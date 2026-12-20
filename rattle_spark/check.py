"""Pre-extraction Catalyst-vs-IR checker.

A fast bounded differential semantic regression check on sampled rows: it
interprets a frozen Catalyst snapshot independently of extraction and
compares every output's name and value to the extracted IR on a bounded
domain of interesting values. It is not an SMT check, and it does not run
`rattle theorem`, `rattle verdict`, or compiled kernels. Typical runtime is
a few milliseconds (budget 0.2s for Milestone 1). It emits a concrete
witness for the known extractor escape classes:

1. boundary off-by-one (`GreaterThan` extracted as `>=`, witness `a = 100`)
2. signed compared as unsigned (witness a negative value)
3. dropped predicate (`b < 50` removed, witness `a = 101`, `b = 50`)
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from itertools import product
from typing import Callable, Iterable, Optional, Sequence

from rattle_spark.catalyst import (
    CatalystSnapshot,
    catalyst_literals,
    dtype_from_catalyst,
    eval_snapshot,
)
from rattle_spark.evaluate import eval_expr
from rattle_spark.ir import (
    And,
    Arith,
    Compare,
    Expr,
    Literal,
    Project,
    replace_children,
    walk,
)
from rattle_spark.types import (
    DataType,
    OverflowError_,
    OverflowMode,
    SqlValue,
    bounds,
    fits_int,
)

CHECK_BUDGET_SECONDS = 0.2
DOMAIN_CAP = 4096


@dataclass(frozen=True)
class Witness:
    assignment: dict[str, SqlValue]
    catalyst: object
    ir: object
    note: str

    def as_row(self, names: Sequence[str]) -> tuple[SqlValue, ...]:
        return tuple(self.assignment[name] for name in names)


@dataclass(frozen=True)
class CheckResult:
    equivalent: bool
    elapsed: float
    samples: int
    witness: Optional[Witness] = None


class ExtractionMismatch(Exception):
    def __init__(self, result: CheckResult):
        witness = result.witness
        detail = "no witness" if witness is None else (
            f"{witness.note}: assignment={witness.assignment} "
            f"catalyst={witness.catalyst!r} ir={witness.ir!r}"
        )
        super().__init__(f"Catalyst snapshot disagrees with extracted IR ({detail})")
        self.result = result


def check_extraction(snapshot: CatalystSnapshot, project: Project) -> CheckResult:
    started = time.perf_counter()
    mismatch = _schema_mismatch(snapshot, project)
    if mismatch is not None:
        return CheckResult(False, time.perf_counter() - started, 0, mismatch)
    names = [field.name for field in snapshot.inputs]
    domain = list(_domain(snapshot, project))
    preferred = []
    for known in KNOWN_WITNESS_ROWS:
        if set(known) <= set(names):
            preferred.append(tuple(known.get(name, 0) for name in names))
    seen = set(preferred)
    domain = preferred + [row for row in domain if row not in seen]
    for row in domain:
        assignment = {name: value for name, value in zip(names, row)}
        cat_vals = _capture(lambda: tuple(eval_snapshot(snapshot, row)))
        ir_vals = _capture(
            lambda: tuple(eval_expr(expr, row) for _, expr in project.outputs)
        )
        if cat_vals == "overflow" or ir_vals == "overflow":
            if cat_vals != ir_vals:
                note = _classify(assignment, cat_vals, ir_vals)
                witness = Witness(
                    assignment=assignment, catalyst=cat_vals, ir=ir_vals, note=note
                )
                return CheckResult(
                    False, time.perf_counter() - started, domain.index(row) + 1, witness
                )
            continue
        for (snap_name, _), (ir_name, _), cat, ir in zip(
            snapshot.outputs, project.outputs, cat_vals, ir_vals
        ):
            if snap_name != ir_name:
                witness = Witness(
                    assignment=assignment,
                    catalyst=snap_name,
                    ir=ir_name,
                    note="output name mismatch",
                )
                return CheckResult(
                    False, time.perf_counter() - started, domain.index(row) + 1, witness
                )
            if cat != ir:
                note = _classify(assignment, cat, ir)
                if len(project.outputs) > 1:
                    note = f"output {ir_name}: {note}"
                witness = Witness(assignment=assignment, catalyst=cat, ir=ir, note=note)
                return CheckResult(
                    False, time.perf_counter() - started, domain.index(row) + 1, witness
                )
    return CheckResult(True, time.perf_counter() - started, len(domain), None)


def require_equivalent(snapshot: CatalystSnapshot, project: Project) -> CheckResult:
    result = check_extraction(snapshot, project)
    if not result.equivalent:
        raise ExtractionMismatch(result)
    return result


def mutate_gt_to_ge(project: Project) -> Project:
    """Escape class 1: `a > 100` extracted as `a >= 100`."""

    def rewrite(expr: Expr) -> Expr:
        if isinstance(expr, Compare) and expr.op == "gt":
            return Compare(
                dtype=expr.dtype,
                nullable=expr.nullable,
                op="ge",
                left=expr.left,
                right=expr.right,
            )
        return expr

    return _map_project(project, rewrite)


def mutate_signed_to_unsigned(project: Project) -> Project:
    """Escape class 2: integer compares evaluated in the unsigned domain.

    Adding the type minimum with wrapping addition flips the sign bit, which
    is the two's-complement encoding of unsigned comparison.
    """

    def rewrite(expr: Expr) -> Expr:
        if isinstance(expr, Compare) and expr.left.dtype in {DataType.INT32, DataType.INT64}:
            return Compare(
                dtype=expr.dtype,
                nullable=expr.nullable,
                op=expr.op,
                left=_unsigned_bias(expr.left),
                right=_unsigned_bias(expr.right),
            )
        return expr

    return _map_project(project, rewrite)


def mutate_drop_lt_predicate(project: Project) -> Project:
    """Escape class 3: drop `b < 50` from `a > 100 AND b < 50`."""

    def rewrite(expr: Expr) -> Expr:
        if isinstance(expr, And) and isinstance(expr.right, Compare) and expr.right.op == "lt":
            return expr.left
        return expr

    return _map_project(project, rewrite)


def expected_off_by_one_witness() -> dict[str, SqlValue]:
    # a = 100 is the GreaterThan boundary; b = 1 keeps the AND's right side true
    # so `>=` takes the THEN branch and `>` takes ELSE.
    return {"a": 100, "b": 1}


def expected_unsigned_witness() -> dict[str, SqlValue]:
    return {"a": -1, "b": 1}


def expected_dropped_predicate_witness() -> dict[str, SqlValue]:
    return {"a": 101, "b": 50}


KNOWN_WITNESS_ROWS: tuple[dict[str, SqlValue], ...] = (
    expected_off_by_one_witness(),
    expected_unsigned_witness(),
    expected_dropped_predicate_witness(),
)


def run_escape_class_suite() -> list[str]:
    """Regression suite that preserves the three known witnesses."""
    from rattle_spark.milestone import case_ir, case_snapshot

    snapshot = case_snapshot()
    honest = case_ir()
    failures: list[str] = []

    honest_result = check_extraction(snapshot, honest)
    if not honest_result.equivalent:
        failures.append(f"honest extraction rejected: {honest_result.witness}")

    cases = (
        (
            "boundary off-by-one",
            mutate_gt_to_ge(honest),
            expected_off_by_one_witness(),
            "off-by-one",
        ),
        (
            "signed-to-unsigned",
            mutate_signed_to_unsigned(honest),
            expected_unsigned_witness(),
            "signed-unsigned",
        ),
        (
            "dropped predicate",
            mutate_drop_lt_predicate(honest),
            expected_dropped_predicate_witness(),
            "dropped-predicate",
        ),
    )
    for title, mutated, expected, tag in cases:
        result = check_extraction(snapshot, mutated)
        if result.equivalent or result.witness is None:
            failures.append(f"{title}: mutated IR was accepted")
            continue
        if not _contains(result.witness.assignment, expected):
            failures.append(
                f"{title}: expected witness {expected}, got {result.witness.assignment} ({result.witness.note})"
            )
            continue
        if tag not in result.witness.note:
            failures.append(f"{title}: witness note {result.witness.note!r} missing {tag!r}")
    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Bounded differential Catalyst-vs-IR check on sampled rows "
            "(not SMT; not rattle theorem/verdict)"
        )
    )
    parser.add_argument("--budget", type=float, default=CHECK_BUDGET_SECONDS)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    failures = run_escape_class_suite()
    elapsed = time.perf_counter() - started
    if failures:
        for item in failures:
            print(f"FAIL {item}")
        print(f"checker failed in {elapsed:.4f}s")
        return 1
    if elapsed > args.budget:
        print(f"FAIL checker took {elapsed:.4f}s, budget {args.budget}s")
        return 1
    print(f"ok catalyst-vs-ir checker in {elapsed:.4f}s (budget {args.budget}s)")
    return 0


def _schema_mismatch(snapshot: CatalystSnapshot, project: Project) -> Optional[Witness]:
    if len(snapshot.inputs) != len(project.inputs):
        return Witness({}, "schema", "schema", "input count mismatch")
    if len(snapshot.outputs) != len(project.outputs):
        return Witness({}, "schema", "schema", "output count mismatch")
    for snap, ir in zip(snapshot.inputs, project.inputs):
        if snap.name != ir.name:
            return Witness({}, snap.name, ir.name, "input name mismatch")
        if dtype_from_catalyst(snap.dtype) is not ir.dtype:
            return Witness({snap.name: None}, snap.dtype, ir.dtype.value, "input type mismatch")
    for (snap_name, _), (ir_name, _) in zip(snapshot.outputs, project.outputs):
        if snap_name != ir_name:
            return Witness({}, snap_name, ir_name, "output name mismatch")
    return None


def _domain(snapshot: CatalystSnapshot, project: Project) -> Iterable[tuple[SqlValue, ...]]:
    extras: dict[str, set[int]] = {field.name: set() for field in snapshot.inputs}
    for _, expr in snapshot.outputs:
        for literal in catalyst_literals(expr):
            for field in snapshot.inputs:
                extras[field.name].add(literal)
    for _, expr in project.outputs:
        for node in walk(expr):
            if isinstance(node, Literal) and isinstance(node.value, int):
                for field in snapshot.inputs:
                    extras[field.name].add(int(node.value))
    axes = []
    for field, ir_field in zip(snapshot.inputs, project.inputs):
        axes.append(_interesting(ir_field.dtype, extras[field.name]))
    sizes = [len(axis) for axis in axes]
    total = 1
    for size in sizes:
        total *= size
    if total <= DOMAIN_CAP:
        return product(*axes)
    # Cap: all-boundary product of a reduced per-column set, still includes
    # NULL, signs, type bounds, and every literal threshold.
    reduced = []
    for field, ir_field in zip(snapshot.inputs, project.inputs):
        reduced.append(_interesting(ir_field.dtype, extras[field.name], compact=True))
    return product(*reduced)


def _interesting(dtype: DataType, extra: set[int], compact: bool = False) -> list[SqlValue]:
    if dtype is DataType.BOOL:
        return [None, False, True]
    lo, hi = bounds(dtype)
    values: set[Optional[int]] = {None, lo, lo + 1, -1, 0, 1, hi - 1, hi, 49, 50, 51, 99, 100, 101}
    if compact:
        values = {None, lo, -1, 0, 1, hi}
    values.update(extra)
    for literal in list(extra):
        values.add(literal - 1)
        values.add(literal + 1)
    out: list[SqlValue] = []
    seen: set[object] = set()
    for value in values:
        if value is None:
            key: object = None
        elif not fits_int(int(value), dtype):
            continue
        else:
            key = int(value)
        if key in seen:
            continue
        seen.add(key)
        out.append(None if key is None else int(key))
    out.sort(key=lambda item: (item is not None, item is None or item))
    return out


def _capture(fn: Callable[[], SqlValue]) -> object:
    try:
        return fn()
    except OverflowError_:
        return "overflow"


def _classify(assignment: dict[str, SqlValue], catalyst: object, ir: object) -> str:
    a = assignment.get("a")
    b = assignment.get("b")
    if a == 100 and catalyst != ir:
        return "off-by-one: GreaterThan vs GreaterThanOrEqual at a=100"
    if isinstance(a, int) and a < 0 and catalyst != ir:
        return "signed-unsigned: negative signed value disagreed with unsigned compare"
    if a == 101 and b == 50 and catalyst != ir:
        return "dropped-predicate: b<50 was required at a=101 b=50"
    return "counterexample"


def _contains(assignment: dict[str, SqlValue], expected: dict[str, SqlValue]) -> bool:
    return all(assignment.get(key) == value for key, value in expected.items())


def _unsigned_bias(expr: Expr) -> Expr:
    lo, _hi = bounds(expr.dtype)
    return Arith(
        dtype=expr.dtype,
        nullable=expr.nullable,
        op="add",
        left=expr,
        right=Literal(dtype=expr.dtype, nullable=False, value=lo),
        overflow=OverflowMode.LEGACY,
    )


def _map_expr(expr: Expr, fn: Callable[[Expr], Expr]) -> Expr:
    children = tuple(_map_expr(child, fn) for child in expr.children())
    if children:
        expr = replace_children(expr, children)
    return fn(expr)


def _map_project(project: Project, fn: Callable[[Expr], Expr]) -> Project:
    outputs = tuple((name, _map_expr(expr, fn)) for name, expr in project.outputs)
    return Project(inputs=project.inputs, outputs=outputs, overflow=project.overflow)


if __name__ == "__main__":
    sys.exit(main())
