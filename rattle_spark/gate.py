"""Fast pre-push adversarial gate.

A bounded differential semantic regression check on sampled rows through the
reference evaluator and the Catalyst-vs-IR checker. Typical runtime is ~5 ms
(budget 2 seconds). It is not an SMT check, and it does not run
`rattle theorem`, `rattle verdict`, or compiled kernels.

Exercises negatives, INT64_MIN/INT64_MAX, exact `>` vs `>=` thresholds, NULL
three-valued logic, and every CASE branch combination.
"""

from __future__ import annotations

import argparse
import sys
import time
from itertools import product
from typing import Callable, Optional, Sequence

from rattle_spark.catalyst import eval_snapshot
from rattle_spark.check import (
    check_extraction,
    mutate_drop_lt_predicate,
    mutate_gt_to_ge,
    mutate_signed_to_unsigned,
)
from rattle_spark.evaluate import eval_expr
from rattle_spark.ir import And, Arith, CaseWhen, Column, Compare, Literal, Or, Project
from rattle_spark.milestone import case_expected, case_ir, case_snapshot
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_specs
from rattle_spark.types import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    DataType,
    OverflowError_,
    OverflowMode,
    SqlValue,
)

GATE_BUDGET_SECONDS = 2.0

BOOLS: tuple[SqlValue, ...] = (None, False, True)
INT32_POINTS: tuple[SqlValue, ...] = (
    None,
    INT32_MIN,
    INT32_MIN + 1,
    -2,
    -1,
    0,
    1,
    2,
    49,
    50,
    51,
    99,
    100,
    101,
    200,
    INT32_MAX - 1,
    INT32_MAX,
)
INT64_POINTS: tuple[SqlValue, ...] = (
    None,
    INT64_MIN,
    INT64_MIN + 1,
    -1,
    0,
    1,
    INT64_MAX - 1,
    INT64_MAX,
)


class GateFailure(Exception):
    pass


def run_gate() -> list[str]:
    failures: list[str] = []
    for name, fn in _CASES:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - the gate reports every failure
            failures.append(f"{name}: {exc}")
    return failures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Bounded differential semantic regression gate on sampled rows "
            "(~5 ms typical; not SMT; not rattle theorem/verdict)"
        )
    )
    parser.add_argument("--budget", type=float, default=GATE_BUDGET_SECONDS)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    failures = run_gate()
    elapsed = time.perf_counter() - started
    if failures:
        for item in failures:
            print(f"FAIL {item}")
        print(f"adversarial gate failed in {elapsed:.4f}s")
        return 1
    if elapsed > args.budget:
        print(f"FAIL adversarial gate took {elapsed:.4f}s, budget {args.budget}s")
        return 1
    print(f"ok adversarial gate in {elapsed:.4f}s (budget {args.budget}s)")
    return 0


def _case_all_branches() -> None:
    project = case_ir()
    snapshot = case_snapshot()
    seen = {"null": False, "add": False, "sub": False}
    for a, b in product(INT32_POINTS, INT32_POINTS):
        row = (a, b)
        got = _capture(lambda: eval_expr(project.outputs[0][1], row))
        expect = _capture(lambda: case_expected(a, b))
        if got != expect:
            raise GateFailure(f"CASE IR {row}: got {got!r} expected {expect!r}")
        cat = _capture(lambda: eval_snapshot(snapshot, row)[0])
        if cat != expect:
            raise GateFailure(f"CASE snapshot {row}: got {cat!r} expected {expect!r}")
        if a is None or b is None:
            seen["null"] = True
        elif isinstance(a, int) and isinstance(b, int) and a > 100 and b < 50:
            seen["add"] = True
        else:
            seen["sub"] = True
    missing = [name for name, hit in seen.items() if not hit]
    if missing:
        raise GateFailure(f"CASE did not cover branches {missing}")
    result = check_extraction(snapshot, project)
    if not result.equivalent:
        raise GateFailure(f"CASE snapshot/IR mismatch {result.witness}")


def _threshold_gt_vs_ge() -> None:
    a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
    gt = Compare(
        dtype=DataType.BOOL,
        nullable=True,
        op="gt",
        left=a,
        right=Literal(dtype=DataType.INT32, nullable=False, value=100),
    )
    ge = Compare(
        dtype=DataType.BOOL,
        nullable=True,
        op="ge",
        left=a,
        right=Literal(dtype=DataType.INT32, nullable=False, value=100),
    )
    for value in (99, 100, 101, -1, INT32_MIN, INT32_MAX, None):
        got_gt = eval_expr(gt, (value,))
        got_ge = eval_expr(ge, (value,))
        if value is None:
            if got_gt is not None or got_ge is not None:
                raise GateFailure(f"NULL compare returned {got_gt!r}/{got_ge!r}")
            continue
        expect_gt = value > 100
        expect_ge = value >= 100
        if got_gt is not expect_gt or got_ge is not expect_ge:
            raise GateFailure(f"threshold {value}: gt={got_gt!r} ge={got_ge!r}")
        if value == 100 and got_gt is got_ge:
            raise GateFailure("a=100 must distinguish > from >=")


def _null_three_valued() -> None:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    and_expr = And(dtype=DataType.BOOL, nullable=True, left=a, right=b)
    or_expr = Or(dtype=DataType.BOOL, nullable=True, left=a, right=b)
    for left, right in product(BOOLS, BOOLS):
        got_and = eval_expr(and_expr, (left, right))
        got_or = eval_expr(or_expr, (left, right))
        if got_and != _and3(left, right):
            raise GateFailure(f"AND {left!r} {right!r}: {got_and!r}")
        if got_or != _or3(left, right):
            raise GateFailure(f"OR {left!r} {right!r}: {got_or!r}")


def _and3(left: SqlValue, right: SqlValue) -> SqlValue:
    if left is False or right is False:
        return False
    if left is True and right is True:
        return True
    return None


def _or3(left: SqlValue, right: SqlValue) -> SqlValue:
    if left is True or right is True:
        return True
    if left is False and right is False:
        return False
    return None


def _int64_bounds() -> None:
    a = Column(dtype=DataType.INT64, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.INT64, nullable=True, name="b", index=1)
    ansi = Arith(
        dtype=DataType.INT64,
        nullable=True,
        op="add",
        left=a,
        right=b,
        overflow=OverflowMode.ANSI,
    )
    legacy = Arith(
        dtype=DataType.INT64,
        nullable=True,
        op="add",
        left=a,
        right=b,
        overflow=OverflowMode.LEGACY,
    )
    for left, right in product(INT64_POINTS, INT64_POINTS):
        if left is None or right is None:
            if eval_expr(ansi, (left, right)) is not None:
                raise GateFailure(f"NULL INT64 add {left!r}+{right!r}")
            continue
        raw = int(left) + int(right)
        if raw < INT64_MIN or raw > INT64_MAX:
            try:
                eval_expr(ansi, (left, right))
            except OverflowError_:
                pass
            else:
                raise GateFailure(f"ANSI missed INT64 overflow {left}+{right}")
            wrapped = eval_expr(legacy, (left, right))
            # Two's-complement wrap of the 64-bit sum.
            expect = ((raw + 2**63) % 2**64) - 2**63
            if wrapped != expect:
                raise GateFailure(f"legacy wrap {left}+{right}={wrapped!r} expected {expect}")
        else:
            if eval_expr(ansi, (left, right)) != raw:
                raise GateFailure(f"INT64 add {left}+{right}")


def _negatives() -> None:
    project = case_ir()
    rows = [
        (-1, 0),
        (-1, 10),
        (INT32_MIN, 0),
        (INT32_MIN, 1),
        (-200, -3),
        (101, -1),
    ]
    for a, b in rows:
        got = _capture(lambda a=a, b=b: eval_expr(project.outputs[0][1], (a, b)))
        expect = _capture(lambda a=a, b=b: case_expected(a, b))
        if got != expect:
            raise GateFailure(f"negative CASE {(a, b)}: {got!r} != {expect!r}")


def _escape_classes_still_rejected() -> None:
    snapshot = case_snapshot()
    honest = case_ir()
    mutated = (
        mutate_gt_to_ge(honest),
        mutate_signed_to_unsigned(honest),
        mutate_drop_lt_predicate(honest),
    )
    for project in mutated:
        result = check_extraction(snapshot, project)
        if result.equivalent:
            raise GateFailure("mutated IR passed the checker")


def _preopt_specs_keep_predicates() -> None:
    specs = generate_specs(case_ir())
    if "pos 100" not in specs or "pos 50" not in specs:
        raise GateFailure("pre-opt CASE specs dropped a threshold literal")
    if "ltb_ℤ" not in specs:
        raise GateFailure("pre-opt CASE specs dropped a signed comparison")
    dead = _dead_branch_project()
    optimized = optimize(dead).project
    pre_specs = generate_specs(dead)
    post_specs = generate_specs(optimized)
    if pre_specs == post_specs:
        raise GateFailure("optimizer deleted the dead branch but specs were identical")
    if "pos 7" not in pre_specs:
        raise GateFailure("pre-opt specs lost the ELSE literal")


def _dead_branch_project() -> Project:
    overflow = Arith(
        dtype=DataType.INT32,
        nullable=False,
        op="add",
        left=Literal(dtype=DataType.INT32, nullable=False, value=INT32_MAX),
        right=Literal(dtype=DataType.INT32, nullable=False, value=1),
        overflow=OverflowMode.ANSI,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=False,
        branches=((Literal(dtype=DataType.BOOL, nullable=False, value=False), overflow),),
        otherwise=Literal(dtype=DataType.INT32, nullable=False, value=7),
    )
    return Project(inputs=(), outputs=(("result", expr),), overflow=OverflowMode.ANSI)


def _capture(fn: Callable[[], SqlValue]) -> object:
    try:
        return fn()
    except OverflowError_:
        return "overflow"


_CASES: tuple[tuple[str, Callable[[], None]], ...] = (
    ("case-all-branches", _case_all_branches),
    ("threshold-gt-vs-ge", _threshold_gt_vs_ge),
    ("null-three-valued", _null_three_valued),
    ("int64-bounds", _int64_bounds),
    ("negatives", _negatives),
    ("escape-classes", _escape_classes_still_rejected),
    ("preopt-specs", _preopt_specs_keep_predicates),
)


if __name__ == "__main__":
    sys.exit(main())
