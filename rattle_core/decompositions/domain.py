"""Bounded-domain orig==decomp checks: values, NULL flags, and overflow flags.

This is not SMT. It is the same class of sampled-row gate as
``rattle_spark.gate``: interesting integer points, NULLs, and overflow
boundaries. A disagreement is a hard failure with a concrete witness.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Optional, Sequence

from rattle_core.evaluate import eval_expr
from rattle_core.ir import Project
from rattle_core.types import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    DataType,
    OverflowError_,
    SqlValue,
)

DOMAIN_CAP = 4096

INT32_POINTS: tuple[SqlValue, ...] = (
    INT32_MIN,
    INT32_MIN + 1,
    -2,
    -1,
    0,
    1,
    2,
    3,
    4,
    10,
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
    INT64_MIN,
    INT64_MIN + 1,
    -1,
    0,
    1,
    INT64_MAX - 1,
    INT64_MAX,
)

BOOL_POINTS: tuple[SqlValue, ...] = (False, True)

OVERFLOW = object()


@dataclass(frozen=True)
class Outcome:
    """One evaluation: a value, NULL, or overflow trap."""

    kind: str  # "value" | "null" | "overflow"
    value: object = None

    @staticmethod
    def of(raw: object) -> "Outcome":
        if raw is OVERFLOW:
            return Outcome("overflow")
        if raw is None:
            return Outcome("null")
        return Outcome("value", raw)


@dataclass(frozen=True)
class Witness:
    row: tuple[SqlValue, ...]
    orig: Outcome
    decomp: Outcome
    note: str


@dataclass(frozen=True)
class DomainResult:
    equivalent: bool
    samples: int
    witness: Optional[Witness] = None


def capture(project: Project, row: Sequence[SqlValue]) -> Outcome:
    try:
        value = eval_expr(project.outputs[0][1], row)
    except OverflowError_:
        return Outcome("overflow")
    return Outcome.of(value)


def column_points(dtype: DataType, nullable: bool) -> tuple[SqlValue, ...]:
    if dtype is DataType.BOOL:
        pts = BOOL_POINTS
    elif dtype is DataType.INT64:
        pts = INT64_POINTS
    else:
        pts = INT32_POINTS
    if nullable:
        return (None,) + pts
    return pts


def sample_rows(project: Project, cap: int = DOMAIN_CAP) -> list[tuple[SqlValue, ...]]:
    axes = [column_points(field.dtype, field.nullable) for field in project.inputs]
    rows: list[tuple[SqlValue, ...]] = []
    for row in product(*axes):
        rows.append(row)
        if len(rows) >= cap:
            break
    return rows


def union_rows(
    project: Project,
    extra: Sequence[Sequence[SqlValue]] | None = None,
    cap: int = DOMAIN_CAP,
) -> list[tuple[SqlValue, ...]]:
    """Full sampled domain, plus any extra workload rows not already included."""
    rows = sample_rows(project, cap=cap)
    if not extra:
        return rows
    seen = set(rows)
    for row in extra:
        item = tuple(row)
        if item not in seen:
            seen.add(item)
            rows.append(item)
    return rows


def check_equivalent(
    orig: Project,
    decomp: Project,
    *,
    rows: Sequence[Sequence[SqlValue]] | None = None,
    cap: int = DOMAIN_CAP,
) -> DomainResult:
    """True iff orig and decomp agree on value, NULL, and overflow for every row."""
    if len(orig.inputs) != len(decomp.inputs):
        return DomainResult(
            False,
            0,
            Witness((), Outcome("value"), Outcome("value"), "schema-arity"),
        )
    sampled = list(rows) if rows is not None else sample_rows(orig, cap=cap)
    for row in sampled:
        left = capture(orig, row)
        right = capture(decomp, row)
        if left != right:
            return DomainResult(
                False,
                len(sampled),
                Witness(tuple(row), left, right, "orig!=decomp"),
            )
    return DomainResult(True, len(sampled))


def require_equivalent(orig: Project, decomp: Project, **kwargs) -> DomainResult:
    result = check_equivalent(orig, decomp, **kwargs)
    if not result.equivalent:
        w = result.witness
        detail = "no witness" if w is None else (
            f"{w.note} row={w.row!r} orig={w.orig!r} decomp={w.decomp!r}"
        )
        raise AssertionError(f"orig==decomp failed: {detail}")
    return result


def require_rejected(orig: Project, decomp: Project, **kwargs) -> Witness:
    """Unsound decompositions MUST produce a witness. Missing a witness is a bug."""
    result = check_equivalent(orig, decomp, **kwargs)
    if result.equivalent or result.witness is None:
        raise AssertionError(
            "expected an unsound decomposition to disagree on the sampled domain"
        )
    return result.witness
