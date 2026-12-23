"""Tiny IR constructors shared by the experimental frontends."""

from __future__ import annotations

from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    CastNull,
    Column,
    Compare,
    Expr,
    IsNotNull,
    Literal,
    Not,
    Or,
    Project,
)
from rattle_core.types import DataType, Field, OverflowMode, fits_int


def int_lit(value: int, dtype: DataType) -> Literal:
    if not fits_int(value, dtype):
        raise ValueError(f"literal {value} does not fit {dtype.value}")
    return Literal(dtype=dtype, nullable=False, value=value)


def bool_lit(value: bool) -> Literal:
    return Literal(dtype=DataType.BOOL, nullable=False, value=value)


def column(name: str, index: int, dtype: DataType, nullable: bool = False) -> Column:
    return Column(dtype=dtype, nullable=nullable, name=name, index=index)


def arith(op: str, left: Expr, right: Expr, overflow: OverflowMode) -> Arith:
    if left.dtype is not right.dtype:
        raise TypeError(f"arithmetic operand dtype mismatch {left.dtype} vs {right.dtype}")
    if left.dtype not in (DataType.INT32, DataType.INT64):
        raise TypeError(f"arithmetic on {left.dtype}")
    return Arith(
        dtype=left.dtype,
        nullable=left.nullable or right.nullable,
        op=op,
        left=left,
        right=right,
        overflow=overflow,
    )


def compare(op: str, left: Expr, right: Expr) -> Compare:
    if left.dtype is not right.dtype:
        raise TypeError(f"comparison dtype mismatch {left.dtype} vs {right.dtype}")
    return Compare(
        dtype=DataType.BOOL,
        nullable=left.nullable or right.nullable,
        op=op,
        left=left,
        right=right,
    )


def land(left: Expr, right: Expr) -> And:
    if left.dtype is not DataType.BOOL or right.dtype is not DataType.BOOL:
        raise TypeError("boolean and requires bool operands")
    return And(
        dtype=DataType.BOOL,
        nullable=left.nullable or right.nullable,
        left=left,
        right=right,
    )


def lor(left: Expr, right: Expr) -> Or:
    if left.dtype is not DataType.BOOL or right.dtype is not DataType.BOOL:
        raise TypeError("boolean or requires bool operands")
    return Or(
        dtype=DataType.BOOL,
        nullable=left.nullable or right.nullable,
        left=left,
        right=right,
    )


def lnot(child: Expr) -> Not:
    if child.dtype is not DataType.BOOL:
        raise TypeError("boolean not requires a bool operand")
    return Not(dtype=DataType.BOOL, nullable=child.nullable, child=child)


def select(cond: Expr, then: Expr, otherwise: Expr) -> CaseWhen:
    if cond.dtype is not DataType.BOOL:
        raise TypeError("condition must be bool")
    if then.dtype is not otherwise.dtype:
        raise TypeError("branch dtype mismatch")
    return CaseWhen(
        dtype=then.dtype,
        nullable=then.nullable or otherwise.nullable,
        branches=((cond, then),),
        otherwise=otherwise,
    )


def coalesce(*args: Expr) -> CaseWhen:
    """``COALESCE(a, b, ...)`` → nested ``CASE WHEN a IS NOT NULL THEN a ELSE …``.

    ``b`` is **not** evaluated when ``a`` is non-NULL (ANSI CASE short-circuit),
    so an overflowing fallback is skipped whenever the primary is present.
    The result is nullable only when every argument is nullable.
    """
    if len(args) < 2:
        raise TypeError("COALESCE needs at least two arguments")
    dtype = args[0].dtype
    for arg in args:
        if arg.dtype is not dtype:
            raise TypeError(f"COALESCE dtype mismatch {dtype} vs {arg.dtype}")
    acc = args[-1]
    for primary in reversed(args[:-1]):
        cond = IsNotNull(dtype=DataType.BOOL, nullable=False, child=primary)
        acc = CaseWhen(
            dtype=dtype,
            nullable=primary.nullable and acc.nullable,
            branches=((cond, primary),),
            otherwise=acc,
        )
    assert isinstance(acc, CaseWhen)
    return acc


def nullif(left: Expr, right: Expr) -> CaseWhen:
    """``NULLIF(a, b)`` → ``CASE WHEN a = b THEN NULL ELSE a END``.

    3VL: if ``a`` is NULL, ``a = b`` is NULL (not TRUE) so the ELSE returns
    ``a`` (NULL). If ``a = b`` is TRUE the THEN is NULL. Otherwise ``a``.
    Overflow: the comparison evaluates ``a`` then ``b`` (F-046). ELSE ``a``
    is a second evaluation only when not equal; an overflowing ``a`` already
    trapped in the comparison, so overflow is unchanged.
    """
    if left.dtype is not right.dtype:
        raise TypeError(f"NULLIF dtype mismatch {left.dtype} vs {right.dtype}")
    cond = compare("eq", left, right)
    null = CastNull(dtype=left.dtype, nullable=True)
    return CaseWhen(
        dtype=left.dtype,
        nullable=True,
        branches=((cond, null),),
        otherwise=left,
    )


def project(
    inputs: list[Field],
    expr: Expr,
    overflow: OverflowMode,
    name: str = "result",
) -> Project:
    return Project(inputs=tuple(inputs), outputs=((name, expr),), overflow=overflow)
