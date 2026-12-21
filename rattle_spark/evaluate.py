"""Reference evaluator for rattle-spark-ir/1.

Semantics match Spark 4.3 measurements recorded in docs/semantics.md:
- three-valued logic
- AND/OR evaluate the left operand first; they skip the right operand only
  when the left operand is FALSE (AND) or TRUE (OR)
- CASE WHEN evaluates branches in order and skips untaken values
- a NULL CASE condition is not TRUE, so evaluation continues
- ANSI arithmetic overflow raises; legacy arithmetic wraps
- NULL arithmetic and comparison operands yield NULL and do not overflow
- null-intolerant binary ops evaluate left first (F-046 / EXT-05): a NULL
  left returns NULL without evaluating the right child, so a right-child
  ANSI overflow is suppressed; a left-child overflow still fails
"""

from __future__ import annotations

from typing import Optional, Sequence

from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    Cast,
    CastNull,
    Column,
    Compare,
    Expr,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    Or,
    Project,
)
from rattle_spark.types import (
    DataType,
    OverflowError_,
    OverflowMode,
    SqlValue,
    fits_int,
    wrap_int,
)


def eval_project(project: Project, rows: Sequence[Sequence[SqlValue]]) -> list[list[SqlValue]]:
    out: list[list[SqlValue]] = []
    for row in rows:
        if len(row) != len(project.inputs):
            raise ValueError("row width does not match the input schema")
        out.append([eval_expr(expr, row) for _, expr in project.outputs])
    return out


def eval_expr(expr: Expr, row: Sequence[SqlValue]) -> SqlValue:
    if isinstance(expr, Column):
        return row[expr.index]
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, CastNull):
        return None
    if isinstance(expr, Cast):
        value = eval_expr(expr.child, row)
        if value is None:
            return None
        if expr.dtype is DataType.BOOL or expr.child.dtype is DataType.BOOL:
            raise TypeError("boolean casts are outside Milestone 1")
        number = int(value)
        if expr.dtype is expr.child.dtype or expr.dtype is DataType.INT64:
            return number
        if expr.overflow is OverflowMode.LEGACY:
            return wrap_int(number, expr.dtype)
        if not fits_int(number, expr.dtype):
            raise OverflowError_(f"{expr.dtype.value} cast overflow")
        return number
    if isinstance(expr, IsNull):
        return eval_expr(expr.child, row) is None
    if isinstance(expr, IsNotNull):
        return eval_expr(expr.child, row) is not None
    if isinstance(expr, Not):
        value = eval_expr(expr.child, row)
        if value is None:
            return None
        return not bool(value)
    if isinstance(expr, And):
        left = eval_expr(expr.left, row)
        if left is False:
            return False
        right = eval_expr(expr.right, row)
        if right is False:
            return False
        if left is True and right is True:
            return True
        return None
    if isinstance(expr, Or):
        left = eval_expr(expr.left, row)
        if left is True:
            return True
        right = eval_expr(expr.right, row)
        if right is True:
            return True
        if left is False and right is False:
            return False
        return None
    if isinstance(expr, Compare):
        left = eval_expr(expr.left, row)
        if left is None:
            return None
        right = eval_expr(expr.right, row)
        if right is None:
            return None
        return _compare(expr.op, left, right)
    if isinstance(expr, Arith):
        left = eval_expr(expr.left, row)
        if left is None:
            return None
        right = eval_expr(expr.right, row)
        if right is None:
            return None
        return _arith(expr.op, int(left), int(right), expr.dtype, expr.overflow)
    if isinstance(expr, CaseWhen):
        for cond, value in expr.branches:
            taken = eval_expr(cond, row)
            if taken is True:
                return eval_expr(value, row)
        if expr.otherwise is None:
            return None
        return eval_expr(expr.otherwise, row)
    raise TypeError(type(expr))


def _compare(op: str, left: SqlValue, right: SqlValue) -> bool:
    if op == "eq":
        return left == right
    if op == "neq":
        return left != right
    if op == "lt":
        return left < right  # type: ignore[operator]
    if op == "le":
        return left <= right  # type: ignore[operator]
    if op == "gt":
        return left > right  # type: ignore[operator]
    if op == "ge":
        return left >= right  # type: ignore[operator]
    raise ValueError(op)


def _arith(op: str, left: int, right: int, dtype: DataType, overflow: OverflowMode) -> int:
    if op == "add":
        raw = left + right
    elif op == "sub":
        raw = left - right
    elif op == "mul":
        raw = left * right
    else:
        raise ValueError(op)
    if overflow is OverflowMode.LEGACY:
        return wrap_int(raw, dtype)
    if not fits_int(raw, dtype):
        raise OverflowError_(f"{dtype.value} {op} overflow")
    return raw
