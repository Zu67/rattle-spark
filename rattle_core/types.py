"""Scalar types, overflow modes, and runtime values for the shared IR.

SQL names ``ANSI`` / ``LEGACY`` are preserved for Spark/SQL frontends.
Language-independent names ``CHECKED`` / ``WRAPPING`` are the same *integer*
overflow behaviors (trap vs two's-complement wrap) but are **not** a silent
substitution of SQL 3-valued NULL or SQL LEGACY wrapping into another
language. Frontends must pick a mode explicitly; Python, JS/TS, and C-like
default to ``CHECKED`` and must never be lowered with ``LEGACY``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union


class DataType(str, Enum):
    BOOL = "bool"
    INT32 = "int32"
    INT64 = "int64"
    NULL = "null"


class OverflowMode(str, Enum):
    """Integer overflow policy stored on every ``Arith`` / narrowing ``Cast``.

    Pairings (codegen / evaluator / AnTT):

    - ``ANSI`` and ``CHECKED`` → ``checked_*`` / ``Fits`` / trap (``Err 1``)
    - ``LEGACY`` and ``WRAPPING`` → ``wrapping_*`` / ``wrapped``

    ``LEGACY`` is SQL-only. Using it for Python, JS, or C-like is a
    ``SemanticsError`` in those frontends.
    """

    ANSI = "ansi"
    LEGACY = "legacy"
    CHECKED = "checked"
    WRAPPING = "wrapping"

    @property
    def wraps(self) -> bool:
        return self in (OverflowMode.LEGACY, OverflowMode.WRAPPING)

    @property
    def traps(self) -> bool:
        return not self.wraps

    @property
    def semantic_name(self) -> str:
        """Language-independent overflow tag for cross-frontend IR comparison."""
        return "wrapping" if self.wraps else "checked"


INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


def bounds(dtype: DataType) -> tuple[int, int]:
    if dtype is DataType.INT32:
        return INT32_MIN, INT32_MAX
    if dtype is DataType.INT64:
        return INT64_MIN, INT64_MAX
    raise ValueError(f"{dtype} is not an integer type")


def wrap_int(value: int, dtype: DataType) -> int:
    lo, hi = bounds(dtype)
    width = hi - lo + 1
    return (value - lo) % width + lo


def fits_int(value: int, dtype: DataType) -> bool:
    lo, hi = bounds(dtype)
    return lo <= value <= hi


SqlValue = Optional[Union[bool, int]]
ScalarValue = SqlValue  # language-independent alias; NULL is still represented as None


@dataclass(frozen=True)
class Field:
    name: str
    dtype: DataType
    nullable: bool


class OverflowError_(Exception):
    """Raised when checked/ANSI arithmetic overflows. Named to avoid clobbering builtins."""


class EvalError(Exception):
    """Raised when a kernel cannot evaluate an input batch."""
