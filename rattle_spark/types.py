"""Scalar types and three-valued runtime values for the Milestone 1 IR."""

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
    ANSI = "ansi"
    LEGACY = "legacy"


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


@dataclass(frozen=True)
class Field:
    name: str
    dtype: DataType
    nullable: bool


class OverflowError_(Exception):
    """Raised when ANSI arithmetic overflows. Named to avoid clobbering builtins."""


class EvalError(Exception):
    """Raised when a kernel cannot evaluate an input batch."""
