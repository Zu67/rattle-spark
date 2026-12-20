"""IR constructors for the kernels exercised by fixtures and the C-ABI harness."""

from __future__ import annotations

from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    CastNull,
    Column,
    Compare,
    IsNull,
    Literal,
    Or,
    Project,
)
from rattle_spark.types import DataType, Field, OverflowMode


def int_add_project(dtype: DataType, overflow: OverflowMode) -> Project:
    a = Column(dtype=dtype, nullable=True, name="a", index=0)
    b = Column(dtype=dtype, nullable=True, name="b", index=1)
    expr = Arith(dtype=dtype, nullable=True, op="add", left=a, right=b, overflow=overflow)
    return Project(
        (Field("a", dtype, True), Field("b", dtype, True)),
        (("result", expr),),
        overflow,
    )


def bool_and_project() -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    expr = And(dtype=DataType.BOOL, nullable=True, left=a, right=b)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def bool_or_project() -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    expr = Or(dtype=DataType.BOOL, nullable=True, left=a, right=b)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def milestone1_case_project() -> Project:
    """CASE query used by the Milestone 1 benchmark."""
    a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.INT32, nullable=True, name="b", index=1)
    missing = Or(
        dtype=DataType.BOOL,
        nullable=False,
        left=IsNull(dtype=DataType.BOOL, nullable=False, child=a),
        right=IsNull(dtype=DataType.BOOL, nullable=False, child=b),
    )
    taken = And(
        dtype=DataType.BOOL,
        nullable=True,
        left=Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="gt",
            left=a,
            right=Literal(dtype=DataType.INT32, nullable=False, value=100),
        ),
        right=Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="lt",
            left=b,
            right=Literal(dtype=DataType.INT32, nullable=False, value=50),
        ),
    )
    add = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=a,
        right=b,
        overflow=OverflowMode.ANSI,
    )
    sub = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="sub",
        left=a,
        right=b,
        overflow=OverflowMode.ANSI,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (missing, CastNull(dtype=DataType.INT32, nullable=True)),
            (taken, add),
        ),
        otherwise=sub,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )
