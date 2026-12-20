"""IR builders for Milestone 1 kernels and the multi-op helper tests."""

from rattle_spark.ir import And, Arith, CaseWhen, Column, Compare, IsNull, Literal, Or, Project
from rattle_spark.types import DataType, Field, OverflowMode


def col(name, index, dtype=DataType.INT32, nullable=True):
    return Column(dtype=dtype, nullable=nullable, name=name, index=index)


def lit(value, dtype=DataType.INT32):
    return Literal(dtype=dtype, nullable=value is None, value=value)


def ansi_add(left, right, dtype=DataType.INT32):
    return Arith(
        dtype=dtype,
        nullable=True,
        op="add",
        left=left,
        right=right,
        overflow=OverflowMode.ANSI,
    )


def add_chain(ops: int, dtype=DataType.INT32, overflow=OverflowMode.ANSI) -> Project:
    """Left-associated `a + b + a + b + ...` with `ops` additions."""
    a = col("a", 0, dtype)
    b = col("b", 1, dtype)
    expr = a
    for index in range(ops):
        expr = Arith(
            dtype=dtype,
            nullable=True,
            op="add",
            left=expr,
            right=b if index % 2 == 0 else a,
            overflow=overflow,
        )
    return Project(
        (Field("a", dtype, True), Field("b", dtype, True)),
        (("result", expr),),
        overflow,
    )


def int32_ansi_add() -> Project:
    return add_chain(1)


def int64_ansi_add() -> Project:
    return add_chain(1, dtype=DataType.INT64, overflow=OverflowMode.ANSI)


def int64_legacy_add() -> Project:
    return add_chain(1, dtype=DataType.INT64, overflow=OverflowMode.LEGACY)


def bool_and() -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", And(DataType.BOOL, True, a, b)),),
        OverflowMode.ANSI,
    )


def bool_or() -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", Or(DataType.BOOL, True, a, b)),),
        OverflowMode.ANSI,
    )


def milestone_case() -> Project:
    a = col("a", 0)
    b = col("b", 1)
    null_pred = Or(
        DataType.BOOL,
        True,
        IsNull(DataType.BOOL, False, a),
        IsNull(DataType.BOOL, False, b),
    )
    taken = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "gt", a, lit(100)),
        Compare(DataType.BOOL, True, "lt", b, lit(50)),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (null_pred, lit(None)),
            (
                taken,
                Arith(
                    DataType.INT32,
                    True,
                    "add",
                    a,
                    b,
                    OverflowMode.ANSI,
                ),
            ),
        ),
        otherwise=Arith(
            DataType.INT32,
            True,
            "sub",
            a,
            b,
            OverflowMode.ANSI,
        ),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def nested_case_arith(extra_adds: int = 8) -> Project:
    """Nested CASE plus an arithmetic chain, well above the 10-op cliff."""
    a = col("a", 0)
    b = col("b", 1)
    inner = ansi_add(a, b)
    for _ in range(extra_adds):
        inner = ansi_add(inner, b)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Compare(DataType.BOOL, True, "gt", a, lit(0)),
                CaseWhen(
                    dtype=DataType.INT32,
                    nullable=True,
                    branches=(
                        (
                            Compare(DataType.BOOL, True, "gt", b, lit(0)),
                            inner,
                        ),
                    ),
                    otherwise=Arith(
                        DataType.INT32,
                        True,
                        "sub",
                        a,
                        b,
                        OverflowMode.ANSI,
                    ),
                ),
            ),
        ),
        otherwise=a,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


MILESTONE_KERNELS = {
    "int32_ansi_add": int32_ansi_add,
    "milestone_case": milestone_case,
    "bool_and": bool_and,
    "bool_or": bool_or,
    "int64_ansi_add": int64_ansi_add,
    "int64_legacy_add": int64_legacy_add,
}
