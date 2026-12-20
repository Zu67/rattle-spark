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


def add_chain_with_constant_fold(ops: int = 12, dtype=DataType.INT32) -> Project:
    """12-add ANSI chain whose first add is `a + (1 + 2)` (constant-foldable).

    After folding, helper roots no longer match the pre-opt tree by
    `canonical()`; binding must use pre-opt subtree origin (F-036).
    `ops` counts IR additions, including the inner `1+2`.
    """
    a = col("a", 0, dtype)
    b = col("b", 1, dtype)
    inner = ansi_add(lit(1, dtype), lit(2, dtype), dtype=dtype)
    expr = ansi_add(a, inner, dtype=dtype)
    for index in range(max(0, ops - 2)):
        expr = Arith(
            dtype=dtype,
            nullable=True,
            op="add",
            left=expr,
            right=b if index % 2 == 0 else a,
            overflow=OverflowMode.ANSI,
        )
    return Project(
        (Field("a", dtype, True), Field("b", dtype, True)),
        (("result", expr),),
        OverflowMode.ANSI,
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


INT32_MAX = 2147483647


def overflow_add():
    return ansi_add(lit(INT32_MAX), lit(1))


def _chain_expr(ops: int = 12):
    return add_chain(ops).outputs[0][1]


def dead_false_overflow_else_12add() -> Project:
    """CASE WHEN false THEN INT32_MAX+1 ELSE 12-add. Optimizer drops the THEN."""
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((lit(False, DataType.BOOL), overflow_add()),),
        otherwise=_chain_expr(12),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def dead_null_overflow_else_12add() -> Project:
    """NULL CASE condition is not taken; overflowing THEN is dead."""
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Literal(dtype=DataType.BOOL, nullable=True, value=None),
                overflow_add(),
            ),
        ),
        otherwise=_chain_expr(12),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def dead_false_overflow_when_12add() -> Project:
    """Dead overflowing branch before a live 12-add WHEN."""
    a = col("a", 0)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (lit(False, DataType.BOOL), overflow_add()),
            (Compare(DataType.BOOL, True, "gt", a, lit(0)), _chain_expr(12)),
        ),
        otherwise=a,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def dead_true_12add_else_overflow() -> Project:
    """TRUE 12-add THEN; overflowing ELSE is unreachable."""
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((lit(True, DataType.BOOL), _chain_expr(12)),),
        otherwise=overflow_add(),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


DEAD_CASE_KERNELS = {
    "dead_false_overflow_else_12add": dead_false_overflow_else_12add,
    "dead_null_overflow_else_12add": dead_null_overflow_else_12add,
    "dead_false_overflow_when_12add": dead_false_overflow_when_12add,
    "dead_true_12add_else_overflow": dead_true_12add_else_overflow,
}


MILESTONE_KERNELS = {
    "int32_ansi_add": int32_ansi_add,
    "milestone_case": milestone_case,
    "bool_and": bool_and,
    "bool_or": bool_or,
    "int64_ansi_add": int64_ansi_add,
    "int64_legacy_add": int64_legacy_add,
}
