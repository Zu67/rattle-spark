"""IR builders for Milestone 1 kernels and the multi-op helper tests."""

from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    Column,
    Compare,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    Or,
    Project,
)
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


def select_a_plus_one() -> Project:
    """1-column `SELECT a + 1`."""
    a = col("a", 0)
    expr = ansi_add(a, lit(1))
    return Project((Field("a", DataType.INT32, True),), (("result", expr),), OverflowMode.ANSI)


def three_col_case() -> Project:
    """3-column `SELECT CASE WHEN a > 0 THEN b + c ELSE c - b END`."""
    a, b, c = col("a", 0), col("b", 1), col("c", 2)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Compare(DataType.BOOL, True, "gt", a, lit(0)),
                ansi_add(b, c),
            ),
        ),
        otherwise=Arith(
            DataType.INT32,
            True,
            "sub",
            c,
            b,
            OverflowMode.ANSI,
        ),
    )
    return Project(
        (
            Field("a", DataType.INT32, True),
            Field("b", DataType.INT32, True),
            Field("c", DataType.INT32, True),
        ),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def four_col_null_logic() -> Project:
    """4-column 3-valued `AND`/`OR`/`NOT` + `CASE`."""
    a = col("a", 0, DataType.BOOL)
    b = col("b", 1, DataType.BOOL)
    c = col("c", 2, DataType.BOOL)
    d = col("d", 3)
    pred = Or(
        DataType.BOOL,
        True,
        And(DataType.BOOL, True, a, b),
        Not(DataType.BOOL, True, c),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred, d),),
        otherwise=lit(0),
    )
    return Project(
        (
            Field("a", DataType.BOOL, True),
            Field("b", DataType.BOOL, True),
            Field("c", DataType.BOOL, True),
            Field("d", DataType.INT32, True),
        ),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def three_col_mixed_bool_int64() -> Project:
    """3-column mixed `BOOL`/`INT64` with non-`a` names: `f`, `x`, `y`."""
    flag = col("f", 0, DataType.BOOL)
    x = col("x", 1, DataType.INT64)
    y = col("y", 2, DataType.INT64)
    expr = CaseWhen(
        dtype=DataType.INT64,
        nullable=True,
        branches=((flag, ansi_add(x, y, dtype=DataType.INT64)),),
        otherwise=Arith(
            DataType.INT64,
            True,
            "sub",
            y,
            x,
            OverflowMode.ANSI,
        ),
    )
    return Project(
        (
            Field("f", DataType.BOOL, True),
            Field("x", DataType.INT64, True),
            Field("y", DataType.INT64, True),
        ),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def five_col_sum() -> Project:
    """5-column `SELECT a + b + c + d + e`."""
    cols = [col(name, index) for index, name in enumerate("abcde")]
    expr = cols[0]
    for extra in cols[1:]:
        expr = ansi_add(expr, extra)
    return Project(
        tuple(Field(name, DataType.INT32, True) for name in "abcde"),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def int64_ansi_add() -> Project:
    return add_chain(1, dtype=DataType.INT64, overflow=OverflowMode.ANSI)


def int64_legacy_add() -> Project:
    return add_chain(1, dtype=DataType.INT64, overflow=OverflowMode.LEGACY)


def bool_and(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", And(DataType.BOOL, True, a, b)),),
        overflow,
    )


def bool_or(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", Or(DataType.BOOL, True, a, b)),),
        overflow,
    )


def bool_not(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    p = Column(dtype=DataType.BOOL, nullable=True, name="p", index=0)
    return Project(
        (Field("p", DataType.BOOL, True),),
        (("result", Not(DataType.BOOL, True, p)),),
        overflow,
    )


def bool_and_gt_zero(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """SELECT p AND (b + 1 > 0)."""
    p = Column(dtype=DataType.BOOL, nullable=True, name="p", index=0)
    b = col("b", 1)
    plus = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=b,
        right=lit(1),
        overflow=overflow,
    )
    pred = Compare(DataType.BOOL, True, "gt", plus, lit(0))
    return Project(
        (Field("p", DataType.BOOL, True), Field("b", DataType.INT32, True)),
        (("result", And(DataType.BOOL, True, p, pred)),),
        overflow,
    )


def select_is_null(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    a = col("a", 0)
    return Project(
        (Field("a", DataType.INT32, True),),
        (("result", IsNull(DataType.BOOL, False, a)),),
        overflow,
    )


def select_is_not_null(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    a = col("a", 0)
    return Project(
        (Field("a", DataType.INT32, True),),
        (("result", IsNotNull(DataType.BOOL, False, a)),),
        overflow,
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


def g1_case_gt100() -> Project:
    """Milestone 1 CASE: `WHEN a > 100 THEN a + b WHEN a > 50 THEN a - b ELSE b`."""
    a, b = col("a", 0), col("b", 1)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Compare(DataType.BOOL, True, "gt", a, lit(100)),
                ansi_add(a, b),
            ),
            (
                Compare(DataType.BOOL, True, "gt", a, lit(50)),
                Arith(DataType.INT32, True, "sub", a, b, OverflowMode.ANSI),
            ),
        ),
        otherwise=b,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def g1_five_col_compound() -> Project:
    """`CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END`."""
    a, b, c_, d, e = (col(n, i) for i, n in enumerate("abcde"))
    pred = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "lt", ansi_add(a, b), c_),
        Compare(DataType.BOOL, True, "eq", d, e),
    )
    then = Arith(DataType.INT32, True, "mul", a, lit(3), OverflowMode.ANSI)
    otherwise = Arith(DataType.INT32, True, "sub", b, a, OverflowMode.ANSI)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred, then),),
        otherwise=otherwise,
    )
    return Project(
        tuple(Field(n, DataType.INT32, True) for n in "abcde"),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def g1_int64_case_or_not() -> Project:
    """INT64 `CASE WHEN NOT (a > b) OR (c = d) THEN a + e ELSE a - e END`."""
    a, b, c_, d, e = (col(n, i, DataType.INT64) for i, n in enumerate("abcde"))
    pred = Or(
        DataType.BOOL,
        True,
        Not(
            DataType.BOOL,
            True,
            Compare(DataType.BOOL, True, "gt", a, b),
        ),
        Compare(DataType.BOOL, True, "eq", c_, d),
    )
    then = Arith(DataType.INT64, True, "add", a, e, OverflowMode.ANSI)
    otherwise = Arith(DataType.INT64, True, "sub", a, e, OverflowMode.ANSI)
    expr = CaseWhen(
        dtype=DataType.INT64,
        nullable=True,
        branches=((pred, then),),
        otherwise=otherwise,
    )
    return Project(
        tuple(Field(n, DataType.INT64, True) for n in "abcde"),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def ext04_live_condition_overflow(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """`CASE WHEN (a + b) < c THEN a ELSE c END` — live condition arithmetic."""
    a, b, c_ = col("a", 0), col("b", 1), col("c", 2)
    pred = Compare(
        DataType.BOOL,
        True,
        "lt",
        Arith(DataType.INT32, True, "add", a, b, overflow),
        c_,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred, a),),
        otherwise=c_,
    )
    return Project(
        (
            Field("a", DataType.INT32, True),
            Field("b", DataType.INT32, True),
            Field("c", DataType.INT32, True),
        ),
        (("result", expr),),
        overflow,
    )


def ext04_shadowed_condition_overflow(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`CASE WHEN a > 0 THEN a WHEN (a + b) < c THEN c ELSE b END`.

    An overflowing second WHEN must not fire when the first WHEN is taken.
    """
    a, b, c_ = col("a", 0), col("b", 1), col("c", 2)
    pred2 = Compare(
        DataType.BOOL,
        True,
        "lt",
        Arith(DataType.INT32, True, "add", a, b, overflow),
        c_,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (Compare(DataType.BOOL, True, "gt", a, lit(0)), a),
            (pred2, c_),
        ),
        otherwise=b,
    )
    return Project(
        (
            Field("a", DataType.INT32, True),
            Field("b", DataType.INT32, True),
            Field("c", DataType.INT32, True),
        ),
        (("result", expr),),
        overflow,
    )


def ext05_left_null_right_add_overflow(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`a - (b + 1)` — F-046: NULL left suppresses right-child ANSI overflow."""
    a, b = col("a", 0), col("b", 1)
    right = Arith(DataType.INT32, True, "add", b, lit(1), overflow)
    expr = Arith(DataType.INT32, True, "sub", a, right, overflow)
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def ext06_row_id_minus_growth_plus_one(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`row_id - (growth + 1)` — EXT-06: names containing `row` stay intact."""
    row_id, growth = col("row_id", 0), col("growth", 1)
    right = Arith(DataType.INT32, True, "add", growth, lit(1), overflow)
    expr = Arith(DataType.INT32, True, "sub", row_id, right, overflow)
    return Project(
        (Field("row_id", DataType.INT32, True), Field("growth", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def ext05_left_null_right_cmp_overflow(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`a < (b + 1)` — F-046 compare form of right-child overflow."""
    a, b = col("a", 0), col("b", 1)
    right = Arith(DataType.INT32, True, "add", b, lit(1), overflow)
    expr = Compare(DataType.BOOL, True, "lt", a, right)
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def ext05_left_overflow_right_null_add(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`(b + 1) - a` — left child overflows even when `a` is NULL."""
    a, b = col("a", 0), col("b", 1)
    left = Arith(DataType.INT32, True, "add", b, lit(1), overflow)
    expr = Arith(DataType.INT32, True, "sub", left, a, overflow)
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def ext05_left_overflow_right_null_cmp(
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """`(b + 1) < a` — left-child overflow is live regardless of `a`."""
    a, b = col("a", 0), col("b", 1)
    left = Arith(DataType.INT32, True, "add", b, lit(1), overflow)
    expr = Compare(DataType.BOOL, True, "lt", left, a)
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def compound_plus_literal(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """F-071: `(n1 + n2) + 1` — literal combined with a compound subexpression."""
    n1, n2 = col("n1", 0), col("n2", 1)
    inner = Arith(DataType.INT32, True, "add", n1, n2, overflow)
    expr = Arith(DataType.INT32, True, "add", inner, lit(1), overflow)
    return Project(
        (Field("n1", DataType.INT32, True), Field("n2", DataType.INT32, True)),
        (("res", expr),),
        overflow,
    )


def literal_plus_compound(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """F-071: `1 + (n1 + n2)` — left-literal + compound."""
    n1, n2 = col("n1", 0), col("n2", 1)
    inner = Arith(DataType.INT32, True, "add", n1, n2, overflow)
    expr = Arith(DataType.INT32, True, "add", lit(1), inner, overflow)
    return Project(
        (Field("n1", DataType.INT32, True), Field("n2", DataType.INT32, True)),
        (("res", expr),),
        overflow,
    )


def ge_then_nested_arith(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """F-072: `CASE WHEN p >= q THEN (p - r) + (q * 2) ELSE (r - p) + 5 END`."""
    p, q, r = col("p", 0), col("q", 1), col("r", 2)
    then = Arith(
        DataType.INT32,
        True,
        "add",
        Arith(DataType.INT32, True, "sub", p, r, overflow),
        Arith(DataType.INT32, True, "mul", q, lit(2), overflow),
        overflow,
    )
    otherwise = Arith(
        DataType.INT32,
        True,
        "add",
        Arith(DataType.INT32, True, "sub", r, p, overflow),
        lit(5),
        overflow,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((Compare(DataType.BOOL, True, "ge", p, q), then),),
        otherwise=otherwise,
    )
    return Project(
        (
            Field("p", DataType.INT32, True),
            Field("q", DataType.INT32, True),
            Field("r", DataType.INT32, True),
        ),
        (("res", expr),),
        overflow,
    )


def le_ge_bool_compound() -> Project:
    """F-072: Kleene `<=` / `>=` / `!=` compound BOOL."""
    m1, m2, m3, m4 = (col(n, i) for i, n in enumerate(("m1", "m2", "m3", "m4")))
    left = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "lt", m1, m2),
        Compare(DataType.BOOL, True, "ge", m3, m4),
    )
    right = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "neq", m1, m4),
        Not(DataType.BOOL, True, Compare(DataType.BOOL, True, "le", m2, lit(0))),
    )
    expr = Or(DataType.BOOL, True, left, right)
    return Project(
        tuple(Field(n, DataType.INT32, True) for n in ("m1", "m2", "m3", "m4")),
        (("res", expr),),
        OverflowMode.ANSI,
    )


def case_nested_arith_nolit(
    overflow: OverflowMode = OverflowMode.ANSI,
    dtype: DataType = DataType.INT32,
) -> Project:
    """F-073: `CASE WHEN a > b THEN (a + b) - c ELSE (b - c) + a END`."""
    a, b, c_ = (col(n, i, dtype) for i, n in enumerate("abc"))
    then = Arith(
        dtype,
        True,
        "sub",
        Arith(dtype, True, "add", a, b, overflow),
        c_,
        overflow,
    )
    otherwise = Arith(
        dtype,
        True,
        "add",
        Arith(dtype, True, "sub", b, c_, overflow),
        a,
        overflow,
    )
    expr = CaseWhen(
        dtype=dtype,
        nullable=True,
        branches=((Compare(DataType.BOOL, True, "gt", a, b), then),),
        otherwise=otherwise,
    )
    return Project(
        tuple(Field(n, dtype, True) for n in "abc"),
        (("res", expr),),
        overflow,
    )


def n_col_sum(n: int, dtype: DataType = DataType.INT32) -> Project:
    """F-074: `v0 + v1 + ... + v{n-1}` — N-column well_formed / tile proofs."""
    cols = [col(f"v{i}", i, dtype) for i in range(n)]
    expr = cols[0]
    for extra in cols[1:]:
        expr = ansi_add(expr, extra, dtype=dtype)
    return Project(
        tuple(Field(f"v{i}", dtype, True) for i in range(n)),
        (("res", expr),),
        OverflowMode.ANSI,
    )


def deep_compound_20(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """F-075: 20+ op nested CASE / compare / arithmetic (U17-shaped)."""
    a, b, c_, d = (col(n, i) for i, n in enumerate("abcd"))
    pred1 = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "gt", a, b),
        Compare(DataType.BOOL, True, "le", c_, d),
    )
    then1 = Arith(
        DataType.INT32,
        True,
        "mul",
        Arith(
            DataType.INT32,
            True,
            "sub",
            ansi_add(a, b),
            ansi_add(c_, d),
            overflow,
        ),
        lit(2),
        overflow,
    )
    pred2 = Or(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "eq", a, c_),
        Compare(DataType.BOOL, True, "neq", b, d),
    )
    then2 = Arith(
        DataType.INT32,
        True,
        "sub",
        Arith(
            DataType.INT32,
            True,
            "add",
            Arith(DataType.INT32, True, "sub", a, d, overflow),
            Arith(DataType.INT32, True, "mul", b, lit(3), overflow),
            overflow,
        ),
        c_,
        overflow,
    )
    inner = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Compare(DataType.BOOL, True, "gt", d, lit(0)),
                Arith(
                    DataType.INT32,
                    True,
                    "sub",
                    ansi_add(a, c_),
                    b,
                    overflow,
                ),
            ),
        ),
        otherwise=Arith(
            DataType.INT32,
            True,
            "sub",
            ansi_add(b, d),
            a,
            overflow,
        ),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred1, then1), (pred2, then2)),
        otherwise=inner,
    )
    return Project(
        tuple(Field(n, DataType.INT32, True) for n in "abcd"),
        (("res", expr),),
        overflow,
    )


ADVERSARIAL_COL_NAMES = ("chunk", "bytes", "k", "row", "out", "vals", "valid", "len")


def adversarial_column_names() -> Project:
    """F-070: SQL names that collide with Rattle/AnTT internals."""
    cols = [col(name, index) for index, name in enumerate(ADVERSARIAL_COL_NAMES)]
    expr = cols[0]
    for extra in cols[1:]:
        expr = ansi_add(expr, extra)
    return Project(
        tuple(Field(name, DataType.INT32, True) for name in ADVERSARIAL_COL_NAMES),
        (("res", expr),),
        OverflowMode.ANSI,
    )


MILESTONE_KERNELS = {
    "int32_ansi_add": int32_ansi_add,
    "milestone_case": milestone_case,
    "bool_and": bool_and,
    "bool_or": bool_or,
    "int64_ansi_add": int64_ansi_add,
    "int64_legacy_add": int64_legacy_add,
    "g1_case_gt100": g1_case_gt100,
    "g1_five_col_compound": g1_five_col_compound,
    "g1_int64_case_or_not": g1_int64_case_or_not,
}
