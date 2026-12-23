"""Mathematically plausible but semantically UNSOUND decompositions.

Each case MUST be rejected by the sampled-domain checker (value / NULL /
overflow disagree) and, when Rattle is present, by ``rattle theorem`` on a
mutated helper. These are soundness gates, not optimizations.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_core.frontends.ir_build import (
    arith,
    bool_lit,
    coalesce,
    column,
    compare,
    int_lit,
    land,
    lnot,
    lor,
    nullif,
    project,
    select,
)
from rattle_core.frontends.sql_frontend import compile_sql
from rattle_core.ir import (
    CaseWhen,
    Column,
    Compare,
    Expr,
    IsNull,
    Project,
    replace_children,
)
from rattle_core.types import INT32_MAX, INT32_MIN, DataType, Field, OverflowMode, SqlValue

I32 = DataType.INT32
ANSI = OverflowMode.ANSI


@dataclass(frozen=True)
class NegativeCase:
    name: str
    reason: str
    orig: Project
    unsound: Project
    witness_row: tuple[SqlValue, ...]
    notes: str


def _a(nullable: bool = False) -> Column:
    return column("a", 0, I32, nullable)


def _b(nullable: bool = False) -> Column:
    return column("b", 1, I32, nullable)


def _c(nullable: bool = False) -> Column:
    return column("c", 2, I32, nullable)


def _proj(*fields_and_expr: object) -> Project:
    *fields, expr = fields_and_expr
    typed = []
    for item in fields:
        if isinstance(item, Field):
            typed.append(item)
        else:
            name, null = item
            typed.append(Field(name, I32, null))
    assert isinstance(expr, Expr)
    return project(typed, expr, ANSI)


def cancel_add_sub() -> NegativeCase:
    """``(a + b) - b → a`` is unsound under i32 ANSI: ``MAX + 1`` overflows."""
    a, b = _a(), _b()
    orig_expr = arith("sub", arith("add", a, b, ANSI), b, ANSI)
    unsound_expr = a
    return NegativeCase(
        name="overflow-cancel-add-sub",
        reason="(a+b)-b → a drops ANSI overflow of a+b",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 1),
        notes="orig=OVERFLOW, unsound=a=INT32_MAX",
    )


def distribute_mul() -> NegativeCase:
    """``a * (b + c) → a*b + a*c`` is unsound under i32 ANSI overflow."""
    a, b, c = _a(), _b(), _c()
    orig_expr = arith("mul", a, arith("add", b, c, ANSI), ANSI)
    unsound_expr = arith(
        "add",
        arith("mul", a, b, ANSI),
        arith("mul", a, c, ANSI),
        ANSI,
    )
    # a=2^30, b=2, c=-1: orig = 2^30 * 1 fits; decomp 2^30*2 overflows.
    return NegativeCase(
        name="overflow-distribute-mul",
        reason="a*(b+c) → a*b+a*c changes which multiplies overflow",
        orig=_proj(("a", False), ("b", False), ("c", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), ("c", False), unsound_expr),
        witness_row=(1 << 30, 2, -1),
        notes="orig=2^30, unsound=OVERFLOW on a*b",
    )


def mul_zero_null() -> NegativeCase:
    """``x * 0 → 0`` drops SQL NULL: ``NULL * 0`` is NULL."""
    a = _a(nullable=True)
    zero = int_lit(0, I32)
    orig_expr = arith("mul", a, zero, ANSI)
    unsound_expr = zero
    return NegativeCase(
        name="null-mul-zero",
        reason="x*0 → 0 is wrong when x is NULL",
        orig=_proj(("a", True), orig_expr),
        unsound=_proj(("a", True), unsound_expr),
        witness_row=(None,),
        notes="orig=NULL, unsound=0",
    )


def drop_null_branch() -> NegativeCase:
    """Dropping a WHEN whose condition can be NULL changes the result."""
    a = _a(nullable=True)
    orig_expr = CaseWhen(
        dtype=I32,
        nullable=False,
        branches=(
            (compare("gt", a, int_lit(0, I32)), int_lit(1, I32)),
            (IsNull(dtype=DataType.BOOL, nullable=False, child=a), int_lit(2, I32)),
        ),
        otherwise=int_lit(0, I32),
    )
    unsound_expr = select(compare("gt", a, int_lit(0, I32)), int_lit(1, I32), int_lit(0, I32))
    return NegativeCase(
        name="null-drop-isnull-branch",
        reason="dropping IS NULL WHEN treats NULL like a non-taken compare",
        orig=_proj(("a", True), orig_expr),
        unsound=_proj(("a", True), unsound_expr),
        witness_row=(None,),
        notes="orig=2, unsound=0",
    )


def gt_vs_ge() -> NegativeCase:
    """Predicate boundary mutation ``>`` vs ``>=``."""
    a = _a()
    orig_expr = select(
        compare("gt", a, int_lit(100, I32)),
        int_lit(1, I32),
        int_lit(0, I32),
    )
    unsound_expr = select(
        compare("ge", a, int_lit(100, I32)),
        int_lit(1, I32),
        int_lit(0, I32),
    )
    return NegativeCase(
        name="predicate-gt-vs-ge",
        reason="a > 100 vs a >= 100 disagrees at a=100",
        orig=_proj(("a", False), orig_expr),
        unsound=_proj(("a", False), unsound_expr),
        witness_row=(100,),
        notes="orig=0, unsound=1",
    )


def sub_self_nullable() -> NegativeCase:
    """``x - x → 0`` is unsound when x can be NULL."""
    a = _a(nullable=True)
    orig_expr = arith("sub", a, a, ANSI)
    unsound_expr = int_lit(0, I32)
    return NegativeCase(
        name="null-sub-self-zero",
        reason="NULL-NULL is NULL, not 0",
        orig=_proj(("a", True), orig_expr),
        unsound=_proj(("a", True), unsound_expr),
        witness_row=(None,),
        notes="orig=NULL, unsound=0",
    )


def associate_add() -> NegativeCase:
    """``(a + b) + c → a + (b + c)`` is unsound under checked overflow."""
    a, b, c = _a(), _b(), _c()
    orig_expr = arith("add", arith("add", a, b, ANSI), c, ANSI)
    unsound_expr = arith("add", a, arith("add", b, c, ANSI), ANSI)
    # a=INT32_MAX, b=1, c=-1: orig overflows on a+b; decomp b+c=0, a+0=MAX.
    return NegativeCase(
        name="overflow-associate-add",
        reason="checked + is not associative",
        orig=_proj(("a", False), ("b", False), ("c", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), ("c", False), unsound_expr),
        witness_row=(INT32_MAX, 1, -1),
        notes="orig=OVERFLOW, unsound=INT32_MAX",
    )


def sql_mul_zero_from_source() -> NegativeCase:
    """SQL frontend pair: ``a * 0`` vs ``0`` with a nullable column."""
    orig = compile_sql("a * 0", (("a", "i32", True),), overflow=ANSI).project
    unsound = compile_sql("0", (("a", "i32", True),), overflow=ANSI).project
    return NegativeCase(
        name="sql-null-mul-zero",
        reason="SQL a*0 → 0 drops NULL",
        orig=orig,
        unsound=unsound,
        witness_row=(None,),
        notes="orig=NULL, unsound=0",
    )


def _overflow_gt_zero():
    """``(a + b) > 0`` overflows at ``a=INT32_MAX, b=1`` under ANSI."""
    return compare("gt", arith("add", _a(), _b(), ANSI), int_lit(0, I32))


def and_false_drops_overflow() -> NegativeCase:
    """``x AND FALSE → FALSE`` is unsound: ``x`` is evaluated first (semantics.md).

    ``NULL AND FALSE`` is FALSE in Kleene 3VL, so this is **not** a NULL bug.
    The witness is ANSI overflow of ``a+b``.
    """
    pred = _overflow_gt_zero()
    orig_expr = land(pred, bool_lit(False))
    unsound_expr = bool_lit(False)
    return NegativeCase(
        name="overflow-and-false",
        reason="x AND FALSE → FALSE drops ANSI overflow of x (x is evaluated first)",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 1),
        notes="orig=OVERFLOW, unsound=FALSE. NULL AND FALSE is FALSE (sound); overflow is not.",
    )


def or_true_drops_overflow() -> NegativeCase:
    """``x OR TRUE → TRUE`` is unsound: ``x`` is evaluated first."""
    pred = _overflow_gt_zero()
    orig_expr = lor(pred, bool_lit(True))
    unsound_expr = bool_lit(True)
    return NegativeCase(
        name="overflow-or-true",
        reason="x OR TRUE → TRUE drops ANSI overflow of x (x is evaluated first)",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 1),
        notes="orig=OVERFLOW, unsound=TRUE. NULL OR TRUE is TRUE (sound); overflow is not.",
    )


def true_and_as_true_drops_overflow() -> NegativeCase:
    """``TRUE AND x → TRUE`` drops overflow of ``x`` (TRUE does not short-circuit AND)."""
    pred = _overflow_gt_zero()
    orig_expr = land(bool_lit(True), pred)
    unsound_expr = bool_lit(True)
    return NegativeCase(
        name="overflow-true-and-as-true",
        reason="TRUE AND x → TRUE drops overflow of x; the sound rewrite is TRUE AND x → x",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 1),
        notes="orig=OVERFLOW, unsound=TRUE",
    )


def not_gt_as_lt() -> NegativeCase:
    """``NOT (a > b) → a < b`` disagrees at equality (must be ``a <= b``)."""
    a, b = _a(), _b()
    orig_expr = lnot(compare("gt", a, b))
    unsound_expr = compare("lt", a, b)
    return NegativeCase(
        name="predicate-not-gt-as-lt",
        reason="NOT (a > b) is a <= b, not a < b",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(100, 100),
        notes="orig=TRUE, unsound=FALSE",
    )


def same_branch_case_drops_overflow() -> NegativeCase:
    """``CASE WHEN (a+b)>0 THEN v ELSE v END → v`` drops overflow of the cond."""
    pred = _overflow_gt_zero()
    value = int_lit(7, I32)
    orig_expr = select(pred, value, value)
    unsound_expr = value
    return NegativeCase(
        name="overflow-same-branch-case",
        reason="CASE WHEN overflowing cond THEN v ELSE v END → v drops ANSI overflow of cond",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 1),
        notes="orig=OVERFLOW, unsound=7",
    )


def sub_zero_flipped() -> NegativeCase:
    """``0 - x → x`` is unsound: it drops negation and INT32_MIN overflow.

    ``x - 0 → x`` is the sound rewrite. ``0 - x`` is unary minus; at
    ``INT32_MIN`` the subtraction overflows under ANSI.
    """
    a = _a()
    orig_expr = arith("sub", int_lit(0, I32), a, ANSI)
    unsound_expr = a
    return NegativeCase(
        name="overflow-sub-zero-flipped",
        reason="0 - x → x drops negation and INT32_MIN overflow",
        orig=_proj(("a", False), orig_expr),
        unsound=_proj(("a", False), unsound_expr),
        witness_row=(INT32_MIN,),
        notes="orig=OVERFLOW, unsound=INT32_MIN",
    )


def double_neg_as_id() -> NegativeCase:
    """``-(-x) → x`` i.e. ``0-(0-x) → x`` overflows on the inner negation at INT_MIN."""
    a = _a()
    orig_expr = arith("sub", int_lit(0, I32), arith("sub", int_lit(0, I32), a, ANSI), ANSI)
    unsound_expr = a
    return NegativeCase(
        name="overflow-double-neg",
        reason="0-(0-x) → x drops INT32_MIN overflow of the inner 0-x",
        orig=_proj(("a", False), orig_expr),
        unsound=_proj(("a", False), unsound_expr),
        witness_row=(INT32_MIN,),
        notes="orig=OVERFLOW, unsound=INT32_MIN",
    )


def mul_neg_one_as_zero() -> NegativeCase:
    """Pretending ``x * (-1)`` never overflows: rewrite to a constant 0.

    ``x * (-1)`` and ``0 - x`` both overflow at ``INT32_MIN`` under ANSI, so
    that pair is sound and is **not** in the catalog (grind needs a lemma).
    Collapsing to 0 is unsound at every non-zero ``x``, including ``INT32_MIN``.
    """
    a = _a()
    orig_expr = arith("mul", a, int_lit(-1, I32), ANSI)
    unsound_expr = int_lit(0, I32)
    return NegativeCase(
        name="mul-neg-one-as-zero",
        reason="x * (-1) → 0 drops every non-zero value and INT32_MIN overflow",
        orig=_proj(("a", False), orig_expr),
        unsound=_proj(("a", False), unsound_expr),
        witness_row=(INT32_MIN,),
        notes="orig=OVERFLOW, unsound=0",
    )


def coalesce_drop_fallback() -> NegativeCase:
    """``COALESCE(a, b) → a`` drops the fallback when ``a`` is NULL."""
    a = _a(nullable=True)
    b = _b()
    orig_expr = coalesce(a, b)
    unsound_expr = a
    return NegativeCase(
        name="null-coalesce-drop-fallback",
        reason="COALESCE(a, b) → a drops the fallback on NULL a",
        orig=_proj(("a", True), ("b", False), orig_expr),
        unsound=_proj(("a", True), ("b", False), unsound_expr),
        witness_row=(None, 7),
        notes="orig=7, unsound=NULL",
    )


def coalesce_eager_overflow_fallback() -> NegativeCase:
    """Evaluating the overflowing fallback even when ``a`` is non-NULL is unsound.

    Sound COALESCE short-circuits: ``b`` is not evaluated when ``a`` is
    present. Rewriting to ``CASE WHEN TRUE THEN a ELSE (a+b) END`` still
    skips the ELSE, so the unsound form is a comma/sequence that always
    evaluates the overflow: ``(a+b) - (a+b) + a``.
    """
    a, b = _a(), _b()
    overflow = arith("add", a, b, ANSI)
    orig_expr = coalesce(a, overflow)
    # Always evaluate overflow, then ignore it: (overflow - overflow) + a.
    # When a is non-NULL the orig skips overflow; unsound traps at MAX+1.
    unsound_expr = arith(
        "add",
        arith("sub", overflow, overflow, ANSI),
        a,
        ANSI,
    )
    return NegativeCase(
        name="overflow-coalesce-eager-fallback",
        reason="eagerly evaluating overflowing COALESCE fallback when primary is non-NULL",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(5, INT32_MAX),
        notes="orig=5 (fallback skipped), unsound=OVERFLOW on a+b",
    )


def coalesce_drop_isnull_guard() -> NegativeCase:
    """Flipping ``IS NOT NULL`` to ``IS NULL`` returns NULL instead of the fallback."""
    a = _a(nullable=True)
    b = _b()
    orig_expr = coalesce(a, b)
    unsound_expr = select(IsNull(dtype=DataType.BOOL, nullable=False, child=a), a, b)
    return NegativeCase(
        name="null-coalesce-drop-isnull-guard",
        reason="dropping/flipping the IS NOT NULL COALESCE guard returns NULL instead of b",
        orig=_proj(("a", True), ("b", False), orig_expr),
        unsound=_proj(("a", True), ("b", False), unsound_expr),
        witness_row=(None, 9),
        notes="orig=9, unsound=NULL",
    )


def case_bool_collapse() -> NegativeCase:
    """``CASE WHEN nullable_cond THEN TRUE ELSE FALSE END → nullable_cond``.

    When ``nullable_cond`` is NULL, CASE is not taken (NULL is not TRUE) so
    ELSE yields FALSE. Rewriting to the condition yields NULL.
    """
    cond = compare("gt", _a(nullable=True), int_lit(0, I32))
    orig_expr = select(cond, bool_lit(True), bool_lit(False))
    unsound_expr = cond
    return NegativeCase(
        name="null-case-bool-collapse",
        reason="CASE WHEN nullable_cond THEN TRUE ELSE FALSE END → cond is NULL when cond is NULL",
        orig=_proj(("a", True), orig_expr),
        unsound=_proj(("a", True), unsound_expr),
        witness_row=(None,),
        notes="orig=FALSE, unsound=NULL",
    )


def nullif_swapped() -> NegativeCase:
    """``NULLIF(a, b) → NULLIF(b, a)`` is not symmetric under 3VL.

    ``a=NULL, b=7``: ``NULLIF(a, b)`` is NULL (ELSE a); ``NULLIF(b, a)`` is 7
    (``b = a`` is NULL, ELSE b).
    """
    a = _a(nullable=True)
    b = _b()
    orig_expr = nullif(a, b)
    unsound_expr = nullif(b, a)
    return NegativeCase(
        name="null-nullif-swapped",
        reason="NULLIF(a, b) → NULLIF(b, a) returns b instead of NULL when a is NULL",
        orig=_proj(("a", True), ("b", False), orig_expr),
        unsound=_proj(("a", True), ("b", False), unsound_expr),
        witness_row=(None, 7),
        notes="orig=NULL, unsound=7",
    )


def nullif_drop_check() -> NegativeCase:
    """``NULLIF(a, b) → a`` drops the equal-to-sentinel → NULL rewrite."""
    a, b = _a(), _b()
    orig_expr = nullif(a, b)
    unsound_expr = a
    return NegativeCase(
        name="null-nullif-drop-check",
        reason="NULLIF(a, b) → a keeps a when a == b instead of NULL",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(5, 5),
        notes="orig=NULL, unsound=5",
    )


def if_same_branch_drops_overflow() -> NegativeCase:
    """``IF(a + 1 > 0, x, x) → x`` drops ANSI overflow of ``a + 1`` at INT32_MAX."""
    a, b = _a(), _b()
    pred = compare("gt", arith("add", a, int_lit(1, I32), ANSI), int_lit(0, I32))
    orig_expr = select(pred, b, b)
    unsound_expr = b
    return NegativeCase(
        name="overflow-if-same-branch-drop",
        reason="IF(a + 1 > 0, x, x) → x drops ANSI overflow of a + 1 at INT32_MAX",
        orig=_proj(("a", False), ("b", False), orig_expr),
        unsound=_proj(("a", False), ("b", False), unsound_expr),
        witness_row=(INT32_MAX, 7),
        notes="orig=OVERFLOW, unsound=7",
    )


def coalesce_nullable_drop() -> NegativeCase:
    """``COALESCE(nullable_a, b) → nullable_a`` is unsound when ``a`` is NULL."""
    a = _a(nullable=True)
    b = _b()
    orig_expr = coalesce(a, b)
    unsound_expr = a
    return NegativeCase(
        name="null-coalesce-nullable-drop",
        reason="COALESCE(nullable_a, b) → nullable_a drops the fallback when a is NULL",
        orig=_proj(("a", True), ("b", False), orig_expr),
        unsound=_proj(("a", True), ("b", False), unsound_expr),
        witness_row=(None, 4),
        notes="orig=4, unsound=NULL",
    )


def abs_negation_int_min() -> NegativeCase:
    """``IF(x < 0, -x, x) → x`` (unchecked abs/identity) overflows at INT32_MIN.

    ``abs(INT32_MIN)`` via ``0 - x`` traps under ANSI; rewriting to ``x``
    returns ``INT32_MIN`` without a trap.
    """
    a = _a()
    orig_expr = select(
        compare("lt", a, int_lit(0, I32)),
        arith("sub", int_lit(0, I32), a, ANSI),
        a,
    )
    unsound_expr = a
    return NegativeCase(
        name="overflow-abs-negation",
        reason="IF(x < 0, 0-x, x) → x drops INT32_MIN overflow of the taken negation",
        orig=_proj(("a", False), orig_expr),
        unsound=_proj(("a", False), unsound_expr),
        witness_row=(INT32_MIN,),
        notes="orig=OVERFLOW, unsound=INT32_MIN",
    )


def mutate_gt_in_project(project: Project) -> Project:
    """Replace the first ``gt`` compare with ``ge`` (extractor escape class)."""

    def rec(expr: Expr) -> Expr:
        kids = [rec(child) for child in expr.children()]
        node = replace_children(expr, kids) if kids else expr
        if isinstance(node, Compare) and node.op == "gt":
            return Compare(
                dtype=node.dtype,
                nullable=node.nullable,
                op="ge",
                left=node.left,
                right=node.right,
            )
        return node

    name, expr = project.outputs[0]
    return Project(
        inputs=project.inputs,
        outputs=((name, rec(expr)),),
        overflow=project.overflow,
    )


def mutate_first_helper_source(source: str) -> str:
    """Same live-helper mutation as tests/test_helpers.py (EXT-01)."""
    start = source.index("fn h_e")
    body = source.index("Ok((", start)
    end = source.index("))", body) + 2
    dtype = "0i32" if "i32" in source[body : body + 40] else "0i64"
    if "bool" in source[start : start + 80] and "i32" not in source[body : body + 40]:
        dtype = "false"
    return source[:body] + f"Ok((false, {dtype}))" + source[end:]


NEGATIVE_CASES: tuple[NegativeCase, ...] = (
    cancel_add_sub(),
    distribute_mul(),
    mul_zero_null(),
    drop_null_branch(),
    gt_vs_ge(),
    sub_self_nullable(),
    associate_add(),
    sql_mul_zero_from_source(),
    and_false_drops_overflow(),
    or_true_drops_overflow(),
    true_and_as_true_drops_overflow(),
    not_gt_as_lt(),
    mul_neg_one_as_zero(),
    same_branch_case_drops_overflow(),
    sub_zero_flipped(),
    double_neg_as_id(),
    coalesce_drop_fallback(),
    coalesce_eager_overflow_fallback(),
    coalesce_drop_isnull_guard(),
    case_bool_collapse(),
    nullif_swapped(),
    nullif_drop_check(),
    if_same_branch_drops_overflow(),
    coalesce_nullable_drop(),
    abs_negation_int_min(),
)
