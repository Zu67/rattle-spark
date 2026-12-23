"""Sound high-performance decompositions of rattle_core IR.

A decomposition is a rewritten IR tree plus the existing 5-op helper split
used at codegen / AnTT time. The Rattle orig==decomp proof is the established
F-025/F-036 bundle: ``eval_row`` implements the decomposed body, while
``agrees`` / helper ``*_agrees`` stay on the original un-decomposed spec.

Algebraic rewrites here are applied only when they cannot change a successful
value, a NULL, or an ANSI/CHECKED overflow. Operator-changing rewrites
(``x * 2 → x + x``) are kept when helper alignment succeeds; they are still
differentially checked on the full sampled domain even if grind later needs
an integer lemma on a live Rattle box.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from rattle_core.helpers import (
    MAX_INLINE_OPS,
    HelperPlan,
    aligned_plans,
    is_leaf,
    op_count,
    plan_helpers,
)
from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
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
    can_overflow,
    inherit_origin,
    is_literal_false,
    is_literal_true,
    is_structurally_non_null,
    replace_children,
    stamp_origins,
)
from rattle_core.optimize import OptResult, optimize
from rattle_core.types import DataType

# x * 2 → x + x duplicates ``x``. Only fire on a leaf or a tiny cone so a
# large helper-sized subtree is never copied. ``op_count`` of a leaf is 0.
MUL_TWO_MAX_OPS = 2

# Integer/bool trichotomy for ``NOT (a op b)``. Float/double NaN is excluded:
# ``NOT (NaN <= x)`` is True while ``NaN > x`` is False.
_COMPARE_DTYPES = (DataType.INT32, DataType.INT64, DataType.BOOL)

_NEGATE_CMP = {
    "gt": "le",
    "ge": "lt",
    "lt": "ge",
    "le": "gt",
    "eq": "neq",
    "neq": "eq",
}

# Literal-on-left comparison flip. Integer/bool literals never overflow;
# NULL propagation is symmetric for a non-null literal (F-046 still evaluates
# the non-literal first after the flip, matching "eval literal (no-op) then x").
_FLIP_CMP = {
    "lt": "gt",
    "le": "ge",
    "gt": "lt",
    "ge": "le",
    "eq": "eq",
    "neq": "neq",
}

RewriteFn = Callable[[Expr], tuple[Expr, Optional[str]]]


@dataclass(frozen=True)
class RewriteRule:
    """One named, documented rewrite with an explicit soundness condition."""

    name: str
    summary: str
    soundness: str
    apply: RewriteFn
    changes_operator: bool = False


@dataclass(frozen=True)
class Stage:
    """One helper-sized cone in the decomposed body (compositional proof unit)."""

    ident: str
    fn: str
    ops: int
    helper: bool
    canonical: str


@dataclass
class Decomposition:
    """Original spec project, decomposed body, helper plan, and rewrite notes."""

    name: str
    language: str
    orig: Project
    decomp: Project
    applied: list[str] = field(default_factory=list)
    plan: HelperPlan | None = None
    spec_plan: HelperPlan | None = None
    stages: tuple[Stage, ...] = ()
    proof_class: str = "helpers"
    notes: list[str] = field(default_factory=list)

    @property
    def orig_expr(self) -> Expr:
        return self.orig.outputs[0][1]

    @property
    def decomp_expr(self) -> Expr:
        return self.decomp.outputs[0][1]

    @property
    def same_tree(self) -> bool:
        return self.orig.canonical() == self.decomp.canonical()

    @property
    def helper_count(self) -> int:
        if self.plan is None:
            return 0
        return len(self.plan.helper_indices)


def _is_int_lit(expr: Expr, value: int) -> bool:
    return (
        isinstance(expr, Literal)
        and expr.dtype in (DataType.INT32, DataType.INT64)
        and expr.value == value
        and not expr.nullable
    )


def _arith_copy(expr: Arith, op: str, left: Expr, right: Expr) -> Arith:
    node = Arith(
        dtype=expr.dtype,
        nullable=left.nullable or right.nullable,
        op=op,
        left=left,
        right=right,
        overflow=expr.overflow,
    )
    inherit_origin(node, expr)
    return node


def rewrite_add_zero(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x + 0`` / ``0 + x`` → ``x``. The add never overflows; NULL of ``x`` is kept."""
    if not isinstance(expr, Arith) or expr.op != "add":
        return expr, None
    if _is_int_lit(expr.right, 0):
        return expr.left, "algebraic:add-zero"
    if _is_int_lit(expr.left, 0):
        return expr.right, "algebraic:add-zero"
    return expr, None


def rewrite_sub_zero(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x - 0`` → ``x``. ``0 - x`` is negation and is left alone."""
    if isinstance(expr, Arith) and expr.op == "sub" and _is_int_lit(expr.right, 0):
        return expr.left, "algebraic:sub-zero"
    return expr, None


def rewrite_mul_one(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x * 1`` / ``1 * x`` → ``x``. The mul never overflows; NULL of ``x`` is kept."""
    if not isinstance(expr, Arith) or expr.op != "mul":
        return expr, None
    if _is_int_lit(expr.right, 1):
        return expr.left, "algebraic:mul-one"
    if _is_int_lit(expr.left, 1):
        return expr.right, "algebraic:mul-one"
    return expr, None


def _small_mul_two_operand(expr: Expr) -> bool:
    """True when ``x * 2 → x + x`` would not duplicate a large subtree."""
    return is_leaf(expr) or op_count(expr) <= MUL_TWO_MAX_OPS


def rewrite_mul_two(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x * 2`` / ``2 * x`` → ``x + x`` when ``x`` is a leaf or tiny cone.

    Under two's-complement wrap and under checked ``Fits``, ``2x`` overflows
    iff ``x + x`` does. NULL of ``x`` is preserved (both sides NULL → NULL).
    Guarded by ``op_count(x) <= MUL_TWO_MAX_OPS`` so a 5-op helper cone is
    never copied. ``x * 0`` is **not** rewritten (NULL and overflow of ``x``).
    """
    if not isinstance(expr, Arith) or expr.op != "mul":
        return expr, None
    if _is_int_lit(expr.right, 2) and _small_mul_two_operand(expr.left):
        return _arith_copy(expr, "add", expr.left, expr.left), "algebraic:mul-two"
    if _is_int_lit(expr.left, 2) and _small_mul_two_operand(expr.right):
        return _arith_copy(expr, "add", expr.right, expr.right), "algebraic:mul-two"
    return expr, None


def rewrite_sub_self(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x - x`` → ``0`` only when ``x`` is non-null and cannot overflow.

    Nullable ``x``: ``NULL - NULL`` is NULL, not 0. Overflowing ``x``: the
    original still traps on the first evaluation of ``x``.
    """
    if not isinstance(expr, Arith) or expr.op != "sub":
        return expr, None
    if expr.left.canonical() != expr.right.canonical():
        return expr, None
    if expr.left.nullable or can_overflow(expr.left):
        return expr, None
    zero = Literal(dtype=expr.dtype, nullable=False, value=0)
    inherit_origin(zero, expr)
    return zero, "algebraic:sub-self-zero"


def rewrite_flatten_case(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``CASE c1 THEN t1 ELSE (CASE c2 THEN t2 ELSE e)`` → one multi-WHEN CASE.

    A NULL or FALSE outer condition is not taken, so the inner CASE runs
    exactly when the flattened second WHEN would. Untaken THEN values stay
    unevaluated, matching ANSI overflow.

    Inner CASE trees heavier than ``MAX_INLINE_OPS`` stay nested so they
    remain a helper root. Flattening them dumps duplicated spec CASE copies
    (and ``Fits 32 (x +ℤ 0)`` wrappers) into ``eval_row``'s grind goal.
    """
    if not isinstance(expr, CaseWhen) or not isinstance(expr.otherwise, CaseWhen):
        return expr, None
    inner = expr.otherwise
    if op_count(inner) > MAX_INLINE_OPS:
        return expr, None
    nullable = True if inner.otherwise is None else inner.otherwise.nullable
    nullable = nullable or any(v.nullable for _, v in expr.branches)
    nullable = nullable or any(v.nullable for _, v in inner.branches)
    flat = CaseWhen(
        dtype=expr.dtype,
        nullable=nullable,
        branches=expr.branches + inner.branches,
        otherwise=inner.otherwise,
    )
    inherit_origin(flat, expr)
    return flat, "control:flatten-nested-case"


def rewrite_and_same(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x AND x`` → ``x``. Short-circuit and overflow of ``x`` are unchanged."""
    if isinstance(expr, And) and expr.left.canonical() == expr.right.canonical():
        return expr.left, "boolean:and-same"
    return expr, None


def rewrite_or_same(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x OR x`` → ``x``."""
    if isinstance(expr, Or) and expr.left.canonical() == expr.right.canonical():
        return expr.left, "boolean:or-same"
    return expr, None


def rewrite_and_true(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x AND TRUE`` / ``TRUE AND x`` → ``x``.

    Kleene 3VL: ``NULL AND TRUE`` is NULL, ``FALSE AND TRUE`` is FALSE.
    Overflow of ``x`` is still evaluated (TRUE does not short-circuit AND).
    ``x AND FALSE → FALSE`` is **not** applied: ``x`` is evaluated first and
    ANSI overflow of ``x`` must still trap (docs/semantics.md).
    """
    if not isinstance(expr, And):
        return expr, None
    if is_literal_true(expr.right):
        return expr.left, "boolean:and-true"
    if is_literal_true(expr.left):
        return expr.right, "boolean:and-true"
    return expr, None


def rewrite_or_false(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x OR FALSE`` / ``FALSE OR x`` → ``x``.

    Kleene 3VL: ``NULL OR FALSE`` is NULL, ``TRUE OR FALSE`` is TRUE.
    Overflow of ``x`` is still evaluated (FALSE does not short-circuit OR).
    ``x OR TRUE → TRUE`` is **not** applied: overflow of ``x`` must still trap.
    """
    if not isinstance(expr, Or):
        return expr, None
    if is_literal_false(expr.right):
        return expr.left, "boolean:or-false"
    if is_literal_false(expr.left):
        return expr.right, "boolean:or-false"
    return expr, None


def rewrite_double_not(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``NOT (NOT x)`` → ``x``. ``NOT NULL`` is NULL, so double-NOT keeps NULL."""
    if isinstance(expr, Not) and isinstance(expr.child, Not):
        return expr.child.child, "boolean:double-not"
    return expr, None


def rewrite_not_compare(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``NOT (a op b)`` → ``a negated-op b``.

    Comparisons yield NULL if either operand is NULL; ``NOT NULL`` is NULL,
    and the negated comparison is also NULL. Integer trichotomy holds on
    non-NULL values. Overflow of ``a``/``b`` is evaluated left-then-right
    on both sides (F-046).

    Guarded to INT32/INT64/BOOL. IEEE NaN breaks trichotomy
    (``NOT (NaN <= x)`` is True, ``NaN > x`` is False), so a later float
    dtype must never take this rewrite.
    """
    if not isinstance(expr, Not) or not isinstance(expr.child, Compare):
        return expr, None
    cmp = expr.child
    if cmp.left.dtype not in _COMPARE_DTYPES or cmp.right.dtype not in _COMPARE_DTYPES:
        return expr, None
    flipped = _NEGATE_CMP.get(cmp.op)
    if flipped is None:
        return expr, None
    node = Compare(
        dtype=cmp.dtype,
        nullable=cmp.nullable,
        op=flipped,
        left=cmp.left,
        right=cmp.right,
    )
    inherit_origin(node, expr)
    return node, f"boolean:not-{cmp.op}"


def rewrite_not_is_null(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``NOT (x IS NULL)`` → ``x IS NOT NULL`` and the dual.

    ``IS NULL`` / ``IS NOT NULL`` never yield NULL and never overflow on
    their own; they still evaluate ``x`` (so overflow of ``x`` is kept).
    ``NOT NULL`` does not arise: the child is a non-null bool.
    """
    if not isinstance(expr, Not):
        return expr, None
    if isinstance(expr.child, IsNull):
        node = IsNotNull(dtype=DataType.BOOL, nullable=False, child=expr.child.child)
        inherit_origin(node, expr)
        return node, "boolean:not-is-null"
    if isinstance(expr.child, IsNotNull):
        node = IsNull(dtype=DataType.BOOL, nullable=False, child=expr.child.child)
        inherit_origin(node, expr)
        return node, "boolean:not-is-not-null"
    return expr, None


def _overflow_free_cond(expr: Expr) -> bool:
    """True when ``expr`` cannot ANSI/CHECKED-trap (no checked arith/cast)."""
    return not can_overflow(expr)


def rewrite_case_same_branches(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``CASE WHEN c THEN v ELSE v END → v`` when every ``c`` is overflow-free.

    Conditions still run in the original (NULL is not TRUE → ELSE). Dropping
    a cond that can overflow is **unsound** (negative control
    ``overflow-same-branch-case``). All THEN values and ELSE must be
    canonical-equal. ``-(-x) → x`` is **not** this rewrite (INT_MIN).
    """
    if not isinstance(expr, CaseWhen) or expr.otherwise is None or not expr.branches:
        return expr, None
    values = [value for _, value in expr.branches]
    values.append(expr.otherwise)
    key = values[0].canonical()
    if any(value.canonical() != key for value in values):
        return expr, None
    if any(not _overflow_free_cond(cond) for cond, _ in expr.branches):
        return expr, None
    return expr.branches[0][1], "control:case-same-branches"


def rewrite_case_false_drop(expr: Expr) -> tuple[Expr, Optional[str]]:
    """Drop ``WHEN FALSE`` / ``WHEN NULL`` branches (never taken).

    Untaken THEN values stay unevaluated, matching ANSI overflow. A NULL
    condition is not TRUE, so it is also dead.
    """
    if not isinstance(expr, CaseWhen):
        return expr, None
    kept: list[tuple[Expr, Expr]] = []
    changed = False
    for cond, value in expr.branches:
        if is_literal_false(cond) or (isinstance(cond, Literal) and cond.value is None):
            changed = True
            continue
        kept.append((cond, value))
    if not changed:
        return expr, None
    if not kept:
        if expr.otherwise is None:
            null = CastNull(dtype=expr.dtype, nullable=True)
            inherit_origin(null, expr)
            return null, "control:case-false-drop"
        return expr.otherwise, "control:case-false-drop"
    nullable = True if expr.otherwise is None else expr.otherwise.nullable
    nullable = nullable or any(v.nullable for _, v in kept)
    node = CaseWhen(
        dtype=expr.dtype,
        nullable=nullable,
        branches=tuple(kept),
        otherwise=expr.otherwise,
    )
    inherit_origin(node, expr)
    return node, "control:case-false-drop"


def rewrite_cmp_literal_left(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``const < x → x > const`` (and the other five comparisons).

    Exact under 3-valued NULL and checked overflow: a non-null INT32/INT64/BOOL
    literal never overflows, and ``NULL < x`` / ``x > NULL`` are both NULL.
    Guarded to those dtypes so a later float/NaN dtype cannot sneak in.
    Two-literal comparisons are left alone (would ping-pong / fight const-fold).
    A NULL literal on the left is **not** flipped: original skips evaluating
    ``x`` (F-046), but ``x > NULL`` would evaluate overflowing ``x`` first.
    """
    if not isinstance(expr, Compare):
        return expr, None
    if not isinstance(expr.left, Literal) or isinstance(expr.right, Literal):
        return expr, None
    if expr.left.value is None or expr.left.nullable:
        return expr, None
    if expr.left.dtype not in _COMPARE_DTYPES or expr.right.dtype not in _COMPARE_DTYPES:
        return expr, None
    flipped = _FLIP_CMP.get(expr.op)
    if flipped is None:
        return expr, None
    node = Compare(
        dtype=expr.dtype,
        nullable=expr.nullable,
        op=flipped,
        left=expr.right,
        right=expr.left,
    )
    inherit_origin(node, expr)
    return node, f"compare:literal-left-{expr.op}"


def rewrite_coalesce_non_null(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``COALESCE(x, fallback) → x`` when ``x`` is structurally non-null.

    ``COALESCE(x, f)`` is ``CASE WHEN x IS NOT NULL THEN x ELSE f END``.
    ``x`` must be non-null in the IR even when every ``in_i_null : Bool`` is
    unconstrained (Rattle ``eval_row``). A bare ``Column`` is never eligible
    — schema ``nullable=False`` is not a proof. Non-null literals,
    ``COALESCE(a, 0)`` (last fallback structurally non-null), and
    ``IF(c, 1, 2)`` (every branch structurally non-null) are. Overflow of
    ``x`` is still evaluated by ``IS NOT NULL`` and by returning ``x``.
    """
    if not isinstance(expr, CaseWhen) or len(expr.branches) != 1 or expr.otherwise is None:
        return expr, None
    cond, value = expr.branches[0]
    if not isinstance(cond, IsNotNull):
        return expr, None
    x = cond.child
    if x.canonical() != value.canonical():
        return expr, None
    if not is_structurally_non_null(x):
        return expr, None
    return x, "control:coalesce-non-null"


def rewrite_case_duplicate_guard(expr: Expr) -> tuple[Expr, Optional[str]]:
    """Drop a later ``WHEN c1`` that duplicates an earlier ``WHEN c1``.

    ``CASE WHEN c1 THEN t1 WHEN c1 THEN t2 ELSE f END``: if ``c1`` is TRUE
    the first branch fires; if ``c1`` is FALSE/NULL the second ``c1`` is
    also FALSE/NULL, so ``t2`` is unreachable. ``c1`` was already evaluated
    in branch 1, so overflow of ``c1`` is unchanged. Intervening distinct
    guards stay (they may still fire when ``c1`` is FALSE/NULL).
    """
    if not isinstance(expr, CaseWhen) or len(expr.branches) < 2:
        return expr, None
    seen: set[str] = set()
    kept: list[tuple[Expr, Expr]] = []
    changed = False
    for cond, value in expr.branches:
        key = cond.canonical()
        if key in seen:
            changed = True
            continue
        seen.add(key)
        kept.append((cond, value))
    if not changed:
        return expr, None
    nullable = True if expr.otherwise is None else expr.otherwise.nullable
    nullable = nullable or any(v.nullable for _, v in kept)
    node = CaseWhen(
        dtype=expr.dtype,
        nullable=nullable,
        branches=tuple(kept),
        otherwise=expr.otherwise,
    )
    inherit_origin(node, expr)
    return node, "control:case-duplicate-guard"


def rewrite_coalesce_idempotent(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``COALESCE(x, x) → x`` when ``x`` is a column, leaf, or overflow-free.

    ``COALESCE(x, x)`` is ``CASE WHEN x IS NOT NULL THEN x ELSE x END``:
    non-NULL ``x`` returns ``x``; NULL ``x`` returns ELSE ``x`` = NULL.
    Overflow of ``x`` is evaluated by ``IS NOT NULL``; rewriting to ``x``
    still evaluates it once. Duplicated overflowing cones that are not the
    same IR node are left alone so evaluation count cannot change.
    """
    if not isinstance(expr, CaseWhen) or len(expr.branches) != 1 or expr.otherwise is None:
        return expr, None
    cond, value = expr.branches[0]
    if not isinstance(cond, IsNotNull):
        return expr, None
    x = cond.child
    if x.canonical() != value.canonical() or x.canonical() != expr.otherwise.canonical():
        return expr, None
    same_obj = x is value and value is expr.otherwise
    if not (isinstance(x, Column) or is_leaf(x) or not can_overflow(x) or same_obj):
        return expr, None
    return x, "control:coalesce-same"


def rewrite_case_true_collapse(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``WHEN TRUE THEN a`` collapses: leading TRUE → ``a``; later TRUE → ELSE.

    Earlier live WHENs stay: their conditions (and overflow) still run, so a
    non-leading TRUE cannot skip them. Remaining WHENs after TRUE are dead.
    """
    if not isinstance(expr, CaseWhen):
        return expr, None
    kept: list[tuple[Expr, Expr]] = []
    for cond, value in expr.branches:
        if is_literal_true(cond):
            if not kept:
                return value, "control:case-true-collapse"
            nullable = value.nullable or any(v.nullable for _, v in kept)
            node = CaseWhen(
                dtype=expr.dtype,
                nullable=nullable,
                branches=tuple(kept),
                otherwise=value,
            )
            inherit_origin(node, expr)
            return node, "control:case-true-collapse"
        kept.append((cond, value))
    return expr, None


SOUND_RULES: tuple[RewriteRule, ...] = (
    RewriteRule(
        "add-zero",
        "x + 0 / 0 + x → x",
        "The add with a non-null 0 never overflows; NULL/overflow of x are kept.",
        rewrite_add_zero,
    ),
    RewriteRule(
        "sub-zero",
        "x - 0 → x",
        "Subtracting non-null 0 never overflows; 0 - x is not rewritten.",
        rewrite_sub_zero,
    ),
    RewriteRule(
        "mul-one",
        "x * 1 / 1 * x → x",
        "The mul with a non-null 1 never overflows; NULL/overflow of x are kept.",
        rewrite_mul_one,
    ),
    RewriteRule(
        "mul-two",
        "x * 2 / 2 * x → x + x on a leaf/tiny cone (op_count <= 2)",
        "2x overflows iff x+x under Fits or wrap; NULL of x is kept. "
        "Large cones are not duplicated. x*(-1) is not rewritten "
        "(INT32_MIN/INT64_MIN overflow; grind would need an integer lemma).",
        rewrite_mul_two,
        changes_operator=True,
    ),
    RewriteRule(
        "sub-self-zero",
        "x - x → 0 when x is non-null and overflow-free",
        "NULL-NULL is NULL; overflowing x must still trap. Guarded. x*0 is never rewritten.",
        rewrite_sub_self,
    ),
    RewriteRule(
        "and-true",
        "x AND TRUE / TRUE AND x → x",
        "NULL AND TRUE is NULL (Kleene). Overflow of x is evaluated. "
        "x AND FALSE → FALSE is unsound when x overflows.",
        rewrite_and_true,
    ),
    RewriteRule(
        "or-false",
        "x OR FALSE / FALSE OR x → x",
        "NULL OR FALSE is NULL (Kleene). Overflow of x is evaluated. "
        "x OR TRUE → TRUE is unsound when x overflows.",
        rewrite_or_false,
    ),
    RewriteRule(
        "double-not",
        "NOT (NOT x) → x",
        "NOT NULL is NULL, so double-NOT preserves NULL and overflow of x.",
        rewrite_double_not,
    ),
    RewriteRule(
        "not-compare",
        "NOT (a op b) → a negated-op b",
        "NULL comparisons and NOT NULL are both NULL. Integer/bool trichotomy "
        "on values. Guarded to INT32/INT64/BOOL (NaN breaks trichotomy).",
        rewrite_not_compare,
        changes_operator=True,
    ),
    RewriteRule(
        "not-is-null",
        "NOT (x IS NULL) → x IS NOT NULL (and the dual)",
        "IS NULL never yields NULL and never overflows; overflow of x is kept.",
        rewrite_not_is_null,
        changes_operator=True,
    ),
    RewriteRule(
        "case-same-branches",
        "CASE WHEN c THEN v ELSE v END → v when c cannot overflow",
        "NULL/FALSE c takes ELSE (= v). Dropping an overflowing c is unsound.",
        rewrite_case_same_branches,
    ),
    RewriteRule(
        "and-same",
        "x AND x → x",
        "Left-to-right AND of the same cone evaluates x once vs twice equivalently.",
        rewrite_and_same,
    ),
    RewriteRule(
        "or-same",
        "x OR x → x",
        "Left-to-right OR of the same cone evaluates x once vs twice equivalently.",
        rewrite_or_same,
    ),
    RewriteRule(
        "case-false-drop",
        "CASE WHEN FALSE/NULL THEN a … drops the dead branch",
        "FALSE/NULL WHEN is not taken; untaken THEN overflow is not evaluated.",
        rewrite_case_false_drop,
    ),
    RewriteRule(
        "case-true-collapse",
        "CASE WHEN TRUE THEN a … collapses to a (no earlier live WHEN)",
        "A leading TRUE is taken; a later TRUE becomes ELSE so earlier WHENs still run.",
        rewrite_case_true_collapse,
    ),
    RewriteRule(
        "flatten-nested-case",
        "Nested ELSE CASE → multi-WHEN CASE",
        "NULL/FALSE outer WHEN is not taken, matching sequential WHEN order.",
        rewrite_flatten_case,
    ),
    RewriteRule(
        "cmp-literal-left",
        "const < x → x > const (and the other five comparisons)",
        "Non-null INT32/INT64/BOOL literals never overflow; NULL propagation "
        "is symmetric. A NULL literal is not flipped (F-046 would start "
        "evaluating overflowing x). Two-literal comparisons are not flipped.",
        rewrite_cmp_literal_left,
        changes_operator=True,
    ),
    RewriteRule(
        "coalesce-same",
        "COALESCE(x, x) → x when x is a column/leaf/overflow-free/same node",
        "Non-NULL x → x; NULL x → x (NULL). Overflow of x is still evaluated. "
        "Duplicated overflowing cones that are not the same IR node are not rewritten.",
        rewrite_coalesce_idempotent,
    ),
    RewriteRule(
        "coalesce-non-null",
        "COALESCE(x, fallback) → x when x is structurally non-null",
        "x must be non-null even with unconstrained in_i_null (literal / "
        "COALESCE with a structurally non-null fallback / CASE whose every "
        "branch is structurally non-null). A ColumnRef is never eligible. "
        "Fallback is never evaluated.",
        rewrite_coalesce_non_null,
    ),
    RewriteRule(
        "case-duplicate-guard",
        "CASE WHEN c1 THEN t1 WHEN c1 THEN t2 ELSE f → CASE WHEN c1 THEN t1 ELSE f",
        "The second identical c1 is unreachable: TRUE already took branch 1; "
        "FALSE/NULL c1 is FALSE/NULL again. c1 was already evaluated in branch 1.",
        rewrite_case_duplicate_guard,
    ),
)

# COALESCE / NULLIF / IF are not themselves IR operators: SQL ``COALESCE`` /
# ``NULLIF`` / ``IF(cond, t, f)`` and Python ``a if a is not None else b`` /
# ``None if a == b else a`` / ``t if cond else f`` lower in the frontends to
# CASE (``ir_build.coalesce`` / ``ir_build.nullif`` / ``ir_build.select``).
# ``coalesce-same`` rewrites ``COALESCE(x, x) → x``; ``coalesce-non-null``
# collapses ``COALESCE(x, f) → x`` when x is structurally non-null (never a
# ColumnRef); ``case-same-branches``
# is ``IF(cond, x, x) → x`` when cond is overflow-free; ``case-duplicate-guard``
# drops an unreachable second identical WHEN. Literal-on-left comparisons are
# canonicalized after the frontends.

RULE_BY_NAME = {rule.name: rule for rule in SOUND_RULES}


def _rule_frame(node: Expr) -> dict:
    return {
        "node": node,
        "kids": node.children(),
        "i": 0,
        "opt_kids": [],
        "notes": [],
        "cont": "children",
    }


def _apply_rules(root: Expr, rules: tuple[RewriteRule, ...]) -> tuple[Expr, list[str]]:
    frames: list[dict] = [_rule_frame(root)]
    ret_expr: Expr | None = None
    ret_notes: list[str] | None = None
    while frames:
        fr = frames[-1]
        if ret_expr is not None:
            if fr["cont"] == "after_rule":
                notes = fr["notes"]
                notes.extend(ret_notes)
                frames.pop()
                ret_notes = notes
                continue
            fr["opt_kids"].append(ret_expr)
            fr["notes"].extend(ret_notes)
            ret_expr = None
            ret_notes = None
        if fr["cont"] == "after_rule":
            raise RuntimeError("rewrite stack: rule continuation without result")
        if fr["i"] < len(fr["kids"]):
            child = fr["kids"][fr["i"]]
            fr["i"] += 1
            frames.append(_rule_frame(child))
            continue
        node = fr["node"]
        notes = fr["notes"]
        if fr["kids"]:
            rebuilt = replace_children(node, fr["opt_kids"])
            inherit_origin(rebuilt, node)
            node = rebuilt
        applied = False
        for rule in rules:
            rewritten, note = rule.apply(node)
            if note:
                inherit_origin(rewritten, node)
                notes.append(note)
                frames.pop()
                frames.append(
                    {
                        "node": node,
                        "kids": (),
                        "i": 0,
                        "opt_kids": [],
                        "notes": notes,
                        "cont": "after_rule",
                    }
                )
                frames.append(_rule_frame(rewritten))
                applied = True
                break
        if applied:
            continue
        ret_expr, ret_notes = node, notes
        frames.pop()
    assert ret_expr is not None and ret_notes is not None
    return ret_expr, ret_notes


def _stamp_project(project: Project) -> Project:
    counter = [0]
    for _, expr in project.outputs:
        stamp_origins(expr, counter)
    return project


def _with_output(project: Project, expr: Expr) -> Project:
    name = project.outputs[0][0]
    return Project(inputs=project.inputs, outputs=((name, expr),), overflow=project.overflow)


def _inlined_ops(plan: HelperPlan, root_index: int) -> int:
    ops = 0
    for index in plan.inlined_indices(root_index):
        child = plan.nodes[index].expr
        if not isinstance(child, (Column, Literal)):
            ops += 1
    return ops


def _stages_of(plan: HelperPlan) -> tuple[Stage, ...]:
    stages: list[Stage] = []
    for node in plan.extra_helpers():
        ops = _inlined_ops(plan, node.index)
        stages.append(
            Stage(
                ident=plan.ident(node.index),
                fn=plan.helper_fn(node.index),
                ops=ops,
                helper=True,
                canonical=node.expr.canonical(),
            )
        )
    stages.append(
        Stage(
            ident=plan.ident(0),
            fn="eval_row",
            ops=_inlined_ops(plan, 0),
            helper=False,
            canonical=plan.nodes[0].expr.canonical(),
        )
    )
    return tuple(stages)


def _try_align(impl: Project, spec: Project) -> tuple[HelperPlan, HelperPlan] | None:
    try:
        return aligned_plans(impl.outputs[0][1], spec.outputs[0][1])
    except RuntimeError:
        return None


def decompose(
    project: Project,
    *,
    name: str = "expr",
    language: str = "ir",
    algebraic: bool = True,
    use_optimize: bool = True,
) -> Decomposition:
    """Rewrite ``project`` and plan 5-op helpers against the original spec tree.

    ``project`` is frozen as the orig spec (after origin stamps). The body is
    the optimized / algebraically rewritten tree. Helper idents bind by
    pre-opt origin (F-036) then structural identity (F-025).
    """
    orig = project
    _stamp_project(orig)
    applied: list[str] = []
    body = orig
    if use_optimize:
        opt: OptResult = optimize(orig)
        applied.extend(opt.applied)
        body = opt.project
    if algebraic:
        expr, notes = _apply_rules(body.outputs[0][1], SOUND_RULES)
        applied.extend(notes)
        candidate = _with_output(body, expr)
        if _try_align(candidate, orig) is None:
            applied.append("align:drop-algebraic-unmatched-helpers")
        else:
            body = candidate
    aligned = _try_align(body, orig)
    if aligned is None:
        # Last resort: body = orig (helpers only). optimize() is F-025-safe
        # in-tree; if even that fails, refuse algebraic and keep orig.
        body = orig
        applied.append("align:fallback-orig")
        aligned = aligned_plans(body.outputs[0][1], orig.outputs[0][1])
    impl_plan, spec_plan = aligned
    if orig.canonical() == body.canonical():
        proof_class = "helpers" if impl_plan.helper_indices else "identity"
    else:
        proof_class = "f025"
    notes = [
        f"orig_ops={op_count(orig.outputs[0][1])}",
        f"decomp_ops={op_count(body.outputs[0][1])}",
        f"helpers={len(impl_plan.helper_indices)}",
        f"max_inline={MAX_INLINE_OPS}",
        f"proof_class={proof_class}",
    ]
    return Decomposition(
        name=name,
        language=language,
        orig=orig,
        decomp=body,
        applied=applied,
        plan=impl_plan,
        spec_plan=spec_plan,
        stages=_stages_of(impl_plan),
        proof_class=proof_class,
        notes=notes,
    )


def decompose_pair(
    orig: Project,
    decomp: Project,
    *,
    name: str = "pair",
    language: str = "ir",
) -> Decomposition:
    """Record a caller-supplied orig/decomp pair (used by negative controls)."""
    _stamp_project(orig)
    _stamp_project(decomp)
    aligned = _try_align(decomp, orig)
    plan = aligned[0] if aligned is not None else plan_helpers(decomp.outputs[0][1])
    spec_plan = aligned[1] if aligned is not None else None
    proof_class = "supplied"
    if aligned is None:
        proof_class = "unaligned"
    elif orig.canonical() == decomp.canonical():
        proof_class = "helpers" if plan.helper_indices else "identity"
    else:
        proof_class = "f025"
    return Decomposition(
        name=name,
        language=language,
        orig=orig,
        decomp=decomp,
        applied=["supplied-pair"],
        plan=plan,
        spec_plan=spec_plan,
        stages=_stages_of(plan),
        proof_class=proof_class,
        notes=[
            f"orig_ops={op_count(orig.outputs[0][1])}",
            f"decomp_ops={op_count(decomp.outputs[0][1])}",
        ],
    )


def catalog_rules() -> tuple[RewriteRule, ...]:
    return SOUND_RULES
