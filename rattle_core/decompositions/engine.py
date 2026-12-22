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
    op_count,
    plan_helpers,
)
from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    Column,
    Expr,
    Literal,
    Or,
    Project,
    can_overflow,
    inherit_origin,
    replace_children,
    stamp_origins,
)
from rattle_core.optimize import OptResult, optimize
from rattle_core.types import DataType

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


def rewrite_mul_two(expr: Expr) -> tuple[Expr, Optional[str]]:
    """``x * 2`` / ``2 * x`` → ``x + x``.

    Under two's-complement wrap and under checked ``Fits``, ``2x`` overflows
    iff ``x + x`` does. NULL of ``x`` is preserved (both sides NULL → NULL).
    """
    if not isinstance(expr, Arith) or expr.op != "mul":
        return expr, None
    if _is_int_lit(expr.right, 2):
        return _arith_copy(expr, "add", expr.left, expr.left), "algebraic:mul-two"
    if _is_int_lit(expr.left, 2):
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
    """
    if not isinstance(expr, CaseWhen) or not isinstance(expr.otherwise, CaseWhen):
        return expr, None
    inner = expr.otherwise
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
        "x * 2 / 2 * x → x + x",
        "2x overflows iff x+x overflows under Fits or wrap; NULL of x is kept.",
        rewrite_mul_two,
        changes_operator=True,
    ),
    RewriteRule(
        "sub-self-zero",
        "x - x → 0 when x is non-null and overflow-free",
        "NULL-NULL is NULL; overflowing x must still trap. Guarded.",
        rewrite_sub_self,
    ),
    RewriteRule(
        "flatten-nested-case",
        "Nested ELSE CASE → multi-WHEN CASE",
        "NULL/FALSE outer WHEN is not taken, matching sequential WHEN order.",
        rewrite_flatten_case,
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
)

RULE_BY_NAME = {rule.name: rule for rule in SOUND_RULES}


def _apply_rules(expr: Expr, rules: tuple[RewriteRule, ...]) -> tuple[Expr, list[str]]:
    notes: list[str] = []
    children = []
    for child in expr.children():
        new_child, child_notes = _apply_rules(child, rules)
        children.append(new_child)
        notes.extend(child_notes)
    if expr.children():
        rebuilt = replace_children(expr, children)
        inherit_origin(rebuilt, expr)
        expr = rebuilt
    changed = True
    while changed:
        changed = False
        for rule in rules:
            rewritten, note = rule.apply(expr)
            if note:
                inherit_origin(rewritten, expr)
                notes.append(note)
                expr = rewritten
                changed = True
                expr, more = _apply_rules(expr, rules)
                notes.extend(more)
                break
    return expr, notes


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
