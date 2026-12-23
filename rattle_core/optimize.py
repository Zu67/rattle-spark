"""Semantic optimizations with explicit applicability conditions.

Every rewrite is local and is applied only when it cannot change a successful
result, a NULL, or an ANSI overflow that Spark would raise.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from rattle_core.evaluate import eval_expr
from rattle_core.ir import (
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
    bool_lit,
    can_overflow,
    inherit_origin,
    int_lit,
    is_literal_false,
    is_literal_true,
    is_structurally_non_null,
    replace_children,
    stamp_origins,
    walk,
)
from rattle_core.types import DataType, OverflowError_


@dataclass
class OptResult:
    project: Project
    applied: list[str] = field(default_factory=list)


def optimize(project: Project) -> OptResult:
    applied: list[str] = []
    outputs = []
    counter = [0]
    for _, expr in project.outputs:
        stamp_origins(expr, counter)
    for name, expr in project.outputs:
        optimized, notes = _optimize_expr(expr)
        applied.extend(notes)
        outputs.append((name, optimized))
    # CSE only after local rewrites, and only for overflow-free expressions.
    outputs, cse_notes = _cse_project(tuple(outputs))
    applied.extend(cse_notes)
    return OptResult(
        project=Project(inputs=project.inputs, outputs=outputs, overflow=project.overflow),
        applied=applied,
    )


def _opt_frame(node: Expr) -> dict:
    return {
        "node": node,
        "kids": node.children(),
        "i": 0,
        "opt_kids": [],
        "notes": [],
        "cont": "children",
    }


def _optimize_expr(root: Expr) -> tuple[Expr, list[str]]:
    frames: list[dict] = [_opt_frame(root)]
    ret_expr: Expr | None = None
    ret_notes: list[str] | None = None
    while frames:
        fr = frames[-1]
        if ret_expr is not None:
            if fr["cont"] == "after_rewrite":
                notes = fr["notes"]
                notes.extend(ret_notes)
                frames.pop()
                ret_notes = notes
                continue
            fr["opt_kids"].append(ret_expr)
            fr["notes"].extend(ret_notes)
            ret_expr = None
            ret_notes = None
        if fr["cont"] == "after_rewrite":
            raise RuntimeError("optimizer stack: rewrite continuation without result")
        if fr["i"] < len(fr["kids"]):
            child = fr["kids"][fr["i"]]
            fr["i"] += 1
            frames.append(_opt_frame(child))
            continue
        node = fr["node"]
        notes = fr["notes"]
        if fr["kids"]:
            rebuilt = replace_children(node, fr["opt_kids"])
            inherit_origin(rebuilt, node)
            node = rebuilt
        rewritten, note = _rewrite(node)
        inherit_origin(rewritten, node)
        if note:
            notes.append(note)
            frames.pop()
            frames.append(
                {
                    "node": node,
                    "kids": (),
                    "i": 0,
                    "opt_kids": [],
                    "notes": notes,
                    "cont": "after_rewrite",
                }
            )
            frames.append(_opt_frame(rewritten))
            continue
        folded, fold_note = _fold(rewritten)
        inherit_origin(folded, rewritten)
        if fold_note:
            notes.append(fold_note)
            ret_expr, ret_notes = folded, notes
        else:
            ret_expr, ret_notes = rewritten, notes
        frames.pop()
    assert ret_expr is not None and ret_notes is not None
    return ret_expr, ret_notes


def _rewrite(expr: Expr) -> tuple[Expr, str | None]:
    # IS NULL / IS NOT NULL of a structurally non-null child (never a Column:
    # eval_row quantifies over unconstrained in_i_null even when the schema
    # says nullable=False).
    if isinstance(expr, IsNull) and is_structurally_non_null(expr.child):
        return bool_lit(False), "nullability-specialization:isnull"
    if isinstance(expr, IsNotNull) and is_structurally_non_null(expr.child):
        return bool_lit(True), "nullability-specialization:isnotnull"

    if isinstance(expr, Not) and isinstance(expr.child, Not):
        return expr.child.child, "boolean-simplification:double-not"
    if isinstance(expr, Not) and is_literal_true(expr.child):
        return bool_lit(False), "boolean-simplification:not-true"
    if isinstance(expr, Not) and is_literal_false(expr.child):
        return bool_lit(True), "boolean-simplification:not-false"

    # AND/OR identities. Do not drop an operand that can overflow: Spark still
    # evaluates the right operand unless the left is FALSE/TRUE.
    if isinstance(expr, And):
        if is_literal_false(expr.left):
            return bool_lit(False), "boolean-simplification:and-false-left"
        if is_literal_true(expr.left) and not can_overflow(expr.right):
            return expr.right, "boolean-simplification:and-true-left"
        if is_literal_true(expr.right) and not expr.left.nullable and not can_overflow(expr.left):
            return expr.left, "boolean-simplification:and-true-right"
    if isinstance(expr, Or):
        if is_literal_true(expr.left):
            return bool_lit(True), "boolean-simplification:or-true-left"
        if is_literal_false(expr.left) and not can_overflow(expr.right):
            return expr.right, "boolean-simplification:or-false-left"
        if is_literal_false(expr.right) and not expr.left.nullable and not can_overflow(expr.left):
            return expr.left, "boolean-simplification:or-false-right"

    if isinstance(expr, CaseWhen):
        kept: list[tuple[Expr, Expr]] = []
        changed = False
        for cond, value in expr.branches:
            if is_literal_false(cond) or (isinstance(cond, Literal) and cond.value is None):
                # NULL and FALSE conditions are not taken. Dropping the value is
                # required for Spark compatibility when that value can overflow.
                changed = True
                continue
            if is_literal_true(cond):
                # Remaining WHEN branches and the old ELSE are unreachable.
                # Promote this THEN to ELSE so a non-leading TRUE does not
                # stay as `WHEN TRUE` and retrigger this rewrite forever.
                if not kept:
                    return value, "conditional-simplification:case-true"
                nullable = value.nullable or any(v.nullable for _, v in kept)
                return (
                    CaseWhen(
                        dtype=expr.dtype,
                        nullable=nullable,
                        branches=tuple(kept),
                        otherwise=value,
                    ),
                    "conditional-simplification:case-true-tail",
                )
            kept.append((cond, value))
        if changed:
            if not kept:
                if expr.otherwise is None:
                    return CastNull(dtype=expr.dtype, nullable=True), "conditional-simplification:case-empty"
                return expr.otherwise, "conditional-simplification:case-else-only"
            nullable = True if expr.otherwise is None else expr.otherwise.nullable
            nullable = nullable or any(v.nullable for _, v in kept)
            return (
                CaseWhen(
                    dtype=expr.dtype,
                    nullable=nullable,
                    branches=tuple(kept),
                    otherwise=expr.otherwise,
                ),
                "conditional-simplification:drop-dead-branch",
            )
    return expr, None


def _fold(expr: Expr) -> tuple[Expr, str | None]:
    if isinstance(expr, (Column, Literal, CastNull)):
        return expr, None
    if not all(isinstance(child, (Literal, CastNull)) or _is_const(child) for child in expr.children()):
        return expr, None
    if any(can_overflow(child) for child in expr.children()):
        return expr, None
    try:
        value = eval_expr(expr, ())
    except OverflowError_:
        # Leave overflowing ANSI constants in place so execution still fails.
        return expr, None
    if expr.dtype is DataType.BOOL:
        return bool_lit(None if value is None else bool(value)), "constant-folding"
    if expr.dtype in (DataType.INT32, DataType.INT64):
        return int_lit(None if value is None else int(value), expr.dtype), "constant-folding"
    return expr, None


def _is_const(expr: Expr) -> bool:
    return all(isinstance(node, (Literal, CastNull)) for node in walk(expr))


def _cse_project(outputs: tuple[tuple[str, Expr], ...]) -> tuple[tuple[tuple[str, Expr], ...], list[str]]:
    """Share overflow-free subexpressions that appear more than once.

    Applicability: the expression cannot raise, so evaluating it once or twice
    cannot change an ANSI overflow. Overflowing arithmetic is left duplicated
    unless a later fusion pass proves both uses are reached together.
    """
    counts: dict[str, int] = {}
    samples: dict[str, Expr] = {}
    for _, expr in outputs:
        for node in walk(expr):
            if isinstance(node, (Column, Literal, CastNull)):
                continue
            if can_overflow(node):
                continue
            key = node.canonical()
            counts[key] = counts.get(key, 0) + 1
            samples[key] = node
    shared = {key for key, count in counts.items() if count > 1}
    if not shared:
        return outputs, []
    # Milestone 1 records CSE candidates. Codegen emits one local per shared
    # overflow-free node inside a single output expression tree walk by
    # structural identity of the canonical form. The IR itself stays a tree;
    # the note is the optimization decision consumed by codegen.
    return outputs, [f"common-subexpression-elimination:{len(shared)}"]
