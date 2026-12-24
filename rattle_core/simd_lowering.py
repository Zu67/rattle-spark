"""Automatic IR → 8-lane SIMD-tile lowering onto frozen `rattle_simd_lib`.

The walker emits `eval_tile8` for supported `Expr` trees (INT32/INT64, ANSI
and LEGACY, Kleene 3VL, CASE). Unsupported ops/types fall back to the
proved scalar/chunked path. Generated kernel proofs import
`Rattle.rattle_simd_lib.specs` and never `RattleAssembly`.

EXT-04 (CASE / AND / OR active-mask overflow): a lane reports ANSI overflow
iff it is reachable (`active`) and any of `condition_err`, a taken THEN, or
the remaining ELSE overflows. Multi-WHEN uses `active_next = active & ~take`
with `take = cond_bits & cond_valid`. AND/OR gate the right operand the same
way. This matches frozen `agrees` CASE overflow
`cond_over ⊎ (taken × then_over) ⊎ (¬taken × else_over)`.

F-046 / EXT-05: every binary arith/compare threads
`right_active = active & left_valid` into the right child so a NULL left
lane never reports right-child ANSI overflow. Matches frozen `agrees`
`left_over ⊎ ((¬left_null) × (right_over ⊎ op_over))`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from rattle_core.helpers import HelperPlan, TNode, aligned_plans, spec_names_for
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
    antt_int,
    can_overflow,
    walk,
)
from rattle_core.idents import col_ident
from rattle_core.planner import (
    SimdDecompPlan,
    plan_simd_decomposition,
    resolve_decomposition,
)
from rattle_core.types import DataType, OverflowMode
from rattle_core.variants import DEFAULT_VARIANT, KernelVariant

K = 8
LANES = tuple(range(K))
ALL_VALID = "255u8"

# F-046 / EXT-05 (Spark 4.0.1; related notes: https://github.com/Zu67/rattle-research):
# right-child ANSI overflow is live iff the left child is valid.
EXT05_GATE_RIGHT_ON_LEFT_VALID = True

CMP_FN = {
    ("lt", DataType.INT32): "v_cmp_lt_i32",
    ("gt", DataType.INT32): "v_cmp_gt_i32",
    ("eq", DataType.INT32): "v_cmp_eq_i32",
    ("lt", DataType.INT64): "v_cmp_lt_i64",
    ("gt", DataType.INT64): "v_cmp_gt_i64",
    ("eq", DataType.INT64): "v_cmp_eq_i64",
}

ARITH_CHECKED = {
    ("add", DataType.INT32): ("v_add_i32_checked", "v_add_i32_checked_post"),
    ("sub", DataType.INT32): ("v_sub_i32_checked", "v_sub_i32_checked_post"),
    ("mul", DataType.INT32): ("v_mul_i32_checked", "v_mul_i32_checked_post"),
    ("add", DataType.INT64): ("v_add_i64_checked", "v_add_i64_checked_post"),
    ("sub", DataType.INT64): ("v_sub_i64_checked", "v_sub_i64_checked_post"),
    ("mul", DataType.INT64): ("v_mul_i64_checked", "v_mul_i64_checked_post"),
}

ARITH_WRAP = {
    ("add", DataType.INT32): ("v_add_i32_wrapping", "v_add_i32_wrapping_post"),
    ("sub", DataType.INT32): ("v_sub_i32_wrapping", "v_sub_i32_wrapping_post"),
    ("mul", DataType.INT32): ("v_mul_i32_wrapping", "v_mul_i32_wrapping_post"),
    ("add", DataType.INT64): ("v_add_i64_wrapping", "v_add_i64_wrapping_post"),
    ("sub", DataType.INT64): ("v_sub_i64_wrapping", "v_sub_i64_wrapping_post"),
    ("mul", DataType.INT64): ("v_mul_i64_wrapping", "v_mul_i64_wrapping_post"),
}

SELECT_FN = {
    DataType.INT32: ("v_select_i32", "v_select_post"),
    DataType.INT64: ("v_select_i64", "v_select_post"),
}

CMP_POST = {
    "lt": "v_cmp_lt_post",
    "gt": "v_cmp_gt_post",
    "eq": "v_cmp_eq_post",
}


def can_lower_expr(expr: Expr) -> bool:
    """True iff every node is a supported SIMD-tile op/type."""
    try:
        for node in walk(expr):
            _check_node(node)
    except _Unsupported:
        return False
    return True


def can_lower_project(project: Project) -> bool:
    if len(project.outputs) != 1:
        return False
    expr = project.outputs[0][1]
    if expr.dtype not in (DataType.INT32, DataType.INT64, DataType.BOOL):
        return False
    for field in project.inputs:
        if field.dtype not in (DataType.INT32, DataType.INT64, DataType.BOOL):
            return False
    return can_lower_expr(expr)


def coerce_lowering_variant(variant: KernelVariant | str | None) -> KernelVariant:
    if variant is None:
        return DEFAULT_VARIANT
    if isinstance(variant, KernelVariant):
        return variant
    return KernelVariant(variant)


def effective_variant(project: Project, variant: KernelVariant | str | None) -> KernelVariant:
    """SIMD falls back to the proved 8-row chunked path for unsupported ops."""
    requested = coerce_lowering_variant(variant)
    if requested.simd and not can_lower_project(project):
        return KernelVariant.C_CHUNKED
    return requested


def uses_simd(project: Project, variant: KernelVariant | str | None) -> bool:
    return effective_variant(project, variant).simd


def tile8_has_overflow_contract(expr: Expr) -> bool:
    """F-052: every lowered tile carries full lane-wise `eval_tile8_post`."""
    return True


class _Unsupported(Exception):
    pass


def _check_node(node: Expr) -> None:
    if isinstance(node, (Column, Literal)):
        if node.dtype not in (DataType.INT32, DataType.INT64, DataType.BOOL):
            raise _Unsupported(node)
        return
    if isinstance(node, (Cast, CastNull)):
        raise _Unsupported(node)
    if isinstance(node, (IsNull, IsNotNull, Not, And, Or, CaseWhen)):
        return
    if isinstance(node, Compare):
        if node.op not in ("lt", "gt", "eq", "le", "ge", "neq"):
            raise _Unsupported(node)
        if node.left.dtype not in (DataType.INT32, DataType.INT64):
            raise _Unsupported(node)
        if node.left.dtype is not node.right.dtype:
            raise _Unsupported(node)
        return
    if isinstance(node, Arith):
        if node.op not in ("add", "sub", "mul"):
            raise _Unsupported(node)
        if node.dtype not in (DataType.INT32, DataType.INT64):
            raise _Unsupported(node)
        if node.left.dtype is not node.dtype or node.right.dtype is not node.dtype:
            raise _Unsupported(node)
        return
    raise _Unsupported(node)


@dataclass
class Tile:
    """One 8-lane nullable tile: int arrays or Kleene bitmasks."""

    dtype: DataType
    valid: str
    ovf: str
    vals: str | None = None
    bits: str | None = None

    @property
    def is_bool(self) -> bool:
        return self.dtype is DataType.BOOL


@dataclass
class SimdCall:
    fn: str
    result: str | None
    post: str
    mut_out: bool = False
    # ``out`` when the call writes the function's ``out`` argument (no
    # ``borrow-{fn}.new`` crate field — use ``known.args.out.new``).
    dest: str | None = None


# SIMD ops that take `&mut [T; 8]` and expose `borrow-{fn}[-N].new`.
_MUT_OUT_FNS = frozenset(
    {
        "v_add_i32_checked",
        "v_sub_i32_checked",
        "v_mul_i32_checked",
        "v_add_i64_checked",
        "v_sub_i64_checked",
        "v_mul_i64_checked",
        "v_add_i32_wrapping",
        "v_sub_i32_wrapping",
        "v_mul_i32_wrapping",
        "v_add_i64_wrapping",
        "v_sub_i64_wrapping",
        "v_mul_i64_wrapping",
        "v_select_i32",
        "v_select_i64",
    }
)


@dataclass
class NodeStep:
    """One lowered IR node, in topological (children-first) order."""

    ident: str
    expr: Expr
    tile: Tile
    child_idents: tuple[str, ...]
    call_idxs: tuple[int, ...]
    lets: tuple[str, ...]
    active: str
    helper_fn: str | None = None
    repr_ident: str | None = None


@dataclass
class Lowering:
    project: Project
    plan: object | None = None
    lines: list[str] = field(default_factory=list)
    next_id: int = 0
    used_posts: set[str] = field(default_factory=set)
    used_fns: set[str] = field(default_factory=set)
    calls: list[SimdCall] = field(default_factory=list)
    steps: list[NodeStep] = field(default_factory=list)
    simd_helpers: frozenset[int] = field(default_factory=frozenset)
    current_root: int = 0
    helper_fn_of: dict[int, str] = field(default_factory=dict)
    repr_ident_of: dict[int, str] = field(default_factory=dict)
    ident_override: dict[int, str] = field(default_factory=dict)

    def temp(self, suffix: str = "") -> str:
        name = f"s{self.next_id}{suffix}"
        self.next_id += 1
        return name

    def note(
        self,
        fn: str,
        post: str | None = None,
        result: str | None = None,
        mut_out: bool = False,
        dest: str | None = None,
    ) -> None:
        self.used_fns.add(fn)
        if post:
            self.used_posts.add(post)
            self.calls.append(
                SimdCall(fn=fn, result=result, post=post, mut_out=mut_out, dest=dest)
            )

    def add(self, line: str) -> None:
        self.lines.append(line)

    def ident_of(self, node: TNode) -> str:
        if node.index in self.ident_override:
            return self.ident_override[node.index]
        return self.plan.ident(node.index)  # type: ignore[union-attr]

    def record(
        self,
        node: TNode,
        tile: Tile,
        child_idents: tuple[str, ...],
        call_start: int,
        let_start: int,
        active: str,
        helper_fn: str | None = None,
        repr_ident: str | None = None,
    ) -> None:
        owned = set(range(call_start, len(self.calls)))
        descendant_lets: set[str] = set()
        for step in self.steps:
            owned.difference_update(step.call_idxs)
            descendant_lets.update(step.lets)
        lets = tuple(
            match.group(1)
            for line in self.lines[let_start:]
            for match in [re.match(r"\s*let (s\d+_\w+) = (.*);", line)]
            if match is not None
            and "rattle_simd_lib::" not in match.group(2)
            and not re.fullmatch(r"\d+u8", match.group(2).strip())
            and match.group(1) not in descendant_lets
        )
        self.steps.append(
            NodeStep(
                ident=self.ident_of(node),
                expr=node.expr,
                tile=tile,
                child_idents=child_idents,
                call_idxs=tuple(sorted(owned)),
                lets=lets,
                active=active,
                helper_fn=helper_fn,
                repr_ident=repr_ident,
            )
        )


@dataclass
class TileEmit:
    """One emitted tile function (a SIMD helper or the root ``eval_tile8``)."""

    fn_name: str
    root_ident: str
    root_expr: Expr
    root_index: int
    source: str
    used_posts: set[str]
    calls: list[SimdCall]
    steps: list[NodeStep]
    ovf: str
    valid: str
    lets: list[str]
    is_helper: bool
    dag_lemmas: tuple[str, ...] = ()


def generate_eval_tile8(
    project: Project,
    spec_project: Project | None = None,
    decomp=None,
) -> tuple[str, set[str]]:
    """Return the `eval_tile8` function source and the SIMD post names it uses.

    Also stashes the `Lowering` call list on `generate_eval_tile8.last_calls`
    so proof generation can name each primitive's `ensures`. Large kernels are
    split into coarse ``eval_tile8_part_i`` helpers according to
    ``DecompositionConfig``; small kernels keep the historical single body.
    """
    expr = project.outputs[0][1]
    spec_expr = (spec_project or project).outputs[0][1]
    impl_plan, spec_plan = aligned_plans(expr, spec_expr)
    ident_of = {node.index: impl_plan.ident(node.index) for node in impl_plan.nodes}
    cfg = resolve_decomposition(decomp)
    simd_plan = filter_simd_spec_reuse(
        plan_simd_decomposition(expr, cfg, ident_of=ident_of), spec_plan
    )
    generate_eval_tile8.last_simd_plan = simd_plan  # type: ignore[attr-defined]
    generate_eval_tile8.last_decomp = cfg  # type: ignore[attr-defined]
    generate_eval_tile8.last_spec_plan = spec_plan  # type: ignore[attr-defined]
    if not simd_plan.monolithic:
        return _generate_eval_tile8_composed(project, impl_plan, simd_plan)
    lowering = Lowering(project, plan=impl_plan)
    root = _emit(lowering, impl_plan.root, ALL_VALID)
    ovf_bound = any(line.strip().startswith(f"let {root.ovf} =") for line in lowering.lines)
    # LEGACY / all-quiet tiles keep a literal `0u8` overflow so `eval_tile8_post`
    # can explode `test_bit 0` instead of chasing `ret_ovf = 0u8 | 0u8`.
    if root.ovf not in ("0u8", "0") and not ovf_bound:
        ret_ovf = lowering.temp("_ret_ovf")
        lowering.add(f"    let {ret_ovf} = {root.ovf} | 0u8;")
        root = Tile(
            dtype=root.dtype,
            vals=root.vals,
            bits=root.bits,
            valid=root.valid,
            ovf=ret_ovf,
        )
    if expr.dtype is DataType.BOOL:
        bits = lowering.temp("_bits")
        lowering.add(f"    let {bits} = {root.bits} & {root.valid};")
        body_ret = f"    ({root.valid}, {bits}, {root.ovf})"
        ret_ty = "(u8, u8, u8)"
        ensures = (
            f"specs.eval_tile8_post {_ensures_args(project)} "
            "result.1 result.0 result.2"
        )
        header_args = _tile_params(project, out_mut=None)
        header = (
            "#[inline(always)]\n"
            "#[total]\n"
            "#[never_panics]\n"
            f"fn eval_tile8({header_args}) -> {ret_ty}"
        )
    else:
        ty = "i32" if expr.dtype is DataType.INT32 else "i64"
        zeros = lowering.temp("_zero")
        sel, post = SELECT_FN[expr.dtype]
        lowering.note(sel, post, dest="out")
        lowering.add(f"    let {zeros}: [{ty}; 8] = [0; 8];")
        lowering.add(
            f"    rattle_simd_lib::{sel}(out, {root.valid}, &{root.vals}, &{zeros});"
        )
        body_ret = f"    ({root.valid}, {root.ovf})"
        ret_ty = "(u8, u8)"
        header_args = _tile_params(project, out_mut=ty)
        header = (
            "#[inline(always)]\n"
            "#[total]\n"
            "#[never_panics]\n"
            f"fn eval_tile8({header_args}) -> {ret_ty}"
        )
        ensures = (
            f"specs.eval_tile8_post {_ensures_args(project)} "
            "out.new result.0 result.1"
        )
    body = "\n".join(lowering.lines)
    source = (
        f"{header}\n"
        f"    ensures {{ {ensures} }}\n"
        "{\n"
        f"{body}\n"
        f"{body_ret}\n"
        "}\n"
    )
    generate_eval_tile8.last_contract = True  # type: ignore[attr-defined]
    generate_eval_tile8.last_calls = list(lowering.calls)  # type: ignore[attr-defined]
    generate_eval_tile8.last_ovf = root.ovf  # type: ignore[attr-defined]
    generate_eval_tile8.last_valid = root.valid  # type: ignore[attr-defined]
    generate_eval_tile8.last_steps = list(lowering.steps)  # type: ignore[attr-defined]
    generate_eval_tile8.last_lets = [  # type: ignore[attr-defined]
        match.group(1)
        for line in lowering.lines
        for match in [re.match(r"\s*let (s\d+_\w+) = (.*);", line)]
        if match is not None
        and "rattle_simd_lib::" not in match.group(2)
        and not re.fullmatch(r"\d+u8", match.group(2).strip())
    ]
    generate_eval_tile8.last_emits = [  # type: ignore[attr-defined]
        TileEmit(
            fn_name="eval_tile8",
            root_ident="e0",
            root_expr=expr,
            root_index=0,
            source=source,
            used_posts=set(lowering.used_posts),
            calls=list(lowering.calls),
            steps=list(lowering.steps),
            ovf=root.ovf,
            valid=root.valid,
            lets=list(generate_eval_tile8.last_lets),  # type: ignore[attr-defined]
            is_helper=False,
        )
    ]
    generate_eval_tile8.proof_ctx = None  # type: ignore[attr-defined]
    return source, set(lowering.used_posts)


def _tile_col_args(project: Project) -> str:
    parts: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"{ident}_bits")
            parts.append(f"{ident}_valid")
        else:
            parts.append(ident)
            parts.append(f"{ident}_valid")
    return ", ".join(parts)


def _lowering_lets(lines: list[str]) -> list[str]:
    return [
        match.group(1)
        for line in lines
        for match in [re.match(r"\s*let (s\d+_\w+) = (.*);", line)]
        if match is not None
        and "rattle_simd_lib::" not in match.group(2)
        and not re.fullmatch(r"\d+u8", match.group(2).strip())
    ]


def _helper_fn_map(simd_plan: SimdDecompPlan) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for chunk in simd_plan.chunks:
        mapping[chunk.index] = chunk.fn_name
    return mapping


def _repr_ident_map(simd_plan: SimdDecompPlan) -> dict[int, str]:
    mapping: dict[int, str] = {}
    by_index = {chunk.index: chunk for chunk in simd_plan.chunks}
    for chunk in simd_plan.chunks:
        mapping[chunk.index] = by_index[chunk.repr_index].ident
    return mapping


def _unique_helper_order(impl_plan: object, simd_plan: SimdDecompPlan) -> list[TNode]:
    """Callees before callers: smaller nested cones first."""
    by_index = {node.index: node for node in impl_plan.nodes}  # type: ignore[union-attr]
    unique = [by_index[chunk.index] for chunk in simd_plan.unique_helpers()]

    def subtree_ops(node: TNode) -> int:
        return sum(1 for _ in _walk_tnodes(node))

    unique.sort(key=lambda node: (subtree_ops(node), node.index))
    return unique


def _walk_tnodes(root: TNode):
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.children)


def _finish_tile_root(lowering: Lowering, root: Tile, expr: Expr) -> Tile:
    ovf_bound = any(line.strip().startswith(f"let {root.ovf} =") for line in lowering.lines)
    if root.ovf not in ("0u8", "0") and not ovf_bound:
        ret_ovf = lowering.temp("_ret_ovf")
        lowering.add(f"    let {ret_ovf} = {root.ovf} | 0u8;")
        root = Tile(
            dtype=root.dtype,
            vals=root.vals,
            bits=root.bits,
            valid=root.valid,
            ovf=ret_ovf,
        )
    return root


def _wrap_tile_fn(
    project: Project,
    lowering: Lowering,
    root: Tile,
    expr: Expr,
    fn_name: str,
    *,
    is_helper: bool,
    spec_ident: str,
) -> tuple[str, Tile]:
    root = _finish_tile_root(lowering, root, expr)
    active_param = ", active: u8" if is_helper else ""
    post_name = f"{fn_name}_post" if is_helper else "eval_tile8_post"
    extra_ensures = "active " if is_helper else ""
    if expr.dtype is DataType.BOOL:
        bits = lowering.temp("_bits")
        lowering.add(f"    let {bits} = {root.bits} & {root.valid};")
        body_ret = f"    ({root.valid}, {bits}, {root.ovf})"
        ret_ty = "(u8, u8, u8)"
        header_args = _tile_params(project, out_mut=None) + active_param
        # Helper post is `active out_valid out_bits out_ovf`; eval_tile8_post
        # is `out_bits out_valid out_ovf`. The return is `(valid, bits, ovf)`,
        # so the composing `eval_tile8` must swap `.0`/`.1` like the
        # monolithic path. Otherwise batch `miss.2` is the bits crate.
        result_args = (
            "result.0 result.1 result.2" if is_helper else "result.1 result.0 result.2"
        )
        ensures = (
            f"specs.{post_name} {_ensures_args(project)} {extra_ensures}"
            f"{result_args}"
        )
    else:
        ty = "i32" if expr.dtype is DataType.INT32 else "i64"
        zeros = lowering.temp("_zero")
        sel, post = SELECT_FN[expr.dtype]
        lowering.note(sel, post, dest="out")
        lowering.add(f"    let {zeros}: [{ty}; 8] = [0; 8];")
        if is_helper:
            # Full-lane copy into the helper's ``out`` so the post talks about
            # ``out.new`` without zeroing NULL payload lanes the parent still
            # uses as intermediate tiles.
            lowering.add(
                f"    rattle_simd_lib::{sel}(out, {ALL_VALID}, &{root.vals}, &{root.vals});"
            )
        else:
            lowering.add(
                f"    rattle_simd_lib::{sel}(out, {root.valid}, &{root.vals}, &{zeros});"
            )
        body_ret = f"    ({root.valid}, {root.ovf})"
        ret_ty = "(u8, u8)"
        header_args = _tile_params(project, out_mut=ty) + active_param
        ensures = (
            f"specs.{post_name} {_ensures_args(project)} {extra_ensures}"
            "out.new result.0 result.1"
        )
    header = (
        "#[inline(always)]\n"
        "#[total]\n"
        "#[never_panics]\n"
        f"fn {fn_name}({header_args}) -> {ret_ty}"
    )
    body = "\n".join(lowering.lines)
    source = (
        f"{header}\n"
        f"    ensures {{ {ensures} }}\n"
        "{\n"
        f"{body}\n"
        f"{body_ret}\n"
        "}\n"
    )
    del spec_ident
    return source, root


def _make_tile_emit(
    project: Project,
    lowering: Lowering,
    root: Tile,
    expr: Expr,
    fn_name: str,
    *,
    is_helper: bool,
    spec_ident: str,
    root_index: int,
) -> TileEmit:
    source, root = _wrap_tile_fn(
        project,
        lowering,
        root,
        expr,
        fn_name,
        is_helper=is_helper,
        spec_ident=spec_ident,
    )
    if is_helper and lowering.steps and expr.dtype is not DataType.BOOL:
        last = lowering.steps[-1]
        select_idxs = [
            i for i, call in enumerate(lowering.calls) if call.post == "v_select_post"
        ]
        if select_idxs and select_idxs[-1] not in last.call_idxs:
            last.call_idxs = last.call_idxs + (select_idxs[-1],)
    return TileEmit(
        fn_name=fn_name,
        root_ident=spec_ident,
        root_expr=expr,
        root_index=root_index,
        source=source,
        used_posts=set(lowering.used_posts),
        calls=list(lowering.calls),
        steps=list(lowering.steps),
        ovf=root.ovf,
        valid=root.valid,
        lets=_lowering_lets(lowering.lines),
        is_helper=is_helper,
    )


def _new_part_lowering(
    project: Project,
    impl_plan: object,
    simd_plan: SimdDecompPlan,
    current_root: int,
) -> Lowering:
    return Lowering(
        project,
        plan=impl_plan,
        simd_helpers=simd_plan.helper_indices,
        current_root=current_root,
        helper_fn_of=_helper_fn_map(simd_plan),
        repr_ident_of=_repr_ident_map(simd_plan),
    )


def _generate_eval_tile8_composed(
    project: Project,
    impl_plan: object,
    simd_plan: SimdDecompPlan,
) -> tuple[str, set[str]]:
    """Emit coarse ``eval_tile8_part_i`` helpers plus the composing ``eval_tile8``."""
    root_node = impl_plan.root  # type: ignore[union-attr]
    by_index = {node.index: node for node in impl_plan.nodes}  # type: ignore[union-attr]
    emits: list[TileEmit] = []
    used: set[str] = set()
    for node in _unique_helper_order(impl_plan, simd_plan):
        ident = impl_plan.ident(node.index)  # type: ignore[union-attr]
        fn_name = simd_plan.fn_name_of(node.index) or f"eval_tile8_part_{node.index}"
        lowering = _new_part_lowering(project, impl_plan, simd_plan, node.index)
        tile = _emit(lowering, by_index[node.index], "active")
        emit = _make_tile_emit(
            project,
            lowering,
            tile,
            node.expr,
            fn_name,
            is_helper=True,
            spec_ident=ident,
            root_index=node.index,
        )
        emits.append(emit)
        used |= emit.used_posts
        used.add(f"{fn_name}_post")

    lowering = _new_part_lowering(project, impl_plan, simd_plan, 0)
    root = _emit(lowering, root_node, ALL_VALID)
    expr = project.outputs[0][1]
    root_emit = _make_tile_emit(
        project,
        lowering,
        root,
        expr,
        "eval_tile8",
        is_helper=False,
        spec_ident="e0",
        root_index=0,
    )
    emits.append(root_emit)
    used |= root_emit.used_posts

    source = "\n".join(item.source for item in emits)
    generate_eval_tile8.last_contract = True  # type: ignore[attr-defined]
    generate_eval_tile8.last_calls = list(root_emit.calls)  # type: ignore[attr-defined]
    generate_eval_tile8.last_ovf = root_emit.ovf  # type: ignore[attr-defined]
    generate_eval_tile8.last_valid = root_emit.valid  # type: ignore[attr-defined]
    generate_eval_tile8.last_steps = list(root_emit.steps)  # type: ignore[attr-defined]
    generate_eval_tile8.last_lets = list(root_emit.lets)  # type: ignore[attr-defined]
    generate_eval_tile8.last_emits = emits  # type: ignore[attr-defined]
    generate_eval_tile8.proof_ctx = None  # type: ignore[attr-defined]
    return source, used


def _tile_params(project: Project, out_mut: str | None) -> str:
    parts: list[str] = []
    if out_mut is not None:
        parts.append(f"out: &mut [{out_mut}; 8]")
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"{ident}_bits: u8")
            parts.append(f"{ident}_valid: u8")
        else:
            ty = "i32" if field.dtype is DataType.INT32 else "i64"
            parts.append(f"{ident}: &[{ty}; 8]")
            parts.append(f"{ident}_valid: u8")
    return ", ".join(parts)


def _ensures_args(project: Project) -> str:
    parts: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"{ident}_bits")
            parts.append(f"{ident}_valid")
        else:
            parts.append(f"{ident}.now")
            parts.append(f"{ident}_valid")
    return " ".join(parts)


def _tile8_val_eq(expr: Expr, lane_args: str) -> str:
    """Lane-wise value equality against frozen `e0_val` (F-052)."""
    if expr.dtype is DataType.BOOL:
        return f"tile_bit out_bits k ≡ (e0_val {lane_args})"
    return f"tile_lane out k ≡ (e0_val {lane_args})"


def generate_tile8_spec(project: Project) -> str:
    """Lane-wise postcondition in terms of frozen `e0_null` / `e0_val` / `e0_over`."""
    expr = project.outputs[0][1]
    binders, tys = _spec_binders(project)
    lane_args = _lane_e0_args(project)
    if expr.dtype is DataType.BOOL:
        params = f"{tys} → ℕ → ℕ → ℕ → Type 0"
        names = f"{binders} out_bits out_valid out_ovf"
    else:
        params = f"{tys} → List ℤ → ℕ → ℕ → Type 0"
        names = f"{binders} out out_valid out_ovf"
    return f"""abbrev pub tile_bit : ℕ → ℕ → Bool
tile_bit m k = test_bit m k

abbrev pub tile_lane : List ℤ → ℕ → ℤ
tile_lane xs k = get_or xs k (pos 0)

abbrev pub eval_tile8_post : {params}
eval_tile8_post {names} =
    (k : ℕ) → k < 8 →
        ((test_bit out_ovf k ≡ true) × (e0_over {lane_args}))
        ⊎ ((test_bit out_ovf k ≡ false)
            × (¬ e0_over {lane_args})
            × (test_bit out_valid k ≡ cond (e0_null {lane_args}) false true)
            × ({_tile8_val_eq(expr, lane_args)}))
"""


def _spec_expr_for(
    ident: str,
    fallback: Expr,
    spec_plan: HelperPlan | None = None,
) -> Expr:
    """Spec-plan expression for ``ident``, else the SIMD/impl fallback."""
    plan = (
        spec_plan
        if spec_plan is not None
        else getattr(generate_eval_tile8, "last_spec_plan", None)
    )
    if plan is not None:
        idx = _ident_index(ident)
        if idx is not None and idx < len(plan.nodes):
            return plan.nodes[idx].expr
    return fallback


def _helper_spec_id(
    ident: str,
    expr: Expr,
    *,
    spec_plan: HelperPlan | None = None,
    declared: set[str] | None = None,
) -> str:
    """Stem used in helper posts / ``n*_`` facts: ``eN_b0`` only when declared.

    SIMD lowering may keep a CASE at an ident whose spec node is arith
    (identity rewrite, orig≠decomp). ``eval_tile8_part_i_post`` must name
    the spec functions that ``specs/Lib.antt`` actually declared.
    """
    spec_expr = _spec_expr_for(ident, expr, spec_plan)
    b0 = f"{ident}_b0"
    if declared is not None:
        if f"{b0}_over" in declared or f"{b0}_val" in declared:
            return b0
        return ident
    return b0 if isinstance(spec_expr, CaseWhen) else ident


def _ident_is_spec_case(ident: str, expr: Expr) -> bool:
    """True when the spec (not the SIMD impl) for ``ident`` is a CASE."""
    return isinstance(_spec_expr_for(ident, expr), CaseWhen)


def _part_val_eq(
    expr: Expr,
    ident: str,
    lane_args: str,
    *,
    spec_plan: HelperPlan | None = None,
    declared: set[str] | None = None,
) -> str:
    spec_id = _helper_spec_id(
        ident, expr, spec_plan=spec_plan, declared=declared
    )
    if expr.dtype is DataType.BOOL:
        return f"tile_bit out_bits k ≡ ({spec_id}_val {lane_args})"
    return f"tile_lane out k ≡ ({spec_id}_val {lane_args})"


def generate_tile8_part_spec(
    project: Project,
    ident: str,
    fn_name: str,
    expr: Expr,
    *,
    spec_plan: HelperPlan | None = None,
    declared: set[str] | None = None,
) -> str:
    """Verified pre/post for one coarse ``eval_tile8_part_i`` helper.

    The post is the three per-node facts (overflow coproduct, value, validity)
    of the helper root, parameterized by the call-site active mask. It does
    not weaken ``eN_*`` — it is exactly those spec functions on each lane.
    """
    binders, tys = _spec_binders(project)
    lane_args = _lane_e0_args(project)
    spec_id = _helper_spec_id(
        ident, expr, spec_plan=spec_plan, declared=declared
    )
    over_tm = f"{spec_id}_over {lane_args}"
    null_tm = f"{spec_id}_null {lane_args}"
    val_eq = _part_val_eq(
        expr, ident, lane_args, spec_plan=spec_plan, declared=declared
    )
    if expr.dtype is DataType.BOOL:
        params = f"{tys} → ℕ → ℕ → ℕ → ℕ → Type 0"
        names = f"{binders} active out_valid out_bits out_ovf"
    else:
        params = f"{tys} → ℕ → List ℤ → ℕ → ℕ → Type 0"
        names = f"{binders} active out out_valid out_ovf"
    ovf_ty = (
        f"((test_bit out_ovf k ≡ true) × (test_bit active k ≡ true) × ({over_tm}))"
        f" ⊎ ((test_bit out_ovf k ≡ false)"
        f" × ((test_bit active k ≡ false) ⊎ (¬ {over_tm})))"
    )
    val_ty = f"(¬ {over_tm}) → (test_bit out_valid k ≡ true) → {val_eq}"
    if isinstance(expr, CaseWhen):
        valid_ty = (
            f"(¬ {over_tm}) → (test_bit active k ≡ true) → "
            f"(test_bit out_valid k ≡ cond ({null_tm}) false true)"
        )
    else:
        valid_ty = (
            f"(¬ {over_tm}) → "
            f"(test_bit out_valid k ≡ cond ({null_tm}) false true)"
        )
    return f"""abbrev pub {fn_name}_post : {params}
{fn_name}_post {names} =
    (k : ℕ) → k < 8 →
        ({ovf_ty}) × ({val_ty}) × ({valid_ty})
"""


_SPEC_IDENT = re.compile(r"^(e\d+)_")
_RUST_INT_SUFFIX = re.compile(r"^(\d+)(?:u8|i32|i64|u32|u64)$")


def _ident_index(ident: str) -> int | None:
    if ident.startswith("e") and ident[1:].isdigit():
        return int(ident[1:])
    return None


def _spec_canonical(spec_plan: HelperPlan | None, ident: str) -> str | None:
    if spec_plan is None:
        return None
    idx = _ident_index(ident)
    if idx is None or idx >= len(spec_plan.nodes):
        return None
    return spec_plan.nodes[idx].expr.canonical()


def _same_spec_canonical(
    spec_plan: HelperPlan | None, site_ident: str, repr_ident: str
) -> bool:
    """True when a DAG-bridge `h = h` is definitionally justified."""
    if spec_plan is None:
        return True
    left = _spec_canonical(spec_plan, site_ident)
    right = _spec_canonical(spec_plan, repr_ident)
    if left is None or right is None:
        return False
    return left == right


def filter_simd_spec_reuse(
    simd_plan: SimdDecompPlan, spec_plan: HelperPlan | None
) -> SimdDecompPlan:
    """Inline SIMD helper copies whose spec cones are not the same tree."""
    if spec_plan is None or simd_plan.monolithic:
        return simd_plan
    drop = {
        chunk.index
        for chunk in simd_plan.chunks
        if chunk.reused
        and not _same_spec_canonical(spec_plan, chunk.site_ident, chunk.ident)
    }
    if not drop:
        return simd_plan
    chunks = tuple(chunk for chunk in simd_plan.chunks if chunk.index not in drop)
    return SimdDecompPlan(
        config=simd_plan.config,
        nodes=simd_plan.nodes,
        helper_indices=simd_plan.helper_indices - frozenset(drop),
        chunks=chunks,
        reuse_of=tuple(pair for pair in simd_plan.reuse_of if pair[0] not in drop),
        monolithic=not chunks,
        ident_of=simd_plan.ident_of,
    )


def _spec_subtree_idents(spec_plan: HelperPlan, ident: str) -> set[str]:
    """Spec idents in the transitive cone of ``ident`` (the node and descendants)."""
    idents = {ident}
    idx = _ident_index(ident)
    if idx is None or idx >= len(spec_plan.nodes):
        return idents
    stack = [spec_plan.nodes[idx]]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur.index in seen:
            continue
        seen.add(cur.index)
        idents.add(spec_plan.ident(cur.index))
        stack.extend(cur.children)
    return idents


def _declared_for_idents(declared: set[str], idents: set[str]) -> list[str]:
    """Declared `eN_*` names whose ident is in ``idents``, in stable order."""
    found: list[str] = []
    seen: set[str] = set()

    def sort_key(name: str) -> tuple[int, str]:
        match = _SPEC_IDENT.match(name)
        number = int(match.group(1)[1:]) if match else 10**9
        return (number, name)

    for name in sorted(declared, key=sort_key):
        match = _SPEC_IDENT.match(name)
        if (
            match
            and match.group(1) in idents
            and name not in seen
            and "_of_" not in name
            and not name.endswith("_agrees")
        ):
            seen.add(name)
            found.append(name)
    return found


def _cone_spec_names(
    node: TNode,
    simd_plan: SimdDecompPlan,
    *,
    declared: set[str] | None = None,
    spec_plan: HelperPlan | None = None,
) -> list[str]:
    """Declared `eN_*` spec names in ``node``'s cone, for DAG-bridge unfolding."""
    if declared is not None and spec_plan is not None:
        ident = simd_plan.node_ident(node.index)
        return _declared_for_idents(declared, _spec_subtree_idents(spec_plan, ident))
    found: list[str] = []
    seen: set[str] = set()
    stack = [node]
    while stack:
        cur = stack.pop()
        ident = simd_plan.node_ident(cur.index)
        expr = cur.expr
        if spec_plan is not None:
            idx = _ident_index(ident)
            if idx is not None and idx < len(spec_plan.nodes):
                expr = spec_plan.nodes[idx].expr
        for name in spec_names_for(expr, ident):
            if declared is not None and name not in declared:
                continue
            if name not in seen:
                seen.add(name)
                found.append(name)
        stack.extend(reversed(cur.children))
    return found


def dag_bridge_lemma_names(simd_plan: SimdDecompPlan) -> list[str]:
    """Spec names of DAG ident-conversion lemmas (imported into proofs)."""
    names: list[str] = []
    seen: set[str] = set()
    for chunk in simd_plan.chunks:
        if not chunk.reused or chunk.site_ident == chunk.ident:
            continue
        for stem in (
            f"{chunk.site_ident}_over_of_{chunk.ident}",
            f"{chunk.ident}_over_of_{chunk.site_ident}",
            f"{chunk.site_ident}_val_of_{chunk.ident}",
            f"{chunk.site_ident}_null_of_{chunk.ident}",
        ):
            if stem not in seen:
                seen.add(stem)
                names.append(stem)
    return names


def generate_tile8_part_specs(
    project: Project,
    simd_plan: SimdDecompPlan,
    *,
    declared: set[str] | None = None,
    spec_plan: HelperPlan | None = None,
) -> str:
    """All unique SIMD helper posts, plus DAG ident-conversion lemmas."""
    by_index = {node.index: node for node in simd_plan.nodes}
    lines: list[str] = []
    for chunk in simd_plan.unique_helpers():
        node = by_index[chunk.index]
        lines.append(
            generate_tile8_part_spec(
                project,
                chunk.ident,
                chunk.fn_name,
                node.expr,
                spec_plan=spec_plan,
                declared=declared,
            )
        )
    typed, names = _e0_row_binders(project)
    seen: set[tuple[str, str]] = set()
    for chunk in simd_plan.chunks:
        if not chunk.reused:
            continue
        repr_ident = chunk.ident
        site_ident = chunk.site_ident
        key = (site_ident, repr_ident)
        if key in seen or site_ident == repr_ident:
            continue
        if not _same_spec_canonical(spec_plan, site_ident, repr_ident):
            continue
        seen.add(key)
        site_node = by_index[chunk.index]
        repr_node = by_index[chunk.repr_index]
        unfold_names = _cone_spec_names(
            repr_node, simd_plan, declared=declared, spec_plan=spec_plan
        ) + _cone_spec_names(
            site_node, simd_plan, declared=declared, spec_plan=spec_plan
        )
        # Dedup while keeping spec-cone order (repr cone first).
        ordered: list[str] = []
        seen_names: set[str] = set()
        for name in unfold_names:
            if name not in seen_names:
                seen_names.add(name)
                ordered.append(name)
        unfold = " ".join(ordered)
        lines.append(
            f"""pub {site_ident}_over_of_{repr_ident} : {typed} → {repr_ident}_over {names} → {site_ident}_over {names}
unfolding {unfold}
{site_ident}_over_of_{repr_ident} {names} h = h

pub {repr_ident}_over_of_{site_ident} : {typed} → {site_ident}_over {names} → {repr_ident}_over {names}
unfolding {unfold}
{repr_ident}_over_of_{site_ident} {names} h = h

pub {site_ident}_val_of_{repr_ident} : {typed} → {site_ident}_val {names} ≡ {repr_ident}_val {names}
unfolding {unfold}
{site_ident}_val_of_{repr_ident} {names} = λ i. {site_ident}_val {names}

pub {site_ident}_null_of_{repr_ident} : {typed} → {site_ident}_null {names} ≡ {repr_ident}_null {names}
unfolding {unfold}
{site_ident}_null_of_{repr_ident} {names} = λ i. {site_ident}_null {names}
"""
        )
    return "\n".join(lines)



def _e0_row_binders(project: Project) -> tuple[str, str]:
    """`e0_*` binders (`in_0_null in_0_val ...`), not the tile `List ℤ` binders."""
    typed: list[str] = []
    names: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        names.append(f"{ident}_null")
        typed.append(f"({ident}_null : Bool)")
        names.append(f"{ident}_val")
        val_ty = "Bool" if field.dtype is DataType.BOOL else "ℤ"
        typed.append(f"({ident}_val : {val_ty})")
    return " ".join(typed), " ".join(names)


def _case_e0_bridges(project: Project) -> str:
    """Tiny unfolding of opaque `e0_*` onto abbrev `e0_b0_*` (CASE root)."""
    typed, names = _e0_row_binders(project)
    zero = "false" if project.outputs[0][1].dtype is DataType.BOOL else "pos 0"
    return f"""e0_over_of_b0 : {typed} → e0_b0_over {names} → e0_over {names}
unfolding e0_over
e0_over_of_b0 {names} h = h

e0_b0_of_over : {typed} → e0_over {names} → e0_b0_over {names}
unfolding e0_over
e0_b0_of_over {names} h = h

e0_null_b0 : {typed} → e0_null {names} ≡ e0_b0_null {names}
unfolding e0_null
e0_null_b0 {names} = refl

e0_val_b0 : {typed} → e0_val {names} ≡ cond (e0_b0_null {names}) ({zero}) (e0_b0_val {names})
unfolding e0_val e0_null
e0_val_b0 {names} = refl

"""


def _e0_val_of_null_lemma(project: Project) -> str:
    """One-layer `e0_val`: NULL lanes are zero. Does not unfold `e0_null`'s IR."""
    typed, names = _e0_row_binders(project)
    zero = "false" if project.outputs[0][1].dtype is DataType.BOOL else "pos 0"
    return f"""e0_val_of_null : {typed} → e0_null {names} ≡ true → e0_val {names} ≡ {zero}
unfolding e0_val e0_null
e0_val_of_null {names} h = grind only (h)

"""


def _spec_binders(project: Project) -> tuple[str, str]:
    names: list[str] = []
    types: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            names += [f"{ident}_bits", f"{ident}_valid"]
            types += ["ℕ", "ℕ"]
        else:
            names += [ident, f"{ident}_valid"]
            types += ["List ℤ", "ℕ"]
    if not names:
        return "", "⊤"
    return " ".join(names), " → ".join(types)


def _lane_e0_args(project: Project) -> str:
    parts: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"(not (tile_bit {ident}_valid k))")
            parts.append(f"(tile_bit {ident}_bits k)")
        else:
            parts.append(f"(not (tile_bit {ident}_valid k))")
            parts.append(f"(tile_lane {ident} k)")
    return " ".join(parts)


def _post_projections(ident: str, post: str, kind: str) -> list[str]:
    """The 1–2 lane facts of a single `*_post` used by one IR node."""
    if post.endswith("_checked_post"):
        if kind == "val":
            return [f"{ident}.0 k hk"]
        if kind == "ovf":
            return [f"{ident}.2 k hk"]
        return []
    if post.endswith("_wrapping_post") or post == "v_select_post":
        return [f"{ident} k hk"] if kind == "val" else []
    if post.startswith("v_kleene_"):
        return [f"{ident}.2 k hk", f"{ident}.3 k hk"] if kind != "ovf" else []
    if post in ("tile_effective_overflow_post", "v_select_overflow_post"):
        return [f"{ident}.1 k hk"] if kind == "ovf" else []
    if post.endswith("_post"):
        return [f"{ident}.1 k hk"] if kind != "ovf" else []
    return [ident] if kind != "ovf" else []


def _call_terms(calls: list[SimdCall]) -> tuple[list[str], list[str], list[str]]:
    """`(ensures, result, out_new)` crate terms for each SIMD call."""
    fn_counts: dict[str, int] = {}
    borrow_counts: dict[str, int] = {}
    ensures: list[str] = []
    results: list[str] = []
    out_news: list[str] = []
    for call in calls:
        if call.result:
            ensures.append(f"known.{call.fn}-{call.result}.ensures.value")
            results.append(f"known.{call.fn}-{call.result}.result")
        else:
            fn_counts[call.fn] = fn_counts.get(call.fn, 0) + 1
            n = fn_counts[call.fn]
            tag = call.fn if n == 1 else f"{call.fn}-{n}"
            ensures.append(f"known.{tag}.ensures.value")
            results.append(f"known.{tag}.result")
        if call.dest == "out":
            # Writes the function ``out`` argument: crate field is
            # ``args.out.new``, not ``borrow-v_select_*.new``.
            out_news.append("known.args.out.new")
        elif call.mut_out or call.fn in _MUT_OUT_FNS:
            bkey = f"borrow-{call.fn}"
            borrow_counts[bkey] = borrow_counts.get(bkey, 0) + 1
            bn = borrow_counts[bkey]
            btag = bkey if bn == 1 else f"{bkey}-{bn}"
            out_news.append(f"known.{btag}.new")
        else:
            out_news.append("")
    return ensures, results, out_news


def _known_lane_args(project: Project) -> str:
    parts: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"(not (tile_bit known.args.{ident}_valid k))")
            parts.append(f"(tile_bit known.args.{ident}_bits k)")
        else:
            parts.append(f"(not (tile_bit known.args.{ident}_valid k))")
            parts.append(f"(tile_lane known.args.{ident}.now k)")
    return " ".join(parts)


def _antt_nat_lit(term: str) -> str:
    """Strip Rust integer suffixes (`255u8` → `255`) from an AnTT numeral."""
    inner = _strip_antt_parens(term.strip())
    match = _RUST_INT_SUFFIX.fullmatch(inner)
    return match.group(1) if match else term.strip()


def _is_crate_term(term: str) -> bool:
    """True when ``term`` is already a crate projection or a 0/255 literal."""
    t = _strip_antt_parens(_antt_nat_lit(term))
    if t in ("0", "255"):
        return True
    return t.startswith("known.")


def _as_crate_result(term: str) -> str:
    """`known.{name}.result` unless ``term`` is already a crate expression."""
    raw = term.strip()
    if not raw:
        return raw
    lit = _antt_nat_lit(raw)
    inner = _strip_antt_parens(lit)
    if inner in ("0", "255"):
        return inner
    if inner.startswith("known."):
        return raw
    return f"known.{inner}.result"


def _crate_nat(
    name: str,
    project: Project,
    calls: list[SimdCall],
    results: list[str],
) -> str:
    """Crate term for a u8 tile mask / overflow / bits name."""
    raw = name.strip()
    if raw in ("0u8", "0"):
        return "0"
    if raw in ("255u8", "255"):
        return "255"
    if _is_crate_term(raw):
        return raw
    if "." in raw and re.match(r"s\d+_", raw.split(".", 1)[0]):
        base, proj = raw.rsplit(".", 1)
        return f"{_crate_nat(base, project, calls, results)}.{proj}"
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if raw == f"{ident}_valid":
            return f"known.args.{ident}_valid"
        if raw == f"{ident}_bits":
            return f"known.args.{ident}_bits"
    if raw == "active":
        return "known.args.active"
    for call, result_term in zip(calls, results):
        if call.result == raw:
            return result_term
    return _as_crate_result(raw)


def _step_vals_crate(
    step: NodeStep,
    project: Project,
    calls: list[SimdCall],
    out_news: list[str],
) -> str:
    name = step.tile.vals
    if not name:
        return "known.args.out.new"
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if name == ident:
            return f"known.args.{ident}.now"
    for i in reversed(step.call_idxs):
        if out_news[i]:
            return out_news[i]
    return _as_crate_result(name)


def _node_idx(ident: str) -> str:
    return ident[1:] if ident.startswith("e") else ident


def _proof_steps() -> list[NodeStep]:
    ctx = getattr(generate_eval_tile8, "proof_ctx", None)
    if ctx is not None:
        return list(ctx.steps)
    return list(getattr(generate_eval_tile8, "last_steps", []))


def _proof_calls() -> list[SimdCall]:
    ctx = getattr(generate_eval_tile8, "proof_ctx", None)
    if ctx is not None:
        return list(ctx.calls)
    return list(getattr(generate_eval_tile8, "last_calls", []))


def _is_leaf_node(idx: int | str | None) -> bool:
    want = _idx_str(idx)
    if want is None:
        return False
    for st in _proof_steps():
        if _node_idx(st.ident) == want:
            return isinstance(st.expr, (Column, Literal, CastNull))
    return True


def _split_antt_args(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
            cur.append(ch)
        elif ch == ")":
            depth -= 1
            cur.append(ch)
        elif ch == " " and depth == 0:
            if cur:
                parts.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _strip_antt_parens(term: str) -> str:
    t = term.strip()
    while len(t) >= 2 and t[0] == "(" and t[-1] == ")":
        inner = t[1:-1].strip()
        if inner.count("(") != inner.count(")"):
            break
        t = inner
    return t


def _lt256_prf(term: str) -> str:
    """Explicit `x < 256` witness. Never a bare `(grind)` on `bit_and`/`bit_or`."""
    t = _strip_antt_parens(term)
    if t in ("255", "255u8"):
        return "lt256_255"
    if t in ("0", "0u8"):
        return "lt256_0"
    known = re.fullmatch(r"known\.([A-Za-z0-9_./-]+)\.result", t)
    if known:
        return f"known.{known.group(1)}.range"
    proj = re.fullmatch(r"known\.([A-Za-z0-9_./-]+)\.result\.([01])", t)
    if proj:
        # Tuple-valued SIMD calls (kleene and/or) carry per-field ranges.
        return f"known.{proj.group(1)}.range-field-{proj.group(2)}"
    if t.startswith("bit_and "):
        args = _split_antt_args(t[len("bit_and "):])
        if len(args) >= 2:
            left, right = args[0], args[1]
            return f"(bit_and_lt256 {left} {right} {_lt256_prf(right)})"
    if t.startswith("bit_or "):
        args = _split_antt_args(t[len("bit_or "):])
        if len(args) >= 2:
            left, right = args[0], args[1]
            return (
                f"(bit_or_lt256 {left} {right} {_lt256_prf(left)} {_lt256_prf(right)})"
            )
    if t.startswith("255 - "):
        inner = t[len("255 - "):].strip()
        return f"(sub255_lt256 {inner} {_lt256_prf(inner)})"
    if t.startswith("known.args."):
        # u8 arguments are ℕ; the `< 256` witness is the `known.ranges` field
        # named after the argument (`known.ranges.in_0_valid`).
        name = t[len("known.args."):].split(".", 1)[0]
        return f"known.ranges.{name}"
    if t.startswith("known."):
        return f"{t}.range"
    return "lt256_255"


def _z_lit(expr: Literal) -> str:
    lit_v = int(expr.value) if expr.value is not None else 0
    return antt_int(lit_v)


def _csv(*parts: str) -> str:
    """Join AnTT `rw` / `grind only` names, dropping empty entries.

    Empty strings used to produce `rw (, lemma)` (a leading comma) when a
    BOOL nested CASE had no `v_select_post` rewrites to put first.
    """
    items: list[str] = []
    for part in parts:
        if not part:
            continue
        for item in str(part).split(","):
            item = item.strip()
            if item:
                items.append(item)
    return ", ".join(items)


def _idx_str(idx: int | str | None) -> str | None:
    if idx is None:
        return None
    text = str(idx)
    return None if text in ("", "None") else text


def _over_tm(idx: int | str | None, args: str) -> str:
    """Overflow proposition for a lowered node, matching that node's `n*_ovf`.

    CASE lemmas are stated on `eN_b0_over`, not `eN_over`. Using the latter
    (or a bare `_over` / `_b0_over`) is an out-of-scope name in the closer.
    """
    st = _step_by_idx(idx)
    if st is None:
        return "⊥"
    spec_id = _helper_spec_id(st.ident, st.expr)
    return f"{spec_id}_over {args}"


def _taken_accum_false_hyps(
    step: NodeStep,
    acc_name: str,
    take_false_stem: str,
    j: int,
    *prior_false: str,
) -> str:
    """Facts that discharge `test_bit (bit_or prev take) k ≡ false`.

    Multi-WHEN `_taken` is `prev_taken | this_take`. After `test_bit-bit_or`,
    both bits must be false: every prior WHEN take-false (`n0`/`nv0` …), any
    already-proved accumulated-false facts, each earlier `_taken`.is so grind
    can see through nested ORs, plus `zero-test_bit k` for `0 | take0`.
    """
    hyps: list[str] = []
    for i in range(j):
        hyps.append(f"{take_false_stem}{i}")
    hyps.extend(prior_false)
    for name in step.lets:
        if name.endswith("_taken"):
            hyps.append(f"known.{name}.is")
            if name == acc_name:
                break
    # Nested `_taken = prev | take` needs `test_bit-bit_or` again after the
    # outer `rw` consumed one instance on the current accum.
    hyps.append("test_bit-bit_or _ _ k")
    hyps.append("zero-test_bit k")
    return _csv(*hyps)


def _taken_false_lets(
    step: NodeStep,
    acc_name: str,
    take_false_stem: str,
    pad: str,
    fact_prefix: str,
) -> tuple[str, str | None]:
    """Lets proving each `_taken` through `acc_name` is bit-false.

    Multi-WHEN accumulators nest (`s14 = 0 | take0`, `s29 = s14 | take1`).
    Proving the later one false requires the earlier `test_bit s14 k ≡ false`
    as a hypothesis, not only `s14.is`. Returns `(block, last_fact)`.
    """
    lines: list[str] = []
    last: str | None = None
    take_i = 0
    n = 0
    for name in step.lets:
        if name.endswith("_take"):
            take_i += 1
        elif name.endswith("_taken"):
            fact = f"{fact_prefix}_p{n}"
            hyps = _taken_accum_false_hyps(
                step,
                name,
                take_false_stem,
                take_i,
                *([last] if last else []),
            )
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                f"(grind_qf only ({hyps})) in"
            )
            last = fact
            n += 1
            if name == acc_name:
                break
    pre = ("\n".join(lines) + "\n") if lines else ""
    return pre, last


def _child_valid_app(
    idx: int | str | None,
    nover: str | None = None,
    hactive: str | None = None,
) -> str:
    """Apply `n*_valid` with the hypotheses that lemma actually binds."""
    key = _idx_str(idx)
    if key is None:
        return "grind_qf only (zero-test_bit k)"
    if _node_leaf(key):
        return f"n{key}_valid"
    app = f"n{key}_valid {nover}" if nover else f"n{key}_valid"
    st = _step_by_idx(key)
    if st is not None and _gated_valid(st) and hactive:
        app = f"{app} {hactive}"
    return app


def _literal_int_node(idx: int | str | None) -> bool:
    """True when `n*_val` is `eN_val ≡ pos n` / `negsuc n` (INT literal)."""
    st = _step_by_idx(idx)
    return (
        st is not None
        and isinstance(st.expr, Literal)
        and st.expr.dtype is not DataType.BOOL
    )


def _spec_val_rw(idx: int | str | None, hit: str) -> str:
    """Rewrite a non-literal spec `eN_val` onto the SIMD form named by `hit`.

    INT-literal `eN_val` is an `abbrev` for `pos n` / `negsuc n`. AnTT
    already reduces `x -ℤ eN_val` to `x +ℤ negsuc …`, so `rw hit` finds
    no `eN_val` in the computed `fits_i32` / `fits_i64` goal. Leave the
    literal operand alone; rewrite only the other operand with `sym hit`
    (`tile_lane … ≡ eN_val`).
    """
    if _literal_int_node(idx):
        return ""
    return f"sym {hit}"


def _rw_apps(rewrites: list[str], inner: str) -> str:
    """Nest `rw (eq) (…)` around ``inner``, skipping empty equalities."""
    term = inner
    for item in reversed(rewrites):
        if item:
            term = f"rw ({item}) ({term})"
    return term


def _case_cond_kind(step: NodeStep, *, valid: bool) -> str:
    """Return type of the `cond` this CASE closer reduces: `z` or `b`."""
    if valid or step.tile.is_bool:
        return "b"
    return "z"


def _cond_fact_rw(kind: str, want_true: bool, fact: str) -> str:
    """Reduce `cond b t e` from `fact : b ≡ true/false` without rewriting `b`.

    Bare `rw (nv*_sk)` / `rw (vtkhit*)` also rewrites `b` inside opaque
    child `eK_val` / `eK_null` arguments (`not (tile_bit in_j_valid k)`).
    `cond_false_*` / `cond_true_*` only match the outer `cond`.
    Wildcards follow `bit_at_eq _ k`.
    """
    lemma = "cond_true" if want_true else "cond_false"
    return f"{lemma}_{kind} _ _ _ {fact}"


def _cond_skip_rws(kind: str, skip_names: list[str]) -> list[str]:
    return [_cond_fact_rw(kind, False, name) for name in skip_names]


def _case_over_names(step: NodeStep) -> list[str]:
    """Overflow predicates a CASE closer may `inl`/`inr` against."""
    if not _ident_is_spec_case(step.ident, step.expr):
        return []
    spec_expr = _spec_expr_for(step.ident, step.expr)
    n_when = len(spec_expr.branches) if isinstance(spec_expr, CaseWhen) else 0
    names = [f"{step.ident}_b{j}_over" for j in range(n_when)]
    names.append(f"{step.ident}_else_over")
    names.append(f"{step.ident}_over")
    spec_id = _helper_spec_id(step.ident, step.expr)
    if spec_id != step.ident:
        names.append(f"{spec_id}_over")
    return names


def _all_case_over_names(steps: list[NodeStep]) -> set[str]:
    names: set[str] = set()
    for step in steps:
        names.update(_case_over_names(step))
    return names


def _case_int_lit_close(idx: int | str | None) -> tuple[str, str] | None:
    """(`rv_hit` let, closer) for an INT CASE branch that is a literal.

    Leaf `n*_val` is `spec_val ≡ pos n` / `negsuc n`. The CASE goal is
    `tile_lane ≡ spec_val` (or `lane_z` after `v_select`). Rewrite with
    `rv_hit` so the spec becomes the same `antt_int` term `lit8` proves
    — never `pos 5` against `negsuc 4`, and never `sym rv_hit` which
    looks for the literal in a goal that still has `eN_val`.
    """
    st = _step_by_idx(idx)
    if st is None or not isinstance(st.expr, Literal) or st.expr.dtype is DataType.BOOL:
        return None
    key = _idx_str(idx)
    z = _z_lit(st.expr)
    return (f"let rv_hit = n{key}_val in", f"lit8 ({z}) k hk")


def _step_of(ident: str) -> NodeStep | None:
    want = _node_idx(ident)
    for st in _proof_steps():
        if _node_idx(st.ident) == want:
            return st
    return None


def _lit8_apps(step: NodeStep) -> list[str]:
    """Instantiate `lit8` at the actual literal, never `lit8 _ k hk`."""
    apps: list[str] = []
    exprs: list[Literal] = []
    if isinstance(step.expr, Literal) and step.expr.dtype is not DataType.BOOL:
        exprs.append(step.expr)
    for ident in step.child_idents:
        child = _step_of(ident)
        if (
            child is not None
            and isinstance(child.expr, Literal)
            and child.expr.dtype is not DataType.BOOL
        ):
            exprs.append(child.expr)
    for expr in exprs:
        apps.append(f"lit8 ({_z_lit(expr)}) k hk")
    return apps


def _lit8_csv(step: NodeStep) -> str:
    apps = _lit8_apps(step)
    return (", " + ", ".join(apps)) if apps else ""


def _val_width_lemmas(step: NodeStep) -> list[str]:
    """One width × overflow lemma. Never both 32 and 64, never unused wrap/fits."""
    expr = step.expr
    if not isinstance(expr, Arith):
        return []
    bits = 32 if expr.dtype is DataType.INT32 else 64
    if expr.overflow.wraps:
        return [f"wrapped_fits{bits}"]
    return [f"fits{bits}_yes"]


def _ovf_width_lemmas(step: NodeStep) -> list[str]:
    expr = step.expr
    dtype = getattr(expr, "dtype", None)
    if isinstance(expr, Compare):
        dtype = getattr(expr.left, "dtype", None)
    if dtype is DataType.INT32:
        return ["fits32_no", "fits32_yes"]
    if dtype is DataType.INT64:
        return ["fits64_no", "fits64_yes"]
    return []


def _node_hyps(
    step: NodeStep,
    calls: list[SimdCall],
    kind: str,
) -> str:
    """`grind only` names: this node's `*_post` plus 1–2 children's lets."""
    parts: list[str] = ["hk"]
    if kind == "ovf":
        parts.extend(["zero-test_bit k", "test_bit-bit_and _ _ k"])
        parts.extend(_ovf_width_lemmas(step))
        parts.extend(
            [
                "test_bit-two-pow-sub-one 8 k",
                "test_bit-bit_or _ _ k",
            ]
        )
        let_names = _ovf_let_names(step)
    else:
        let_names = _val_let_names(step)
    if kind == "val":
        parts.extend(_val_width_lemmas(step))
        parts.extend(_lit8_apps(step))
        if any(name.endswith(("_live", "_av", "_cv")) for name in step.lets):
            parts.append("test_bit-bit_and _ _ k")
    elif kind == "valid":
        if any(name.endswith(("_live", "_av", "_cv")) for name in step.lets):
            parts.append("test_bit-bit_and _ _ k")
    for i in step.call_idxs:
        parts.extend(_post_projections(f"h{i}", calls[i].post, kind))
    for let_name in let_names:
        parts.append(f"known.{let_name}.is")
    for child in step.child_idents:
        cidx = _node_idx(child)
        if kind == "ovf":
            parts.extend([f"n{cidx}_ovf", f"n{cidx}_valid"])
        elif kind == "val":
            parts.extend([f"n{cidx}_val", f"n{cidx}_valid"])
        else:
            parts.append(f"n{cidx}_valid")
    if isinstance(step.expr, CaseWhen):
        parts.append("bit_not8_law")
    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        if part not in seen:
            seen.add(part)
            ordered.append(part)
    return ", ".join(ordered)


_OVF_LET_KEYS = (
    "_ovf",
    "_take",
    "_lc",
    "_else",
    "_tt",
    "_govf",
    "_ext04",
    "_right_active",
    "_av",
    "_live",
    "_and_live",
    "_or_live",
)


def _ovf_let_names(step: NodeStep) -> list[str]:
    return [
        name
        for name in step.lets
        if any(key in name for key in _OVF_LET_KEYS)
    ]


def _val_let_names(step: NodeStep) -> list[str]:
    names: list[str] = []
    for name in step.lets:
        if name.endswith(("_and_live", "_or_live", "_right_active")):
            continue
        if name.endswith(
            ("_av", "_cv", "_live", "_vals", "_isnull", "_lit", "_cmp", "_lt", "_eq", "_gt")
        ):
            names.append(name)
    return names


def _kind_posts(step: NodeStep, calls: list[SimdCall], kind: str) -> list[str]:
    posts: list[str] = []
    for i in step.call_idxs:
        if _post_projections(f"h{i}", calls[i].post, kind) or kind != "ovf":
            posts.append(calls[i].post)
    if kind == "ovf":
        return [post for post in posts if post != "v_select_post"]
    return posts


def _unfold_local(posts: list[str]) -> str:
    return "".join(f"unfold {post} in\n      " for post in posts)


def _arith_ovf_tactic(
    step: NodeStep,
    calls: list[SimdCall],
    results: list[str],
    ovf_t: str,
    active_t: str,
    args: str,
) -> str | None:
    """Apply the IR-independent `checked_ovf*` lemma; None if this node is not a raw checked op."""
    expr = step.expr
    if not isinstance(expr, Arith) or expr.overflow.wraps:
        return None
    checked = [
        i
        for i in step.call_idxs
        if calls[i].post.endswith("_checked_post")
    ]
    if len(checked) != 1 or results[checked[0]] != ovf_t:
        return None
    if len(step.child_idents) != 2:
        return None
    bits = 32 if expr.dtype is DataType.INT32 else 64
    op = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}[expr.op]
    left, right = step.child_idents
    lidx, ridx = _node_idx(left), _node_idx(right)
    ln = f"({left}_null {args})"
    rn = f"({right}_null {args})"
    lv = f"({left}_val {args})"
    rv = f"({right}_val {args})"
    sum_tm = f"({lv} {op} {rv})"
    post = calls[checked[0]].post
    hid = checked[0]
    av_hyps = ", ".join(
        f"known.{name}.is"
        for name in step.lets
        if name.endswith(("_av", "_live", "_right_active"))
    )
    extra = f", {av_hyps}" if av_hyps else ""
    lemma = f"checked_ovf{bits}"
    return (
        f"unfold {post} {step.ident}_over in\n"
        f"      let raw_is : test_bit {ovf_t} k ≡ "
        f"((not {ln} && not {rn} && test_bit {active_t} k) && not (fits_i{bits} {sum_tm})) =\n"
        f"        grind only (hk, h{hid}.2 k hk{extra}, "
        f"n{lidx}_val, n{lidx}_valid, n{ridx}_val, n{ridx}_valid, "
        f"test_bit-bit_and _ _ k{_lit8_csv(step)}) in\n"
        f"      {lemma} {ovf_t} {active_t} k hk {ln} {rn} {sum_tm} raw_is"
    )


def _quiet_zero_facts(step: NodeStep) -> str:
    """Witnesses that a LEGACY overflow mask is `0`, for `na` vs `zero-test_bit`."""
    names: list[str] = ["test_bit-bit_and _ _ k"]
    for name in step.lets:
        if name.endswith(("_ovf", "_take", "_govf", "_ext04")):
            names.append(f"known.{name}.is")
    # Do not list n{child}_ovf here: these facts are used inside
    # elim n{child}_ovf, where the matched variable may not be named.
    return ", ".join(names)


def _quiet_ovf_tactic(step: NodeStep, args: str) -> str:
    """LEGACY / wrapping: tile overflow is 0. Unfold opaque `e*_over` (F-073)."""
    unfold = _unfold_local([f"{step.ident}_over"])
    children = step.child_idents
    zero_facts = _quiet_zero_facts(step)
    if not children:
        return f"{unfold}inr (zero-test_bit k, inr (λ o. o))"
    if len(children) == 1:
        cidx = _node_idx(children[0])
        return (
            f"{unfold}elim n{cidx}_ovf [\n"
            f"      inl hit ↦ absurd (grind_qf only (hit.0, zero-test_bit k, {zero_facts}))\n"
            f"    | inr miss ↦ inr (zero-test_bit k, miss.1)\n"
            f"    ]"
        )
    lidx, ridx = _node_idx(children[0]), _node_idx(children[1])
    # Arith: L ⊎ ((¬ln) × (R ⊎ ((¬rn) × extra))); extra is ⊥ in LEGACY.
    # Compare: L ⊎ ((¬ln) × R).
    nested_right = isinstance(step.expr, Arith)
    deny_inner = (
        "elim rest.1 [\n"
        "                inl rch ↦ grind_qf only (nright, rch)\n"
        "              | inr op ↦ absurd op.1\n"
        "              ]"
        if nested_right
        else "grind_qf only (nright, rest.1)"
    )
    # `na` is `test_bit s*_take/ovf.result k ≡ true/false`, not `test_bit 0`.
    # Intro the over witness `o` and the ovf-is-0 facts so grind can derive ⊥.
    na_left = (
        f"inl na ↦ (unfold {children[0]}_over in "
        f"(λ o. absurd (grind_qf only (o, na, zero-test_bit k, {zero_facts}))))"
    )
    na_right = (
        f"inl na ↦ (unfold {children[1]}_over in "
        f"(λ o. absurd (grind_qf only (o, na, zero-test_bit k, {zero_facts}))))"
    )
    return (
        f"{unfold}inr (zero-test_bit k, inr (λ o.\n"
        f"        elim n{lidx}_ovf [\n"
        f"          inl lhit ↦ absurd (grind_qf only (lhit.0, zero-test_bit k, {zero_facts}))\n"
        f"        | inr lmiss ↦\n"
        f"          let nleft : ¬ ({children[0]}_over {args}) =\n"
        f"            elim lmiss.1 [\n"
        f"              {na_left}\n"
        f"            | inr n ↦ n\n"
        f"            ] in\n"
        f"          elim o [\n"
        f"            inl lo ↦ grind_qf only (nleft, lo)\n"
        f"          | inr rest ↦\n"
        f"            elim n{ridx}_ovf [\n"
        f"              inl rhit ↦ absurd (grind_qf only (rhit.0, zero-test_bit k, {zero_facts}))\n"
        f"            | inr rmiss ↦\n"
        f"              let nright : ¬ ({children[1]}_over {args}) =\n"
        f"                elim rmiss.1 [\n"
        f"                  {na_right}\n"
        f"                | inr n ↦ n\n"
        f"                ] in\n"
        f"              {deny_inner}\n"
        f"            ]\n"
        f"          ]\n"
        f"        ]))"
    )


def _gated_right_ovf_tactic(
    step: NodeStep,
    calls: list[SimdCall],
    ovf_t: str,
    active_t: str,
    args: str,
) -> str:
    """And/Or/Compare: `left_over ⊎ ((evaluated) × right_over)` via live-bit split."""
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    if isinstance(step.expr, And):
        live_key = "_and_live"
    elif isinstance(step.expr, Or):
        live_key = "_or_live"
    else:
        live_key = "_right_active"
    live_lets = [name for name in step.lets if name.endswith(live_key)]
    live_nm = live_lets[-1] if live_lets else None
    live_tm = f"known.{live_nm}.result" if live_nm else active_t
    live_is = f"known.{live_nm}.is" if live_nm else ""
    ovf_lets = [name for name in step.lets if name.endswith("_ovf")]
    rw_parts: list[str] = []
    for name in reversed(ovf_lets):
        rw_parts.append(f"known.{name}.is")
        rw_parts.append("test_bit-bit_or _ _ k")
    govf = [name for name in step.lets if name.endswith("_govf")]
    extra = ", ".join(
        p
        for p in (
            live_is,
            *[f"known.{name}.is" for name in govf],
        )
        if p
    )
    post_rws = ", ".join(
        [
            "bit_at_eq _ k",
            *[
                proj
                for i in step.call_idxs
                for proj in _post_projections(f"h{i}", calls[i].post, "ovf")
            ],
        ]
    )
    unfold = _unfold_local(
        _kind_posts(step, calls, "ovf")
        + ["bit_at", f"{step.ident}_over"]
        + _case_unfold_names(lidx)
        + _case_unfold_names(ridx)
    )

    def qf(*parts: str) -> str:
        return f"grind_qf only ({', '.join(p for p in parts if p)})"

    rw_live = f"{live_is}, " if live_is else ""
    active_from_live = (
        f"elim (bool_dec (test_bit {active_t} k)) [\n"
        f"                  inl ok ↦ ok\n"
        f"                | inr off ↦ absurd (\n"
        f"                    let live_off_bit : test_bit {live_tm} k ≡ false =\n"
        f"                      rw ({rw_live}test_bit-bit_and _ _ k) (grind_qf only (off)) in\n"
        f"                    grind_qf only (live_on, live_off_bit))\n"
        f"                ]"
    )
    contra_na_live = (
        f"let live_off_bit : test_bit {live_tm} k ≡ false =\n"
        f"                        rw ({rw_live}test_bit-bit_and _ _ k) (grind_qf only (na)) in\n"
        f"                      grind_qf only (live_on, live_off_bit)"
    )

    def bit_hit(*parts: str) -> str:
        body = qf("hk", *parts, post_rws, extra)
        return _rw_apps(rw_parts, body) if rw_parts else body

    def bit_miss(*parts: str) -> str:
        body = qf("hk", *parts, post_rws, extra, "zero-test_bit k")
        return _rw_apps(rw_parts, body) if rw_parts else body

    act_bit_miss = bit_miss("lmiss.0", "live_off", "act")
    na_bit_miss = bit_miss("lmiss.0", "live_off", "na")

    if isinstance(step.expr, (And, Or)):
        skip = f"{step.ident}_skip {args}"
        left_valid = "255"
        left_bits = "255"
        for st in _proof_steps():
            if _node_idx(st.ident) == lidx:
                left_valid = f"({_case_mask_term(st.tile.valid)})"
                if st.tile.bits:
                    left_bits = f"({_case_mask_term(st.tile.bits)})"
                break
        l_valid_hv = _n_valid_app(lidx, "nlefts")
        l_val_app = (
            f"n{lidx}_val"
            if _is_leaf_node(lidx)
            else f"n{lidx}_val nlefts hvbit"
        )
        is_and = isinstance(step.expr, And)
        # AND live = gate & ((!valid) | bits); OR live = gate & ((!valid) | (!bits)).
        or_inner = (
            f"bit_or (255 - {left_valid}) {left_bits}"
            if is_and
            else f"bit_or (255 - {left_valid}) (255 - {left_bits})"
        )
        live_peel = (
            f"                let live_peel : test_bit (bit_and {active_t} ({or_inner})) k ≡ true =\n"
            f"                  rw (sym {live_is}) live_on in\n"
            f"                let live_and : (test_bit {active_t} k && test_bit ({or_inner}) k) ≡ true =\n"
            f"                  rw (sym (test_bit-bit_and {active_t} ({or_inner}) k)) live_peel in\n"
            f"                let live_or : test_bit ({or_inner}) k ≡ true =\n"
            f"                  grind_qf only (live_and) in\n"
            f"                let nvalid_bit : test_bit (255 - {left_valid}) k ≡ false =\n"
            f"                  taken_clears {left_valid} k hk hvbit in\n"
        )
        if is_and:
            bit_close = (
                f"                let live_bits : (test_bit (255 - {left_valid}) k || test_bit {left_bits} k) ≡ true =\n"
                f"                  rw (sym (test_bit-bit_or (255 - {left_valid}) {left_bits} k)) live_or in\n"
                f"                let hbit : test_bit {left_bits} k ≡ true =\n"
                f"                  grind_qf only (live_bits, nvalid_bit) in\n"
                f"                grind_qf only ({l_val_app}, hvbit, hbit, {l_valid_hv}, hvskip, tile_bit_eq _ k)\n"
            )
        else:
            bit_close = (
                f"                let live_bits : (test_bit (255 - {left_valid}) k || test_bit (255 - {left_bits}) k) ≡ true =\n"
                f"                  rw (sym (test_bit-bit_or (255 - {left_valid}) (255 - {left_bits}) k)) live_or in\n"
                f"                let nbit : test_bit (255 - {left_bits}) k ≡ true =\n"
                f"                  grind_qf only (live_bits, nvalid_bit) in\n"
                f"                let hbit : test_bit {left_bits} k ≡ false =\n"
                f"                  elim (bool_dec (test_bit {left_bits} k)) [\n"
                f"                    inl hb ↦ absurd (grind_qf only (taken_clears {left_bits} k hk hb, nbit))\n"
                f"                  | inr nb ↦ nb\n"
                f"                  ] in\n"
                f"                grind_qf only ({l_val_app}, hvbit, hbit, {l_valid_hv}, hvskip, tile_bit_eq _ k)\n"
            )
        skip_false = (
            f"let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
            f"            elim lmiss.1 [\n"
            f"              inl na ↦ absurd ({contra_na_live})\n"
            f"            | inr nleft ↦ nleft\n"
            f"            ] in\n"
            f"            let nsk : {skip} ≡ false =\n"
            f"            unfold {step.ident}_skip in\n"
            f"            elim (bool_dec ({step.child_idents[0]}_null {args})) [\n"
            f"              inl hnskip ↦ grind_qf only (hnskip)\n"
            f"            | inr hvskip ↦\n"
            f"                let hvbit : test_bit {left_valid} k ≡ true =\n"
            f"                  grind_qf only ({l_valid_hv}, hvskip, tile_bit_eq _ k) in\n"
            f"{live_peel}{bit_close}"
            f"            ] in\n"
        )
        # live_off + parent active: AND ⇒ valid ∧ ¬bits; OR ⇒ valid ∧ bits.
        if is_and:
            skip_true = (
                f"let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
                f"            elim lmiss.1 [\n"
                f"              inl na ↦ absurd (grind_qf only (na, act))\n"
                f"            | inr nleft ↦ nleft\n"
                f"            ] in\n"
                f"            let sk : {skip} ≡ true =\n"
                f"            unfold {step.ident}_skip in\n"
                f"            let off_peel : test_bit (bit_and {active_t} ({or_inner})) k ≡ false =\n"
                f"              rw (sym {live_is}) live_off in\n"
                f"            let off_and : (test_bit {active_t} k && test_bit ({or_inner}) k) ≡ false =\n"
                f"              rw (sym (test_bit-bit_and {active_t} ({or_inner}) k)) off_peel in\n"
                f"            let inner_off : test_bit ({or_inner}) k ≡ false =\n"
                f"              grind_qf only (off_and, act) in\n"
                f"            let bits_off : (test_bit (255 - {left_valid}) k || test_bit {left_bits} k) ≡ false =\n"
                f"              rw (sym (test_bit-bit_or (255 - {left_valid}) {left_bits} k)) inner_off in\n"
                f"            let hvbit : test_bit {left_valid} k ≡ true =\n"
                f"              grind_qf only (bits_off, bit_not8_law {left_valid} k {_lt256_prf(left_valid)} hk) in\n"
                f"            let hbit : test_bit {left_bits} k ≡ false =\n"
                f"              grind_qf only (bits_off) in\n"
                f"            grind_qf only ({l_valid_hv}, {l_val_app}, hvbit, hbit, tile_bit_eq _ k) in\n"
            )
        else:
            skip_true = (
                f"let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
                f"            elim lmiss.1 [\n"
                f"              inl na ↦ absurd (grind_qf only (na, act))\n"
                f"            | inr nleft ↦ nleft\n"
                f"            ] in\n"
                f"            let sk : {skip} ≡ true =\n"
                f"            unfold {step.ident}_skip in\n"
                f"            let off_peel : test_bit (bit_and {active_t} ({or_inner})) k ≡ false =\n"
                f"              rw (sym {live_is}) live_off in\n"
                f"            let off_and : (test_bit {active_t} k && test_bit ({or_inner}) k) ≡ false =\n"
                f"              rw (sym (test_bit-bit_and {active_t} ({or_inner}) k)) off_peel in\n"
                f"            let inner_off : test_bit ({or_inner}) k ≡ false =\n"
                f"              grind_qf only (off_and, act) in\n"
                f"            let bits_off : (test_bit (255 - {left_valid}) k || test_bit (255 - {left_bits}) k) ≡ false =\n"
                f"              rw (sym (test_bit-bit_or (255 - {left_valid}) (255 - {left_bits}) k)) inner_off in\n"
                f"            let hvbit : test_bit {left_valid} k ≡ true =\n"
                f"              grind_qf only (bits_off, bit_not8_law {left_valid} k {_lt256_prf(left_valid)} hk) in\n"
                f"            let hbit : test_bit {left_bits} k ≡ true =\n"
                f"              grind_qf only (bits_off, bit_not8_law {left_bits} k {_lt256_prf(left_bits)} hk) in\n"
                f"            grind_qf only ({l_valid_hv}, {l_val_app}, hvbit, hbit, tile_bit_eq _ k) in\n"
            )
        right_hit = "inr (nsk, rhit.2)"
        deny_skip = "grind_qf only (ro.0, sk)"
        skip_true_live_off = skip_true
    else:
        ln = f"({step.child_idents[0]}_null {args})"
        left_gated = _gated_valid(_step_by_idx(lidx))
        hact_let = (
            f"            let hactL : test_bit {active_t} k ≡ true =\n"
            f"              {active_from_live} in\n"
            if left_gated
            else ""
        )
        l_valid_live = _n_valid_app(lidx, "nlefts", "hactL" if left_gated else None)
        if _is_leaf_node(lidx):
            skip_false = (
                f"let nsk : {ln} ≡ false =\n"
                f"            grind only (hk, live_on, {live_is}, n{lidx}_valid, lmiss,\n"
                f"              test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in\n"
            )
        else:
            skip_false = (
                f"let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
                f"            elim lmiss.1 [\n"
                f"              inl na ↦ absurd ({contra_na_live})\n"
                f"            | inr nleft ↦ nleft\n"
                f"            ] in\n"
                f"{hact_let}"
                f"            let nsk : {ln} ≡ false =\n"
                f"            grind only (hk, live_on, {live_is}, {l_valid_live}, lmiss,\n"
                f"              test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in\n"
            )
        skip_true_live_off = ""
        right_hit = (
            "inr (nsk, inl rhit.2)"
            if isinstance(step.expr, Arith)
            else "inr (nsk, rhit.2)"
        )
        l_valid_app = _n_valid_app(
            lidx, "nleft2", "act" if left_gated else None
        )
        deny_skip = (
            f"let nleft2 : ¬ ({step.child_idents[0]}_over {args}) =\n"
            f"                      elim lmiss.1 [\n"
            f"                        inl na ↦ absurd (grind_qf only (na, act))\n"
            f"                      | inr nleft ↦ nleft\n"
            f"                      ] in\n"
            f"                    let hv : cond ({ln}) false true ≡ true =\n"
            f"                      grind_qf only ({l_valid_app}, ro.0) in\n"
            f"                    let live_on_bit : test_bit {live_tm} k ≡ true =\n"
            f"                      rw ({rw_live}test_bit-bit_and _ _ k) (grind_qf only (act, hv, {l_valid_app}, ro.0)) in\n"
            f"                    grind_qf only (live_on_bit, live_off)"
        )
    deny_rmiss = (
        f"elim o [\n"
        f"                  inl lo ↦\n"
        f"                    elim lmiss.1 [\n"
        f"                      inl na ↦ {contra_na_live}\n"
        f"                    | inr nleft ↦ grind_qf only (nleft, lo)\n"
        f"                    ]\n"
        f"                | inr ro ↦\n"
        f"                    elim rmiss.1 [\n"
        f"                      inl na ↦ grind_qf only (na, live_on)\n"
        f"                    | inr nright ↦ grind_qf only (nright, ro.1)\n"
        f"                    ]\n"
        f"                ]"
    )
    rmiss_branch = (
        f"inr (\n"
        f"              {bit_miss('lmiss.0', 'rmiss.0', 'live_on')},\n"
        f"              inr (λ o. {deny_rmiss}))"
    )
    raw_t = None
    raw_hid = 0
    if isinstance(step.expr, Arith):
        for i in step.call_idxs:
            if calls[i].post.endswith("_checked_post"):
                raw_t = _ovf_result_term(calls[i])
                raw_hid = i
                break
    if raw_t:
        r_valid = (
            f"n{ridx}_valid"
            if _is_leaf_node(ridx)
            else f"n{ridx}_valid nright"
        )
        r_val = (
            f"n{ridx}_val"
            if _is_leaf_node(ridx)
            else f"n{ridx}_val nright hv_r"
        )
        l_valid = (
            f"n{lidx}_valid"
            if _is_leaf_node(lidx)
            else f"n{lidx}_valid nlefts"
        )
        right_valid = "255"
        for st in _proof_steps():
            if _node_idx(st.ident) == ridx:
                right_valid = f"({_case_mask_term(st.tile.valid)})"
                break
        av_hyps = ", ".join(
            f"known.{name}.is"
            for name in step.lets
            if name.endswith("_av")
        )
        av_part = f", {av_hyps}" if av_hyps else ""
        av_lets = [name for name in step.lets if name.endswith("_av")]
        av_nm = av_lets[-1] if av_lets else None
        left_valid_tm = "255"
        for st in _proof_steps():
            if _node_idx(st.ident) == lidx:
                left_valid_tm = f"({_case_mask_term(st.tile.valid)})"
                break
        if av_nm:
            hv_r_let = (
                f"              let av_on : test_bit known.{av_nm}.result k ≡ true =\n"
                f"                grind_qf only (raw_hit, h{raw_hid}.2 k hk, bit_at_eq _ k) in\n"
                f"              let av_peel : test_bit (bit_and (bit_and {left_valid_tm} {right_valid}) {active_t}) k ≡ true =\n"
                f"                rw (sym known.{av_nm}.is) av_on in\n"
                f"              let av_split : (test_bit (bit_and {left_valid_tm} {right_valid}) k && test_bit {active_t} k) ≡ true =\n"
                f"                rw (sym (test_bit-bit_and (bit_and {left_valid_tm} {right_valid}) {active_t} k)) av_peel in\n"
                f"              let av_lr : (test_bit {left_valid_tm} k && test_bit {right_valid} k) ≡ true =\n"
                f"                rw (sym (test_bit-bit_and {left_valid_tm} {right_valid} k)) (grind_qf only (hk, av_split, test_bit-two-pow-sub-one 8 k)) in\n"
                f"              let hv_r : test_bit {right_valid} k ≡ true =\n"
                f"                grind_qf only (av_lr) in\n"
            )
        else:
            hv_r_let = (
                f"              let hv_r : test_bit {right_valid} k ≡ true =\n"
                f"                grind only (raw_hit, h{raw_hid}.2 k hk{av_part}, "
                f"test_bit-bit_and _ _ k, live_on, {live_is}) in\n"
            )
        assert isinstance(step.expr, Arith)
        bits = 32 if step.expr.dtype is DataType.INT32 else 64
        op = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}[step.expr.op]
        lv = f"({step.child_idents[0]}_val {args})"
        rv = f"({step.child_idents[1]}_val {args})"
        sum_tm = f"({lv} {op} {rv})"
        l_val = (
            f"n{lidx}_val"
            if _is_leaf_node(lidx)
            else f"n{lidx}_val nlefts hv_left"
        )
        ln = f"({step.child_idents[0]}_null {args})"
        if _is_leaf_node(lidx):
            deny_left = (
                f"let nsk_op : {ln} ≡ false =\n"
                f"                          grind only (hk, live_on, {live_is}, n{lidx}_valid, lmiss,\n"
                f"                            test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in\n"
                f"                        let lv = n{lidx}_val in\n"
            )
        else:
            deny_left = (
                f"let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
                f"                          elim lmiss.1 [\n"
                f"                            inl na ↦ absurd ({contra_na_live})\n"
                f"                          | inr nleft ↦ nleft\n"
                f"                          ] in\n"
                f"                        let nsk_op : {ln} ≡ false =\n"
                f"                          grind only (hk, live_on, {live_is}, n{lidx}_valid nlefts, lmiss,\n"
                f"                            test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in\n"
                f"                        let hv_left : test_bit {left_valid_tm} k ≡ true =\n"
                f"                          grind_qf only (n{lidx}_valid nlefts, nsk_op) in\n"
                f"                        let lv = n{lidx}_val nlefts hv_left in\n"
            )
        deny_rv = (
            f"let rv = n{ridx}_val in\n"
            if _is_leaf_node(ridx)
            else f"let rv = n{ridx}_val nright hv_op in\n"
        )
        # raw_miss + checked_post give Fits only when av is on. `inr op`
        # already has right-not-null (`op.0`); live_on has gate ∧ left-valid.
        if av_nm and live_is:
            av_on_lets = (
                f"                        let live_peel_op : test_bit (bit_and {active_t} {left_valid_tm}) k ≡ true =\n"
                f"                          rw (sym {live_is}) live_on in\n"
                f"                        let live_split_op : (test_bit {active_t} k && test_bit {left_valid_tm} k) ≡ true =\n"
                f"                          rw (sym (test_bit-bit_and {active_t} {left_valid_tm} k)) live_peel_op in\n"
                f"                        let g_on : test_bit {active_t} k ≡ true =\n"
                f"                          grind_qf only (live_split_op, hk, test_bit-two-pow-sub-one 8 k) in\n"
                f"                        let l_on : test_bit {left_valid_tm} k ≡ true =\n"
                f"                          grind_qf only (live_split_op) in\n"
                f"                        let lr_and : (test_bit {left_valid_tm} k && test_bit {right_valid} k) ≡ true =\n"
                f"                          grind_qf only (l_on, hv_op) in\n"
                f"                        let lr_on : test_bit (bit_and {left_valid_tm} {right_valid}) k ≡ true =\n"
                f"                          rw (test_bit-bit_and {left_valid_tm} {right_valid} k) lr_and in\n"
                f"                        let av_and : (test_bit (bit_and {left_valid_tm} {right_valid}) k && test_bit {active_t} k) ≡ true =\n"
                f"                          grind_qf only (lr_on, g_on) in\n"
                f"                        let av_bits : test_bit (bit_and (bit_and {left_valid_tm} {right_valid}) {active_t}) k ≡ true =\n"
                f"                          rw (test_bit-bit_and (bit_and {left_valid_tm} {right_valid}) {active_t} k) av_and in\n"
                f"                        let av_on : test_bit known.{av_nm}.result k ≡ true =\n"
                f"                          rw known.{av_nm}.is av_bits in\n"
            )
            yes_hyps = (
                f"raw_miss, h{raw_hid}.2 k hk, bit_at_eq _ k, av_on, "
                f"tile_lane_z _ k{_lit8_csv(step)}"
            )
            govf_hids = [
                i
                for i in step.call_idxs
                if calls[i].post == "tile_effective_overflow_post"
            ]
            govf_block = ""
            govf_hyps = ""
            for i in govf_hids:
                gterm = _ovf_result_term(calls[i])
                govf_block += (
                    f"            let govf_off{i} : test_bit {gterm} k ≡ false =\n"
                    f"              grind_qf only (h{i}.1 k hk, live_off, bit_at_eq _ k) in\n"
                )
                govf_hyps += f", govf_off{i}"
            if live_is:
                act_bit_miss = (
                    f"let live_peel_off : test_bit (bit_and {active_t} {left_valid_tm}) k ≡ false =\n"
                    f"              rw (sym {live_is}) live_off in\n"
                    f"            let live_and_off : (test_bit {active_t} k && test_bit {left_valid_tm} k) ≡ false =\n"
                    f"              rw (sym (test_bit-bit_and {active_t} {left_valid_tm} k)) live_peel_off in\n"
                    f"            let lv_off : test_bit {left_valid_tm} k ≡ false =\n"
                    f"              grind_qf only (live_and_off, act) in\n"
                    f"            let lr_off : test_bit (bit_and {left_valid_tm} {right_valid}) k ≡ false =\n"
                    f"              rw (test_bit-bit_and {left_valid_tm} {right_valid} k) (grind_qf only (lv_off)) in\n"
                    f"            let av_off_bits : test_bit (bit_and (bit_and {left_valid_tm} {right_valid}) {active_t}) k ≡ false =\n"
                    f"              rw (test_bit-bit_and (bit_and {left_valid_tm} {right_valid}) {active_t} k) (grind_qf only (lr_off)) in\n"
                    f"            let av_off : test_bit known.{av_nm}.result k ≡ false =\n"
                    f"              rw known.{av_nm}.is av_off_bits in\n"
                    f"            let raw_off : test_bit {raw_t} k ≡ false =\n"
                    f"              grind_qf only (h{raw_hid}.2 k hk, av_off, bit_at_eq _ k) in\n"
                    f"{govf_block}"
                    f"            {_rw_apps(rw_parts, f'grind_qf only (raw_off{govf_hyps}, lmiss.0, zero-test_bit k)')}"
                )
                na_bit_miss = (
                    f"let av_off_na : test_bit (bit_and (bit_and {left_valid_tm} {right_valid}) {active_t}) k ≡ false =\n"
                    f"              rw (test_bit-bit_and (bit_and {left_valid_tm} {right_valid}) {active_t} k) (grind_qf only (na)) in\n"
                    f"            let av_off : test_bit known.{av_nm}.result k ≡ false =\n"
                    f"              rw known.{av_nm}.is av_off_na in\n"
                    f"            let raw_off : test_bit {raw_t} k ≡ false =\n"
                    f"              grind_qf only (h{raw_hid}.2 k hk, av_off, bit_at_eq _ k) in\n"
                    f"{govf_block}"
                    f"            {_rw_apps(rw_parts, f'grind_qf only (raw_off{govf_hyps}, lmiss.0, zero-test_bit k)')}"
                )
        else:
            av_on_lets = ""
            yes_hyps = (
                f"raw_miss, h{raw_hid}.2 k hk, bit_at_eq _ k, "
                f"tile_lane, lane_z{_lit8_csv(step)}, {r_valid}, hv_op, nright, live_on, {live_is}{av_part}"
            )
        lv_rw = _spec_val_rw(lidx, "lv")
        rv_rw = _spec_val_rw(ridx, "rv")
        yes_close = _rw_apps(
            [rv_rw, lv_rw],
            f"grind only ({yes_hyps})",
        )
        deny_op = (
            f"let hv_op : test_bit {right_valid} k ≡ true =\n"
            f"                          grind_qf only ({r_valid}, op.0) in\n"
            f"                        {deny_left}"
            f"                        {deny_rv}"
            f"{av_on_lets}"
            f"                        let yes : fits_i{bits} {sum_tm} ≡ true =\n"
            f"                          {yes_close} in\n"
            f"                        absurd (op.1 (fits{bits}_of_true {sum_tm} yes))"
        )
        deny_rmiss = (
            f"elim o [\n"
            f"                  inl lo ↦\n"
            f"                    elim lmiss.1 [\n"
            f"                      inl na ↦ {contra_na_live}\n"
            f"                    | inr nleft ↦ grind_qf only (nleft, lo)\n"
            f"                    ]\n"
            f"                | inr ro ↦\n"
            f"                    elim rmiss.1 [\n"
            f"                      inl na ↦ grind_qf only (na, live_on)\n"
            f"                    | inr nright ↦ elim ro.1 [\n"
            f"                        inl rch ↦ grind_qf only (nright, rch)\n"
            f"                      | inr op ↦ {deny_op}\n"
            f"                      ]\n"
            f"                    ]\n"
            f"                ]"
        )
        hv_left_hit = (
            ""
            if _is_leaf_node(lidx)
            else (
                f"                  let hv_left : test_bit {left_valid_tm} k ≡ true =\n"
                f"                    grind_qf only (n{lidx}_valid nlefts, nsk) in\n"
            )
        )
        nfi_close = _rw_apps(
            [_spec_val_rw(ridx, "rv_hit"), _spec_val_rw(lidx, "lv_hit")],
            f"grind only (raw_hit, h{raw_hid}.2 k hk, bit_at_eq _ k, "
            f"tile_lane, lane_z{_lit8_csv(step)}, {r_valid}, hv_r, nright, live_on, {live_is}{av_part})",
        )
        rmiss_branch = (
            f"elim (bool_dec (test_bit {raw_t} k)) [\n"
            f"            inl raw_hit ↦\n"
            f"              {skip_false}"
            f"              let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
            f"                elim rmiss.1 [\n"
            f"                  inl na ↦ absurd (grind_qf only (na, live_on))\n"
            f"                | inr nr ↦ nr\n"
            f"                ] in\n"
            f"{hv_r_let}"
            f"              inl (\n"
            f"                {bit_hit('raw_hit', 'live_on')},\n"
            f"                {active_from_live},\n"
            f"                inr (nsk, inr (\n"
            f"                  let hrn : ({step.child_idents[1]}_null {args}) ≡ false =\n"
            f"                    grind_qf only ({r_valid}, hv_r) in\n"
            f"{hv_left_hit}"
            f"                  let lv_hit = {l_val} in\n"
            f"                  let rv_hit = {r_val} in\n"
            f"                                    let nfi : fits_i{bits} {sum_tm} ≡ false =\n"
            f"                    {nfi_close} in\n"
            f"                  let nfits : ¬ Fits {bits} {sum_tm} =\n"
            f"                    fits{bits}_of_false {sum_tm} nfi in\n"
            f"                  (hrn, nfits))))\n"
            f"          | inr raw_miss ↦ inr (\n"
            f"              {bit_miss('lmiss.0', 'rmiss.0', 'live_on', 'raw_miss')},\n"
            f"              inr (λ o. {deny_rmiss}))\n"
            f"          ]"
        )
    return (
        f"{unfold}elim n{lidx}_ovf [\n"
        f"      inl lhit ↦ inl (\n"
        f"        {bit_hit('lhit.0')},\n"
        f"        lhit.1,\n"
        f"        inl lhit.2)\n"
        f"    | inr lmiss ↦\n"
        f"      elim (bool_dec (test_bit {live_tm} k)) [\n"
        f"        inl live_on ↦\n"
        f"          elim n{ridx}_ovf [\n"
        f"            inl rhit ↦\n"
        f"              {skip_false}"
        f"              inl (\n"
        f"                {bit_hit('rhit.0', 'live_on')},\n"
        f"                {active_from_live},\n"
        f"                {right_hit})\n"
        f"          | inr rmiss ↦ {rmiss_branch}\n"
        f"          ]\n"
        f"      | inr live_off ↦\n"
        f"          elim (bool_dec (test_bit {active_t} k)) [\n"
        f"            inl act ↦\n"
        f"              {skip_true_live_off}"
        f"              inr (\n"
        f"                {act_bit_miss},\n"
        f"                inr (λ o.\n"
        f"                  elim o [\n"
        f"                    inl lo ↦\n"
        f"                      elim lmiss.1 [\n"
        f"                        inl na ↦ grind_qf only (na, act)\n"
        f"                      | inr nleft ↦ grind_qf only (nleft, lo)\n"
        f"                      ]\n"
        f"                  | inr ro ↦ {deny_skip}\n"
        f"                  ]))\n"
        f"          | inr na ↦ inr ({na_bit_miss}, inl na)\n"
        f"          ]\n"
        f"      ]\n"
        f"    ]"
    )


def _unary_ovf_tactic(step: NodeStep, ovf_t: str) -> str:
    """Not/IsNull: `e_over = child_over`. Transport the child's coproduct."""
    cidx = _node_idx(step.child_idents[0])
    unfold = _unfold_local([f"{step.ident}_over"])
    if ovf_t == "0":
        zero_facts = _quiet_zero_facts(step)
        return (
            f"{unfold}elim n{cidx}_ovf [\n"
            f"      inl hit ↦ absurd (grind_qf only (hit.0, zero-test_bit k, {zero_facts}))\n"
            f"    | inr miss ↦ inr (miss.0, miss.1)\n"
            f"    ]"
        )
    return (
        f"{unfold}elim n{cidx}_ovf [\n"
        f"      inl hit ↦ inl (hit.0, hit.1, hit.2)\n"
        f"    | inr miss ↦ inr (miss.0, miss.1)\n"
        f"    ]"
    )


def _bool_tile_masks(idx: str) -> tuple[str, str]:
    valid, bits = "255", "255"
    for st in _proof_steps():
        if _node_idx(st.ident) == str(idx):
            valid = f"({_case_mask_term(st.tile.valid)})"
            if st.tile.bits:
                bits = f"({_case_mask_term(st.tile.bits)})"
            break
    return valid, bits


def _kleene_hid(step: NodeStep, calls: list[SimdCall], *posts: str) -> tuple[int, str]:
    for i in step.call_idxs:
        if calls[i].post in posts:
            return i, calls[i].post
    raise ValueError(f"no kleene post in {posts}")


def _n_valid_app(idx: str, nmiss: str, hactive: str | None = None) -> str:
    """Apply `n*_valid`, including a nested-CASE active hyp when the lemma binds one."""
    if _is_leaf_node(idx):
        return f"n{idx}_valid"
    app = f"n{idx}_valid {nmiss}"
    st = _step_by_idx(idx)
    if st is not None and _gated_valid(st) and hactive:
        app = f"{app} {hactive}"
    return app


def _case_unfold_names(idx: str) -> list[str]:
    """CASE spec names a parent closer must unfold to match `eN_b0_*` lemmas."""
    st = _step_by_idx(idx)
    if st is None or not isinstance(st.expr, CaseWhen):
        return []
    return [
        f"{st.ident}_over",
        f"{st.ident}_null",
        f"{st.ident}_val",
        f"{st.ident}_b0_over",
        f"{st.ident}_b0_null",
        f"{st.ident}_b0_val",
        f"{st.ident}_b0_taken",
    ]


def _bool_child_unfolds(idx: str) -> str:
    """Unfold a CASE child's `eN_*` / `eN_b0_*` so parent closers see `tile_bit`."""
    return "".join(f"        unfold {name} in\n" for name in _case_unfold_names(idx))


def _n_val_app(idx: str, nmiss: str, hv: str) -> str:
    return f"n{idx}_val" if _is_leaf_node(idx) else f"n{idx}_val {nmiss} {hv}"


def _logic_val_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """And/Or value: skip-split, apply child `n*_val`, close via kleene_*.val."""
    is_and = isinstance(step.expr, And)
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    hid, post = _kleene_hid(step, calls, "v_kleene_and_post", "v_kleene_or_post")
    left_valid, left_bits = _bool_tile_masks(lidx)
    right_valid, right_bits = _bool_tile_masks(ridx)
    skip = f"{step.ident}_skip {args}"
    ln = f"({step.child_idents[0]}_null {args})"
    lv = f"({step.child_idents[0]}_val {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    k_val = "kleene_and_val" if is_and else "kleene_or_val"
    k_valid = "kleene_and_valid" if is_and else "kleene_or_valid"
    skip_bit = "false" if is_and else "true"
    r_need = _gated_valid(_step_by_idx(ridx))
    l_valid = _n_valid_app(lidx, "nlefts")
    r_valid = _n_valid_app(ridx, "nright", "hlive" if r_need else None)
    l_val = _n_val_app(lidx, "nlefts", "hvL")
    r_val = _n_val_app(ridx, "nright", "hvR")
    nskip_bit = "true" if is_and else "false"
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    hlive_let = _hlive_from_nskip(step, lidx, args, None) if r_need else ""
    return (
        f"λ nover hvalid.\n"
        f"        unfold {post} in\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_val in\n"
        f"        unfold {step.ident}_skip in\n"
        f"        unfold {step.ident}_null in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        elim (bool_dec ({skip})) [\n"
        f"          inl hskip ↦\n"
        f"            let hvL : test_bit {left_valid} k ≡ true =\n"
        f"              grind_qf only ({l_valid}, hskip, tile_bit_eq _ k) in\n"
        f"            let hbL : tile_bit {left_bits} k ≡ {skip_bit} =\n"
        f"              grind_qf only ({l_val}, hskip, hvL, tile_bit_eq _ k) in\n"
        f"            unfold {step.ident}_val in\n"
        f"            rw (sym (bit_at_eq _ k)) (grind_qf only (h{hid}.2 k hk, hskip, hbL, {k_val}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"        | inr nskip ↦\n"
        f"            let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"              λ h. nover (inr (nskip, h)) in\n"
        f"{hlive_let}"
        f"            elim (bool_dec {ln}) [\n"
        f"              inl hlnull ↦\n"
        f"                let nvL : test_bit {left_valid} k ≡ false =\n"
        f"                  grind_qf only ({l_valid}, hlnull, tile_bit_eq _ k) in\n"
        f"                elim (bool_dec {rn}) [\n"
        f"                  inl hrnull ↦\n"
        f"                    let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                      grind_qf only ({r_valid}, hrnull, tile_bit_eq _ k) in\n"
        f"                    unfold {step.ident}_val in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.2 k hk, h{hid}.3 k hk, nskip, hlnull, hrnull,\n"
        f"                      hvalid, nvL, nvR, {k_val}, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                | inr hrv ↦\n"
        f"                    let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                      grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                    let rb = {r_val} in\n"
        f"                    unfold {step.ident}_val in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.2 k hk, h{hid}.3 k hk, nskip, hlnull, hrv,\n"
        f"                      hvalid, nvL, hvR, rb, {k_val}, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                ]\n"
        f"            | inr hlv ↦\n"
        f"                let hvL : test_bit {left_valid} k ≡ true =\n"
        f"                  grind_qf only ({l_valid}, hlv, tile_bit_eq _ k) in\n"
        f"                let hlbit : {lv} ≡ {nskip_bit} =\n"
        f"                  grind_qf only (nskip, hlv) in\n"
        f"                let lb = {l_val} in\n"
        f"                elim (bool_dec {rn}) [\n"
        f"                  inl hrnull ↦\n"
        f"                    let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                      grind_qf only ({r_valid}, hrnull, tile_bit_eq _ k) in\n"
        f"                    unfold {step.ident}_val in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.2 k hk, h{hid}.3 k hk, nskip, hlv, hlbit, hrnull,\n"
        f"                      hvalid, lb, hvL, nvR, {k_val}, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                | inr hrv ↦\n"
        f"                    let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                      grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                    let rb = {r_val} in\n"
        f"                    unfold {step.ident}_val in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.2 k hk, nskip, hlv, hlbit, hrv, lb, rb, hvL, hvR,\n"
        f"                      {k_val}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                ]\n"
        f"            ]\n"
        f"        ]"
    )


def _logic_valid_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """And/Or valid: skip-split, apply child bits, close via kleene_*.valid."""
    is_and = isinstance(step.expr, And)
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    hid, post = _kleene_hid(step, calls, "v_kleene_and_post", "v_kleene_or_post")
    left_valid, left_bits = _bool_tile_masks(lidx)
    right_valid, right_bits = _bool_tile_masks(ridx)
    skip = f"{step.ident}_skip {args}"
    ln = f"({step.child_idents[0]}_null {args})"
    lv = f"({step.child_idents[0]}_val {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    k_val = "kleene_and_val" if is_and else "kleene_or_val"
    k_valid = "kleene_and_valid" if is_and else "kleene_or_valid"
    skip_bit = "false" if is_and else "true"
    nskip_bit = "true" if is_and else "false"
    parent_hact = "hactive" if _gated_valid(step) else None
    l_hact = parent_hact if _gated_valid(_step_by_idx(lidx)) else None
    r_need = _gated_valid(_step_by_idx(ridx))
    l_valid = _n_valid_app(lidx, "nlefts", l_hact)
    r_valid = _n_valid_app(ridx, "nright", "hlive" if r_need else None)
    l_val = _n_val_app(lidx, "nlefts", "hvL")
    r_val = _n_val_app(ridx, "nright", "hvR")
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    hlive_let = _hlive_from_nskip(step, lidx, args, parent_hact) if r_need else ""
    return (
        f"{_valid_lambda(step)}\n"
        f"        unfold {post} in\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_null in\n"
        f"        unfold {step.ident}_skip in\n"
        f"        unfold {step.ident}_val in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        elim (bool_dec ({skip})) [\n"
        f"          inl hskip ↦\n"
        f"            let hvL : test_bit {left_valid} k ≡ true =\n"
        f"              grind_qf only ({l_valid}, hskip, tile_bit_eq _ k) in\n"
        f"            let hbL : tile_bit {left_bits} k ≡ {skip_bit} =\n"
        f"              grind_qf only ({l_val}, hskip, hvL, tile_bit_eq _ k) in\n"
        f"            unfold {step.ident}_null in\n"
        f"            rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"              h{hid}.3 k hk, hskip, hvL, hbL, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"        | inr nskip ↦\n"
        f"            let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"              λ h. nover (inr (nskip, h)) in\n"
        f"{hlive_let}"
        f"            elim (bool_dec {ln}) [\n"
        f"              inl hlnull ↦\n"
        f"                let nvL : test_bit {left_valid} k ≡ false =\n"
        f"                  grind_qf only ({l_valid}, hlnull, tile_bit_eq _ k) in\n"
        f"                elim (bool_dec {rn}) [\n"
        f"                  inl hrnull ↦\n"
        f"                    let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                      grind_qf only ({r_valid}, hrnull, tile_bit_eq _ k) in\n"
        f"                    unfold {step.ident}_null in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.3 k hk, nskip, hlnull, hrnull, nvL, nvR,\n"
        f"                      {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                | inr hrv ↦\n"
        f"                    let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                      grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                    let rb = {r_val} in\n"
        f"                    unfold {step.ident}_null in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.3 k hk, nskip, hlnull, hrv, nvL, hvR, rb,\n"
        f"                      {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                ]\n"
        f"            | inr hlv ↦\n"
        f"                let hvL : test_bit {left_valid} k ≡ true =\n"
        f"                  grind_qf only ({l_valid}, hlv, tile_bit_eq _ k) in\n"
        f"                let hlbit : {lv} ≡ {nskip_bit} =\n"
        f"                  grind_qf only (nskip, hlv) in\n"
        f"                let lb = {l_val} in\n"
        f"                elim (bool_dec {rn}) [\n"
        f"                  inl hrnull ↦\n"
        f"                    let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                      grind_qf only ({r_valid}, hrnull, tile_bit_eq _ k) in\n"
        f"                    unfold {step.ident}_null in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.3 k hk, nskip, hlv, hlbit, hrnull,\n"
        f"                      hvL, lb, nvR, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                | inr hrv ↦\n"
        f"                    let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                      grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                    let rb = {r_val} in\n"
        f"                    unfold {step.ident}_null in\n"
        f"                    rw (sym (bit_at_eq _ k)) (grind_qf only (\n"
        f"                      h{hid}.3 k hk, nskip, hlv, hlbit, hrv, hvL, hvR,\n"
        f"                      lb, rb, {k_valid}, tile_bit_eq _ k, bit_at_eq _ k))\n"
        f"                ]\n"
        f"            ]\n"
        f"        ]"
    )


def _not_val_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Not value: `out_bits = not child_bits` when the child is valid."""
    cidx = _node_idx(step.child_idents[0])
    hid, post = _kleene_hid(step, calls, "v_kleene_not_post")
    child_valid, child_bits = _bool_tile_masks(cidx)
    cn = f"({step.child_idents[0]}_null {args})"
    c_valid = _n_valid_app(cidx, "nchild")
    c_val = _n_val_app(cidx, "nchild", "hvC")
    return (
        f"λ nover hvalid.\n"
        f"        unfold {post} in\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_val in\n"
        f"        unfold {step.ident}_null in\n"
        f"        let nchild : ¬ ({step.child_idents[0]}_over {args}) = nover in\n"
        f"        elim (bool_dec {cn}) [\n"
        f"          inl hn ↦\n"
        f"            absurd (grind_qf only (hn, hvalid, h{hid}.3 k hk, {c_valid}, bit_at_eq _ k))\n"
        f"        | inr hv ↦\n"
        f"            let hvC : test_bit {child_valid} k ≡ true =\n"
        f"              grind_qf only ({c_valid}, hv) in\n"
        f"            let cb = {c_val} in\n"
        f"            unfold {step.ident}_val in\n"
        f"            rw (sym (bit_at_eq _ k)) (grind_qf only (h{hid}.2 k hk, hv, hvC, cb, bit_at_eq _ k))\n"
        f"        ]"
    )


def _not_valid_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Not valid: `out_valid = child_valid`."""
    cidx = _node_idx(step.child_idents[0])
    hid, post = _kleene_hid(step, calls, "v_kleene_not_post")
    child_valid, _child_bits = _bool_tile_masks(cidx)
    c_valid = _n_valid_app(cidx, "nchild")
    return (
        f"λ nover.\n"
        f"        unfold {post} in\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_null in\n"
        f"        let nchild : ¬ ({step.child_idents[0]}_over {args}) = nover in\n"
        f"        unfold {step.ident}_null in\n"
        f"        rw (sym (bit_at_eq _ k)) (grind_qf only (h{hid}.3 k hk, {c_valid}, bit_at_eq _ k))"
    )


def _arith_valid_tactic(step: NodeStep, args: str) -> str:
    """Nested arith valid: `live = left.valid & right.valid` vs null-union."""
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    left_valid, _ = _bool_tile_masks(lidx)
    right_valid, _ = _bool_tile_masks(ridx)
    live_lets = [name for name in step.lets if name.endswith("_live")]
    live_nm = live_lets[-1] if live_lets else None
    if live_nm is None:
        return f"grind only (hk, test_bit-bit_and _ _ k, n{lidx}_valid, n{ridx}_valid)"
    ln = f"({step.child_idents[0]}_null {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    parent_hact = "hactive" if _gated_valid(step) else None
    l_hact = parent_hact if _gated_valid(_step_by_idx(lidx)) else None
    r_hact = parent_hact if _gated_valid(_step_by_idx(ridx)) else None
    l_valid = _n_valid_app(lidx, "nlefts", l_hact)
    r_valid = _n_valid_app(ridx, "nright", r_hact)
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    return (
        f"{_valid_lambda(step)}\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_null in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        elim (bool_dec {ln}) [\n"
        f"          inl hl ↦\n"
        f"            let nvL : test_bit {left_valid} k ≡ false =\n"
        f"              grind_qf only ({l_valid}, hl, tile_bit_eq _ k) in\n"
        f"            unfold {step.ident}_null in\n"
        f"            rw (known.{live_nm}.is) (\n"
        f"              rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (nvL, hl)))\n"
        f"        | inr hv ↦\n"
        f"            let hvL : test_bit {left_valid} k ≡ true =\n"
        f"              grind_qf only ({l_valid}, hv) in\n"
        f"            let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"              λ h. nover (inr (hv, inl h)) in\n"
        f"            elim (bool_dec {rn}) [\n"
        f"              inl hr ↦\n"
        f"                let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                  grind_qf only ({r_valid}, hr) in\n"
        f"                unfold {step.ident}_null in\n"
        f"                rw (known.{live_nm}.is) (\n"
        f"                  rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (nvR, hr, hv)))\n"
        f"            | inr hrv ↦\n"
        f"                let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                  grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                unfold {step.ident}_null in\n"
        f"                rw (known.{live_nm}.is) (\n"
        f"                  rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (hvL, hvR, hv, hrv)))\n"
        f"            ]\n"
        f"        ]"
    )


def _isnull_val_tactic(step: NodeStep, args: str) -> str:
    """IsNull: `bit_not8(in_valid)`; IsNotNull: the valid mask itself."""
    cidx = _node_idx(step.child_idents[0])
    child_valid, _ = _bool_tile_masks(cidx)
    valid_raw = _strip_antt_parens(child_valid)
    nchild = _n_valid_app(cidx, "nover")
    if isinstance(step.expr, IsNotNull):
        return (
            f"λ nover hvalid.\n"
            f"        unfold {step.ident}_over in\n"
            f"        unfold {step.ident}_val in\n"
            f"        unfold {step.ident}_null in\n"
            f"        grind_qf only ({nchild}, hvalid, nover, bit_at_eq _ k)"
        )
    is_lets = [name for name in step.lets if name.endswith("_isnull")]
    is_nm = is_lets[-1] if is_lets else None
    is_rw = f"known.{is_nm}.is, " if is_nm else ""
    hx = _lt256_prf(valid_raw)
    return (
        f"λ nover hvalid.\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_val in\n"
        f"        unfold {step.ident}_null in\n"
        f"        rw ({is_rw}bit_not8_law {valid_raw} k {hx} hk) (\n"
        f"          grind_qf only ({nchild}, hvalid, nover, bit_at_eq _ k))"
    )


def _isnull_valid_tactic(step: NodeStep) -> str:
    """IsNull / IsNotNull result is always valid (`255`)."""
    return (
        f"λ nover.\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_null in\n"
        f"        grind only (hk, test_bit-two-pow-sub-one 8 k, nover)"
    )


def _arith_val_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Nested arith value: apply child `n*_val`, close via SIMD post + `lit8` (F-071)."""
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    left_valid, _ = _bool_tile_masks(lidx)
    right_valid, _ = _bool_tile_masks(ridx)
    ln = f"({step.child_idents[0]}_null {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    hactL_lets, hactL = _hact_from_hv(lidx, "hvL")
    hactR_lets, hactR = _hact_from_hv(ridx, "hvR")
    l_valid = _n_valid_app(lidx, "nlefts", hactL)
    r_valid = _n_valid_app(ridx, "nright", hactR)
    l_val = _n_val_app(lidx, "nlefts", "hvL")
    r_val = _n_val_app(ridx, "nright", "hvR")
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    live_lets = [name for name in step.lets if name.endswith("_live")]
    live_nm = live_lets[-1] if live_lets else None
    live_sym = f", sym known.{live_nm}.is" if live_nm else ""
    post_hyps = []
    unfold_posts: list[str] = []
    for i in step.call_idxs:
        post_hyps.extend(_post_projections(f"h{i}", calls[i].post, "val"))
        if calls[i].post not in unfold_posts:
            unfold_posts.append(calls[i].post)
    post_part = ", ".join(post_hyps)
    post_part = f", {post_part}" if post_part else ""
    width_part = ", ".join(_val_width_lemmas(step))
    width_part = f", {width_part}" if width_part else ""
    lit8_part = ", ".join(_lit8_apps(step))
    lit8_part = f", {lit8_part}" if lit8_part else ""
    unfold = _unfold_local(unfold_posts)
    fits_lets = ""
    close_tactic = (
        f"rw (sym (tile_lane_z _ k)) (grind only (\n"
        f"          lv, rv, nsk, nrn, hvL, hvR, tile_lane_z _ k"
        f"{lit8_part}{width_part}{post_part}))"
    )
    expr = step.expr
    if (
        isinstance(expr, Arith)
        and not expr.overflow.wraps
        and expr.dtype in (DataType.INT32, DataType.INT64)
    ):
        bits = 32 if expr.dtype is DataType.INT32 else 64
        op_sym = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}.get(expr.op)
        if op_sym is not None:
            lc, rc = step.child_idents[:2]
            sum_tm = f"(({lc}_val {args}) {op_sym} ({rc}_val {args}))"
            fits_lets = (
                f"let fitsok : Fits {bits} {sum_tm} =\n"
                f"          elim (bool_dec (fits_i{bits} {sum_tm})) [\n"
                f"            inl fy ↦ fits{bits}_of_true {sum_tm} fy\n"
                f"          | inr fn ↦ absurd (nover (inr (nsk, inr (nrn, fits{bits}_of_false {sum_tm} fn))))\n"
                f"          ] in\n"
                f"        let wf = wrapped_fits{bits} {sum_tm} fitsok in\n"
                f"        "
            )
            close_tactic = (
                f"rw (sym (tile_lane_z _ k)) (grind only (\n"
                f"          lv, rv, nsk, nrn, hvL, hvR, tile_lane_z _ k"
                f"{lit8_part}, wf{post_part}))"
            )
    return (
        f"λ nover hvalid.\n"
        f"        {unfold}"
        f"unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_val in\n"
        f"        unfold {step.ident}_null in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        let live_and : (test_bit {left_valid} k && test_bit {right_valid} k) ≡ true =\n"
        f"          rw (sym (test_bit-bit_and {left_valid} {right_valid} k){live_sym}) hvalid in\n"
        f"        let hvL : test_bit {left_valid} k ≡ true =\n"
        f"          grind_qf only (live_and) in\n"
        f"        let hvR : test_bit {right_valid} k ≡ true =\n"
        f"          grind_qf only (live_and) in\n"
        f"{hactL_lets}"
        f"        let nsk : {ln} ≡ false =\n"
        f"          grind_qf only ({l_valid}, hvL, tile_bit_eq _ k) in\n"
        f"        let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"          λ h. nover (inr (nsk, inl h)) in\n"
        f"{hactR_lets}"
        f"        let nrn : {rn} ≡ false =\n"
        f"          grind_qf only ({r_valid}, hvR, tile_bit_eq _ k) in\n"
        f"        let lv = {l_val} in\n"
        f"        let rv = {r_val} in\n"
        f"        unfold {step.ident}_val in\n"
        f"        {fits_lets}"
        f"{close_tactic}"
    )


def _cmp_hid(step: NodeStep, calls: list[SimdCall]) -> tuple[int, str]:
    want = {
        "lt": "v_cmp_lt_post",
        "gt": "v_cmp_gt_post",
        "eq": "v_cmp_eq_post",
        "le": "v_cmp_lt_post",
        "ge": "v_cmp_gt_post",
        "neq": "v_cmp_eq_post",
    }[step.expr.op]  # type: ignore[union-attr]
    for i in step.call_idxs:
        if calls[i].post == want:
            return i, calls[i].post
    return _kleene_hid(step, calls, *CMP_POST.values())


def _compare_cv_name(step: NodeStep) -> str | None:
    cvs = [name for name in step.lets if name.endswith("_cv")]
    return cvs[-1] if cvs else None


def _compare_val_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Compare value: apply child `n*_val`, close via `v_cmp_*_post`.

    `<=` / `>=` are `lt|eq` / `gt|eq`: rewrite `bit_or` first so grind does
    not see both posts at once (F-072).
    """
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    hid, post = _cmp_hid(step, calls)
    left_valid, _ = _bool_tile_masks(lidx)
    right_valid, _ = _bool_tile_masks(ridx)
    ln = f"({step.child_idents[0]}_null {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    hactL_lets, hactL = _hact_from_hv(lidx, "hvL")
    hactR_lets, hactR = _hact_from_hv(ridx, "hvR")
    l_valid = _n_valid_app(lidx, "nlefts", hactL)
    r_valid = _n_valid_app(ridx, "nright", hactR)
    l_val = _n_val_app(lidx, "nlefts", "hvL")
    r_val = _n_val_app(ridx, "nright", "hvR")
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    cv = _compare_cv_name(step)
    extra_posts = []
    for i in step.call_idxs:
        if i != hid and calls[i].post in CMP_POST.values():
            extra_posts.append(f"h{i}.1 k hk")
    extra = ", ".join(extra_posts)
    extra_part = f", {extra}" if extra else ""
    or_lets = [name for name in step.lets if name.endswith("_cmp")]
    part_lets = [
        name
        for name in step.lets
        if name.endswith(("_lt", "_eq", "_gt"))
    ]
    or_is = ", ".join(f"known.{name}.is" for name in or_lets)
    neq_lets = [
        f"{calls[i].fn}-{calls[i].result}"
        for i in step.call_idxs
        if calls[i].post == "v_cmp_eq_post" and calls[i].result
    ]
    neq_part = ""
    if isinstance(step.expr, Compare) and step.expr.op == "neq":
        neq_part = "".join(
            f", bit_not8_law known.{name}.result k known.{name}.range hk"
            for name in neq_lets
        )
    part_rw = ", ".join(f"known.{name}.is" for name in part_lets)
    or_part = f", {or_is}, test_bit-bit_or _ _ k" if or_lets else ""
    part_part = f", {part_rw}" if part_rw else ""
    lit8_part = ", ".join(_lit8_apps(step))
    lit8_part = f", {lit8_part}" if lit8_part else ""
    cv_sym = f", sym known.{cv}.is" if cv else ""
    close = (
        f"h{hid}.1 k hk, lv, rv, nsk, nrn, hvL, hvR,\n"
        f"          bit_at_eq _ k, tile_lane_z _ k{lit8_part}{extra_part}"
        f"{or_part}{part_part}{neq_part}"
    )
    composite = isinstance(step.expr, Compare) and step.expr.op in ("le", "ge")
    if composite:
        # `<=` / `>=` are `lt|eq` / `gt|eq`: pass `bit_or`, both `v_cmp_*`
        # posts, and `known.s*_cmp.is` inside `grind_qf only` (F-072).
        return (
            f"λ nover hvalid.\n"
            f"        unfold {post} in\n"
            f"        unfold v_cmp_eq_post in\n"
            f"        unfold {step.ident}_over in\n"
            f"        unfold {step.ident}_val in\n"
            f"        unfold {step.ident}_null in\n"
            f"{child_unfold}"
            f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
            f"          λ h. nover (inl h) in\n"
            f"        let cv_and : (test_bit {left_valid} k && test_bit {right_valid} k) ≡ true =\n"
            f"          rw (sym (test_bit-bit_and {left_valid} {right_valid} k){cv_sym}) hvalid in\n"
            f"        let hvL : test_bit {left_valid} k ≡ true =\n"
            f"          grind_qf only (cv_and) in\n"
            f"        let hvR : test_bit {right_valid} k ≡ true =\n"
            f"          grind_qf only (cv_and) in\n"
            f"{hactL_lets}"
            f"        let nsk : {ln} ≡ false =\n"
            f"          grind_qf only ({l_valid}, hvL, tile_bit_eq _ k) in\n"
            f"        let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
            f"          λ h. nover (inr (nsk, h)) in\n"
            f"{hactR_lets}"
            f"        let nrn : {rn} ≡ false =\n"
            f"          grind_qf only ({r_valid}, hvR, tile_bit_eq _ k) in\n"
            f"        let lv = {l_val} in\n"
            f"        let rv = {r_val} in\n"
            f"        unfold {step.ident}_val in\n"
            f"        rw (sym (bit_at_eq _ k)) (grind only ({close}))"
        )
    return (
        f"λ nover hvalid.\n"
        f"        unfold {post} in\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_val in\n"
        f"        unfold {step.ident}_null in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        let cv_and : (test_bit {left_valid} k && test_bit {right_valid} k) ≡ true =\n"
        f"          rw (sym (test_bit-bit_and {left_valid} {right_valid} k){cv_sym}) hvalid in\n"
        f"        let hvL : test_bit {left_valid} k ≡ true =\n"
        f"          grind_qf only (cv_and) in\n"
        f"        let hvR : test_bit {right_valid} k ≡ true =\n"
        f"          grind_qf only (cv_and) in\n"
        f"{hactL_lets}"
        f"        let nsk : {ln} ≡ false =\n"
        f"          grind_qf only ({l_valid}, hvL, tile_bit_eq _ k) in\n"
        f"        let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"          λ h. nover (inr (nsk, h)) in\n"
        f"{hactR_lets}"
        f"        let nrn : {rn} ≡ false =\n"
        f"          grind_qf only ({r_valid}, hvR, tile_bit_eq _ k) in\n"
        f"        let lv = {l_val} in\n"
        f"        let rv = {r_val} in\n"
        f"        unfold {step.ident}_val in\n"
        f"        rw (sym (bit_at_eq _ k)) (grind only ({close}))"
    )


def _compare_valid_tactic(step: NodeStep, args: str) -> str:
    """Compare valid: `left.valid & right.valid` vs null-union."""
    lidx, ridx = (_node_idx(c) for c in step.child_idents[:2])
    left_valid, _ = _bool_tile_masks(lidx)
    right_valid, _ = _bool_tile_masks(ridx)
    cv = _compare_cv_name(step)
    if cv is None:
        return f"grind only (hk, test_bit-bit_and _ _ k, n{lidx}_valid, n{ridx}_valid)"
    ln = f"({step.child_idents[0]}_null {args})"
    rn = f"({step.child_idents[1]}_null {args})"
    parent_hact = "hactive" if _gated_valid(step) else None
    l_hact = parent_hact if _gated_valid(_step_by_idx(lidx)) else None
    r_hact = parent_hact if _gated_valid(_step_by_idx(ridx)) else None
    l_valid = _n_valid_app(lidx, "nlefts", l_hact)
    r_valid = _n_valid_app(ridx, "nright", r_hact)
    child_unfold = _bool_child_unfolds(lidx) + _bool_child_unfolds(ridx)
    return (
        f"{_valid_lambda(step)}\n"
        f"        unfold {step.ident}_over in\n"
        f"        unfold {step.ident}_null in\n"
        f"{child_unfold}"
        f"        let nlefts : ¬ ({step.child_idents[0]}_over {args}) =\n"
        f"          λ h. nover (inl h) in\n"
        f"        elim (bool_dec {ln}) [\n"
        f"          inl hl ↦\n"
        f"            let nvL : test_bit {left_valid} k ≡ false =\n"
        f"              grind_qf only ({l_valid}, hl, tile_bit_eq _ k) in\n"
        f"            unfold {step.ident}_null in\n"
        f"            rw (known.{cv}.is) (\n"
        f"              rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (nvL, hl)))\n"
        f"        | inr hv ↦\n"
        f"            let hvL : test_bit {left_valid} k ≡ true =\n"
        f"              grind_qf only ({l_valid}, hv, tile_bit_eq _ k) in\n"
        f"            let nright : ¬ ({step.child_idents[1]}_over {args}) =\n"
        f"              λ h. nover (inr (hv, h)) in\n"
        f"            elim (bool_dec {rn}) [\n"
        f"              inl hr ↦\n"
        f"                let nvR : test_bit {right_valid} k ≡ false =\n"
        f"                  grind_qf only ({r_valid}, hr, tile_bit_eq _ k) in\n"
        f"                unfold {step.ident}_null in\n"
        f"                rw (known.{cv}.is) (\n"
        f"                  rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (nvR, hr, hv)))\n"
        f"            | inr hrv ↦\n"
        f"                let hvR : test_bit {right_valid} k ≡ true =\n"
        f"                  grind_qf only ({r_valid}, hrv, tile_bit_eq _ k) in\n"
        f"                unfold {step.ident}_null in\n"
        f"                rw (known.{cv}.is) (\n"
        f"                  rw (test_bit-bit_and {left_valid} {right_valid} k) (grind_qf only (hvL, hvR, hv, hrv)))\n"
        f"            ]\n"
        f"        ]"
    )


def _ovf_result_term(call: SimdCall) -> str:
    if call.result:
        return f"known.{call.fn}-{call.result}.result"
    return f"known.{call.fn}.result"


def _case_ovf_groups(step: NodeStep, calls: list[SimdCall]) -> list[list[int]]:
    """Per-WHEN `[cond_err, govf, select_overflow]` call indexes."""
    groups: list[list[int]] = []
    cur: list[int] = []
    for i in step.call_idxs:
        post = calls[i].post
        if post not in ("tile_effective_overflow_post", "v_select_overflow_post"):
            continue
        cur.append(i)
        if post == "v_select_overflow_post":
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)
    return groups


def _case_ovf_tactic(
    step: NodeStep,
    calls: list[SimdCall],
    ovf_t: str,
    active_t: str,
    args: str,
) -> str:
    """Case-split on each WHEN take-bit; rewrite overflow bits; intro coproducts."""
    takes = [name for name in step.lets if name.endswith("_take")]
    unfold_ovf = _unfold_local(
        _kind_posts(step, calls, "ovf") + ["bit_at"] + _case_over_names(step)
    )
    n_when = len(takes)
    then_idxs = [
        _node_idx(step.child_idents[2 * i + 1])
        for i in range(n_when)
        if 2 * i + 1 < len(step.child_idents)
    ]
    cond_idxs = [
        _node_idx(step.child_idents[2 * i])
        for i in range(n_when)
        if 2 * i < len(step.child_idents)
    ]
    else_idx = None
    if len(step.child_idents) == 2 * n_when + 1:
        else_idx = _node_idx(step.child_idents[-1])
    ovf_lets = [name for name in step.lets if name.endswith("_ovf")]
    # Each `_ovf` let is one binary `|`. Do NOT `rw` post projections: their
    # LHS is `bit_at` while `test_bit-bit_or` rewrites the goal to `test_bit`.
    rw_parts: list[str] = []
    for name in reversed(ovf_lets):
        rw_parts.append(f"known.{name}.is")
        rw_parts.append("test_bit-bit_or _ _ k")

    def rw_ovf(inner: str) -> str:
        if rw_parts:
            return _rw_apps(rw_parts, inner)
        return f"rw (test_bit-bit_or _ _ k) ({inner})"

    post_rws = ", ".join(
        [
            "bit_at_eq _ k",
            *[
                proj
                for i in step.call_idxs
                for proj in _post_projections(f"h{i}", calls[i].post, "ovf")
            ],
        ]
    )
    extra_hit = ", ".join(
        f"known.{name}.is"
        for name in step.lets
        if name.endswith(("_take", "_lc", "_else", "_tt", "_govf", "_ext04"))
    )
    act_qf = "grind_qf only (hk, test_bit-two-pow-sub-one 8 k)"
    # A nested CASE is active only on its parent's mask (active_t), so a
    # taken WHEN (or the ELSE) shows the active bit through the take/else
    # masks, which are subsets of active_t. A top-level CASE is active on
    # 255, where the 255-bit fact alone closes it.
    act_masks = ", ".join(
        f"known.{name}.is" for name in step.lets
        if name.endswith(("_take", "_lc", "_else", "_taken"))
    )

    def then_act_qf(t_fact: str) -> str:
        if active_t.strip() == "255":
            return act_qf
        return (
            f"grind only (hk, {t_fact}, test_bit-bit_and _ _ k,"
            f" test_bit-two-pow-sub-one 8 k, {act_masks})"
        )

    def else_act_qf(else_hyps: str) -> str:
        if active_t.strip() == "255":
            return act_qf
        hyps = ", ".join(p for p in (else_hyps, act_masks) if p)
        return (
            f"grind only (hk, {hyps}, test_bit-bit_and _ _ k,"
            " test_bit-two-pow-sub-one 8 k)"
        )
    groups = _case_ovf_groups(step, calls)

    def qf(*parts: str) -> str:
        named = _csv(*parts)
        return f"grind_qf only ({named})"

    def taken_tm(j: int) -> str:
        return f"{step.ident}_b{j}_taken {args}"

    def _lc_of_take(j: int) -> str | None:
        prev = None
        for name in step.lets:
            if name.endswith(("_lc", "_else")):
                prev = name
            if j < len(takes) and name == takes[j]:
                return prev
        return prev

    def taken_true_prf(j: int, t_fact: str) -> str:
        name = takes[j]
        cidx = cond_idxs[j] if j < len(cond_idxs) else None
        conds = f", n{cidx}_val, n{cidx}_valid, cmiss{j}" if cidx is not None else ""
        lc = _lc_of_take(j)
        live = f", known.{lc}.is" if lc else ""
        return (
            f"grind only (hk, {t_fact}, known.{name}.is{conds}{live}, "
            f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k)"
        )

    def taken_false_prf(j: int, n_fact: str) -> str:
        name = takes[j]
        cidx = cond_idxs[j] if j < len(cond_idxs) else None
        conds = f", n{cidx}_val, n{cidx}_valid, cmiss{j}" if cidx is not None else ""
        lc = _lc_of_take(j)
        live = f", known.{lc}.is" if lc else ""
        return (
            f"grind only (hk, {n_fact}, known.{name}.is{conds}{live}, "
            f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k)"
        )

    def wrap_skips(inner: str, index: int, skip_names: list[str]) -> str:
        term = inner
        for j in reversed(range(index)):
            term = f"inr (inr ({skip_names[j]}, {term}))"
        return term

    def _taken_before_lc(lc_name: str) -> str | None:
        prev = None
        for name in step.lets:
            if name.endswith("_taken"):
                prev = name
            if name == lc_name:
                return prev
        return prev

    def live_true_lets(
        j: int, pad: str, fact: str, live_src: str | None = None
    ) -> str:
        lc = _lc_of_take(j)
        if lc is None:
            return ""
        if live_src and active_t.strip() != "255":
            return (
                f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
                f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
                f"(grind only (hk, {live_src}, test_bit-two-pow-sub-one 8 k, {act_masks})) in\n"
            )
        if j == 0:
            return (
                f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
                f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
                f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, zero-test_bit k)) in\n"
            )
        acc = _taken_before_lc(lc)
        if acc is None:
            return (
                f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
                f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
                f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, zero-test_bit k)) in\n"
            )
        acc_block, acc_f = _taken_false_lets(step, acc, "n", pad, f"{fact}_t")
        if not acc_f:
            return (
                f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
                f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
                f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, zero-test_bit k)) in\n"
            )
        return (
            f"{acc_block}"
            f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
            f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
            f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, "
            f"taken_sets known.{acc}.result k hk known.{acc}.range {acc_f})) in\n"
        )

    def skip_lets(index: int, pad: str, live_src: str | None = None) -> tuple[str, list[str]]:
        names: list[str] = []
        lines: list[str] = []
        for j in range(index):
            live = f"lv{index}_{j}"
            live_block = live_true_lets(j, pad, live)
            lc_j = _lc_of_take(j)
            if live_block and live_src and lc_j is not None and active_t.strip() != "255":
                # Nested CASE: this node's active bit (live_src) gives the
                # WHEN live-mask bit, since the mask is active & ~earlier takes.
                live_block = (
                    f"{pad}let {live} : test_bit known.{lc_j}.result k ≡ true =\n"
                    f"{pad}  rw (known.{lc_j}.is, test_bit-bit_and _ _ k) "
                    f"(grind only (hk, {live_src}, test_bit-two-pow-sub-one 8 k, {act_masks})) in\n"
                )
            if live_block:
                lines.append(live_block.rstrip("\n"))
            fact = f"sk{index}_{j}"
            cidx = cond_idxs[j] if j < len(cond_idxs) else None
            conds = f", n{cidx}_val, n{cidx}_valid, cmiss{j}" if cidx is not None else ""
            live_hyp = f", {live}" if live_block else ""
            lines.append(
                f"{pad}let {fact} : {taken_tm(j)} ≡ false =\n"
                f"{pad}  grind only (hk, n{j}{live_hyp}, known.{takes[j]}.is{conds}, "
                f"test_bit-bit_and _ _ k) in"
            )
            names.append(fact)
        block = ("\n".join(lines) + "\n") if lines else ""
        return block, names

    def intro_then(index: int, t_fact: str, pad: str) -> str:
        block, names = skip_lets(index, pad)
        tk = f"tkhit{index}"
        taken_let = (
            f"{pad}let {tk} : {taken_tm(index)} ≡ true =\n"
            f"{pad}  {taken_true_prf(index, t_fact)} in\n"
        )
        inner = f"inr (inl ({tk}, hit.2))"
        return block + taken_let + pad + wrap_skips(inner, index, names)

    def intro_else(pad: str) -> str:
        block, names = skip_lets(
            n_when, pad, None if active_t.strip() == "255" else "eact"
        )
        return block + pad + wrap_skips("hit.2", n_when, names)

    def else_on_lets(pad: str, hit: str | None = None) -> tuple[str, str]:
        """Prove the ELSE mask bit from skipped WHEN take-bits (`n0`..)."""
        lines: list[str] = []
        last_false: str | None = None
        last_taken: str | None = None
        last_n: str | None = None
        take_i = 0
        n = 0
        else_fact = ""
        for name in step.lets:
            if name.endswith("_take"):
                last_n = f"n{take_i}"
                take_i += 1
            elif name.endswith("_taken"):
                fact = f"etk_{n}"
                hyps = _taken_accum_false_hyps(
                    step,
                    name,
                    "n",
                    take_i,
                    *([last_false] if last_false else []),
                )
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                    f"(grind_qf only ({hyps})) in"
                )
                last_false, last_taken, n = fact, name, n + 1
            elif name.endswith("_else") and last_false and last_taken:
                fact = f"eelse_{n}"
                if hit is not None and active_t.strip() != "255":
                    # Nested CASE: the ELSE child's overflow hit already carries
                    # its active bit, the ELSE mask bit.
                    lines.append(
                        f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                        f"{pad}  {hit}.1 in"
                    )
                    else_fact, n = fact, n + 1
                    break
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, "
                    f"taken_sets known.{last_taken}.result k hk "
                    f"known.{last_taken}.range {last_false})) in"
                )
                else_fact, n = fact, n + 1
                break
        block = ("\n".join(lines) + "\n") if lines else ""
        return block, else_fact

    def deny_over(index: int, t_fact: str, live_src: str | None = None) -> str:
        """¬root_over by eliminating the nested CASE coproduct along this path."""

        def rec(d: int, scrut: str) -> str:
            if d == n_when:
                if else_idx is None:
                    return f"grind_qf only ({scrut})"
                eblock, efact = else_on_lets("            ")
                if live_src and efact and active_t.strip() != "255":
                    eblock_orig = eblock
                    em = re.search(r"known\.(\w+)\.result k ≡ true", eblock)
                    if em:
                        eblock = (
                            f"            let {efact} : test_bit known.{em.group(1)}.result k ≡ true =\n"
                            f"              rw (known.{em.group(1)}.is, test_bit-bit_and _ _ k) "
                            f"(grind only (hk, {live_src}, test_bit-two-pow-sub-one 8 k,"
                            f" {act_masks}, {', '.join(f'taken_sets known.{m}.result k hk known.{m}.range {f}' for f, m in re.findall(r'let (etk_\d+) : test_bit known\.(\w+)\.result k ≡ false', eblock_orig))}, {', '.join(f'n{j}' for j in range(n_when))})) in\n"
                        )
                        cut = eblock_orig.rfind(f"let {efact} :")
                        if cut >= 0:
                            eblock = eblock_orig[:cut] + eblock.lstrip()
                nelse_close = (
                    f"grind_qf only (nelse, {scrut})"
                    if efact
                    else f"grind_qf only (nelse, {scrut})"
                )
                na_close = (
                    f"absurd (grind_qf only (na, {efact}))"
                    if efact
                    else "grind_qf only (na)"
                )
                return (
                    f"{eblock}"
                    f"            elim miss.1 [\n"
                    f"              inl na ↦ {na_close}\n"
                    f"            | inr nelse ↦ {nelse_close}\n"
                    f"            ]"
                )
            c_name, r_name, th_name, sk_name = f"c{d}", f"r{d}", f"th{d}", f"sk{d}"
            live_abs = f"lvabs{d}"
            live_abs_block = live_true_lets(d, "            ", live_abs, live_src)
            if live_abs_block:
                # WHEN live-mask bit is true on this path (top-level active
                # is 255, or nested CASE is active via `live_src` / `dact`).
                # That contradicts `na` (live-mask bit false). Do not elim
                # `c_name` as `inl hl` against `⊥` / a coproduct.
                cond_absurd = (
                    f"elim cmiss{d}.1 [\n"
                    f"          inl na ↦\n"
                    f"{live_abs_block}"
                    f"            absurd (grind_qf only (na, {live_abs}))\n"
                    f"        | inr ncond ↦ grind_qf only (ncond, {c_name})\n"
                    f"        ]"
                )
            else:
                cond_absurd = (
                    f"elim cmiss{d}.1 [\n"
                    f"          inl na ↦ grind_qf only (na, {c_name})\n"
                    f"        | inr ncond ↦ grind_qf only (ncond, {c_name})\n"
                    f"        ]"
                )
            if d < index:
                inner = rec(d + 1, f"{sk_name}.1")
                live_name = f"lvdeny{d}"
                live_block = live_true_lets(d, "            ", live_name, live_src)
                cidx = cond_idxs[d] if d < len(cond_idxs) else None
                conds = (
                    f", n{cidx}_val, n{cidx}_valid, cmiss{d}"
                    if cidx is not None
                    else ""
                )
                live_hyp = f", {live_name}" if live_block else ""
                return (
                    f"elim {scrut} [\n"
                    f"        inl {c_name} ↦ {cond_absurd}\n"
                    f"      | inr {r_name} ↦ elim {r_name} [\n"
                    f"          inl {th_name} ↦\n"
                    f"{live_block}"
                    f"            let nt : {taken_tm(d)} ≡ false =\n"
                    f"              grind only (hk, n{d}{live_hyp}, known.{takes[d]}.is{conds}, "
                    f"test_bit-bit_and _ _ k) in\n"
                    f"            absurd (grind_qf only (nt, {th_name}.0))\n"
                    f"        | inr {sk_name} ↦ {inner}\n"
                    f"        ]\n"
                    f"      ]"
                )
            then_contra = (
                f"elim miss.1 [\n"
                f"            inl tf ↦ grind_qf only (tf, {t_fact})\n"
                f"          | inr nthen ↦ grind_qf only (nthen, {th_name}.1)\n"
                f"          ]"
            )
            return (
                f"elim {scrut} [\n"
                f"        inl {c_name} ↦ {cond_absurd}\n"
                f"      | inr {r_name} ↦ elim {r_name} [\n"
                f"          inl {th_name} ↦ {then_contra}\n"
                f"        | inr {sk_name} ↦\n"
                f"            let tk : {taken_tm(d)} ≡ true = {taken_true_prf(d, t_fact)} in\n"
                f"            absurd (grind_qf only (tk, {sk_name}.0))\n"
                f"        ]\n"
                f"      ]"
            )

        return f"λ o. {rec(0, 'o')}"

    def miss_false(index: int, t_fact: str, pad: str) -> str:
        """Tiny lets: this-WHEN overflow bits off, later take bits off, then `rw`."""
        lets_list = list(step.lets)
        cur_take = takes[index] if index < len(takes) else None
        if cur_take in lets_list:
            start = lets_list.index(cur_take) + 1
        elif index >= n_when:
            # Skip-to-else: no later WHEN live-mask to clear; `miss.0` is
            # else-ovf false, not a take-bit.
            start = len(lets_list)
        else:
            start = 0
        lines: list[str] = []
        have_true = t_fact
        have_term = f"known.{cur_take}.result" if cur_take else "0"
        later_off: dict[str, str] = {}
        later_lc: dict[int, str] = {}
        n = 0
        last_lc = ""
        next_when = index + 1
        for name in lets_list[start:]:
            if name.endswith("_taken"):
                fact = f"tk{index}_{n}"
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                    f"(grind_qf only ({have_true}, zero-test_bit k)) in"
                )
                have_true, have_term, n = fact, f"known.{name}.result", n + 1
            elif name.endswith(("_lc", "_else")):
                fact = f"lc{index}_{n}"
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only (taken_clears {have_term} k hk {have_true})) in"
                )
                if name.endswith("_lc"):
                    later_lc[next_when] = fact
                last_lc, n = fact, n + 1
            elif name.endswith("_take"):
                fact = f"off{index}_{n}"
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({last_lc})) in"
                )
                later_off[name] = fact
                next_when += 1
                n += 1
        bit_facts: list[str] = []
        for gi, group in enumerate(groups):
            group_bits: list[str] = []
            for i in group:
                call = calls[i]
                term = _ovf_result_term(call)
                fact = f"b{index}_{i}"
                hyps = ["hk", "zero-test_bit k", "bit_at_eq _ k", f"h{i}.1 k hk", *group_bits]
                if gi < len(cond_idxs) and gi <= index:
                    hyps.append(f"cmiss{gi}")
                if gi == index:
                    hyps.extend([t_fact, "miss.0"])
                elif gi > index:
                    # condition_err is `ovf & live`; later take-false is not enough.
                    if gi in later_lc:
                        hyps.append(later_lc[gi])
                    later = takes[gi] if gi < len(takes) else None
                    if later and later in later_off:
                        hyps.append(later_off[later])
                    elif gi >= n_when and last_lc:
                        hyps.append(last_lc)
                else:
                    hyps.append(f"n{gi}")
                if index >= n_when and else_idx is not None:
                    hyps.append("miss.0")
                lines.append(
                    f"{pad}let {fact} : test_bit {term} k ≡ false =\n"
                    f"{pad}  {qf(*hyps)} in"
                )
                bit_facts.append(fact)
                group_bits.append(fact)
        pre = ("\n".join(lines) + "\n") if lines else ""
        close = f"{pad}{rw_ovf(qf(*bit_facts, 'hk', 'zero-test_bit k'))}"
        return pre + close

    def nest(index: int, depth: int) -> str:
        pad = "      " + "  " * depth
        if index == n_when:
            skip_takes = ", ".join(
                [f"n{j}" for j in range(n_when)]
                + [f"cmiss{j}" for j in range(min(n_when, len(cond_idxs)))]
            )
            if else_idx is None:
                return (
                    f"{pad}inr (\n"
                    f"{miss_false(n_when, 'n0', pad + '  ')},\n"
                    + ((f"{pad}    elim (bool_dec (test_bit {active_t} k)) [\n{pad}      inl dact ↦ inr ({deny_over(n_when, 'n0', 'dact')} )\n{pad}    | inr doff ↦ inl doff\n{pad}    ] )") if active_t.strip() != '255' else f"{pad}    inr ({deny_over(n_when, 'n0')}))")
                )
            else_block, else_on = else_on_lets(pad + "    ")
            else_hyps = else_on
            return (
                f"{pad}elim n{else_idx}_ovf [\n"
                f"{pad}  inl hit ↦\n"
                + f"{else_on_lets(pad + '    ', 'hit')[0]}"
                + (
                    ""
                    if active_t.strip() == "255" or not else_hyps
                    else (
                        f"{pad}    let eact : test_bit {active_t} k ≡ true =\n"
                        f"{pad}      {else_act_qf(else_hyps)} in\n"
                    )
                )
                + f"{pad}    inl (\n"
                + f"{pad}    {rw_ovf(qf('hk', 'hit.0', else_hyps, post_rws, extra_hit))},\n"
                + (
                    f"{pad}    {act_qf},\n"
                    if active_t.strip() == "255" or not else_hyps
                    else f"{pad}    eact,\n"
                )
                + f"{intro_else(pad + '    ')})\n"
                f"{pad}| inr miss ↦ inr (\n"
                f"{miss_false(n_when, 'miss.0', pad + '  ')},\n"
                + ((f"{pad}    elim (bool_dec (test_bit {active_t} k)) [\n{pad}      inl dact ↦ inr ({deny_over(n_when, 'miss', 'dact')} )\n{pad}    | inr doff ↦ inl doff\n{pad}    ] )") if active_t.strip() != '255' else f"{pad}    inr ({deny_over(n_when, 'miss')}))\n")
                + f"{pad}]"
            )
        name = takes[index]
        then_idx = then_idxs[index] if index < len(then_idxs) else None
        cond_idx = cond_idxs[index] if index < len(cond_idxs) else None
        t_fact, n_fact = f"t{index}", f"n{index}"
        cond_facts = f"n{cond_idx}_val, n{cond_idx}_valid" if cond_idx is not None else ""
        taken_hyps = ", ".join(
            p
            for p in (
                t_fact,
                f"known.{name}.is",
                cond_facts,
                "test_bit-bit_and _ _ k",
            )
            if p
        )
        pad2 = pad + "  "
        skip_facts = [f"n{j}" for j in range(index)]
        for j in range(index):
            if j < len(cond_idxs):
                skip_facts.append(f"n{cond_idxs[j]}_val")
                skip_facts.append(f"n{cond_idxs[j]}_valid")
        if then_idx is None:
            taken = nest(index + 1, depth + 1)
        else:
            taken = (
                f"{pad2}elim n{then_idx}_ovf [\n"
                f"{pad2}  inl hit ↦ inl (\n"
                f"{pad2}    {rw_ovf(qf('hk', t_fact, 'hit.0', post_rws, extra_hit))},\n"
                f"{pad2}    {then_act_qf(t_fact)},\n"
                f"{intro_then(index, t_fact, pad2 + '    ')})\n"
                f"{pad2}| inr miss ↦ inr (\n"
                f"{miss_false(index, t_fact, pad2 + '  ')},\n"
                + ((f"{pad2}    elim (bool_dec (test_bit {active_t} k)) [\n{pad2}      inl dact ↦ inr ({deny_over(index, t_fact, 'dact')} )\n{pad2}    | inr doff ↦ inl doff\n{pad2}    ] )") if active_t.strip() != '255' else f"{pad2}    inr ({deny_over(index, t_fact)}))\n")
                + f"{pad2}]"
            )
        skipped = nest(index + 1, depth + 1)
        take_split = (
            f"{pad}  elim (bool_dec (test_bit known.{name}.result k)) [\n"
            f"{pad}    inl {t_fact} ↦\n{taken}\n"
            f"{pad}  | inr {n_fact} ↦\n{skipped}\n"
            f"{pad}  ]"
        )
        if cond_idx is None:
            return (
                f"{pad}elim (bool_dec (test_bit known.{name}.result k)) [\n"
                f"{pad}  inl {t_fact} ↦\n{taken}\n"
                f"{pad}| inr {n_fact} ↦\n{skipped}\n"
                f"{pad}]"
            )
        skip_block, skip_names = skip_lets(index, pad + "    ")
        cond_intro = wrap_skips(f"inl chit{index}.2", index, skip_names)
        live_hit = live_true_lets(index, pad + "    ", f"lvhit{index}")
        live_hyp = f"lvhit{index}" if live_hit else ""
        cond_err_h = ""
        if index < len(groups) and groups[index]:
            cond_err_h = f"h{groups[index][0]}.1 k hk"
        # EXT-04 condition_err is tile_effective_overflow(cond.ovf, lc). When the
        # WHEN condition can overflow (e.g. `(a + b) < c`), a hit is reachable:
        # it sets the condition_err bit, hence this CASE's overflow bit, and it
        # carries the condition's overflow witness, the first summand of the
        # CASE overflow coproduct (after skipping earlier WHENs).
        chit_block, chit_names = skip_lets(index, pad + "    ")
        cond_err_posts = ", ".join(
            proj
            for gi in range(min(index, len(groups) - 1) + 1)
            if gi < len(groups)
            for i in groups[gi]
            for proj in _post_projections(f"h{i}", calls[i].post, "ovf")
        )
        if active_t.strip() == "255":
            chit_act = act_qf
        else:
            chit_act = (
                f"grind only (hk, chit{index}.1, test_bit-bit_and _ _ k,"
                f" test_bit-two-pow-sub-one 8 k, {act_masks})"
            )
        chit_branch = (
            f"{chit_block}"
            f"{pad}    inl (\n"
            f"{pad}    {rw_ovf(qf('hk', f'chit{index}.0', f'chit{index}.1', 'bit_at_eq _ k', cond_err_posts, extra_hit))},\n"
            f"{pad}    {chit_act},\n"
            f"{pad}    {wrap_skips(f'inl chit{index}.2', index, chit_names)})"
        )
        return (
            f"{pad}elim n{cond_idx}_ovf [\n"
            f"{pad}  inl chit{index} ↦\n{chit_branch}\n"
            f"{pad}| inr cmiss{index} ↦\n"
            f"{take_split}\n"
            f"{pad}]"
        )

    if not takes:
        return f"{unfold_ovf}{rw_ovf('grind_qf only (hk, zero-test_bit k)')}"
    return unfold_ovf + nest(0, 0).lstrip()


def _case_mask_term(name: str) -> str:
    """Crate term for a tile valid mask (`sN_live` let or input `*_valid`)."""
    raw = _antt_nat_lit(name.strip())
    if _is_crate_term(raw):
        inner = _strip_antt_parens(raw)
        return inner if inner in ("0", "255") else raw
    if raw in ("255u8", "255"):
        return "255"
    if raw in ("0u8", "0"):
        return "0"
    if "." in raw:
        base, proj = raw.rsplit(".", 1)
        if re.match(r"s\d+_", base):
            return f"({_case_mask_term(base)}.{proj})"
    for call in _proof_calls():
        if call.result == raw:
            return f"known.{call.fn}-{call.result}.result"
    if re.match(r"s\d+_", raw):
        return _as_crate_result(raw)
    return f"known.args.{raw}"


def _lc_before_take(step: NodeStep, take_name: str) -> str | None:
    prev = None
    for name in step.lets:
        if name.endswith(("_lc", "_else")):
            prev = name
        if name == take_name:
            return prev
    return prev


def _live_true_for_take(
    step: NodeStep,
    j: int,
    pad: str,
    fact: str,
    n_fact: str | None = None,
    want_live_from_hvalid: bool = False,
    active_hyp: str | None = None,
) -> tuple[str, str]:
    """Prove this WHEN's live/active bit is true (prior takes off, or first WHEN)."""
    takes = [name for name in step.lets if name.endswith("_take")]
    if j >= len(takes):
        return "", ""
    lc = _lc_before_take(step, takes[j])
    if lc is None:
        return "", ""
    nested = getattr(step, "active", None) not in (None, 255, "255", "255u8")
    if nested and n_fact is None and active_hyp and not want_live_from_hvalid:
        # Nested CASE, validity lemma: `hactive` says this node's active-mask
        # bit is true, and the first WHEN live mask is active & 255.
        masks = ", ".join(
            f"known.{name}.is" for name in step.lets
            if name.endswith(("_lc", "_else", "_taken"))
        )
        block = (
            f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
            f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
            f"(grind only (hk, {active_hyp}, test_bit-two-pow-sub-one 8 k"
            f"{', ' + masks if masks else ''})) in\n"
        )
        return block, fact
    if nested and n_fact is None and want_live_from_hvalid:
        cvs = [name for name in step.lets if name.endswith("_cv")]
        if cvs:
            masks = ", ".join(
                f"known.{name}.is" for name in step.lets
                if name.endswith(("_cv", "_nl", "_else", "_take", "_lc", "_taken"))
            )
            lc0 = _lc_before_take(step, takes[j]) if j < len(takes) else None
            if lc0 is not None:
                block = (
                    f"{pad}let {fact} : test_bit known.{lc0}.result k ≡ true =\n"
                    f"{pad}  grind only (hk, hvalid, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, {masks}) in\n"
                )
                return block, fact
    if j == 0:
        if nested and n_fact is not None:
            # Nested CASE: the live mask is a subset of the parent mask, so it
            # is true wherever this WHEN's take bit is true.
            block = (
                f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
                f"{pad}  grind only (hk, {n_fact}, known.{takes[j]}.is, "
                f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k) in\n"
            )
            return block, fact
        block = (
            f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
            f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
            f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, zero-test_bit k)) in\n"
        )
        return block, fact
    acc = None
    for name in step.lets:
        if name.endswith("_taken"):
            acc = name
        if name == lc:
            break
    if acc is None:
        return "", ""
    acc_block, acc_f = _taken_false_lets(step, acc, "nv", pad, f"{fact}_t")
    if not acc_f:
        return "", ""
    block = (
        f"{acc_block}"
        f"{pad}let {fact} : test_bit known.{lc}.result k ≡ true =\n"
        f"{pad}  rw (known.{lc}.is, test_bit-bit_and _ _ k) "
        f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, "
        f"taken_sets known.{acc}.result k hk known.{acc}.range {acc_f})) in\n"
    )
    return block, fact


def _spec_taken_let(
    step: NodeStep,
    j: int,
    fact: str,
    n_fact: str,
    want_true: bool,
    args: str,
    pad: str,
    cond_idx: int | None,
    with_hvalid: bool = False,
    active_hyp: str | None = None,
) -> str:
    """Relate SIMD `_take` bit `n_fact` to spec `{ident}_b{j}_taken`."""
    takes = [name for name in step.lets if name.endswith("_take")]
    take = takes[j]
    rhs = "true" if want_true else "false"
    live_block, live_f = _live_true_for_take(
        step,
        j,
        pad,
        f"{fact}_lv",
        n_fact if want_true else None,
        want_live_from_hvalid=(not want_true) and with_hvalid,
        active_hyp=active_hyp,
    )
    live = f", {live_f}" if live_f else ""
    header = (
        f"{live_block}"
        f"{pad}let {fact} : {step.ident}_b{j}_taken {args} ≡ {rhs} =\n"
    )
    if cond_idx is None:
        return (
            f"{header}"
            f"{pad}  grind only (hk, {n_fact}, known.{take}.is{live}, "
            f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in"
        )
    cond_valid = "255"
    cond_bits = "255"
    cond_over = _over_tm(cond_idx, args)
    for st in _proof_steps():
        if _node_idx(st.ident) == _idx_str(cond_idx):
            cond_valid = _case_mask_term(st.tile.valid)
            if st.tile.bits:
                cond_bits = _case_mask_term(st.tile.bits)
            break
    lc = _lc_before_take(step, take)
    lc_term = _case_mask_term(lc) if lc else "255"
    wrap = "inl c"
    for i in reversed(range(j)):
        wrap = f"inr (inr (nv{i}_sk, {wrap}))"
    vncond = f"{fact}_ncond"
    vncond_let = (
        f"{pad}let {vncond} : ¬ {cond_over} = λ c. nover ({wrap}) in\n"
    )
    leaf = _node_leaf(cond_idx)
    if leaf:
        return (
            f"{header}"
            f"{pad}  grind only (hk, {n_fact}, known.{take}.is, "
            f"n{cond_idx}_val, n{cond_idx}_valid{live}, "
            f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in"
        )
    hv = f"{fact}_hv"
    n_valid = _child_valid_app(cond_idx, vncond, live_f or None)
    if want_true:
        peeled = f"{fact}_peel"
        split = f"{fact}_split"
        rhs = f"bit_and (bit_and {cond_bits} {cond_valid}) {lc_term}"
        hv_let = (
            f"{pad}let {peeled} : test_bit ({rhs}) k ≡ true =\n"
            f"{pad}  rw (sym known.{take}.is) {n_fact} in\n"
            f"{pad}let {split} : (test_bit {cond_bits} k && test_bit {cond_valid} k && test_bit {lc_term} k) ≡ true =\n"
            f"{pad}  rw (sym (test_bit-bit_and _ _ k), sym (test_bit-bit_and _ _ k)) {peeled} in\n"
            f"{pad}let {hv} : test_bit {cond_valid} k ≡ true =\n"
            f"{pad}  grind_qf only ({split}) in\n"
        )
        return (
            f"{live_block}{vncond_let}{hv_let}"
            f"{pad}let {fact} : {step.ident}_b{j}_taken {args} ≡ true =\n"
            f"{pad}  grind only (hk, {n_fact}, known.{take}.is, "
            f"n{cond_idx}_val {vncond} {hv}, {n_valid}{live}, "
            f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k) in"
        )
    hn = f"{fact}_hn"
    return (
        f"{live_block}{vncond_let}"
        f"{pad}let {fact} : {step.ident}_b{j}_taken {args} ≡ false =\n"
        f"{pad}  elim (bool_dec (test_bit {cond_valid} k)) [\n"
        f"{pad}    inl {hv} ↦ grind only (hk, {n_fact}, known.{take}.is, "
        f"n{cond_idx}_val {vncond} {hv}, {n_valid}{live}, "
        f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k)\n"
        f"{pad}  | inr {hn} ↦ grind only (hk, {n_fact}, known.{take}.is, "
        f"{n_valid}, {hn}{live}, "
        f"test_bit-bit_and _ _ k, test_bit-two-pow-sub-one 8 k, zero-test_bit k)\n"
        f"{pad}  ] in"
    )


def _case_branch_idxs(step: NodeStep) -> tuple[list[str], list[str], list[str], str | None]:
    takes = [name for name in step.lets if name.endswith("_take")]
    n_when = len(takes)
    then_idxs = [
        _node_idx(step.child_idents[2 * i + 1])
        for i in range(n_when)
        if 2 * i + 1 < len(step.child_idents)
    ]
    cond_idxs = [
        _node_idx(step.child_idents[2 * i])
        for i in range(n_when)
        if 2 * i < len(step.child_idents)
    ]
    else_idx = None
    if len(step.child_idents) == 2 * n_when + 1:
        else_idx = _node_idx(step.child_idents[-1])
    return takes, then_idxs, cond_idxs, else_idx


def _case_later_off(step: NodeStep, index: int, t_fact: str, pad: str) -> tuple[str, list[str]]:
    """Prove later `_take` / `_else` bits are false once this WHEN's take is true."""
    takes = [name for name in step.lets if name.endswith("_take")]
    lets_list = list(step.lets)
    cur_take = takes[index] if index < len(takes) else None
    start = lets_list.index(cur_take) + 1 if cur_take in lets_list else 0
    lines: list[str] = []
    have_true = t_fact
    have_term = f"known.{cur_take}.result" if cur_take else "0"
    offs: list[str] = []
    n = 0
    last_lc = ""
    for name in lets_list[start:]:
        if name.endswith("_taken"):
            fact = f"vtk{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                f"(grind_qf only ({have_true}, zero-test_bit k)) in"
            )
            have_true, have_term, n = fact, f"known.{name}.result", n + 1
        elif name.endswith(("_lc", "_else", "_miss")):
            fact = f"vlc{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                f"(grind_qf only (taken_clears {have_term} k hk {have_true})) in"
            )
            last_lc, n = fact, n + 1
            if name.endswith(("_else", "_miss")):
                offs.append(fact)
        elif name.endswith("_take"):
            fact = f"voff{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                f"(grind_qf only ({last_lc})) in"
            )
            offs.append(fact)
            n += 1
    block = ("\n".join(lines) + "\n") if lines else ""
    return block, offs


def _node_leaf(idx: int | str | None) -> bool:
    want = _idx_str(idx)
    if want is None:
        return False
    for st in _proof_steps():
        if _node_idx(st.ident) == want:
            return isinstance(st.expr, (Column, Literal, CastNull))
    return False


def _case_cv_chain(
    step: NodeStep,
    index: int,
    t_fact: str,
    then_valid_term: str,
    pad: str,
    then_bits_term: str | None = None,
) -> tuple[str, list[str], list[str]]:
    """Walk `_nl` / `_cv` / `_bits` after this WHEN's take.

    Returns lets proving `out_cv ≡ … ≡ then_valid` (and, for BOOL CASE,
    `out_bits ≡ … ≡ then_bits`), plus the equality fact names (this-WHEN
    first). Each `let` is one `rw` plus tiny `grind_qf only`.

    No-ELSE CASE uses `_miss = gate & ~taken` as the remaining live mask
    (`_nl = 255 - miss`). Treat `_miss` like `_else`, not like this WHEN's
    take, so `taken_clears` / `taken_sets` rewrite `255 - miss`.
    """
    takes = [name for name in step.lets if name.endswith("_take")]
    lets_list = list(step.lets)
    cur_take = takes[index] if index < len(takes) else None
    start = lets_list.index(cur_take) + 1 if cur_take in lets_list else 0
    lines: list[str] = []
    n = 0
    src_name = cur_take
    src_true = True
    src_fact = t_fact
    last_nl: str | None = None
    this_cv_done = False
    this_bits_done = False
    eq_facts: list[str] = []
    bits_eq_facts: list[str] = []
    prev_cv = then_valid_term
    prev_bits = then_bits_term
    have_true = t_fact
    have_term = f"known.{cur_take}.result" if cur_take else "0"
    last_lc = ""
    for name in lets_list[start:]:
        if name.endswith("_taken"):
            fact = f"hvtk{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                f"(grind_qf only ({have_true}, zero-test_bit k)) in"
            )
            have_true, have_term, n = fact, f"known.{name}.result", n + 1
        elif name.endswith(("_lc", "_else", "_miss")):
            fact = f"hlc{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                f"(grind_qf only (taken_clears {have_term} k hk {have_true})) in"
            )
            last_lc = fact
            src_name, src_true, src_fact = name, False, fact
            n += 1
        elif name.endswith("_take"):
            fact = f"hoff{index}_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                f"(grind_qf only ({last_lc})) in"
            )
            src_name, src_true, src_fact = name, False, fact
            n += 1
        elif name.endswith("_nl"):
            fact = f"hnl{index}_{n}"
            src_term = f"known.{src_name}.result" if src_name else "0"
            if src_true:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                    f"{pad}  rw (known.{name}.is) "
                    f"(taken_clears {src_term} k hk {src_fact}) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                    f"{pad}  rw (known.{name}.is) "
                    f"(taken_sets {src_term} k hk known.{src_name}.range {src_fact}) in"
                )
            last_nl = fact
            n += 1
        elif name.endswith("_cv"):
            fact = f"hcv{index}_{n}"
            miss_cv = bool(src_name and src_name.endswith("_miss"))
            if not this_cv_done:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ "
                    f"test_bit {then_valid_term} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({t_fact}, {last_nl}, zero-test_bit k)) in"
                )
                this_cv_done = True
            elif miss_cv:
                # no-ELSE: `_cv = nl & prev_cv` (no bit_or of a take).
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ "
                    f"test_bit {prev_cv} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({last_nl})) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ "
                    f"test_bit {prev_cv} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({src_fact}, {last_nl})) in"
                )
            prev_cv = f"known.{name}.result"
            eq_facts.append(fact)
            n += 1
        elif name.endswith("_bits") and then_bits_term is not None:
            fact = f"hbits{index}_{n}"
            miss_bits = bool(src_name and src_name.endswith("_miss"))
            if not this_bits_done:
                lines.append(
                    f"{pad}let {fact} : tile_bit known.{name}.result k ≡ "
                    f"tile_bit {then_bits_term} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({t_fact}, {last_nl}, zero-test_bit k)) in"
                )
                this_bits_done = True
            elif miss_bits:
                lines.append(
                    f"{pad}let {fact} : tile_bit known.{name}.result k ≡ "
                    f"tile_bit {prev_bits} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({last_nl})) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : tile_bit known.{name}.result k ≡ "
                    f"tile_bit {prev_bits} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({src_fact}, {last_nl})) in"
                )
            prev_bits = f"known.{name}.result"
            bits_eq_facts.append(fact)
            n += 1
    pre = ("\n".join(lines) + "\n") if lines else ""
    return pre, eq_facts, bits_eq_facts


def _case_hv_then(
    step: NodeStep,
    index: int,
    t_fact: str,
    then_valid_term: str,
    pad: str,
    then_bits_term: str | None = None,
) -> tuple[str, list[str]]:
    """Transport `hvalid : out_cv k ≡ true` to this WHEN's then-valid bit.

    Also returns BOOL `_bits` equality fact names (this-WHEN first) so the
    val closer can rewrite `tile_bit out_bits` down to the then-arm bits.
    """
    pre, eq_facts, bits_eq = _case_cv_chain(
        step, index, t_fact, then_valid_term, pad, then_bits_term
    )
    if not eq_facts:
        return (
            f"{pre}"
            f"{pad}let hv_then{index} : test_bit {then_valid_term} k ≡ true =\n"
            f"{pad}  grind_qf only (hvalid) in\n"
        ), bits_eq
    # Goal is then-valid ≡ true; rewrite it back to out_cv ≡ true (hvalid).
    chain = ", ".join(f"sym {fact}" for fact in eq_facts)
    return (
        f"{pre}"
        f"{pad}let hv_then{index} : test_bit {then_valid_term} k ≡ true =\n"
        f"{pad}  rw ({chain}) hvalid in\n"
    ), bits_eq


def _case_hv_else(
    step: NodeStep,
    else_valid_term: str,
    pad: str,
    live_src: str | None = None,
    else_bits_term: str | None = None,
) -> tuple[str, str, str | None, list[str]]:
    """When every WHEN take is false, prove ELSE/`_miss` mask true and `out_cv ≡ else_valid`.

    Returns `(lets_block, else_true_fact, cv_eq_fact, bits_eq_facts)`.
    Does not mention `hvalid`. No-ELSE CASE uses `_miss` in place of `_else`.
    """
    takes = [name for name in step.lets if name.endswith("_take")]
    take_false = {takes[i]: f"nv{i}" for i in range(len(takes))}
    lines: list[str] = []
    n = 0
    last_take_nv: str | None = None
    last_taken_false: str | None = None
    last_taken_name: str | None = None
    else_true: str | None = None
    else_name: str | None = None
    else_nl: str | None = None
    cv_eq: str | None = None
    bits_eq_facts: list[str] = []
    prev_bits = else_bits_term
    for name in step.lets:
        if name.endswith("_take"):
            last_take_nv = take_false.get(name)
        elif name.endswith("_taken"):
            if else_true is not None:
                continue
            fact = f"etk_{n}"
            hyps = _taken_accum_false_hyps(
                step,
                name,
                "nv",
                n + 1,
                *([last_taken_false] if last_taken_false else []),
            )
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k) "
                f"(grind_qf only ({hyps})) in"
            )
            last_taken_false, last_taken_name, n = fact, name, n + 1
        elif name.endswith(("_else", "_miss")) and last_taken_false and last_taken_name:
            if else_true is not None:
                continue
            fact = f"eelse_{n}"
            miss_masks = ("_cv", "_nl", "_else", "_miss", "_take", "_lc", "_taken")
            if live_src:
                masks = ", ".join(
                    f"known.{nm}.is" for nm in step.lets if nm.endswith(miss_masks)
                )
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind only (hk, {live_src}, test_bit-bit_and _ _ k, "
                    f"test_bit-two-pow-sub-one 8 k, "
                    f"taken_sets known.{last_taken_name}.result k hk "
                    f"known.{last_taken_name}.range {last_taken_false}, {masks})) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ true =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only (hk, test_bit-two-pow-sub-one 8 k, "
                    f"taken_sets known.{last_taken_name}.result k hk "
                    f"known.{last_taken_name}.range {last_taken_false})) in"
                )
            else_true, else_name, n = fact, name, n + 1
        elif name.endswith("_nl") and else_true and else_name and else_nl is None:
            fact = f"enl_{n}"
            lines.append(
                f"{pad}let {fact} : test_bit known.{name}.result k ≡ false =\n"
                f"{pad}  rw (known.{name}.is) "
                f"(taken_clears known.{else_name}.result k hk {else_true}) in"
            )
            else_nl, n = fact, n + 1
        elif name.endswith("_cv") and else_true and else_nl and cv_eq is None:
            fact = f"ecv_{n}"
            miss_cv = bool(else_name and else_name.endswith("_miss"))
            if miss_cv:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ "
                    f"test_bit {else_valid_term} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({else_nl})) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : test_bit known.{name}.result k ≡ "
                    f"test_bit {else_valid_term} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({else_true}, {else_nl})) in"
                )
            cv_eq, n = fact, n + 1
        elif (
            name.endswith("_bits")
            and else_bits_term is not None
            and else_true
            and else_nl
        ):
            fact = f"ebits_{n}"
            miss_bits = bool(else_name and else_name.endswith("_miss"))
            if miss_bits:
                lines.append(
                    f"{pad}let {fact} : tile_bit known.{name}.result k ≡ "
                    f"tile_bit {prev_bits} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({else_nl})) in"
                )
            else:
                lines.append(
                    f"{pad}let {fact} : tile_bit known.{name}.result k ≡ "
                    f"tile_bit {else_bits_term} k =\n"
                    f"{pad}  rw (known.{name}.is, test_bit-bit_or _ _ k, "
                    f"test_bit-bit_and _ _ k, test_bit-bit_and _ _ k) "
                    f"(grind_qf only ({else_true}, {else_nl})) in"
                )
            prev_bits = f"known.{name}.result"
            bits_eq_facts.append(fact)
            n += 1
    pre = ("\n".join(lines) + "\n") if lines else ""
    return pre, else_true or "hk", cv_eq, bits_eq_facts


def _has_out_select(step: NodeStep, calls: list[SimdCall]) -> bool:
    """True when this CASE also copies into ``out`` with a 255-mask ``v_select``.

    Helper INT tiles end with ``v_select(out, 255, vals, vals)``. Unfolding
    that post yields ``cond (test_bit 255 k) (lane_z x) (lane_z x)``, which
    must rewrite to ``tile_lane x`` via ``test_bit-two-pow-sub-one`` and
    ``tile_lane_z``.
    """
    return any(
        i < len(calls)
        and calls[i].post == "v_select_post"
        and calls[i].dest == "out"
        for i in step.call_idxs
    )


def _case_val_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Split on WHEN take-bits; rewrite `v_select_post`; close with child `n*_val`."""
    takes, then_idxs, cond_idxs, else_idx = _case_branch_idxs(step)
    sel_hyps = [
        f"h{i} k hk"
        for i in step.call_idxs
        if calls[i].post == "v_select_post"
    ]
    sel_rws = _csv(*reversed(sel_hyps))
    sel_unfold = "          unfold v_select_post in\n" if sel_hyps else ""
    all_ones = _has_out_select(step, calls)
    ones_rw = "ht255" if all_ones else ""
    cv_lets = ", ".join(
        f"known.{name}.is"
        for name in step.lets
        if name.endswith(("_take", "_cv", "_nl", "_else", "_taken"))
    )
    n_when = len(takes)

    def nest(index: int) -> str:
        if index == n_when:
            else_valid_term = "0" if else_idx is None else "255"
            else_over = _over_tm(else_idx, args)
            for st in _proof_steps():
                if else_idx is not None and _node_idx(st.ident) == _idx_str(else_idx):
                    else_valid_term = _case_mask_term(st.tile.valid)
                    break
            else_bits_term = _child_bits_term(else_idx)
            if else_idx is None and step.tile.is_bool:
                else_bits_term = "0"
            skip_lets: list[str] = []
            skip_names: list[str] = []
            for j in range(n_when):
                sk = f"nv{j}_sk"
                cj = cond_idxs[j] if j < len(cond_idxs) else None
                skip_lets.append(
                    _spec_taken_let(
                        step, j, sk, f"nv{j}", False, args, "          ", cj, True
                    )
                )
                skip_names.append(sk)
            intro = "th"
            for sk in reversed(skip_names):
                intro = f"inr (inr ({sk}, {intro}))"
            skip_block = ("\n".join(skip_lets) + "\n") if skip_lets else ""
            else_block, else_true, cv_eq, bits_eq = _case_hv_else(
                step,
                else_valid_term,
                "          ",
                "nv0_sk_lv"
                if step.active not in (None, 255, "255", "255u8") and skip_names
                else None,
                else_bits_term,
            )
            else_leaf = _node_leaf(else_idx)
            nelse = (
                f"          let vnelse : ¬ {else_over} = λ th. nover ({intro}) in\n"
                if else_idx is not None and not else_leaf
                else ""
            )
            hv_else = ""
            if cv_eq:
                hv_else = (
                    f"          let hv_else : test_bit {else_valid_term} k ≡ true =\n"
                    f"            rw (sym {cv_eq}) hvalid in\n"
                )
            lit_close = _case_int_lit_close(else_idx)
            rv_let = ""
            extra_rw = ""
            if else_idx is None:
                apply = "grind_qf only (hvalid, zero_lane k hk)"
            elif lit_close is not None:
                rv_let = f"          {lit_close[0]}\n"
                extra_rw = "rv_hit"
                apply = lit_close[1]
            elif else_leaf:
                apply = f"n{else_idx}_val"
            else:
                apply = f"n{else_idx}_val vnelse hv_else"
            bridge_block, bridge_rw = ("", "")
            if else_idx is not None and not else_leaf and cv_eq:
                bridge_block, bridge_rw = _nested_else_val_bridge(
                    step, else_idx, else_valid_term, else_true, args
                )
            # `_bits` lets already orient outer ≡ inner; `sym` inverts that.
            bits_rw = _csv(*reversed(bits_eq))
            use_sel = bool(sel_hyps)
            else_lane = _child_lane_rw(else_idx)
            # `bit_at_eq` rewrites `bit_at` from `v_select_post`. BOOL CASE
            # has no select; the goal is already `tile_bit` / `test_bit`.
            bit_bridge = "bit_at_eq _ k" if use_sel else ""
            cond_kind = _case_cond_kind(step, valid=False)
            rw_list = _csv(
                bits_rw,
                sel_rws,
                bit_bridge,
                else_true if use_sel else "",
                *_cond_skip_rws(cond_kind, skip_names),
                ones_rw,
                else_lane,
                bridge_rw,
                extra_rw,
            )
            return (
                f"{skip_block}{nelse}{else_block}{hv_else}{bridge_block}{rv_let}"
                f"{sel_unfold}"
                f"          rw ({rw_list}) ({apply})"
            )
        t_fact, n_fact = f"tv{index}", f"nv{index}"
        then_idx = then_idxs[index] if index < len(then_idxs) else None
        cond_idx = cond_idxs[index] if index < len(cond_idxs) else None
        off_block, offs = _case_later_off(step, index, t_fact, "          ")
        off_hyps = ", ".join(offs)
        then_over = _over_tm(then_idx, args)
        then_valid_term = "255"
        for st in _proof_steps():
            if then_idx is not None and _node_idx(st.ident) == _idx_str(then_idx):
                then_valid_term = _case_mask_term(st.tile.valid)
                break
        then_bits_term = _child_bits_term(then_idx)
        tk = f"vtkhit{index}"
        nthen = f"vnthen{index}"
        skip_lets: list[str] = []
        skip_names: list[str] = []
        for j in range(index):
            sk = f"nv{j}_sk"
            cj = cond_idxs[j] if j < len(cond_idxs) else None
            skip_lets.append(
                _spec_taken_let(
                    step, j, sk, f"nv{j}", False, args, "          ", cj, True
                )
            )
            skip_names.append(sk)
        intro = "inr (inl (" + tk + ", th))"
        for sk in reversed(skip_names):
            intro = f"inr (inr ({sk}, {intro}))"
        skip_block = ("\n".join(skip_lets) + "\n") if skip_lets else ""
        hv_block, bits_eq = _case_hv_then(
            step, index, t_fact, then_valid_term, "          ", then_bits_term
        )
        tk_let = _spec_taken_let(
            step, index, tk, t_fact, True, args, "          ", cond_idx
        )
        lit_close = _case_int_lit_close(then_idx)
        rv_let = ""
        extra_rw = ""
        if lit_close is not None:
            rv_let = f"          {lit_close[0]}\n"
            # After `v_select`, the CASE crate is the literal list and the
            # goal still has `eN_val`. `rv_hit` (`eN_val ≡ pos/negsuc`)
            # replaces the spec; `sym rv_hit` would look for the literal.
            extra_rw = "rv_hit"
            then_app = lit_close[1]
        elif _node_leaf(then_idx):
            then_app = f"n{then_idx}_val"
        else:
            then_app = f"n{then_idx}_val {nthen} hv_then{index}"
        nthen_let = (
            ""
            if _node_leaf(then_idx) or then_idx is None
            else f"          let {nthen} : ¬ {then_over} = λ th. nover ({intro}) in\n"
        )
        then_bridge, then_bridge_rw = ("", "")
        if then_idx is not None and not _node_leaf(then_idx):
            then_bridge, then_bridge_rw = _nested_then_val_bridge(
                then_idx,
                then_valid_term,
                nthen,
                t_fact,
                f"hv_then{index}",
                args,
            )
        # `_bits` lets already orient outer ≡ inner; `sym` inverts that.
        bits_rw = _csv(*reversed(bits_eq))
        use_sel = bool(sel_hyps)
        # Reduce outer `cond (taken) then else` via `cond_false_*` /
        # `cond_true_*` so `nv*_sk` / `vtkhit*` do not rewrite `b` inside
        # opaque child `eK_val` arguments.
        then_lane = _child_lane_rw(then_idx)
        bit_bridge = "bit_at_eq _ k" if use_sel else ""
        cond_kind = _case_cond_kind(step, valid=False)
        rw_list = _csv(
            bits_rw,
            sel_rws,
            bit_bridge,
            t_fact if use_sel else "",
            *_cond_skip_rws(cond_kind, skip_names),
            _cond_fact_rw(cond_kind, True, tk),
            off_hyps if use_sel else "",
            then_bridge_rw,
            ones_rw,
            then_lane,
            extra_rw,
        )
        return (
            f"elim (bool_dec (test_bit known.{takes[index]}.result k)) [\n"
            f"        inl {t_fact} ↦\n"
            f"{off_block}{skip_block}"
            f"{tk_let}\n"
            f"{nthen_let}"
            f"{hv_block}"
            f"{then_bridge}"
            f"{rv_let}"
            f"{sel_unfold}"
            f"          rw ({rw_list}) "
            f"({then_app})\n"
            f"      | inr {n_fact} ↦ {nest(index + 1)}\n"
            f"      ]"
        )

    ones_let = (
        "      let ht255 : test_bit 255 k ≡ true =\n"
        "        grind_qf only (hk, test_bit-two-pow-sub-one 8 k) in\n"
        if all_ones
        else ""
    )
    if not takes:
        rw_list = _csv(sel_rws, ones_rw)
        if rw_list:
            return (
                f"λ nover hvalid.\n{ones_let}"
                f"      rw ({rw_list}) "
                f"(grind_qf only (hk, hvalid, bit_at_eq _ k))"
            )
        return "λ nover hvalid. grind_qf only (hk, hvalid, bit_at_eq _ k)"
    return f"λ nover hvalid.\n{ones_let}      {nest(0)}"


def _is_full_active(active: object) -> bool:
    return active in (None, 255, "255", "255u8")


def _nested_case(step: NodeStep) -> bool:
    """A CASE whose lane active mask is not the constant 255."""
    return isinstance(step.expr, CaseWhen) and not _is_full_active(
        getattr(step, "active", None)
    )


def _step_active_term(step: NodeStep) -> str:
    raw = getattr(step, "active", None)
    if _is_full_active(raw):
        return "255"
    return _case_mask_term(str(raw))


def _gated_valid(step: NodeStep | None) -> bool:
    """True when `n*_valid` binds `(test_bit active k ≡ true)`.

    Nested CASE already does. A non-leaf whose active mask is not 255 and
    that has a nested-CASE child must too, so it can pass that hyp into
    the child's lemma (Compare of an AND-gated CASE).
    """
    if step is None:
        return False
    if _nested_case(step):
        return True
    if _is_full_active(getattr(step, "active", None)):
        return False
    if isinstance(step.expr, (Column, Literal, CastNull)):
        return False
    for cid in step.child_idents:
        ch = _step_by_idx(_node_idx(cid))
        if ch is not None and _nested_case(ch):
            return True
    return False


def _valid_lambda(step: NodeStep) -> str:
    return "λ nover hactive." if _gated_valid(step) else "λ nover."


def _hact_from_hv(idx: str, hv: str) -> tuple[str, str | None]:
    """Prove a gated child's active bit from a cv-true fact."""
    st = _step_by_idx(idx)
    if st is None or not _gated_valid(st):
        return "", None
    name = f"hact{idx}"
    active = _step_active_term(st)
    extra = ", ".join(
        f"known.{n}.is"
        for n in st.lets
        if n.endswith(
            (
                "_cv",
                "_live",
                "_and_live",
                "_or_live",
                "_right_active",
                "_take",
                "_lc",
                "_nl",
                "_else",
                "_miss",
                "_taken",
                "_bits",
            )
        )
    )
    extra_part = f", {extra}" if extra else ""
    lets = (
        f"        let {name} : test_bit {active} k ≡ true =\n"
        f"          elim (bool_dec (test_bit {active} k)) [\n"
        f"            inl ok ↦ ok\n"
        f"          | inr nact ↦ absurd (grind only (hk, {hv}, nact, tile_bit_eq _ k, "
        f"test_bit-bit_and _ _ k, test_bit-bit_or _ _ k, test_bit-two-pow-sub-one 8 k, "
        f"zero-test_bit k{extra_part}))\n"
        f"          ] in\n"
    )
    return lets, name


def _kleene_live_term(step: NodeStep) -> str | None:
    if isinstance(step.expr, And):
        key = "_and_live"
    elif isinstance(step.expr, Or):
        key = "_or_live"
    else:
        return None
    names = [n for n in step.lets if n.endswith(key)]
    return f"known.{names[-1]}.result" if names else None


def _kleene_live_is(step: NodeStep) -> str:
    term = _kleene_live_term(step)
    if term is None or not term.startswith("known."):
        return ""
    return term[: -len(".result")] + ".is"


def _hlive_from_nskip(
    step: NodeStep,
    lidx: str,
    args: str,
    parent_hact: str | None,
) -> str:
    """Prove the Kleene right-live bit from `nskip : skip ≡ false`."""
    live_tm = _kleene_live_term(step)
    live_is = _kleene_live_is(step)
    if live_tm is None or not live_is:
        return ""
    active_t = _step_active_term(step)
    left_valid, left_bits = _bool_tile_masks(lidx)
    l_valid = _n_valid_app(lidx, "nlefts", parent_hact)
    is_and = isinstance(step.expr, And)
    or_inner = (
        f"bit_or (255 - {left_valid}) {left_bits}"
        if is_and
        else f"bit_or (255 - {left_valid}) (255 - {left_bits})"
    )
    act_prf = (
        parent_hact
        if parent_hact
        else "grind_qf only (hk, test_bit-two-pow-sub-one 8 k)"
    )
    skip = f"{step.ident}_skip {args}"
    bits_off_or = (
        f"test_bit (255 - {left_valid}) k || test_bit {left_bits} k"
        if is_and
        else f"test_bit (255 - {left_valid}) k || test_bit (255 - {left_bits}) k"
    )
    bits_or_args = (
        f"(255 - {left_valid}) {left_bits}"
        if is_and
        else f"(255 - {left_valid}) (255 - {left_bits})"
    )
    hbit_let = (
        f"                let hbit : test_bit {left_bits} k ≡ false =\n"
        f"                  grind_qf only (bits_off) in\n"
        if is_and
        else (
            f"                let hbit : test_bit {left_bits} k ≡ true =\n"
            f"                  grind_qf only (bits_off, bit_not8_law {left_bits} k "
            f"{_lt256_prf(left_bits)} hk) in\n"
        )
    )
    l_val = (
        f"n{lidx}_val"
        if _is_leaf_node(lidx)
        else f"n{lidx}_val nlefts hvbit"
    )
    return (
        f"            let hlive : test_bit {live_tm} k ≡ true =\n"
        f"              elim (bool_dec (test_bit {live_tm} k)) [\n"
        f"                inl ok ↦ ok\n"
        f"              | inr nlive ↦\n"
        f"                let act : test_bit {active_t} k ≡ true =\n"
        f"                  {act_prf} in\n"
        f"                let off_peel : test_bit (bit_and {active_t} ({or_inner})) k ≡ false =\n"
        f"                  rw (sym {live_is}) nlive in\n"
        f"                let off_and : (test_bit {active_t} k && test_bit ({or_inner}) k) ≡ false =\n"
        f"                  rw (sym (test_bit-bit_and {active_t} ({or_inner}) k)) off_peel in\n"
        f"                let inner_off : test_bit ({or_inner}) k ≡ false =\n"
        f"                  grind_qf only (off_and, act) in\n"
        f"                let bits_off : ({bits_off_or}) ≡ false =\n"
        f"                  rw (sym (test_bit-bit_or {bits_or_args} k)) inner_off in\n"
        f"                let hvbit : test_bit {left_valid} k ≡ true =\n"
        f"                  grind_qf only (bits_off, bit_not8_law {left_valid} k "
        f"{_lt256_prf(left_valid)} hk) in\n"
        f"{hbit_let}"
        f"                let sk : {skip} ≡ true =\n"
        f"                  grind_qf only ({l_valid}, {l_val}, hvbit, hbit, tile_bit_eq _ k) in\n"
        f"                absurd (grind_qf only (nskip, sk))\n"
        f"              ] in\n"
    )


def _step_lane_z_rw(st: NodeStep | None) -> str:
    """`sym (tile_lane_z <crate> k)` for a nested CASE child's vals crate.

    The parent's goal is `lane_z`; the child's `n*_val` concludes
    `tile_lane`. Spell the child's crate — a wildcard `_` also matches
    input `lane_z known.args.in_*.now k` inside spec arguments.
    Input columns live at `known.args.in_N.now`, not `known.in_N.result`.

    Do not use this after `sym rv_hit` on a leaf closer: v_select has
    already replaced that crate with the literal list.
    """
    if st is None or st.tile.is_bool:
        return ""
    name = st.tile.vals or ""
    if re.fullmatch(r"in_\d+", name):
        return f"sym (tile_lane_z known.args.{name}.now k)"
    calls = list(_proof_calls())
    _, _, out_news = _call_terms(calls)
    project = getattr(generate_eval_tile8, "proof_project", None)
    crate = None
    if project is not None:
        crate = _step_vals_crate(st, project, calls, out_news)
    else:
        for i in reversed(st.call_idxs):
            if i < len(out_news) and out_news[i]:
                crate = out_news[i]
                break
        if crate is None and name:
            crate = f"known.{name}.result"
    if crate:
        return f"sym (tile_lane_z {crate} k)"
    return "sym (tile_lane_z _ k)"


def _nested_child_lane(idx: int | str | None) -> str:
    """A nested CASE child's `n*_val` concludes `tile_lane …`; the parent's
    goal is stated with `lane_z …`, so rewrite with `tile_lane_z`."""
    return _child_lane_rw(idx)


def _child_lane_rw(idx: int | str | None) -> str:
    """Bridge `lane_z` (v_select / scalar posts) to `tile_lane` (`n*_val`).

    Every non-literal INT `n*_val` concludes `tile_lane`. CASE / helper
    goals after `v_select_post` are `lane_z`. Spell the child's crate so
    a wildcard `_` cannot unify with input `lane_z known.args.in_*.now`.
    Literal branches close with `lit8` (`lane_z`) and must not insert
    this rewrite.
    """
    st = _step_by_idx(idx)
    if st is None or st.tile.is_bool or _literal_int_node(idx):
        return ""
    return _step_lane_z_rw(st)


def _child_bits_term(idx: int | str | None) -> str | None:
    """BOOL child's `tile_bit` crate term, or None for a non-BOOL node."""
    st = _step_by_idx(idx)
    if st is None or not st.tile.is_bool:
        return None
    bits = st.tile.bits
    if not bits:
        return "255"
    return _case_mask_term(bits)


def _step_by_idx(idx: int | str | None) -> NodeStep | None:
    want = _idx_str(idx)
    if want is None:
        return None
    for st in _proof_steps():
        if _node_idx(st.ident) == want:
            return st
    return None


def _nested_else_val_bridge(
    step: NodeStep, else_idx: int | None, else_valid_term: str, else_true: str, args: str
) -> tuple[str, str]:
    """Bridge `{case}_else_val` (which is `cond (child_null) 0 child_b0_val` for a
    nested CASE child) to the child's `eN_b0_val`, using the child's validity
    on this active ELSE lane: a valid lane is not null."""
    st = _step_by_idx(else_idx)
    if st is None or not _ident_is_spec_case(st.ident, st.expr):
        return "", ""
    cv = _as_crate_result(else_valid_term)
    cid = st.ident
    block = (
        f"          let n{else_idx}_cv_eq : test_bit {cv} k ≡ cond ({cid}_b0_null {args}) false true =\n"
        f"            n{else_idx}_valid vnelse {else_true} in\n"
        f"          let n{else_idx}_notnull : {cid}_b0_null {args} ≡ false =\n"
        f"            grind_qf only (hv_else, n{else_idx}_cv_eq) in\n"
        f"          let n{else_idx}_val_eq : {step.ident}_else_val {args} ≡ {cid}_b0_val {args} =\n"
        f"            rw (n{else_idx}_notnull) refl in\n"
    )
    return block, f"n{else_idx}_val_eq"


def _nested_then_val_bridge(
    then_idx: int | str | None,
    then_valid_term: str,
    nthen: str,
    hactive: str,
    hv_then: str,
    args: str,
) -> tuple[str, str]:
    """Bridge a nested CASE THEN-arm `eN_val` (cond null 0 b0_val) to `eN_b0_val`.

    The child's `n*_val` concludes `tile_lane ≡ eN_b0_val`; the parent spec
    names `eN_val`. On a valid active lane the child is not null, so they
    coincide.
    """
    st = _step_by_idx(then_idx)
    if st is None or not _ident_is_spec_case(st.ident, st.expr):
        return "", ""
    cv = _as_crate_result(then_valid_term)
    cid = st.ident
    idx = _idx_str(then_idx)
    block = (
        f"          let n{idx}_cv_eq : test_bit {cv} k ≡ cond ({cid}_b0_null {args}) false true =\n"
        f"            n{idx}_valid {nthen} {hactive} in\n"
        f"          let n{idx}_notnull : {cid}_b0_null {args} ≡ false =\n"
        f"            grind_qf only ({hv_then}, n{idx}_cv_eq) in\n"
        f"          let n{idx}_val_eq : {cid}_val {args} ≡ {cid}_b0_val {args} =\n"
        f"            rw (n{idx}_notnull) refl in\n"
    )
    return block, f"n{idx}_val_eq"


def _case_valid_tactic(step: NodeStep, calls: list[SimdCall], args: str) -> str:
    """Split on WHEN take-bits; close validity from child `n*_valid` and `_cv` lets."""
    takes, then_idxs, cond_idxs, else_idx = _case_branch_idxs(step)
    n_when = len(takes)
    nested_active_hyp = "hactive" if _nested_case(step) else None

    def nest(index: int) -> str:
        if index == n_when:
            else_valid_term = "0" if else_idx is None else "255"
            else_over = _over_tm(else_idx, args)
            for st in _proof_steps():
                if else_idx is not None and _node_idx(st.ident) == _idx_str(else_idx):
                    else_valid_term = _case_mask_term(st.tile.valid)
                    break
            skip_lets: list[str] = []
            skip_names: list[str] = []
            for j in range(n_when):
                sk = f"nv{j}_sk"
                cj = cond_idxs[j] if j < len(cond_idxs) else None
                skip_lets.append(
                    _spec_taken_let(
                        step, j, sk, f"nv{j}", False, args, "          ", cj, active_hyp=nested_active_hyp,
                    )
                )
                skip_names.append(sk)
            intro = "th"
            for sk in reversed(skip_names):
                intro = f"inr (inr ({sk}, {intro}))"
            skip_block = ("\n".join(skip_lets) + "\n") if skip_lets else ""
            hv_block, else_true, cv_eq, _bits_eq = _case_hv_else(
                step, else_valid_term, "          ", nested_active_hyp
            )
            else_leaf = _node_leaf(else_idx)
            nelse = (
                f"          let vnelse : ¬ {else_over} = λ th. nover ({intro}) in\n"
                if else_idx is not None and not else_leaf
                else ""
            )
            child = _child_valid_app(
                else_idx,
                None if else_leaf else "vnelse",
                else_true,
            )
            cv_rw = cv_eq or "bit_at_eq _ k"
            rw_list = _csv(
                cv_rw,
                *_cond_skip_rws(_case_cond_kind(step, valid=True), skip_names),
            )
            return (
                f"{skip_block}{nelse}{hv_block}"
                f"          rw ({rw_list}) ({child})"
            )
        t_fact, n_fact = f"tv{index}", f"nv{index}"
        then_idx = then_idxs[index] if index < len(then_idxs) else None
        cond_idx = cond_idxs[index] if index < len(cond_idxs) else None
        then_over = _over_tm(then_idx, args)
        then_valid_term = "255"
        for st in _proof_steps():
            if then_idx is not None and _node_idx(st.ident) == _idx_str(then_idx):
                then_valid_term = _case_mask_term(st.tile.valid)
                break
        tk = f"vtkhit{index}"
        nthen = f"vnthen{index}"
        skip_lets: list[str] = []
        skip_names: list[str] = []
        for j in range(index):
            sk = f"nv{j}_sk"
            cj = cond_idxs[j] if j < len(cond_idxs) else None
            skip_lets.append(
                _spec_taken_let(
                    step, j, sk, f"nv{j}", False, args, "          ", cj, active_hyp=nested_active_hyp,
                )
            )
            skip_names.append(sk)
        intro = "inr (inl (" + tk + ", th))"
        for sk in reversed(skip_names):
            intro = f"inr (inr ({sk}, {intro}))"
        skip_block = ("\n".join(skip_lets) + "\n") if skip_lets else ""
        cv_block, eq_facts, _bits_eq = _case_cv_chain(
            step, index, t_fact, then_valid_term, "          "
        )
        chain = _csv(*reversed(eq_facts)) if eq_facts else "bit_at_eq _ k"
        tk_let = _spec_taken_let(
            step, index, tk, t_fact, True, args, "          ", cond_idx
        )
        child = _child_valid_app(
            then_idx,
            None if _node_leaf(then_idx) else nthen,
            t_fact,
        )
        nthen_let = (
            ""
            if _node_leaf(then_idx) or then_idx is None
            else f"          let {nthen} : ¬ {then_over} = λ th. nover ({intro}) in\n"
        )
        # Reduce `cond (eN_b0_taken) (eN_b0_null) (eN_else_null)` with
        # `cond_false_b` / `cond_true_b` so skip/taken facts do not rewrite
        # `not (tile_bit …)` inside opaque child `eK_null` arguments.
        cond_kind = _case_cond_kind(step, valid=True)
        rw_list = _csv(
            chain,
            *_cond_skip_rws(cond_kind, skip_names),
            _cond_fact_rw(cond_kind, True, tk),
        )
        return (
            f"elim (bool_dec (test_bit known.{takes[index]}.result k)) [\n"
            f"        inl {t_fact} ↦\n"
            f"{skip_block}"
            f"{tk_let}\n"
            f"{nthen_let}"
            f"{cv_block}"
            f"          rw ({rw_list}) ({child})\n"
            f"      | inr {n_fact} ↦ {nest(index + 1)}\n"
            f"      ]"
        )

    if nested_active_hyp:
        if not takes:
            return f"λ nover hactive. grind_qf only (hk)"
        return f"λ nover hactive.\n      {nest(0)}"
    if not takes:
        return f"λ nover. grind_qf only (hk)"
    return f"λ nover.\n      {nest(0)}"


def _helper_call_lets(
    step: NodeStep,
    idx: str,
    calls: list[SimdCall],
    args: str,
    ovf_t: str,
    valid_t: str,
    active_t: str,
    over_tm: str,
    null_tm: str,
    val_eq: str,
    val_ty: str,
    valid_ty: str,
) -> str:
    """Apply a callee helper's post as the local ``n*_ovf/val/valid`` facts."""
    del valid_t, null_tm, val_eq
    call_i = None
    for i in step.call_idxs:
        if i < len(calls) and calls[i].fn == step.helper_fn:
            call_i = i
            break
    if call_i is None:
        call_i = step.call_idxs[0] if step.call_idxs else 0
    bundle = f"n{idx}_part"
    repr_ident = step.repr_ident or step.ident
    dag_hyps = []
    if repr_ident != step.ident:
        dag_hyps = [
            f"{step.ident}_over_of_{repr_ident} {args}",
            f"{repr_ident}_over_of_{step.ident} {args}",
            f"{step.ident}_val_of_{repr_ident} {args}",
            f"{step.ident}_null_of_{repr_ident} {args}",
        ]
    dag = (", " + ", ".join(dag_hyps)) if dag_hyps else ""
    return f"""    let {bundle} = h{call_i} k hk in
    let n{idx}_ovf :
      ((test_bit {ovf_t} k ≡ true) × (test_bit {active_t} k ≡ true) × ({over_tm}))
      ⊎ ((test_bit {ovf_t} k ≡ false) × ((test_bit {active_t} k ≡ false) ⊎ (¬ {over_tm}))) =
      grind_qf only ({bundle}.0{dag}, tile_bit_eq _ k) in
    let n{idx}_val : {val_ty} =
      grind_qf only ({bundle}.1{dag}, tile_bit_eq _ k, tile_lane_z _ k) in
    let n{idx}_valid : {valid_ty} =
      grind_qf only ({bundle}.2{dag}, tile_bit_eq _ k) in"""


def generate_tile8_proof(
    project: Project,
    used_posts: set[str] | None = None,
    extra_unfold: list[str] | None = None,
    part: TileEmit | None = None,
) -> str:
    """Bottom-up per-IR-node `let` steps; each `grind only` stays local. Zero assembly.

    F-038: `extra_unfold` is the full `all_expression_spec_names` list used
    only for the proofs-file import. It must not be copied onto this theorem's
    `unfolding` line or into per-node `grind only` — that re-opens every
    helper-root `eN_*` and recreates the eval_row expansion cliff.
    `used_posts` is recorded by lowering and MUST appear on this theorem's
    `unfolding` line (F-075: missing `v_cmp_eq_post` in compound queries).
    """
    del extra_unfold
    generate_eval_tile8.proof_project = project  # type: ignore[attr-defined]
    helper_prefix = ""
    if part is None:
        emits = list(getattr(generate_eval_tile8, "last_emits", []) or [])
        saved_ctx = getattr(generate_eval_tile8, "proof_ctx", None)
        parts: list[str] = []
        for emit in emits:
            if not emit.is_helper:
                continue
            generate_eval_tile8.proof_ctx = emit  # type: ignore[attr-defined]
            parts.append(
                generate_tile8_proof(
                    project,
                    used_posts=set(used_posts or ()) | set(emit.used_posts),
                    part=emit,
                )
            )
        generate_eval_tile8.proof_ctx = saved_ctx  # type: ignore[attr-defined]
        helper_prefix = ("\n".join(parts) + "\n") if parts else ""
    else:
        generate_eval_tile8.proof_ctx = part  # type: ignore[attr-defined]
    expr = part.root_expr if part is not None else project.outputs[0][1]
    fn_name = part.fn_name if part is not None else "eval_tile8"
    root_ident = part.root_ident if part is not None else "e0"
    is_helper = part is not None and part.is_helper
    calls = list(_proof_calls())
    steps: list[NodeStep] = list(_proof_steps())
    ensures, results, out_news = _call_terms(calls)
    args = _known_lane_args(project)
    # Unfold SIMD posts + eval_tile8_post. Per-node `e{i}_*` stay `abbrev`
    # (they compute in that node's goal). Root `e0_*` are unfoldable: unfold
    # them only for non-CASE kernels (small cone). CASE n0 uses abbrev `e0_b0_*`.
    # Use the spec node's shape, not the SIMD impl: a helper may be a CASE
    # whose spec ident is arith (`e3` vs `e3_b0`).
    root_spec_case = _ident_is_spec_case(root_ident, expr)
    case_overs = _all_case_over_names(steps)
    unfold_root = (
        {f"{root_ident}_null", f"{root_ident}_val", f"{root_ident}_over"}
        if not root_spec_case
        else set()
    )
    # CASE overflow is `unfoldable` (a nested `⊎`). `inl`/`inr` in a
    # branch closer typecheck only after `eN_b0_over` is opened, including
    # when the CASE sits inside a non-CASE `eval_tile8_part_i` helper.
    unfold_root = set(unfold_root) | case_overs
    unfold_root = unfold_root | {
        # A nested CASE node's own `eN_over` abbreviates `eN_b0_over`, which
        # its `n N_ovf` witness uses; the parent's ELSE coproduct names
        # `eN_over`, so open it where the two meet.
        f"{e.ident}_{suffix}"
        for e in steps
        if _nested_case(e) and _ident_is_spec_case(e.ident, e.expr)
        for suffix in ("null", "val", "over")
    }
    if project.overflow.wraps:
        # LEGACY arith `_quiet_ovf_tactic` opens a child's `eN_over` locally and
        # the witness `o` may be a nested arith coproduct; open every node's
        # `eN_over` so `grind_qf` can see through it (deep LEGACY compound).
        unfold_root = set(unfold_root) | {
            f"{e.ident}_over" for e in steps if isinstance(e.expr, Arith)
        }
    posts = " ".join(
        sorted(
            unfold_root
            | set(used_posts or ())
            | {
                f"{fn_name}_post" if is_helper else "eval_tile8_post",
                "tile_lane",
                "lane_z",
                "test_bit",
                "Fits",
                "fits_i32",
                "fits_i64",
                "wrapped",
                "replicate",
            }
        )
    )
    h_lets = [f"  let h{i} = {src} in" for i, src in enumerate(ensures)]
    h_block = "\n".join(h_lets) + ("\n" if h_lets else "")
    node_lets: list[str] = []
    for step in steps:
        idx = _node_idx(step.ident)
        ovf_t = _crate_nat(step.tile.ovf, project, calls, results)
        valid_t = _crate_nat(step.tile.valid, project, calls, results)
        active_t = _crate_nat(step.active, project, calls, results)
        ovf_hyps = _node_hyps(step, calls, "ovf")
        val_hyps = _node_hyps(step, calls, "val")
        valid_hyps = _node_hyps(step, calls, "valid")
        spec_id = _helper_spec_id(step.ident, step.expr)
        spec_case = _ident_is_spec_case(step.ident, step.expr)
        if isinstance(step.expr, Literal) and step.expr.dtype is not DataType.BOOL:
            lit_v = int(step.expr.value) if step.expr.value is not None else 0
            z_lit = antt_int(lit_v)
            val_eq = f"({spec_id}_val {args}) ≡ {z_lit}"
        elif step.tile.is_bool:
            bits_t = _crate_nat(step.tile.bits or "0u8", project, calls, results)
            val_eq = f"tile_bit {bits_t} k ≡ ({spec_id}_val {args})"
        else:
            vals_t = _step_vals_crate(step, project, calls, out_news)
            val_eq = f"tile_lane {vals_t} k ≡ ({spec_id}_val {args})"
        over_tm = f"{spec_id}_over {args}"
        null_tm = f"{spec_id}_null {args}"
        leaf = isinstance(step.expr, (Column, Literal, CastNull))
        if leaf:
            val_ty = val_eq
            valid_ty = (
                f"test_bit {valid_t} k ≡ cond ({null_tm}) false true"
            )
        else:
            val_ty = (
                f"(¬ {over_tm}) → (test_bit {valid_t} k ≡ true) → {val_eq}"
            )
            valid_ty = (
                f"(¬ {over_tm}) → "
                f"(test_bit {valid_t} k ≡ cond ({null_tm}) false true)"
            )
            if _gated_valid(step):
                # Nested CASE, and any parent that must apply a gated child's
                # `n*_valid`, write `_cv` only on the active mask. Inactive
                # lanes read `_cv` = 0 whatever the spec says, so the lemma
                # is stated on active lanes only.
                valid_ty = (
                    f"(¬ {over_tm}) → (test_bit {active_t} k ≡ true) → "
                    f"(test_bit {valid_t} k ≡ cond ({null_tm}) false true)"
                )
        if step.helper_fn:
            node_lets.append(
                _helper_call_lets(
                    step,
                    idx,
                    calls,
                    args,
                    ovf_t,
                    valid_t,
                    active_t,
                    over_tm,
                    null_tm,
                    val_eq,
                    val_ty,
                    valid_ty,
                )
            )
            continue
        ovf_posts = _kind_posts(step, calls, "ovf")
        val_posts = _kind_posts(step, calls, "val")
        valid_posts = _kind_posts(step, calls, "valid")
        arith_ovf = _arith_ovf_tactic(step, calls, results, ovf_t, active_t, args)
        spec_over = [] if leaf else [f"{spec_id}_over"]
        spec_val = [] if leaf else [f"{spec_id}_val", f"{spec_id}_null"]
        if isinstance(step.expr, (And, Or)):
            spec_val.append(f"{spec_id}_skip")
        if ovf_t == "0" and isinstance(step.expr, (Column, Literal, CastNull)):
            ovf_tactic = f"zero_ovf {active_t} k hk"
        elif arith_ovf is not None:
            ovf_tactic = arith_ovf
        elif spec_case:
            ovf_tactic = _case_ovf_tactic(step, calls, ovf_t, active_t, args)
        elif isinstance(step.expr, CaseWhen):
            # SIMD CASE at a non-CASE spec ident: do not name undeclared
            # `eN_b0_*`. Close against the declared `eN_*` with local grind.
            unfold_ovf = _unfold_local(ovf_posts + spec_over)
            ovf_tactic = f"{unfold_ovf}grind only ({ovf_hyps})"
        elif ovf_t == "0" and isinstance(step.expr, Arith):
            # LEGACY arith: the spec overflow is ⊥, refuted by the zero mask.
            ovf_tactic = _quiet_ovf_tactic(step, args)
        elif isinstance(step.expr, (And, Or, Compare, Arith)):
            ovf_tactic = _gated_right_ovf_tactic(
                step, calls, ovf_t, active_t, args
            )
        elif isinstance(step.expr, (Not, IsNull, IsNotNull)):
            ovf_tactic = _unary_ovf_tactic(step, ovf_t)
        elif ovf_t == "0":
            ovf_tactic = _quiet_ovf_tactic(step, args)
        else:
            unfold_ovf = _unfold_local(ovf_posts + spec_over)
            ovf_tactic = f"{unfold_ovf}grind only ({ovf_hyps})"
        if spec_case:
            # Do not unfold `v_select_post` into the whole n0_* body: each
            # closer already `rw`s the 1–2 local `h{i} k hk` projections.
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _case_val_tactic(step, calls, args)
            valid_tactic = _case_valid_tactic(step, calls, args)
        elif isinstance(step.expr, CaseWhen):
            unfold_val = _unfold_local(val_posts + spec_val)
            unfold_valid = _unfold_local(valid_posts + spec_val)
            val_tactic = f"grind only ({val_hyps})"
            valid_tactic = f"grind only ({valid_hyps})"
        elif isinstance(step.expr, (And, Or)):
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _logic_val_tactic(step, calls, args)
            valid_tactic = _logic_valid_tactic(step, calls, args)
        elif isinstance(step.expr, Compare):
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _compare_val_tactic(step, calls, args)
            valid_tactic = _compare_valid_tactic(step, args)
        elif isinstance(step.expr, Not):
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _not_val_tactic(step, calls, args)
            valid_tactic = _not_valid_tactic(step, calls, args)
        elif isinstance(step.expr, (IsNull, IsNotNull)):
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _isnull_val_tactic(step, args)
            valid_tactic = _isnull_valid_tactic(step)
        elif isinstance(step.expr, Arith) and step.child_idents:
            unfold_val = ""
            unfold_valid = ""
            val_tactic = _arith_val_tactic(step, calls, args)
            valid_tactic = _arith_valid_tactic(step, args)
        else:
            unfold_val = _unfold_local(val_posts + spec_val)
            unfold_valid = _unfold_local(valid_posts + spec_val)
            val_tactic = f"grind only ({val_hyps})"
            valid_tactic = f"grind only ({valid_hyps})"
        node_lets.append(
            f"""    let n{idx}_ovf :
      ((test_bit {ovf_t} k ≡ true) × (test_bit {active_t} k ≡ true) × ({over_tm}))
      ⊎ ((test_bit {ovf_t} k ≡ false) × ((test_bit {active_t} k ≡ false) ⊎ (¬ {over_tm}))) =
      {ovf_tactic} in
    let n{idx}_val : {val_ty} =
      {unfold_val}{val_tactic} in
    let n{idx}_valid : {valid_ty} =
      {unfold_valid}{valid_tactic} in"""
        )
    node_block = "\n".join(node_lets) + ("\n" if node_lets else "")
    ovf_name = part.ovf if part is not None else getattr(generate_eval_tile8, "last_ovf", None)
    last_lets = list(
        part.lets if part is not None else getattr(generate_eval_tile8, "last_lets", []) or []
    )
    ovf_term = None
    if ovf_name:
        for call, result_term in zip(calls, results):
            if call.result == ovf_name:
                ovf_term = result_term
                break
        if ovf_term is None and ovf_name in last_lets:
            ovf_term = f"known.{ovf_name}.result"
        if ovf_term is None:
            ovf_term = _crate_nat(ovf_name, project, calls, results)
    sel_idxs = [i for i, c in enumerate(calls) if c.post == "v_select_post"]
    final_sel = [f"h{i} k hk" for i in sel_idxs[-1:]] if sel_idxs else []
    root_idx = _node_idx(root_ident)
    root_facts = [f"n{root_idx}_ovf", f"n{root_idx}_val", f"n{root_idx}_valid"]
    case_bridges = []
    if isinstance(expr, CaseWhen):
        case_bridges = [
            f"e0_over_of_b0 {args}",
            f"e0_b0_of_over {args}",
            f"e0_null_b0 {args}",
            f"e0_val_b0 {args}",
        ]
    width_close: list[str] = []
    if sel_idxs:
        width_close.append("zero_lane")
        overflow = getattr(expr, "overflow", None) or project.overflow
        if expr.dtype is DataType.INT32:
            width_close.append(
                "wrapped_fits32"
                if overflow.wraps
                else "fits32_yes"
            )
        elif expr.dtype is DataType.INT64:
            width_close.append(
                "wrapped_fits64"
                if overflow.wraps
                else "fits64_yes"
            )
    close_hyps = ", ".join(
        [
            "hk",
            "zero-test_bit k",
            "test_bit-two-pow-sub-one 8 k",
            *width_close,
            *root_facts,
            *final_sel,
            *case_bridges,
        ]
    )
    close_unfold = "unfold v_select_post in\n    " if sel_idxs else ""
    bits_mask = None
    for name in reversed(last_lets):
        if name.endswith("_bits"):
            bits_mask = name
            break
    valid_name = part.valid if part is not None else getattr(generate_eval_tile8, "last_valid", None)
    valid_t = (
        _crate_nat(valid_name, project, calls, results)
        if valid_name
        else "255"
    )
    val_out_let = ""
    if expr.dtype is DataType.BOOL and bits_mask is not None:
        spec_id = _helper_spec_id(root_ident, expr)
        root_leaf = any(
            _node_idx(step.ident) == root_idx
            and isinstance(step.expr, (Column, Literal, CastNull))
            for step in steps
        )
        veq_app = (
            f"n{root_idx}_val"
            if root_leaf
            else f"n{root_idx}_val nover hvt"
        )
        # Wrap `_bits = node_bits & valid` is the post's `out_bits`. `n*_val`
        # names the unmasked node crate (`v_kleene_or-sN_or.result.0` / CASE
        # `_bits`). Bridge here so decomposed Kleene-OR helpers and the
        # composing `eval_tile8` closer talk about the same crate.
        val_out_let = (
            f"    let n{root_idx}_val_out : "
            f"(¬ ({spec_id}_over {args})) → "
            f"(test_bit {valid_t} k ≡ true) → "
            f"tile_bit known.{bits_mask}.result k ≡ ({spec_id}_val {args}) =\n"
            f"      λ nover hvt.\n"
            f"        let veq = {veq_app} in\n"
            f"        rw (tile_bit_eq _ k, known.{bits_mask}.is, test_bit-bit_and _ _ k) "
            f"(grind_qf only (veq, hvt, tile_bit_eq _ k)) in\n"
        )
    ovf_out_let = ""
    ovf_fact = f"n{root_idx}_ovf"
    root_step = next((s for s in steps if _node_idx(s.ident) == root_idx), None)
    inner_ovf_t = (
        _crate_nat(root_step.tile.ovf, project, calls, results)
        if root_step is not None
        else ovf_term
    )
    inner_active_t = (
        _crate_nat(root_step.active, project, calls, results)
        if root_step is not None
        else "255"
    )
    if (
        ovf_term is not None
        and inner_ovf_t
        and inner_ovf_t != ovf_term
        and ovf_name
        and ovf_name in last_lets
    ):
        # `_finish_tile_root` wraps a nested helper's unbound overflow
        # projection (`s0_part.1` INT / `s0_part.2` BOOL) as
        # `sN_ret_ovf = inner | 0u8`. The helper post's `out_ovf` is
        # that wrap crate; `n*_ovf` is still the inner projection.
        spec_id = _helper_spec_id(root_ident, expr)
        over_tm = f"{spec_id}_over {args}"
        ovf_out_let = (
            f"    let n{root_idx}_ovf_out :\n"
            f"      ((test_bit {ovf_term} k ≡ true) × (test_bit {inner_active_t} k ≡ true) × ({over_tm}))\n"
            f"      ⊎ ((test_bit {ovf_term} k ≡ false) × ((test_bit {inner_active_t} k ≡ false) ⊎ (¬ {over_tm}))) =\n"
            f"      let wrap_bit : test_bit {inner_ovf_t} k ≡ test_bit {ovf_term} k =\n"
            f"        rw (known.{ovf_name}.is, test_bit-bit_or _ _ k, zero-test_bit k) "
            f"(grind_qf only (hk)) in\n"
            f"      rw (sym wrap_bit) n{root_idx}_ovf in\n"
        )
        ovf_fact = f"n{root_idx}_ovf_out"
        close_hyps = close_hyps.replace(root_facts[0], ovf_fact, 1)
    if is_helper:
        if expr.dtype is DataType.BOOL and bits_mask is not None:
            body = f"""{h_block}  λ k hk.
{node_block}{val_out_let}{ovf_out_let}
    ({ovf_fact}, n{root_idx}_val_out, {root_facts[2]})"""
        else:
            body = f"""{h_block}  λ k hk.
{node_block}{ovf_out_let}    ({ovf_fact}, {root_facts[1]}, {root_facts[2]})"""
    elif ovf_term is None:
        body = f"""{h_block}  λ k hk.
{node_block}    {close_unfold}grind only ({close_hyps})"""
    elif expr.dtype is DataType.BOOL and bits_mask is not None:
        # out_bits = root.bits & root.valid; n0_val talks about unmasked bits.
        # CASE `n0_ovf` is stated on `e0_b0_over`; the postcondition wants
        # `¬ e0_over`. Convert with `e0_b0_of_over` and keep `n_b0` for
        # `n0_val` / `n0_valid`, which still expect `¬ e0_b0_over`.
        if isinstance(expr, CaseWhen):
            # `n0_*` are stated on `e0_b0_*`. The postcondition wants
            # `e0_over` / `e0_null` / `e0_val`. Convert with the CASE
            # bridges: `e0_b0_of_over`, `e0_null_b0`, `e0_val_b0`.
            nover_lets = (
                f"        let n_b0 : ¬ (e0_b0_over {args}) =\n"
                f"          elim lmiss.1 [\n"
                f"            inl na ↦ absurd (grind_qf only (na, hk, test_bit-two-pow-sub-one 8 k))\n"
                f"          | inr n ↦ n\n"
                f"          ] in\n"
                f"        let nover : ¬ (e0_over {args}) =\n"
                f"          λ h. n_b0 (e0_b0_of_over {args} h) in\n"
                f"        let hv_b0 = n0_valid n_b0 in\n"
                f"        let hv : test_bit {valid_t} k ≡ cond (e0_null {args}) false true =\n"
                f"          rw (e0_null_b0 {args}) hv_b0 in\n"
            )
            hvt_lets = (
                f"            let veq = n0_val_out n_b0 hvt in\n"
                f"            let notnull : e0_b0_null {args} ≡ false =\n"
                f"              grind_qf only (hvt, hv_b0) in\n"
                f"            let val_eq : e0_val {args} ≡ e0_b0_val {args} =\n"
                f"              rw (e0_val_b0 {args}, notnull) refl in\n"
                f"            let masked : tile_bit known.{bits_mask}.result k ≡ (e0_val {args}) =\n"
                f"              rw (val_eq) veq in\n"
            )
        else:
            nover_lets = (
                f"        let nover : ¬ (e0_over {args}) =\n"
                f"          elim lmiss.1 [\n"
                f"            inl na ↦ absurd (grind_qf only (na, hk, test_bit-two-pow-sub-one 8 k))\n"
                f"          | inr n ↦ n\n"
                f"          ] in\n"
                f"        let hv = n0_valid nover in\n"
            )
            hvt_lets = (
                f"            let masked = n0_val_out nover hvt in\n"
            )
        bool_miss = (
            f"elim {ovf_fact} [\n"
            f"        inl lhit ↦ absurd (grind_qf only (lhit.0, miss))\n"
            f"      | inr lmiss ↦\n"
            f"{nover_lets}"
            f"        elim (bool_dec (test_bit {valid_t} k)) [\n"
            f"          inl hvt ↦\n"
            f"{hvt_lets}"
            f"            (miss, nover, hv, masked)\n"
            f"        | inr hvf ↦\n"
            f"            let hn : (e0_null {args}) ≡ true =\n"
            f"              grind_qf only (hv, hvf) in\n"
            f"            let z : (e0_val {args}) ≡ false =\n"
            f"              e0_val_of_null {args} hn in\n"
            f"            let masked_off : tile_bit known.{bits_mask}.result k ≡ false =\n"
            f"              rw (tile_bit_eq _ k, known.{bits_mask}.is, test_bit-bit_and _ _ k) "
            f"(grind_qf only (hvf, tile_bit_eq _ k)) in\n"
            f"            (miss, nover, hv, grind_qf only (masked_off, z))\n"
            f"        ]\n"
            f"      ]"
        )
        over_wit = (
            f"e0_over_of_b0 {args} lhit.2"
            if isinstance(expr, CaseWhen)
            else "lhit.2"
        )
        bool_hit = (
            f"elim {ovf_fact} [\n"
            f"        inl lhit ↦ (hit, {over_wit})\n"
            f"      | inr lmiss ↦ absurd (grind_qf only (lmiss.0, hit))\n"
            f"      ]"
        )
        body = f"""{h_block}  λ k hk.
{node_block}{val_out_let}{ovf_out_let}    let ovf_bit : (test_bit {ovf_term} k ≡ true) ⊎ (test_bit {ovf_term} k ≡ false) =
      bool_dec (test_bit {ovf_term} k) in
    elim ovf_bit [
      inl hit ↦ inl ({bool_hit})
    | inr miss ↦ inr ({bool_miss})
    ]"""
    else:
        over_wit = (
            f"e0_over_of_b0 {args} lhit.2"
            if isinstance(expr, CaseWhen)
            else "lhit.2"
        )
        int_hit = (
            f"elim {ovf_fact} [\n"
            f"        inl lhit ↦ (hit, {over_wit})\n"
            f"      | inr lmiss ↦ absurd (grind_qf only (lmiss.0, hit))\n"
            f"      ]"
        )
        body = f"""{h_block}  λ k hk.
{node_block}{ovf_out_let}    let ovf_bit : (test_bit {ovf_term} k ≡ true) ⊎ (test_bit {ovf_term} k ≡ false) =
      bool_dec (test_bit {ovf_term} k) in
    elim ovf_bit [
      inl hit ↦ inl ({int_hit})
    | inr miss ↦ inr ({close_unfold}grind only (miss, {close_hyps}))
    ]"""
    shared = f"""lt256_255 : 255 < 256
lt256_255 = grind

lt256_0 : 0 < 256
lt256_0 = grind

bit_and_lt256 : (x y : ℕ) → y < 256 → bit_and x y < 256
bit_and_lt256 x y hy = grind (bit_and-le_right)

bit_or_lt256 : (x y : ℕ) → x < 256 → y < 256 → bit_or x y < 256
bit_or_lt256 x y hx hy = bit_or-lt-two-pow 8 x y hx hy

sub255_lt256 : (x : ℕ) → x < 256 → (255 - x) < 256
sub255_lt256 x hx = grind

bit_not8_law : (x k : ℕ) → x < 256 → k < 8 → test_bit (255 - x) k ≡ not (test_bit x k)
bit_not8_law x k hx hk =
    rw (sym (bit_not_of_lt 8 x hx)) (simp (test_bit-bit_not) grind_qf)

fits32_yes : (x : ℤ) → Fits 32 x → fits_i32 x ≡ true
unfolding Fits fits_i32
fits32_yes x h = grind

fits32_no : (x : ℤ) → ¬ Fits 32 x → fits_i32 x ≡ false
unfolding Fits fits_i32
fits32_no x h = grind

fits32_of_true : (x : ℤ) → fits_i32 x ≡ true → Fits 32 x
unfolding Fits fits_i32
fits32_of_true x h = grind

fits32_of_false : (x : ℤ) → fits_i32 x ≡ false → ¬ Fits 32 x
unfolding Fits fits_i32
fits32_of_false x h = grind

fits64_yes : (x : ℤ) → Fits 64 x → fits_i64 x ≡ true
unfolding Fits fits_i64
fits64_yes x h = grind

fits64_no : (x : ℤ) → ¬ Fits 64 x → fits_i64 x ≡ false
unfolding Fits fits_i64
fits64_no x h = grind

fits64_of_true : (x : ℤ) → fits_i64 x ≡ true → Fits 64 x
unfolding Fits fits_i64
fits64_of_true x h = grind

fits64_of_false : (x : ℤ) → fits_i64 x ≡ false → ¬ Fits 64 x
unfolding Fits fits_i64
fits64_of_false x h = grind

bit_at_eq : (m k : ℕ) → bit_at m k ≡ test_bit m k
unfolding bit_at
bit_at_eq m k = refl

tile_lane_z : (xs : List ℤ) (k : ℕ) → tile_lane xs k ≡ lane_z xs k
unfolding tile_lane lane_z
tile_lane_z xs k = refl

tile_bit_eq : (m k : ℕ) → tile_bit m k ≡ test_bit m k
unfolding tile_bit
tile_bit_eq m k = refl

cond_false_z : (b : Bool) (t e : ℤ) → b ≡ false → cond b t e ≡ e
cond_false_z b t e h = rw (h) refl

cond_false_b : (b : Bool) (t e : Bool) → b ≡ false → cond b t e ≡ e
cond_false_b b t e h = rw (h) refl

cond_true_z : (b : Bool) (t e : ℤ) → b ≡ true → cond b t e ≡ t
cond_true_z b t e h = rw (h) refl

cond_true_b : (b : Bool) (t e : Bool) → b ≡ true → cond b t e ≡ t
cond_true_b b t e h = rw (h) refl

taken_clears : (x k : ℕ) → k < 8 → test_bit x k ≡ true → test_bit (255 - x) k ≡ false
taken_clears x k hk hx =
  elim (bool_dec (ltb x 256)) [
    inl hlt ↦
      let lt : x < 256 = grind only (hlt) in
      grind_qf only (bit_not8_law x k lt hk, hx)
  | inr hge ↦ grind only (hx, hge, hk, zero-test_bit k)
  ]

taken_sets : (x k : ℕ) → k < 8 → x < 256 → test_bit x k ≡ false → test_bit (255 - x) k ≡ true
taken_sets x k hk hlt hx = grind_qf only (bit_not8_law x k hlt hk, hx)

zero_ovf : (active : ℕ) (k : ℕ) → k < 8 →
    ((test_bit 0 k ≡ true) × (test_bit active k ≡ true) × ⊥)
    ⊎ ((test_bit 0 k ≡ false) × ((test_bit active k ≡ false) ⊎ (¬ ⊥)))
zero_ovf active k hk = inr (zero-test_bit k, inr (λ p. p))

checked_ovf32 :
    (raw active : ℕ) (k : ℕ) → k < 8 →
    (ln rn : Bool) (sum : ℤ) →
    (test_bit raw k ≡ ((not ln && not rn && test_bit active k) && not (fits_i32 sum))) →
    ((test_bit raw k ≡ true) × (test_bit active k ≡ true) ×
        (⊥ ⊎ ((ln ≡ false) × (⊥ ⊎ ((rn ≡ false) × ¬ Fits 32 sum)))))
    ⊎ ((test_bit raw k ≡ false) × ((test_bit active k ≡ false) ⊎
        ¬ (⊥ ⊎ ((ln ≡ false) × (⊥ ⊎ ((rn ≡ false) × ¬ Fits 32 sum))))))
checked_ovf32 raw active k hk ln rn sum h =
  elim (bool_dec (test_bit active k)) [
    inl ha ↦
      elim (bool_dec ln) [
        inl hln ↦ inr (grind_qf only (h, ha, hln), inr (λ o. grind_qf only (o, hln)))
      | inr nln ↦
          elim (bool_dec rn) [
            inl hrn ↦ inr (grind_qf only (h, ha, nln, hrn), inr (λ o. grind_qf only (o, hrn)))
          | inr nrn ↦
              elim (bool_dec (fits_i32 sum)) [
                inl hf ↦ inr (grind_qf only (h, ha, nln, nrn, hf), inr (λ o. absurd (grind_qf only (o, nln, nrn, hf, fits32_of_true sum hf))))
              | inr nf ↦ inl (grind_qf only (h, ha, nln, nrn, nf), ha, inr (nln, inr (nrn, fits32_of_false sum nf)))
              ]
          ]
      ]
  | inr na ↦ inr (grind_qf only (h, na), inl na)
  ]

checked_ovf64 :
    (raw active : ℕ) (k : ℕ) → k < 8 →
    (ln rn : Bool) (sum : ℤ) →
    (test_bit raw k ≡ ((not ln && not rn && test_bit active k) && not (fits_i64 sum))) →
    ((test_bit raw k ≡ true) × (test_bit active k ≡ true) ×
        (⊥ ⊎ ((ln ≡ false) × (⊥ ⊎ ((rn ≡ false) × ¬ Fits 64 sum)))))
    ⊎ ((test_bit raw k ≡ false) × ((test_bit active k ≡ false) ⊎
        ¬ (⊥ ⊎ ((ln ≡ false) × (⊥ ⊎ ((rn ≡ false) × ¬ Fits 64 sum))))))
checked_ovf64 raw active k hk ln rn sum h =
  elim (bool_dec (test_bit active k)) [
    inl ha ↦
      elim (bool_dec ln) [
        inl hln ↦ inr (grind_qf only (h, ha, hln), inr (λ o. grind_qf only (o, hln)))
      | inr nln ↦
          elim (bool_dec rn) [
            inl hrn ↦ inr (grind_qf only (h, ha, nln, hrn), inr (λ o. grind_qf only (o, hrn)))
          | inr nrn ↦
              elim (bool_dec (fits_i64 sum)) [
                inl hf ↦ inr (grind_qf only (h, ha, nln, nrn, hf), inr (λ o. absurd (grind_qf only (o, nln, nrn, hf, fits64_of_true sum hf))))
              | inr nf ↦ inl (grind_qf only (h, ha, nln, nrn, nf), ha, inr (nln, inr (nrn, fits64_of_false sum nf)))
              ]
          ]
      ]
  | inr na ↦ inr (grind_qf only (h, na), inl na)
  ]

zero_lane : (k : ℕ) → k < 8 → lane_z (replicate 8 (pos 0)) k ≡ pos 0
unfolding lane_z
zero_lane k hk = get_or-replicate (pos 0) (pos 0) 8 hk

lit8 : (x : ℤ) → (k : ℕ) → k < 8 → lane_z (x ∷ x ∷ x ∷ x ∷ x ∷ x ∷ x ∷ x ∷ []) k ≡ x
unfolding lane_z
lit8 x = by_lane8 refl refl refl refl refl refl refl refl

wrapped_fits32 : (x : ℤ) → Fits 32 x → wrapped 32 x ≡ x
unfolding Fits wrapped
wrapped_fits32 x h = grind

wrapped_fits64 : (x : ℤ) → Fits 64 x → wrapped 64 x ≡ x
unfolding Fits wrapped
wrapped_fits64 x h = grind

"""
    theorem = f"""pub {fn_name}-returns {{𝓁}} : {fn_name}-returns-goal {{𝓁}}
unfolding {posts}
{fn_name}-returns known =
{body}

"""
    if is_helper:
        # Helper theorems are emitted after the shared lemmas so `zero_ovf`
        # (and `lit8` / `fits32_*` / `checked_ovf*`) are already in scope.
        return theorem
    case_bridges = (
        _case_e0_bridges(project) if isinstance(expr, CaseWhen) else ""
    )
    return shared + helper_prefix + case_bridges + theorem


def _emit_simd_part_call(low: Lowering, node: TNode, gate: str) -> Tile:
    """Call a coarse SIMD helper instead of inlining its cone."""
    fn = low.helper_fn_of.get(node.index)
    if not fn:
        raise RuntimeError(f"missing SIMD helper name for e{node.index}")
    repr_ident = low.repr_ident_of.get(node.index) or low.ident_of(node)
    call_start, let_start = len(low.calls), len(low.lines)
    args = _tile_col_args(low.project)
    col_args = f"{args}, {gate}" if args else gate
    if node.expr.dtype is DataType.BOOL:
        pair = low.temp("_part")
        low.note(fn, f"{fn}_post", result=pair)
        low.add(f"    let {pair} = {fn}({col_args});")
        tile = Tile(
            dtype=DataType.BOOL,
            bits=f"{pair}.1",
            valid=f"{pair}.0",
            ovf=f"{pair}.2",
        )
    else:
        ty = "i32" if node.expr.dtype is DataType.INT32 else "i64"
        out = low.temp("_part_out")
        pair = low.temp("_part")
        low.add(f"    let mut {out}: [{ty}; 8] = [0; 8];")
        low.note(fn, f"{fn}_post", result=pair, mut_out=True)
        low.add(f"    let {pair} = {fn}(&mut {out}, {col_args});")
        tile = Tile(dtype=node.expr.dtype, vals=out, valid=f"{pair}.0", ovf=f"{pair}.1")
    low.record(
        node,
        tile,
        tuple(low.ident_of(child) for child in node.children),
        call_start,
        let_start,
        gate,
        helper_fn=fn,
        repr_ident=repr_ident,
    )
    return tile


def _emit(low: Lowering, node: TNode, gate: str) -> Tile:
    if (
        low.simd_helpers
        and node.index in low.simd_helpers
        and node.index != low.current_root
    ):
        return _emit_simd_part_call(low, node, gate)
    expr = node.expr
    kids = node.children
    child_idents = tuple(low.ident_of(child) for child in kids)
    if isinstance(expr, Column):
        tile = _emit_column(low, expr)
        low.record(node, tile, (), len(low.calls), len(low.lines), gate)
        return tile
    if isinstance(expr, Literal):
        call_start, let_start = len(low.calls), len(low.lines)
        tile = _emit_literal(low, expr)
        low.record(node, tile, (), call_start, let_start, gate)
        return tile
    if isinstance(expr, IsNull):
        child = _emit(low, kids[0], gate)
        call_start, let_start = len(low.calls), len(low.lines)
        bits = low.temp("_isnull")
        low.add(f"    let {bits} = !{child.valid};")
        tile = Tile(dtype=DataType.BOOL, bits=bits, valid=ALL_VALID, ovf=child.ovf)
        low.record(node, tile, child_idents, call_start, let_start, gate)
        return tile
    if isinstance(expr, IsNotNull):
        child = _emit(low, kids[0], gate)
        tile = Tile(
            dtype=DataType.BOOL, bits=child.valid, valid=ALL_VALID, ovf=child.ovf
        )
        low.record(node, tile, child_idents, len(low.calls), len(low.lines), gate)
        return tile
    if isinstance(expr, Not):
        child = _emit(low, kids[0], gate)
        call_start, let_start = len(low.calls), len(low.lines)
        pair = low.temp("_not")
        low.note("v_kleene_not", "v_kleene_not_post", result=pair)
        low.add(
            f"    let {pair} = rattle_simd_lib::v_kleene_not({child.bits}, {child.valid});"
        )
        tile = Tile(
            dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=child.ovf
        )
        low.record(node, tile, child_idents, call_start, let_start, gate)
        return tile
    if isinstance(expr, And):
        return _emit_and(low, node, gate)
    if isinstance(expr, Or):
        return _emit_or(low, node, gate)
    if isinstance(expr, Compare):
        return _emit_compare(low, node, gate)
    if isinstance(expr, Arith):
        return _emit_arith(low, node, gate)
    if isinstance(expr, CaseWhen):
        return _emit_case(low, node, gate)
    raise _Unsupported(expr)


def _emit_column(low: Lowering, expr: Column) -> Tile:
    field = low.project.inputs[expr.index]
    ident = col_ident(expr.index)
    if field.dtype is DataType.BOOL:
        return Tile(
            dtype=DataType.BOOL,
            bits=f"{ident}_bits",
            valid=f"{ident}_valid",
            ovf="0u8",
        )
    return Tile(
        dtype=field.dtype,
        vals=ident,
        valid=f"{ident}_valid",
        ovf="0u8",
    )


def _emit_literal(low: Lowering, expr: Literal) -> Tile:
    if expr.dtype is DataType.BOOL:
        if expr.value is None:
            return Tile(dtype=DataType.BOOL, bits="0u8", valid="0u8", ovf="0u8")
        bits = ALL_VALID if expr.value else "0u8"
        return Tile(dtype=DataType.BOOL, bits=bits, valid=ALL_VALID, ovf="0u8")
    ty = "i32" if expr.dtype is DataType.INT32 else "i64"
    name = low.temp("_lit")
    if expr.value is None:
        low.add(f"    let {name}: [{ty}; 8] = [0; 8];")
        return Tile(dtype=expr.dtype, vals=name, valid="0u8", ovf="0u8")
    lit = _int_lit(int(expr.value), expr.dtype)
    vals = ", ".join([lit] * K)
    low.add(f"    let {name}: [{ty}; 8] = [{vals}];")
    return Tile(dtype=expr.dtype, vals=name, valid=ALL_VALID, ovf="0u8")


def _gate_ovf(low: Lowering, ovf: str, mask: str) -> str:
    """`tile_effective_overflow(ovf, mask)` = `ovf & mask` (EXT-04 / F-046)."""
    if ovf in ("0u8", "0"):
        return ovf
    name = low.temp("_govf")
    low.note("tile_effective_overflow", "tile_effective_overflow_post", result=name)
    low.add(
        f"    let {name} = rattle_simd_lib::tile_effective_overflow({ovf}, {mask});"
    )
    return name


def _right_active(low: Lowering, active: str, left: Tile) -> str:
    """F-046: `right_active = active & left_valid` for a binary op's right child."""
    name = low.temp("_right_active")
    if EXT05_GATE_RIGHT_ON_LEFT_VALID:
        low.add(f"    let {name} = {active} & {left.valid};")
    else:
        low.add(f"    let {name} = {active};")
    return name


def _or_ovf(low: Lowering, *parts: str) -> str:
    """Binary-fold overflow masks so each `let` is one `bit_or` (one `rw`)."""
    live = [p for p in parts if p not in ("0u8", "0")]
    if not live:
        return "0u8"
    acc = live[0]
    for part in live[1:]:
        name = low.temp("_ovf")
        low.add(f"    let {name} = {acc} | {part};")
        acc = name
    return acc


def _emit_and(low: Lowering, node: TNode, gate: str) -> Tile:
    expr = node.expr
    assert isinstance(expr, And)
    left = _emit(low, node.children[0], gate)
    call_start, let_start = len(low.calls), len(low.lines)
    # Skip right overflow when left is known FALSE (valid=1 and bits=0).
    live = low.temp("_and_live")
    low.add(f"    let {live} = {gate} & ((255u8 - {left.valid}) | {left.bits});")
    right = _emit(low, node.children[1], live)
    pair = low.temp("_and")
    low.note("v_kleene_and", "v_kleene_and_post", result=pair)
    low.add(
        f"    let {pair} = rattle_simd_lib::v_kleene_and("
        f"{left.bits}, {left.valid}, {right.bits}, {right.valid});"
    )
    right_ovf = _gate_ovf(low, right.ovf, live)
    ovf = _or_ovf(low, left.ovf, right_ovf)
    tile = Tile(dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=ovf)
    low.record(
        node,
        tile,
        (low.ident_of(node.children[0]), low.ident_of(node.children[1])),
        call_start,
        let_start,
        gate,
    )
    return tile


def _emit_or(low: Lowering, node: TNode, gate: str) -> Tile:
    expr = node.expr
    assert isinstance(expr, Or)
    left = _emit(low, node.children[0], gate)
    call_start, let_start = len(low.calls), len(low.lines)
    live = low.temp("_or_live")
    low.add(f"    let {live} = {gate} & ((255u8 - {left.valid}) | (255u8 - {left.bits}));")
    right = _emit(low, node.children[1], live)
    pair = low.temp("_or")
    low.note("v_kleene_or", "v_kleene_or_post", result=pair)
    low.add(
        f"    let {pair} = rattle_simd_lib::v_kleene_or("
        f"{left.bits}, {left.valid}, {right.bits}, {right.valid});"
    )
    right_ovf = _gate_ovf(low, right.ovf, live)
    ovf = _or_ovf(low, left.ovf, right_ovf)
    tile = Tile(dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=ovf)
    low.record(
        node,
        tile,
        (low.ident_of(node.children[0]), low.ident_of(node.children[1])),
        call_start,
        let_start,
        gate,
    )
    return tile


def _emit_compare(low: Lowering, node: TNode, gate: str) -> Tile:
    expr = node.expr
    assert isinstance(expr, Compare)
    left = _emit(low, node.children[0], gate)
    call_start, let_start = len(low.calls), len(low.lines)
    right_active = _right_active(low, gate, left)
    right = _emit(low, node.children[1], right_active)
    dtype = expr.left.dtype
    bits = low.temp("_cmp")
    op = expr.op
    if op in ("lt", "gt", "eq"):
        fn = CMP_FN[(op, dtype)]
        low.note(fn, CMP_POST[op], result=bits)
        low.add(
            f"    let {bits} = rattle_simd_lib::{fn}(&{left.vals}, &{right.vals});"
        )
    elif op == "le":
        lt = low.temp("_lt")
        eq = low.temp("_eq")
        low.note(CMP_FN[("lt", dtype)], "v_cmp_lt_post", result=lt)
        low.note(CMP_FN[("eq", dtype)], "v_cmp_eq_post", result=eq)
        low.add(
            f"    let {lt} = rattle_simd_lib::{CMP_FN[('lt', dtype)]}(&{left.vals}, &{right.vals});"
        )
        low.add(
            f"    let {eq} = rattle_simd_lib::{CMP_FN[('eq', dtype)]}(&{left.vals}, &{right.vals});"
        )
        low.add(f"    let {bits} = {lt} | {eq};")
    elif op == "ge":
        gt = low.temp("_gt")
        eq = low.temp("_eq")
        low.note(CMP_FN[("gt", dtype)], "v_cmp_gt_post", result=gt)
        low.note(CMP_FN[("eq", dtype)], "v_cmp_eq_post", result=eq)
        low.add(
            f"    let {gt} = rattle_simd_lib::{CMP_FN[('gt', dtype)]}(&{left.vals}, &{right.vals});"
        )
        low.add(
            f"    let {eq} = rattle_simd_lib::{CMP_FN[('eq', dtype)]}(&{left.vals}, &{right.vals});"
        )
        low.add(f"    let {bits} = {gt} | {eq};")
    elif op == "neq":
        eq = low.temp("_eq")
        low.note(CMP_FN[("eq", dtype)], "v_cmp_eq_post", result=eq)
        low.add(
            f"    let {eq} = rattle_simd_lib::{CMP_FN[('eq', dtype)]}(&{left.vals}, &{right.vals});"
        )
        low.add(f"    let {bits} = !{eq};")
    else:
        raise _Unsupported(expr)
    valid = low.temp("_cv")
    low.add(f"    let {valid} = {left.valid} & {right.valid};")
    right_ovf = _gate_ovf(low, right.ovf, right_active)
    ovf = _or_ovf(low, left.ovf, right_ovf)
    tile = Tile(dtype=DataType.BOOL, bits=bits, valid=valid, ovf=ovf)
    low.record(
        node,
        tile,
        (low.ident_of(node.children[0]), low.ident_of(node.children[1])),
        call_start,
        let_start,
        gate,
    )
    return tile


def _emit_arith(low: Lowering, node: TNode, gate: str) -> Tile:
    expr = node.expr
    assert isinstance(expr, Arith)
    left = _emit(low, node.children[0], gate)
    call_start, let_start = len(low.calls), len(low.lines)
    right_active = _right_active(low, gate, left)
    right = _emit(low, node.children[1], right_active)
    ty = "i32" if expr.dtype is DataType.INT32 else "i64"
    valid = low.temp("_av")
    out = low.temp("_vals")
    low.add(f"    let {valid} = {left.valid} & {right.valid} & {gate};")
    low.add(f"    let mut {out}: [{ty}; 8] = [0; 8];")
    right_ovf = _gate_ovf(low, right.ovf, right_active)
    if expr.overflow.wraps:
        fn, post = ARITH_WRAP[(expr.op, expr.dtype)]
        low.note(fn, post)
        low.add(
            f"    rattle_simd_lib::{fn}(&mut {out}, &{left.vals}, &{right.vals});"
        )
        ovf = _or_ovf(low, left.ovf, right_ovf)
    else:
        fn, post = ARITH_CHECKED[(expr.op, expr.dtype)]
        raw = low.temp("_raw")
        low.note(fn, post, result=raw)
        low.add(
            f"    let {raw} = rattle_simd_lib::{fn}(&mut {out}, &{left.vals}, &{right.vals}, {valid});"
        )
        ovf = _or_ovf(low, left.ovf, right_ovf, raw)
    # Restore the NULL-union valid mask (gate only affects overflow reporting).
    live = low.temp("_live")
    low.add(f"    let {live} = {left.valid} & {right.valid};")
    tile = Tile(dtype=expr.dtype, vals=out, valid=live, ovf=ovf)
    low.record(
        node,
        tile,
        (low.ident_of(node.children[0]), low.ident_of(node.children[1])),
        call_start,
        let_start,
        gate,
    )
    return tile


def _emit_case(low: Lowering, node: TNode, gate: str) -> Tile:
    """CASE with EXT-04 active-mask overflow, in SSA so crate names stay linear.

    ``active & (condition_err | (take & then_err) | (~take & else_err))``
    where ``take = cond_bits & cond_valid`` and
    ``active_next = active & ~take``. Each arm binds a fresh immutable
    overflow / valid / taken / values name; proofs never see `let mut`
    accumulators (those are not `known.{name}.result` in the crate).
    """
    expr = node.expr
    assert isinstance(expr, CaseWhen)
    kids = node.children
    start_calls, start_lines = len(low.calls), len(low.lines)
    ty = {
        DataType.BOOL: None,
        DataType.INT32: "i32",
        DataType.INT64: "i64",
    }[expr.dtype]
    taken = "0u8"
    out_valid = "0u8"
    out_ovf = "0u8"
    if expr.dtype is DataType.BOOL:
        out_bits = "0u8"
        out_vals = None
    else:
        out_vals = low.temp("_vals")
        low.add(f"    let {out_vals}: [{ty}; 8] = [0; 8];")
        out_bits = None

    def take_arm(live: str, arm: Tile) -> None:
        nonlocal taken, out_valid, out_ovf, out_vals, out_bits
        not_live = low.temp("_nl")
        low.add(f"    let {not_live} = 255u8 - {live};")
        if arm.is_bool:
            nxt_bits = low.temp("_bits")
            low.add(
                f"    let {nxt_bits} = ({live} & {arm.bits}) | ({not_live} & {out_bits});"
            )
            out_bits = nxt_bits
        else:
            sel, post = SELECT_FN[expr.dtype]
            low.note(sel, post)
            tmp = low.temp("_sel")
            low.add(f"    let mut {tmp}: [{ty}; 8] = [0; 8];")
            low.add(
                f"    rattle_simd_lib::{sel}(&mut {tmp}, {live}, &{arm.vals}, &{out_vals});"
            )
            out_vals = tmp
        nxt_valid = low.temp("_cv")
        low.add(
            f"    let {nxt_valid} = ({live} & {arm.valid}) | ({not_live} & {out_valid});"
        )
        out_valid = nxt_valid
        nxt_taken = low.temp("_taken")
        low.add(f"    let {nxt_taken} = {taken} | {live};")
        taken = nxt_taken

    for index, (_cond_expr, _value_expr) in enumerate(expr.branches):
        # active for this WHEN = gate & ~already_taken (multi-WHEN short-circuit).
        live_cond = low.temp("_lc")
        low.add(f"    let {live_cond} = {gate} & (255u8 - {taken});")
        cond = _emit(low, kids[2 * index], live_cond)
        take = low.temp("_take")
        low.add(f"    let {take} = {cond.bits} & {cond.valid} & {live_cond};")
        value = _emit(low, kids[2 * index + 1], take)
        # EXT-04: active & (condition_err | (take & then_err) | (~take & rest)).
        cond_err = low.temp("_ext04_condition_err")
        low.note("tile_effective_overflow", "tile_effective_overflow_post", result=cond_err)
        low.add(
            f"    let {cond_err} = rattle_simd_lib::tile_effective_overflow("
            f"{cond.ovf}, {live_cond});"
        )
        then_err = _gate_ovf(low, value.ovf, take)
        take_then = low.temp("_tt")
        low.note("v_select_overflow", "v_select_overflow_post", result=take_then)
        low.add(
            f"    let {take_then} = rattle_simd_lib::v_select_overflow("
            f"{take}, {then_err}, 0u8);"
        )
        out_ovf = _or_ovf(low, out_ovf, cond_err, take_then)
        take_arm(take, value)

    if expr.otherwise is not None:
        live_else = low.temp("_else")
        low.add(f"    let {live_else} = {gate} & (255u8 - {taken});")
        otherwise = _emit(low, kids[2 * len(expr.branches)], live_else)
        else_err = _gate_ovf(low, otherwise.ovf, live_else)
        out_ovf = _or_ovf(low, out_ovf, else_err)
        take_arm(live_else, otherwise)
    else:
        live_else = low.temp("_miss")
        low.add(f"    let {live_else} = {gate} & (255u8 - {taken});")
        not_live = low.temp("_nl")
        low.add(f"    let {not_live} = 255u8 - {live_else};")
        nxt_valid = low.temp("_cv")
        low.add(f"    let {nxt_valid} = {not_live} & {out_valid};")
        out_valid = nxt_valid
        if expr.dtype is DataType.BOOL:
            nxt_bits = low.temp("_bits")
            low.add(f"    let {nxt_bits} = {not_live} & {out_bits};")
            out_bits = nxt_bits
        else:
            zeros = low.temp("_z")
            sel, post = SELECT_FN[expr.dtype]
            low.note(sel, post)
            low.add(f"    let {zeros}: [{ty}; 8] = [0; 8];")
            tmp = low.temp("_sel")
            low.add(f"    let mut {tmp}: [{ty}; 8] = [0; 8];")
            low.add(
                f"    rattle_simd_lib::{sel}(&mut {tmp}, {live_else}, &{zeros}, &{out_vals});"
            )
            out_vals = tmp

    if expr.dtype is DataType.BOOL:
        tile = Tile(dtype=DataType.BOOL, bits=out_bits, valid=out_valid, ovf=out_ovf)
    else:
        tile = Tile(dtype=expr.dtype, vals=out_vals, valid=out_valid, ovf=out_ovf)
    child_idents = tuple(low.ident_of(child) for child in kids)
    low.record(node, tile, child_idents, start_calls, start_lines, gate)
    return tile


def _int_lit(value: int, dtype: DataType) -> str:
    suffix = "i64" if dtype is DataType.INT64 else "i32"
    if value < 0:
        return f"({value}{suffix})"
    return f"{value}{suffix}"


def generate_simd_chunk_loop(project: Project, out_dtype: DataType) -> str:
    """8-row chunk loop: live `eval_tile8` stores, scalar `eval_row` tail only.

    F-051: on `out_ovf != 0` return the overflow encoding; otherwise write
    `out_valid` as the chunk validity byte and store all 8 lanes of
    `out_vals` / `out_bits`. `eval_row` runs only for the `< 8` remainder.
    """
    from rattle_core.codegen import _row_process, RATTLE_TYPES

    loads = _tile_loads(project)
    call_args = _tile_call_args(project, out_dtype)
    out_snaps = _tile_out_snapshots(out_dtype)
    stores = _tile_stores(out_dtype)
    tail = _row_process(project, out_dtype, "        ", dense=False)
    if out_dtype is DataType.BOOL:
        call = f"        let (out_valid, out_bits, out_ovf) = eval_tile8({call_args});\n"
        scratch = ""
    else:
        ty = RATTLE_TYPES[out_dtype]
        scratch = f"        let mut out_vals: [{ty}; 8] = [0; 8];\n"
        call = f"        let (out_valid, out_ovf) = eval_tile8({call_args});\n"
    return f"""    let nchunks = nrows / 8;
    for chunk in 0..nchunks {{
{loads}
{scratch}{call}{out_snaps}
        if out_ovf != 0u8 {{
            return Ok(overflow_bytes());
        }}
        prove! {{ 13 + chunk < length encoded }};
        put_byte(encoded.as_mut_slice(), 13 + chunk, out_valid);
{stores}
    }}
    for row in (nchunks * 8)..nrows {{
{tail}
    }}"""


def _tile_lane_snapshots(project: Project) -> str:
    """Constant-index lane reads so proofs can name `tile_lane` of inputs."""
    lines: list[str] = []
    for index, field in enumerate(project.inputs):
        if field.dtype is DataType.BOOL:
            continue
        ident = col_ident(index)
        for i in LANES:
            lines.append(f"        let {ident}_l{i} = {ident}[{i}];")
    if not lines:
        return ""
    return "\n".join(lines) + "\n"


def _tile_out_snapshots(out_dtype: DataType) -> str:
    """Constant-index reads of `eval_tile8` output lanes (not `out_vals[i]`)."""
    if out_dtype is DataType.BOOL:
        return ""
    lines = [f"        let out{i} = out_vals[{i}];" for i in LANES]
    return "\n".join(lines) + "\n"


def _tile_overflow_mix(project: Project, out_dtype: DataType) -> str:
    """XOR snapshots on the overflow path so crate knowns keep the lanes."""
    parts: list[str] = []
    for index, field in enumerate(project.inputs):
        if field.dtype is DataType.BOOL:
            continue
        ident = col_ident(index)
        parts.extend(f"{ident}_l{i}" for i in LANES)
    if out_dtype is not DataType.BOOL:
        parts.extend(f"out{i}" for i in LANES)
    if not parts:
        return ""
    expr = " ^ ".join(parts)
    ty = "i64" if any(f.dtype is DataType.INT64 for f in project.inputs) or out_dtype is DataType.INT64 else "i32"
    return f"        let mix: {ty} = {expr};\n"


def _tile_loads(project: Project) -> str:
    from rattle_core.codegen import _load_call

    lines: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        lines.append(
            f"        prove! {{ {ident}_valid + chunk < length bytes.now }};"
        )
        lines.append(
            f"        let {ident}_vmask = read_byte(bytes, {ident}_valid + chunk);"
        )
        if field.dtype is DataType.BOOL:
            bits_parts = []
            for i in LANES:
                lines.append(
                    f"        prove! {{ {ident}_vals + chunk * 8 + {i} < length bytes.now }};"
                )
                lines.append(
                    f"        let {ident}_b{i} = load_bool(bytes, {ident}_vals + chunk * 8 + {i});"
                )
                bits_parts.append(
                    f"(if {ident}_b{i} {{ {1 << i}u8 }} else {{ 0u8 }})"
                )
            lines.append(
                f"        let {ident}_bits = " + " | ".join(bits_parts) + ";"
            )
            continue
        ty = "i32" if field.dtype is DataType.INT32 else "i64"
        width = 4 if field.dtype is DataType.INT32 else 8
        lines.append(f"        let mut {ident}: [{ty}; 8] = [0; 8];")
        for i in LANES:
            lines.append(
                f"        prove! {{ {ident}_vals + (chunk * 8 + {i}) * {width} + {width} ≤ length bytes.now }};"
            )
            load = _load_call(field.dtype, ident, f"(chunk * 8 + {i})")
            lines.append(f"        {ident}[{i}] = {load};")
    return "\n".join(lines)


def _tile_call_args(project: Project, out_dtype: DataType) -> str:
    parts: list[str] = []
    if out_dtype is not DataType.BOOL:
        parts.append("&mut out_vals")
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if field.dtype is DataType.BOOL:
            parts.append(f"{ident}_bits")
            parts.append(f"{ident}_vmask")
        else:
            parts.append(f"&{ident}")
            parts.append(f"{ident}_vmask")
    return ", ".join(parts)


def _tile_stores(out_dtype: DataType) -> str:
    """Direct SIMD lane stores. Validity was already written as the chunk byte."""
    lines: list[str] = []
    for i in LANES:
        if out_dtype is DataType.BOOL:
            lines.append(f"        prove! {{ 8 * chunk + {i} < nrows }};")
            lines.append(f"        prove! {{ 13 + vlen + (chunk * 8 + {i}) < length encoded }};")
            lines.append(
                f"        let out{i}_bit = (out_bits & {1 << i}u8) != 0u8;"
            )
            lines.append(
                f"        store_bool(encoded.as_mut_slice(), 13 + vlen + (chunk * 8 + {i}), out{i}_bit);"
            )
            continue
        width = 4 if out_dtype is DataType.INT32 else 8
        store = "store_i32" if out_dtype is DataType.INT32 else "store_i64"
        lines.append(f"        prove! {{ 8 * chunk + {i} < nrows }};")
        lines.append(
            f"        prove! {{ 13 + vlen + (chunk * 8 + {i}) * {width} + {width} ≤ length encoded }};"
        )
        lines.append(
            f"        {store}(encoded.as_mut_slice(), 13 + vlen + (chunk * 8 + {i}) * {width}, out{i});"
        )
    return "\n".join(lines)


def mutate_simd_tile_op(source: str) -> str:
    """F-032: swap a generated SIMD add for sub (or drop overflow masking)."""
    if "v_add_i32_checked" in source:
        return source.replace("v_add_i32_checked", "v_sub_i32_checked", 1)
    if "v_add_i64_checked" in source:
        return source.replace("v_add_i64_checked", "v_sub_i64_checked", 1)
    if "v_add_i32_wrapping" in source:
        return source.replace("v_add_i32_wrapping", "v_sub_i32_wrapping", 1)
    if "tile_effective_overflow" in source:
        return source.replace("tile_effective_overflow", "bit_or_u8_nop", 1)
    if "v_mul_i32_checked" in source:
        return source.replace("v_mul_i32_checked", "v_add_i32_checked", 1)
    if "if out_ovf != 0u8" in source:
        return source.replace("if out_ovf != 0u8", "if false", 1)
    raise ValueError("no SIMD tile op to mutate")


def mutate_drop_condition_err(source: str) -> str:
    """EXT-04: drop CASE `condition_err` from the active-mask overflow union."""
    import re

    before, tile, after = _eval_tile8_region(source)
    mutated, n = re.subn(
        r" = (\w+_ext04_condition_err) \| ",
        " = ",
        tile,
        count=1,
    )
    if n != 1 or mutated == tile:
        mutated, n = re.subn(
            r" = (\w+) \| (\w+_ext04_condition_err) \| ",
            r" = \1 | ",
            tile,
            count=1,
        )
    if n != 1 or mutated == tile:
        mutated, n = re.subn(
            r" \| (\w+_ext04_condition_err) \| ",
            " | ",
            tile,
            count=1,
        )
    if n != 1 or mutated == tile:
        raise ValueError("no EXT-04 condition_err term to drop")
    return before + mutated + after


def _eval_tile8_region(source: str) -> tuple[str, str, str]:
    """Split kernel source into (before, eval_tile8 body+header, after)."""
    start = source.find("fn eval_tile8(")
    if start < 0:
        raise ValueError("no eval_tile8")
    after_start = source.find("\nfn ", start + 1)
    if after_start < 0:
        return source[:start], source[start:], ""
    return source[:start], source[start:after_start], source[after_start:]


def mutate_eager_right_error(source: str) -> str:
    """F-046: drop left-valid gating on the right child inside `eval_tile8` only."""
    import re

    before, tile, after = _eval_tile8_region(source)
    mutated, n = re.subn(
        r"(let s\d+_right_active = )(\S+) & (\S+);",
        r"\1\2;",
        tile,
        count=1,
    )
    if n != 1 or mutated == tile:
        raise ValueError("no F-046 right_active left-valid gate to drop")
    return before + mutated + after


def mutate_tile8_zero_valid(source: str) -> str:
    """F-052: force `eval_tile8` to report `out_valid = 0` (leave `eval_row`)."""
    import re

    before, tile, after = _eval_tile8_region(source)
    mutated, n = re.subn(
        r"return \((\w+), (\w+)\);",
        r"return (0u8, \2);",
        tile,
        count=1,
    )
    if n != 1:
        mutated, n = re.subn(
            r"    \((\w+), (\w+)\)\n\}",
            r"    (0u8, \2)\n}",
            tile,
            count=1,
        )
    if n != 1:
        mutated, n = re.subn(
            r"    \((\w+), (\w+), (\w+)\)\n\}",
            r"    (\1, 0u8, \3)\n}",
            tile,
            count=1,
        )
    if n != 1 or mutated == tile:
        raise ValueError("no eval_tile8 valid return to zero")
    return before + mutated + after


def mutate_tile8_zero_select(source: str) -> str:
    """F-052: `v_select_i32(out, 0u8, ...)` inside `eval_tile8` only."""
    import re

    before, tile, after = _eval_tile8_region(source)
    mutated, n = re.subn(
        r"rattle_simd_lib::v_select_i32\(out, ([^,]+),",
        r"rattle_simd_lib::v_select_i32(out, 0u8,",
        tile,
        count=1,
    )
    if n != 1:
        mutated, n = re.subn(
            r"rattle_simd_lib::v_select_i64\(out, ([^,]+),",
            r"rattle_simd_lib::v_select_i64(out, 0u8,",
            tile,
            count=1,
        )
    if n != 1 or mutated == tile:
        raise ValueError("no eval_tile8 v_select mask to zero")
    return before + mutated + after
