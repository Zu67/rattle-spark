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

from dataclasses import dataclass, field

from rattle_spark.ir import (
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
    can_overflow,
    walk,
)
from rattle_spark.types import DataType, OverflowMode
from rattle_spark.variants import DEFAULT_VARIANT, KernelVariant

K = 8
LANES = tuple(range(K))
ALL_VALID = "255u8"

# F-046 / EXT-05 (Spark 4.0.1, ReviewBot @ rattle-research-hq@f2e4bcb):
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


@dataclass
class Lowering:
    project: Project
    lines: list[str] = field(default_factory=list)
    next_id: int = 0
    used_posts: set[str] = field(default_factory=set)
    used_fns: set[str] = field(default_factory=set)
    calls: list[SimdCall] = field(default_factory=list)

    def temp(self, suffix: str = "") -> str:
        name = f"s{self.next_id}{suffix}"
        self.next_id += 1
        return name

    def note(self, fn: str, post: str | None = None, result: str | None = None) -> None:
        self.used_fns.add(fn)
        if post:
            self.used_posts.add(post)
            self.calls.append(SimdCall(fn=fn, result=result, post=post))

    def add(self, line: str) -> None:
        self.lines.append(line)


def generate_eval_tile8(project: Project) -> tuple[str, set[str]]:
    """Return the `eval_tile8` function source and the SIMD post names it uses.

    Also stashes the `Lowering` call list on `generate_eval_tile8.last_calls`
    so proof generation can name each primitive's `ensures`.
    """
    expr = project.outputs[0][1]
    lowering = Lowering(project)
    root = _emit(lowering, expr, ALL_VALID)
    ovf_bound = any(line.strip().startswith(f"let {root.ovf} =") for line in lowering.lines)
    if not ovf_bound:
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
            "#[total]\n"
            "#[never_panics]\n"
            f"fn eval_tile8({header_args}) -> {ret_ty}"
        )
    else:
        ty = "i32" if expr.dtype is DataType.INT32 else "i64"
        zeros = lowering.temp("_zero")
        sel, post = SELECT_FN[expr.dtype]
        lowering.note(sel, post)
        lowering.add(f"    let {zeros}: [{ty}; 8] = [0; 8];")
        lowering.add(
            f"    rattle_simd_lib::{sel}(out, {root.valid}, &{root.vals}, &{zeros});"
        )
        body_ret = f"    ({root.valid}, {root.ovf})"
        ret_ty = "(u8, u8)"
        header_args = _tile_params(project, out_mut=ty)
        header = (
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
    import re as _re

    generate_eval_tile8.last_lets = [  # type: ignore[attr-defined]
        match.group(1)
        for line in lowering.lines
        for match in [_re.match(r"\s*let (s\d+_\w+) = (.*);", line)]
        if match is not None
        and "rattle_simd_lib::" not in match.group(2)
        and not _re.fullmatch(r"\d+u8", match.group(2).strip())
    ]
    return source, set(lowering.used_posts)


def _tile_params(project: Project, out_mut: str | None) -> str:
    parts: list[str] = []
    if out_mut is not None:
        parts.append(f"out: &mut [{out_mut}; 8]")
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            parts.append(f"{field.name}_bits: u8")
            parts.append(f"{field.name}_valid: u8")
        else:
            ty = "i32" if field.dtype is DataType.INT32 else "i64"
            parts.append(f"{field.name}: &[{ty}; 8]")
            parts.append(f"{field.name}_valid: u8")
    return ", ".join(parts)


def _ensures_args(project: Project) -> str:
    parts: list[str] = []
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            parts.append(f"{field.name}_bits")
            parts.append(f"{field.name}_valid")
        else:
            parts.append(f"{field.name}.now")
            parts.append(f"{field.name}_valid")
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

unfoldable pub eval_tile8_post : {params}
eval_tile8_post {names} =
    (k : ℕ) → k < 8 →
        ((test_bit out_ovf k ≡ true) × (e0_over {lane_args}))
        ⊎ ((test_bit out_ovf k ≡ false)
            × (¬ e0_over {lane_args})
            × (test_bit out_valid k ≡ cond (e0_null {lane_args}) false true)
            × ({_tile8_val_eq(expr, lane_args)}))
"""



def _spec_binders(project: Project) -> tuple[str, str]:
    names: list[str] = []
    types: list[str] = []
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            names += [f"{field.name}_bits", f"{field.name}_valid"]
            types += ["ℕ", "ℕ"]
        else:
            names += [field.name, f"{field.name}_valid"]
            types += ["List ℤ", "ℕ"]
    if not names:
        return "", "⊤"
    return " ".join(names), " → ".join(types)


def _lane_e0_args(project: Project) -> str:
    parts: list[str] = []
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            parts.append(f"(not (tile_bit {field.name}_valid k))")
            parts.append(f"(tile_bit {field.name}_bits k)")
        else:
            parts.append(f"(not (tile_bit {field.name}_valid k))")
            parts.append(f"(tile_lane {field.name} k)")
    return " ".join(parts)


def _post_lane_facts(ident: str, post: str) -> list[tuple[str, str]]:
    """Instantiate the ∀k conjuncts of a SIMD post, tagged by which cone they serve."""
    if post.endswith("_checked_post"):
        return [("val", f"{ident}.0 k hk"), ("ovf_arith", f"{ident}.2 k hk")]
    if post.endswith("_wrapping_post") or post == "v_select_post":
        return [("val", f"{ident} k hk")]
    if post.startswith("v_kleene_"):
        return [("mask", f"{ident}.2 k hk"), ("mask", f"{ident}.3 k hk")]
    if post in ("tile_effective_overflow_post", "v_select_overflow_post"):
        return [("ovf", f"{ident}.1 k hk")]
    if post.endswith("_post"):
        return [("mask", f"{ident}.1 k hk")]
    return [("mask", ident)]


def generate_tile8_proof(
    project: Project,
    used_posts: set[str] | None = None,
    extra_unfold: list[str] | None = None,
) -> str:
    """Composition lemma: `eval_tile8` against `eval_tile8_post`. Zero assembly."""
    expr = project.outputs[0][1]
    posts = " ".join(
        sorted(
            (used_posts or set())
            | {
                "eval_tile8_post",
                "e0_null",
                "e0_val",
                "e0_over",
                "tile_bit",
                "tile_lane",
                "lane_z",
                "test_bit",
                "bit_at",
                "Fits",
                "fits_i32",
                "fits_i64",
                "wrapped",
                "replicate",
            }
            | set(extra_unfold or [])
        )
    )
    lets: list[str] = []
    names: list[str] = []
    fn_counts: dict[str, int] = {}
    for i, call in enumerate(getattr(generate_eval_tile8, "last_calls", [])):
        ident = f"h{i}"
        if call.result:
            src = f"known.{call.fn}-{call.result}.ensures.value"
        else:
            fn_counts[call.fn] = fn_counts.get(call.fn, 0) + 1
            n = fn_counts[call.fn]
            src = (
                f"known.{call.fn}.ensures.value"
                if n == 1
                else f"known.{call.fn}-{n}.ensures.value"
            )
        lets.append(f"  let {ident} = {src} in")
        names.append(ident)
    let_block = "\n".join(lets) + ("\n" if lets else "")
    calls = list(getattr(generate_eval_tile8, "last_calls", []))
    add_idx = next((i for i, c in enumerate(calls) if c.post.endswith("_checked_post")), None)
    sel_idx = next((i for i, c in enumerate(calls) if c.post == "v_select_post"), None)
    fact_lets: list[str] = []
    ovf_names: list[str] = []
    ovf_arith: list[str] = []
    ovf_rw_names: list[str] = []
    last_govf: str | None = None
    val_names: list[str] = []
    mask_names: list[str] = []
    n = 0
    for i, call in enumerate(calls):
        for kind, proj in _post_lane_facts(f"h{i}", call.post):
            fact_lets.append(f"    let p{n} = {proj} in")
            pname = f"p{n}"
            if kind == "ovf":
                ovf_names.append(pname)
                if call.post == "v_select_overflow_post":
                    ovf_rw_names.append(pname)
                elif call.result and "condition_err" in call.result:
                    ovf_rw_names.append(pname)
                else:
                    last_govf = pname
            elif kind == "ovf_arith":
                ovf_arith.append(pname)
            elif kind == "val":
                val_names.append(pname)
            else:
                mask_names.append(pname)
            n += 1
    if last_govf is not None:
        ovf_rw_names.append(last_govf)
    fact_block = ("\n".join(fact_lets) + "\n") if fact_lets else ""
    is_facts = [
        f"known.{name}.is"
        for name in getattr(generate_eval_tile8, "last_lets", [])
    ]
    is_part = (", " + ", ".join(is_facts)) if is_facts else ""
    leftover_ovf = [name for name in ovf_names if name not in ovf_rw_names]
    ovf_rw = ", ".join([*ovf_rw_names, *leftover_ovf, *ovf_arith]) or "refl"
    val_rw = ", ".join(val_names) or "refl"
    mask_rw = ", ".join(mask_names) or "refl"
    simp_bits = "test_bit-bit_or, test_bit-bit_and, test_bit-bit_not, zero-test_bit"
    named = extra_unfold or []
    over_simp = ", ".join(
        name for name in named if name.endswith(("_over", "_taken", "_null", "_val", "_skip"))
    )
    simp_all = f"{simp_bits}, {over_simp}" if over_simp else simp_bits
    grind_hyps = (
        f"hk, fits32_no, fits64_no, fits32_yes, fits64_yes, wrapped_fits32, wrapped_fits64, "
        f"zero_lane, test_bit-two-pow-sub-one 8 k, test_bit-bit_and _ _ k, "
        f"test_bit-bit_or _ _ k, bit_not8_law{is_part}"
    )
    ovf_name = getattr(generate_eval_tile8, "last_ovf", None)
    last_lets = list(getattr(generate_eval_tile8, "last_lets", []) or [])
    ovf_term = None
    if ovf_name:
        for call in calls:
            if call.result == ovf_name:
                ovf_term = (
                    f"known.{call.fn}-{call.result}.result"
                    if call.result
                    else f"known.{call.fn}.result"
                )
                break
        if ovf_term is None and ovf_name in last_lets:
            ovf_term = f"known.{ovf_name}.result"
    all_posts = ", ".join(
        part for part in (ovf_rw, val_rw, mask_rw) if part != "refl"
    )
    posts_part = f", {all_posts}" if all_posts else ""
    if ovf_term is None:
        body = f"""{let_block}  λ k hk.
{fact_block}    grind only ({grind_hyps}{posts_part}) steps 12800000"""
    else:
        body = f"""{let_block}  λ k hk.
{fact_block}    let ovf_bit : (test_bit {ovf_term} k ≡ true) ⊎ (test_bit {ovf_term} k ≡ false) = grind in
    elim ovf_bit [
      inl hit ↦ inl (grind only (hit{posts_part}, {grind_hyps}) steps 12800000)
    | inr miss ↦ inr (grind only (miss{posts_part}, {grind_hyps}) steps 12800000)
    ]"""
    return f"""bit_not8_law : (x k : ℕ) → x < 256 → k < 8 → test_bit (255 - x) k ≡ not (test_bit x k)
bit_not8_law x k hx hk =
    rw (sym (bit_not_of_lt 8 x hx)) (simp (test_bit-bit_not) grind_qf)

fits32_yes : (x : ℤ) → Fits 32 x → fits_i32 x ≡ true
unfolding Fits fits_i32
fits32_yes x h = grind

fits32_no : (x : ℤ) → ¬ Fits 32 x → fits_i32 x ≡ false
unfolding Fits fits_i32
fits32_no x h = grind

fits64_yes : (x : ℤ) → Fits 64 x → fits_i64 x ≡ true
unfolding Fits fits_i64
fits64_yes x h = grind

fits64_no : (x : ℤ) → ¬ Fits 64 x → fits_i64 x ≡ false
unfolding Fits fits_i64
fits64_no x h = grind

zero_lane : (k : ℕ) → k < 8 → lane_z (replicate 8 (pos 0)) k ≡ pos 0
unfolding lane_z
zero_lane k hk = get_or-replicate (pos 0) (pos 0) 8 hk

wrapped_fits32 : (x : ℤ) → Fits 32 x → wrapped 32 x ≡ x
unfolding Fits wrapped
wrapped_fits32 x h = grind

wrapped_fits64 : (x : ℤ) → Fits 64 x → wrapped 64 x ≡ x
unfolding Fits wrapped
wrapped_fits64 x h = grind

pub eval_tile8-returns {{𝓁}} : eval_tile8-returns-goal {{𝓁}}
unfolding {posts}
eval_tile8-returns known =
{body}

"""


def _emit(low: Lowering, expr: Expr, gate: str) -> Tile:
    if isinstance(expr, Column):
        return _emit_column(low, expr)
    if isinstance(expr, Literal):
        return _emit_literal(low, expr)
    if isinstance(expr, IsNull):
        child = _emit(low, expr.child, gate)
        bits = low.temp("_isnull")
        low.add(f"    let {bits} = !{child.valid};")
        return Tile(dtype=DataType.BOOL, bits=bits, valid=ALL_VALID, ovf=child.ovf)
    if isinstance(expr, IsNotNull):
        child = _emit(low, expr.child, gate)
        return Tile(
            dtype=DataType.BOOL, bits=child.valid, valid=ALL_VALID, ovf=child.ovf
        )
    if isinstance(expr, Not):
        child = _emit(low, expr.child, gate)
        pair = low.temp("_not")
        low.note("v_kleene_not", "v_kleene_not_post", result=pair)
        low.add(
            f"    let {pair} = rattle_simd_lib::v_kleene_not({child.bits}, {child.valid});"
        )
        return Tile(
            dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=child.ovf
        )
    if isinstance(expr, And):
        return _emit_and(low, expr, gate)
    if isinstance(expr, Or):
        return _emit_or(low, expr, gate)
    if isinstance(expr, Compare):
        return _emit_compare(low, expr, gate)
    if isinstance(expr, Arith):
        return _emit_arith(low, expr, gate)
    if isinstance(expr, CaseWhen):
        return _emit_case(low, expr, gate)
    raise _Unsupported(expr)


def _emit_column(low: Lowering, expr: Column) -> Tile:
    field = low.project.inputs[expr.index]
    if field.dtype is DataType.BOOL:
        return Tile(
            dtype=DataType.BOOL,
            bits=f"{field.name}_bits",
            valid=f"{field.name}_valid",
            ovf="0u8",
        )
    return Tile(
        dtype=field.dtype,
        vals=field.name,
        valid=f"{field.name}_valid",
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
    """Bitwise-or overflow masks, dropping literal `0u8` so grind sees the source."""
    live = [p for p in parts if p not in ("0u8", "0")]
    if not live:
        name = low.temp("_ovf")
        low.add(f"    let {name} = 0u8;")
        return name
    if len(live) == 1:
        return live[0]
    name = low.temp("_ovf")
    low.add(f"    let {name} = " + " | ".join(live) + ";")
    return name


def _emit_and(low: Lowering, expr: And, gate: str) -> Tile:
    left = _emit(low, expr.left, gate)
    # Skip right overflow when left is known FALSE (valid=1 and bits=0).
    live = low.temp("_and_live")
    low.add(f"    let {live} = {gate} & ((!{left.valid}) | {left.bits});")
    right = _emit(low, expr.right, live)
    pair = low.temp("_and")
    low.note("v_kleene_and", "v_kleene_and_post", result=pair)
    low.add(
        f"    let {pair} = rattle_simd_lib::v_kleene_and("
        f"{left.bits}, {left.valid}, {right.bits}, {right.valid});"
    )
    right_ovf = _gate_ovf(low, right.ovf, live)
    ovf = _or_ovf(low, left.ovf, right_ovf)
    return Tile(dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=ovf)


def _emit_or(low: Lowering, expr: Or, gate: str) -> Tile:
    left = _emit(low, expr.left, gate)
    live = low.temp("_or_live")
    low.add(f"    let {live} = {gate} & ((!{left.valid}) | (!{left.bits}));")
    right = _emit(low, expr.right, live)
    pair = low.temp("_or")
    low.note("v_kleene_or", "v_kleene_or_post", result=pair)
    low.add(
        f"    let {pair} = rattle_simd_lib::v_kleene_or("
        f"{left.bits}, {left.valid}, {right.bits}, {right.valid});"
    )
    right_ovf = _gate_ovf(low, right.ovf, live)
    ovf = _or_ovf(low, left.ovf, right_ovf)
    return Tile(dtype=DataType.BOOL, bits=f"{pair}.0", valid=f"{pair}.1", ovf=ovf)


def _emit_compare(low: Lowering, expr: Compare, gate: str) -> Tile:
    left = _emit(low, expr.left, gate)
    right_active = _right_active(low, gate, left)
    right = _emit(low, expr.right, right_active)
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
    return Tile(dtype=DataType.BOOL, bits=bits, valid=valid, ovf=ovf)


def _emit_arith(low: Lowering, expr: Arith, gate: str) -> Tile:
    left = _emit(low, expr.left, gate)
    right_active = _right_active(low, gate, left)
    right = _emit(low, expr.right, right_active)
    ty = "i32" if expr.dtype is DataType.INT32 else "i64"
    valid = low.temp("_av")
    out = low.temp("_vals")
    low.add(f"    let {valid} = {left.valid} & {right.valid} & {gate};")
    low.add(f"    let mut {out}: [{ty}; 8] = [0; 8];")
    right_ovf = _gate_ovf(low, right.ovf, right_active)
    if expr.overflow is OverflowMode.LEGACY:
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
    return Tile(dtype=expr.dtype, vals=out, valid=live, ovf=ovf)


def _emit_case(low: Lowering, expr: CaseWhen, gate: str) -> Tile:
    """CASE with EXT-04 active-mask overflow:

    ``active & (condition_err | (take & then_err) | (~take & else_err))``
    where ``take = cond_bits & cond_valid`` and
    ``active_next = active & ~take``.
    """
    ty = {
        DataType.BOOL: None,
        DataType.INT32: "i32",
        DataType.INT64: "i64",
    }[expr.dtype]
    taken = low.temp("_taken")
    out_valid = low.temp("_cv")
    out_ovf = low.temp("_ovf")
    low.add(f"    let mut {taken}: u8 = 0u8;")
    low.add(f"    let mut {out_valid}: u8 = 0u8;")
    low.add(f"    let mut {out_ovf}: u8 = 0u8;")
    if expr.dtype is DataType.BOOL:
        out_bits = low.temp("_bits")
        low.add(f"    let mut {out_bits}: u8 = 0u8;")
        out_vals = None
    else:
        out_vals = low.temp("_vals")
        low.add(f"    let mut {out_vals}: [{ty}; 8] = [0; 8];")
        out_bits = None

    def take_arm(live: str, arm: Tile) -> None:
        not_live = low.temp("_nl")
        low.add(f"    let {not_live} = 255u8 - {live};")
        if arm.is_bool:
            low.add(
                f"    {out_bits} = ({live} & {arm.bits}) | ({not_live} & {out_bits});"
            )
        else:
            sel, post = SELECT_FN[expr.dtype]
            low.note(sel, post)
            tmp = low.temp("_sel")
            low.add(f"    let mut {tmp}: [{ty}; 8] = [0; 8];")
            low.add(
                f"    rattle_simd_lib::{sel}(&mut {tmp}, {live}, &{arm.vals}, &{out_vals});"
            )
            low.add(f"    {out_vals} = {tmp};")
        low.add(
            f"    {out_valid} = ({live} & {arm.valid}) | ({not_live} & {out_valid});"
        )
        low.add(f"    {taken} = {taken} | {live};")

    for cond_expr, value_expr in expr.branches:
        # active for this WHEN = gate & ~already_taken (multi-WHEN short-circuit).
        live_cond = low.temp("_lc")
        low.add(f"    let {live_cond} = {gate} & (255u8 - {taken});")
        cond = _emit(low, cond_expr, live_cond)
        take = low.temp("_take")
        low.add(f"    let {take} = {cond.bits} & {cond.valid} & {live_cond};")
        value = _emit(low, value_expr, take)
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
        low.add(f"    {out_ovf} = {out_ovf} | {cond_err} | {take_then};")
        take_arm(take, value)

    if expr.otherwise is not None:
        live_else = low.temp("_else")
        low.add(f"    let {live_else} = {gate} & (255u8 - {taken});")
        otherwise = _emit(low, expr.otherwise, live_else)
        else_err = _gate_ovf(low, otherwise.ovf, live_else)
        low.add(f"    {out_ovf} = {out_ovf} | {else_err};")
        take_arm(live_else, otherwise)
    else:
        live_else = low.temp("_miss")
        low.add(f"    let {live_else} = {gate} & (255u8 - {taken});")
        not_live = low.temp("_nl")
        low.add(f"    let {not_live} = 255u8 - {live_else};")
        low.add(f"    {out_valid} = {not_live} & {out_valid};")
        if expr.dtype is DataType.BOOL:
            low.add(f"    {out_bits} = {not_live} & {out_bits};")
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
            low.add(f"    {out_vals} = {tmp};")

    if expr.dtype is DataType.BOOL:
        return Tile(dtype=DataType.BOOL, bits=out_bits, valid=out_valid, ovf=out_ovf)
    return Tile(dtype=expr.dtype, vals=out_vals, valid=out_valid, ovf=out_ovf)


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
    from rattle_spark.codegen import _row_process, RATTLE_TYPES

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
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            continue
        for i in LANES:
            lines.append(f"        let {field.name}_l{i} = {field.name}[{i}];")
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
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            continue
        parts.extend(f"{field.name}_l{i}" for i in LANES)
    if out_dtype is not DataType.BOOL:
        parts.extend(f"out{i}" for i in LANES)
    if not parts:
        return ""
    expr = " ^ ".join(parts)
    ty = "i64" if any(f.dtype is DataType.INT64 for f in project.inputs) or out_dtype is DataType.INT64 else "i32"
    return f"        let mix: {ty} = {expr};\n"


def _tile_loads(project: Project) -> str:
    from rattle_spark.codegen import _load_call

    lines: list[str] = []
    for field in project.inputs:
        lines.append(
            f"        prove! {{ {field.name}_valid + chunk < length bytes.now }};"
        )
        lines.append(
            f"        let {field.name}_vmask = read_byte(bytes, {field.name}_valid + chunk);"
        )
        if field.dtype is DataType.BOOL:
            bits_parts = []
            for i in LANES:
                lines.append(
                    f"        prove! {{ {field.name}_vals + chunk * 8 + {i} < length bytes.now }};"
                )
                lines.append(
                    f"        let {field.name}_b{i} = load_bool(bytes, {field.name}_vals + chunk * 8 + {i});"
                )
                bits_parts.append(
                    f"(if {field.name}_b{i} {{ {1 << i}u8 }} else {{ 0u8 }})"
                )
            lines.append(
                f"        let {field.name}_bits = " + " | ".join(bits_parts) + ";"
            )
            continue
        ty = "i32" if field.dtype is DataType.INT32 else "i64"
        width = 4 if field.dtype is DataType.INT32 else 8
        lines.append(f"        let mut {field.name}: [{ty}; 8] = [0; 8];")
        for i in LANES:
            lines.append(
                f"        prove! {{ {field.name}_vals + (chunk * 8 + {i}) * {width} + {width} ≤ length bytes.now }};"
            )
            load = _load_call(field.dtype, field.name, f"(chunk * 8 + {i})")
            lines.append(f"        {field.name}[{i}] = {load};")
    return "\n".join(lines)


def _tile_call_args(project: Project, out_dtype: DataType) -> str:
    parts: list[str] = []
    if out_dtype is not DataType.BOOL:
        parts.append("&mut out_vals")
    for field in project.inputs:
        if field.dtype is DataType.BOOL:
            parts.append(f"{field.name}_bits")
            parts.append(f"{field.name}_vmask")
        else:
            parts.append(f"&{field.name}")
            parts.append(f"{field.name}_vmask")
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
