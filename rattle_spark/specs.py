"""Generate full functional AnTT contracts for a Milestone 1 expression.

The contract is a biconditional. On ANSI overflow, `eval_row` must return
`Err 1`. Otherwise it must return exactly the specified null flag and value,
including the zero placeholder stored for a NULL result. A body that returns
a constant does not satisfy the contract.
"""

from __future__ import annotations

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
)
from rattle_spark.types import DataType, OverflowMode

PROOFS = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements, with_powers
from Rattle.core.specs.Lemmas.Traits.Clone use equal_clones
from native.List use length-set
from Rattle.core.specs.Numbers.Bits use little_endian
from Rattle.core.specs.Numbers.Int use unsigned
from Rattle.kernel.crate.needs use run_batch-loop-row-preserved-goal, run_batch-returns-goal
from Prim.Native.Nat use suc, ℕ, ◌+◌, ◌%◌, ◌^◌
from RattleLanguage.Target use word_bytes
from Rattle.kernel.specs use
    batch_agrees, c0_valid, c0_vals, c1_valid, c1_vals, no_overflow, nrows_of, row_null, row_val,
    row_bytes, row_over, success_encoding, validity_upto, values_upto, vlen, well_formed, with_bit
from native.List use length
from RattleGenerated.Prelude use Ok, [], true, ltb, ◌∷◌, ◌++◌, ◌⊎◌
from Prim.Native.Nat use ◌<◌, ◌≤◌
from std.Logic use inl, inr
from std.Path use ◌≡◌

pub ruleset default_tactic = (with_elements, with_powers)

pub run_batch-loop-row-preserved {𝓁} : run_batch-loop-row-preserved-goal {𝓁}
run_batch-loop-row-preserved known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
  let a_place : known.a_vals.result ≡ c0_vals known.args.bytes.now =
    grind only (counted, known.a_valid.is, known.a_vals.is, known.vlen.is) in
  let b_place : known.b_vals.result ≡ c1_vals known.args.bytes.now =
    grind only (counted, known.a_end.is, known.a_vals.is, known.b_valid.is, known.b_vals.is, known.vlen.is, a_place) in
  let a_bits : known.a_valid.result ≡ c0_valid known.args.bytes.now =
    grind only (known.a_valid.is) in
  let b_bits : known.b_valid.result ≡ c1_valid known.args.bytes.now =
    grind only (known.b_valid.is, known.a_end.is, known.a_vals.is, known.vlen.is, a_place, counted) in
  let same_null : known.in-Ok.field-0.0 ≡ row_null known.args.bytes.now known.loop-row.row =
    grind only (
      known.eval_row.ensures.value, known.in-Ok.is,
      known.a_null.is, known.b_null.is,
      known.bit_is_set.ensures.value, known.bit_is_set-2.ensures.value,
      known.load_i32-a_val.ensures.value, known.load_i32-b_val.ensures.value,
      known.loop-row.invariant, known.loop-row-test.is,
      a_place, b_place, a_bits, b_bits, counted
    ) in
  let same_val : known.in-Ok.field-0.1 ≡ row_val known.args.bytes.now known.loop-row.row =
    grind only (
      known.eval_row.ensures.value, known.in-Ok.is, same_null,
      known.a_null.is, known.b_null.is,
      known.bit_is_set.ensures.value, known.bit_is_set-2.ensures.value,
      known.load_i32-a_val.ensures.value, known.load_i32-b_val.ensures.value,
      known.loop-row.invariant, known.loop-row-test.is,
      a_place, b_place, a_bits, b_bits, counted
    ) in
  elim known.if-not-is_null.branch [
    inl way ↦
      let same_bytes : known.extend_from_slice.ensures.value.0 ≡ known.to_le_bytes.result =
        equal_clones known.to_le_bytes.result known.extend_from_slice.ensures.value.0 known.extend_from_slice.ensures.value.1 in
      let updated : way.borrow-deref_mut.new ≡ with_bit known.loop-row.validity known.loop-row.row =
        grind only (way.set_bit.ensures.value, way.deref_mut.ensures.before, way.deref_mut.ensures.after) in
      let next_bits : validity_upto known.args.bytes.now (suc known.loop-row.row) ≡ with_bit (validity_upto known.args.bytes.now known.loop-row.row) known.loop-row.row =
        grind only (same_null, way.if-not-is_null.is) in
      let next_row : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≡ suc known.loop-row.row =
        grind only (
          known.wide_words.address_space, known.nrows.range, known.loop-row-test.is,
          known.ranges-loop-row.row
        ) in
      let bits_now : known.if-not-is_null.validity ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (updated, next_bits, next_row, way.validity-is, known.loop-row.invariant) in
      let same_len : length known.if-not-is_null.validity ≡ vlen known.nrows.result =
        grind only (updated, way.validity-is, length-set, known.loop-row.invariant) in
      let row_bytes_now : known.to_le_bytes.result ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (known.to_le_bytes.ensures.value) in
      let appended : known.borrow-extend_from_slice.new ≡ known.loop-row.out ++ known.to_le_bytes.result =
        grind only (same_bytes, known.extend_from_slice.ensures.value.2) in
      let next_vals : values_upto known.args.bytes.now (suc known.loop-row.row) ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row =
        grind only (same_null, same_val, way.if-not-is_null.is, row_bytes_now) in
      let out_now : known.borrow-extend_from_slice.new ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (appended, next_vals, next_row, known.loop-row.invariant, same_null, same_val, row_bytes_now, way.if-not-is_null.is) in
      let quiet_here : ¬ row_over known.args.bytes.now known.loop-row.row =
        grind only (
          known.eval_row.ensures.value, known.in-Ok.is,
          known.a_null.is, known.b_null.is,
          known.bit_is_set.ensures.value, known.bit_is_set-2.ensures.value,
          known.load_i32-a_val.ensures.value, known.load_i32-b_val.ensures.value,
          a_place, b_place, a_bits, b_bits, counted,
          known.loop-row.invariant, known.loop-row-test.is
        ) in
      let quiet_next : (j : ℕ) → ltb j ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) ≡ true → ¬ row_over known.args.bytes.now j =
        λ j below over.
          let earlier : (j < known.loop-row.row) ⊎ (known.loop-row.row ≤ j) = omega in
          elim earlier [
            inl before ↦ known.loop-row.invariant.5 j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ known.loop-row.row = grind only (below, later, next_row) in
              quiet_here (grind only (same_j, over))
          ] in
      grind only (
        same_null, same_val, same_bytes, bits_now, same_len, out_now, quiet_next, length-set,
        way.if-not-is_null.is, way.validity-is,
        known.loop-row.invariant, known.loop-row-test.is, known.wide_words,
        known.to_le_bytes.ensures.value, known.extend_from_slice.ensures.value.2,
        counted
      )
  | inr way ↦
      let same_bytes : known.extend_from_slice.ensures.value.0 ≡ known.to_le_bytes.result =
        equal_clones known.to_le_bytes.result known.extend_from_slice.ensures.value.0 known.extend_from_slice.ensures.value.1 in
      let next_bits : validity_upto known.args.bytes.now (suc known.loop-row.row) ≡ validity_upto known.args.bytes.now known.loop-row.row =
        grind only (same_null, way.if-not-is_null.is) in
      let next_row : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≡ suc known.loop-row.row =
        grind only (
          known.wide_words.address_space, known.nrows.range, known.loop-row-test.is,
          known.ranges-loop-row.row
        ) in
      let bits_now : known.if-not-is_null.validity ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (next_bits, next_row, way.validity-is, known.loop-row.invariant) in
      let row_bytes_now : known.to_le_bytes.result ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (known.to_le_bytes.ensures.value) in
      let appended : known.borrow-extend_from_slice.new ≡ known.loop-row.out ++ known.to_le_bytes.result =
        grind only (same_bytes, known.extend_from_slice.ensures.value.2) in
      let next_vals : values_upto known.args.bytes.now (suc known.loop-row.row) ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row =
        grind only (same_null, same_val, way.if-not-is_null.is, row_bytes_now) in
      let out_now : known.borrow-extend_from_slice.new ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (appended, next_vals, next_row, known.loop-row.invariant, same_null, same_val, row_bytes_now, way.if-not-is_null.is) in
      let quiet_here : ¬ row_over known.args.bytes.now known.loop-row.row =
        grind only (
          known.eval_row.ensures.value, known.in-Ok.is,
          known.a_null.is, known.b_null.is,
          known.bit_is_set.ensures.value, known.bit_is_set-2.ensures.value,
          known.load_i32-a_val.ensures.value, known.load_i32-b_val.ensures.value,
          a_place, b_place, a_bits, b_bits, counted,
          known.loop-row.invariant, known.loop-row-test.is
        ) in
      let quiet_next : (j : ℕ) → ltb j ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) ≡ true → ¬ row_over known.args.bytes.now j =
        λ j below over.
          let earlier : (j < known.loop-row.row) ⊎ (known.loop-row.row ≤ j) = omega in
          elim earlier [
            inl before ↦ known.loop-row.invariant.5 j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ known.loop-row.row = grind only (below, later, next_row) in
              quiet_here (grind only (same_j, over))
          ] in
      grind only (
        same_null, same_val, same_bytes, bits_now, out_now, quiet_next,
        way.if-not-is_null.is, way.validity-is,
        known.loop-row.invariant, known.loop-row-test.is, known.wide_words,
        known.to_le_bytes.ensures.value, known.extend_from_slice.ensures.value.2,
        counted
      )
  ]

pub run_batch-returns {𝓁} : run_batch-returns-goal {𝓁}
run_batch-returns known =
  let formed : well_formed known.args.bytes.now ≡ true =
    grind only (known.loop-row.invariant) in
  let same_row : known.loop-row.row ≡ known.nrows.result =
    grind only (known.loop-row.is-between, known.loop-row-test.is) in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
  let quiet : no_overflow known.args.bytes.now =
    grind only (known.loop-row.invariant, same_row, counted) in
  let status : known.to_le_bytes-2.result ≡ little_endian 4 0 =
    grind only (known.to_le_bytes-2.ensures.value) in
  let counted_bytes : known.to_le_bytes-3.result ≡ little_endian 4 (nrows_of known.args.bytes.now) =
    grind only (known.to_le_bytes-3.ensures.value, known.read_u32.range, known.nrows.is, counted) in
  let validity_bytes : known.deref.result.now ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (known.deref.ensures.value, known.loop-row.invariant, same_row, counted) in
  let value_bytes : known.deref-2.result.now ≡ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (known.deref-2.ensures.value, known.loop-row.invariant, same_row, counted) in
  let magic : known.extend_from_slice-2.ensures.value.0 ≡ 82 ∷ 83 ∷ 79 ∷ 49 ∷ [] =
    equal_clones (82 ∷ 83 ∷ 79 ∷ 49 ∷ []) known.extend_from_slice-2.ensures.value.0 known.extend_from_slice-2.ensures.value.1 in
  let status_clones : known.extend_from_slice-3.ensures.value.0 ≡ known.to_le_bytes-2.result =
    equal_clones known.to_le_bytes-2.result known.extend_from_slice-3.ensures.value.0 known.extend_from_slice-3.ensures.value.1 in
  let count_clones : known.extend_from_slice-4.ensures.value.0 ≡ known.to_le_bytes-3.result =
    equal_clones known.to_le_bytes-3.result known.extend_from_slice-4.ensures.value.0 known.extend_from_slice-4.ensures.value.1 in
  let validity_clones : known.extend_from_slice-5.ensures.value.0 ≡ known.deref.result.now =
    equal_clones known.deref.result.now known.extend_from_slice-5.ensures.value.0 known.extend_from_slice-5.ensures.value.1 in
  let value_clones : known.extend_from_slice-6.ensures.value.0 ≡ known.deref-2.result.now =
    equal_clones known.deref-2.result.now known.extend_from_slice-6.ensures.value.0 known.extend_from_slice-6.ensures.value.1 in
  let encoded : known.borrow-extend_from_slice-6.new ≡ success_encoding known.args.bytes.now =
    grind only (
      magic, status, status_clones, counted_bytes, count_clones,
      validity_bytes, validity_clones, value_bytes, value_clones,
      known.new-encoded.ensures.value,
      known.extend_from_slice-2.ensures.value.2,
      known.extend_from_slice-3.ensures.value.2,
      known.extend_from_slice-4.ensures.value.2,
      known.push.ensures.value,
      known.extend_from_slice-5.ensures.value.2,
      known.extend_from_slice-6.ensures.value.2
    ) in
  grind only (formed, quiet, encoded)
"""


def generate_specs(project: Project) -> str:
    if len(project.outputs) != 1:
        raise ValueError("Milestone 1 contracts cover one output expression")
    _, expr = project.outputs[0]
    params = _params(project)
    lines = [
        "from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌%◌, ◌^◌",
        "from RattleIntegers.Integer use eqb_ℤ, leb_ℤ, ltb_ℤ, negsuc",
        "from RattleGenerated.Prelude use Bool, Err, Ok, Result, bit_and, bit_or, eqb, false, leb, ltb, true, not, pos, ℤ, ◌+ℤ◌, ◌-ℤ◌, ◌*ℤ◌, ◌≡◌, ◌⊎◌, ◌&&◌",
        "from Rattle.core.specs.Numbers.Int use Fits, signed, unsigned, wrapped",
        "from Rattle.core.specs.Numbers.Bits use little_endian, of_little_endian",
        "from native.List use get_or, length, replicate, set",
        "from std.List use List, [], ◌++◌, ◌∷◌",
        "from std.Bool use cond",
        "",
    ]
    emitter = _Spec(params)
    null_name, val_name, over_name = emitter.emit(expr)
    lines.extend(emitter.lines)
    result_ty = _result_type(expr.dtype)
    lines.append("")
    lines.append(f"abbrev pub agrees : Result (Bool × {result_ty}) ℕ → {params.types} → Type 0")
    lines.append(f"agrees result {params.names} =")
    lines.append(f"    (({over_name} {params.names}) → (result ≡ Err 1))")
    lines.append(
        f"    × ((¬ {over_name} {params.names}) → (result ≡ Ok ({null_name} {params.names}, {val_name} {params.names})))"
    )
    lines.append("")
    lines.extend(_batch_specs(project, null_name, val_name, over_name))
    return "\n".join(lines)


class _Params:
    def __init__(self, project: Project):
        self.fields = project.inputs
        names = []
        types = []
        for field in project.inputs:
            names.append(f"{field.name}_null")
            names.append(f"{field.name}_val")
            types.append("Bool")
            types.append("Bool" if field.dtype is DataType.BOOL else "ℤ")
        self.names = " ".join(names)
        self.types = " → ".join(types) if types else "⊤"


class _Spec:
    def __init__(self, params: _Params):
        self.params = params
        self.lines: list[str] = []
        self.next_id = 0

    def fresh(self) -> str:
        name = f"e{self.next_id}"
        self.next_id += 1
        return name

    def emit(self, expr: Expr) -> tuple[str, str, str]:
        ident = self.fresh()
        binders = self.params.names
        tys = self.params.types
        val_ty = "Bool" if expr.dtype is DataType.BOOL else "ℤ"

        if isinstance(expr, Column):
            field = self.params.fields[expr.index]
            self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{field.name}_null")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, f"{field.name}_val")
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, Literal):
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "true" if expr.value is None else "false")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, _lit(expr))
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, CastNull):
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "true")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, _zero(expr.dtype))
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, IsNull):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "false")
            self._abbrev(f"{ident}_val", tys, "Bool", binders, f"{child[0]} {binders}")
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, IsNotNull):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "false")
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({child[0]} {binders}) false true",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, Not):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{child[0]} {binders}")
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({child[0]} {binders}) false (cond ({child[1]} {binders}) false true)",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, And):
            self._logic(ident, expr, binders, tys, is_and=True)
        elif isinstance(expr, Or):
            self._logic(ident, expr, binders, tys, is_and=False)
        elif isinstance(expr, Compare):
            left = self.emit(expr.left)
            right = self.emit(expr.right)
            self._abbrev(
                f"{ident}_null",
                tys,
                "Bool",
                binders,
                f"cond ({left[0]} {binders}) true ({right[0]} {binders})",
            )
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({left[0]} {binders}) false (cond ({right[0]} {binders}) false ({_cmp(expr, left[1], right[1], binders)}))",
            )
            self._abbrev(
                f"{ident}_over",
                tys,
                "Type 0",
                binders,
                f"({left[2]} {binders}) ⊎ ({right[2]} {binders})",
            )
        elif isinstance(expr, Arith):
            self._arith(ident, expr, binders, tys)
        elif isinstance(expr, Cast):
            self._cast(ident, expr, binders, tys)
        elif isinstance(expr, CaseWhen):
            self._case(ident, expr, binders, tys, val_ty)
        else:
            raise TypeError(type(expr))
        return f"{ident}_null", f"{ident}_val", f"{ident}_over"

    def _logic(self, ident: str, expr: And | Or, binders: str, tys: str, is_and: bool) -> None:
        left = self.emit(expr.left)
        right = self.emit(expr.right)
        # FALSE AND and TRUE OR skip the right operand, matching Spark and the kernel.
        skip = (
            f"cond ({left[0]} {binders}) false (cond ({left[1]} {binders}) false true)"
            if is_and
            else f"cond ({left[0]} {binders}) false ({left[1]} {binders})"
        )
        self._abbrev(f"{ident}_skip", tys, "Bool", binders, skip)
        if is_and:
            null_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) true "
                f"(cond ({right[1]} {binders}) false "
                f"(cond ({left[0]} {binders}) true false)))"
            )
            val_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) false ({right[1]} {binders}))"
            )
        else:
            null_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) true "
                f"(cond ({right[1]} {binders}) false "
                f"(cond ({left[0]} {binders}) true false)))"
            )
            val_body = (
                f"cond ({ident}_skip {binders}) true "
                f"(cond ({right[0]} {binders}) false ({right[1]} {binders}))"
            )
        self._abbrev(f"{ident}_null", tys, "Bool", binders, null_body)
        self._abbrev(f"{ident}_val", tys, "Bool", binders, val_body)
        self._abbrev(
            f"{ident}_over",
            tys,
            "Type 0",
            binders,
            f"({left[2]} {binders}) ⊎ (({ident}_skip {binders} ≡ false) × ({right[2]} {binders}))",
        )

    def _arith(self, ident: str, expr: Arith, binders: str, tys: str) -> None:
        left = self.emit(expr.left)
        right = self.emit(expr.right)
        op = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}[expr.op]
        bits = 32 if expr.dtype is DataType.INT32 else 64
        raw = f"(({left[1]} {binders}) {op} ({right[1]} {binders}))"
        null_body = f"cond ({left[0]} {binders}) true ({right[0]} {binders})"
        if expr.overflow is OverflowMode.LEGACY:
            val_body = f"cond ({null_body}) (pos 0) (wrapped {bits} {raw})"
            over_extra = "⊥"
        else:
            val_body = f"cond ({null_body}) (pos 0) {raw}"
            over_extra = f"¬ Fits {bits} {raw}"
        self._abbrev(f"{ident}_null", tys, "Bool", binders, null_body)
        self._abbrev(f"{ident}_val", tys, "ℤ", binders, val_body)
        self._abbrev(
            f"{ident}_over",
            tys,
            "Type 0",
            binders,
            f"({left[2]} {binders}) ⊎ ({right[2]} {binders}) ⊎ "
            f"((({left[0]} {binders}) ≡ false) × (({right[0]} {binders}) ≡ false) × ({over_extra}))",
        )

    def _cast(self, ident: str, expr: Cast, binders: str, tys: str) -> None:
        child = self.emit(expr.child)
        self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{child[0]} {binders}")
        if expr.dtype is DataType.INT32 and expr.child.dtype is DataType.INT64:
            if expr.overflow is OverflowMode.LEGACY:
                val = f"cond ({child[0]} {binders}) (pos 0) (wrapped 32 ({child[1]} {binders}))"
                extra = "⊥"
            else:
                val = f"cond ({child[0]} {binders}) (pos 0) ({child[1]} {binders})"
                extra = f"¬ Fits 32 ({child[1]} {binders})"
            self._abbrev(f"{ident}_val", tys, "ℤ", binders, val)
            self._abbrev(
                f"{ident}_over",
                tys,
                "Type 0",
                binders,
                f"({child[2]} {binders}) ⊎ ((({child[0]} {binders}) ≡ false) × ({extra}))",
            )
        else:
            self._abbrev(
                f"{ident}_val",
                tys,
                "ℤ",
                binders,
                f"cond ({child[0]} {binders}) (pos 0) ({child[1]} {binders})",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")

    def _case(self, ident: str, expr: CaseWhen, binders: str, tys: str, val_ty: str) -> None:
        # Fold branches from the end so each abbreviation names the remaining CASE.
        rest_null = f"{ident}_else_null"
        rest_val = f"{ident}_else_val"
        rest_over = f"{ident}_else_over"
        if expr.otherwise is None:
            self._abbrev(rest_null, tys, "Bool", binders, "true")
            self._abbrev(rest_val, tys, val_ty, binders, _zero(expr.dtype))
            self._abbrev(rest_over, tys, "Type 0", binders, "⊥")
        else:
            otherwise = self.emit(expr.otherwise)
            self._abbrev(rest_null, tys, "Bool", binders, f"{otherwise[0]} {binders}")
            self._abbrev(rest_val, tys, val_ty, binders, f"{otherwise[1]} {binders}")
            self._abbrev(rest_over, tys, "Type 0", binders, f"{otherwise[2]} {binders}")

        for index, (cond, value) in reversed(list(enumerate(expr.branches))):
            c = self.emit(cond)
            v = self.emit(value)
            taken = f"cond ({c[0]} {binders}) false ({c[1]} {binders})"
            prefix = f"{ident}_b{index}"
            self._abbrev(f"{prefix}_taken", tys, "Bool", binders, taken)
            self._abbrev(
                f"{prefix}_null",
                tys,
                "Bool",
                binders,
                f"cond ({prefix}_taken {binders}) ({v[0]} {binders}) ({rest_null} {binders})",
            )
            self._abbrev(
                f"{prefix}_val",
                tys,
                val_ty,
                binders,
                f"cond ({prefix}_taken {binders}) ({v[1]} {binders}) ({rest_val} {binders})",
            )
            self._abbrev(
                f"{prefix}_over",
                tys,
                "Type 0",
                binders,
                f"({c[2]} {binders}) ⊎ "
                f"((({prefix}_taken {binders}) ≡ true) × ({v[2]} {binders})) ⊎ "
                f"((({prefix}_taken {binders}) ≡ false) × ({rest_over} {binders}))",
            )
            rest_null, rest_val, rest_over = f"{prefix}_null", f"{prefix}_val", f"{prefix}_over"

        self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{rest_null} {binders}")
        self._abbrev(f"{ident}_val", tys, val_ty, binders, f"{rest_val} {binders}")
        self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{rest_over} {binders}")

    def _abbrev(self, name: str, tys: str, result: str, binders: str, body: str) -> None:
        self.lines.append(f"abbrev pub {name} : {tys} → {result}")
        self.lines.append(f"{name} {binders} = {body}")
        self.lines.append("")


def _params(project: Project) -> _Params:
    return _Params(project)


def _result_type(dtype: DataType) -> str:
    return "Bool" if dtype is DataType.BOOL else "ℤ"


def _zero(dtype: DataType) -> str:
    return "false" if dtype is DataType.BOOL else "pos 0"


def _lit(expr: Literal) -> str:
    if expr.value is None:
        return _zero(expr.dtype)
    if expr.dtype is DataType.BOOL:
        return "true" if expr.value else "false"
    value = int(expr.value)
    if value < 0:
        return f"negsuc {abs(value) - 1}"
    return f"pos {value}"


def _batch_specs(project: Project, null_name: str, val_name: str, over_name: str) -> list[str]:
    """Specify decoding, the row loop, LSB-first validity, and overflow bytes."""
    out_dtype = project.outputs[0][1].dtype
    out_code = {DataType.INT32: 1, DataType.INT64: 2, DataType.BOOL: 3}[out_dtype]
    lines = [
        "abbrev pub byte_at : List ℕ → ℕ → ℕ",
        "byte_at bytes at = get_or bytes at 0",
        "",
        "abbrev pub le32 : List ℕ → ℕ → ℕ",
        "le32 bytes at = of_little_endian (byte_at bytes at ∷ byte_at bytes (at + 1) ∷ byte_at bytes (at + 2) ∷ byte_at bytes (at + 3) ∷ [])",
        "",
        "abbrev pub i32_at : List ℕ → ℕ → ℤ",
        "i32_at bytes at = signed 32 (le32 bytes at)",
        "",
        "abbrev pub le64 : List ℕ → ℕ → ℕ",
        "le64 bytes at = of_little_endian (byte_at bytes at ∷ byte_at bytes (at + 1) ∷ byte_at bytes (at + 2) ∷ byte_at bytes (at + 3) ∷ byte_at bytes (at + 4) ∷ byte_at bytes (at + 5) ∷ byte_at bytes (at + 6) ∷ byte_at bytes (at + 7) ∷ [])",
        "",
        "abbrev pub i64_at : List ℕ → ℕ → ℤ",
        "i64_at bytes at = signed 64 (le64 bytes at)",
        "",
        "abbrev pub with_bit : List ℕ → ℕ → List ℕ",
        "with_bit bytes index = set bytes (index / 8) (bit_or (get_or bytes (index / 8) 0) (2 ^ (index % 8)))",
        "",
        "abbrev pub bit_set : List ℕ → ℕ → ℕ → Bool",
        "bit_set bytes start index = not (eqb (bit_and (byte_at bytes (start + index / 8)) (2 ^ (index % 8))) 0)",
        "",
        "abbrev pub vlen : ℕ → ℕ",
        "vlen nrows = (nrows + 7) / 8",
        "",
        "abbrev pub nrows_of : List ℕ → ℕ",
        "nrows_of bytes = le32 bytes 4",
        "",
    ]
    offset = "12"
    col_ok = []
    for index, field in enumerate(project.inputs):
        width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[field.dtype]
        code = {DataType.INT32: 1, DataType.INT64: 2, DataType.BOOL: 3}[field.dtype]
        lines += [
            f"abbrev pub c{index}_valid : List ℕ → ℕ",
            f"c{index}_valid bytes = {offset} + 1",
            "",
            f"abbrev pub c{index}_vals : List ℕ → ℕ",
            f"c{index}_vals bytes = c{index}_valid bytes + vlen (nrows_of bytes)",
            "",
            f"abbrev pub c{index}_end : List ℕ → ℕ",
            f"c{index}_end bytes = c{index}_vals bytes + nrows_of bytes * {width}",
            "",
            f"abbrev pub c{index}_ok : List ℕ → Bool",
            f"c{index}_ok bytes = eqb (byte_at bytes ({offset})) {code} && leb (c{index}_end bytes) (length bytes)",
            "",
        ]
        if field.dtype is DataType.BOOL:
            val = f"not (eqb (byte_at bytes (c{index}_vals bytes + row)) 0)"
            val_ty = "Bool"
        elif field.dtype is DataType.INT64:
            val = f"i64_at bytes (c{index}_vals bytes + row * 8)"
            val_ty = "ℤ"
        else:
            val = f"i32_at bytes (c{index}_vals bytes + row * 4)"
            val_ty = "ℤ"
        lines += [
            f"abbrev pub c{index}_null : List ℕ → ℕ → Bool",
            f"c{index}_null bytes row = not (bit_set bytes (c{index}_valid bytes) row)",
            "",
            f"abbrev pub c{index}_val : List ℕ → ℕ → {val_ty}",
            f"c{index}_val bytes row = {val}",
            "",
        ]
        col_ok.append(f"c{index}_ok bytes")
        offset = f"c{index}_end bytes"

    arg_names = []
    for index in range(len(project.inputs)):
        arg_names.append(f"(c{index}_null bytes row)")
        arg_names.append(f"(c{index}_val bytes row)")
    args = " ".join(arg_names)
    row_ty = "Bool" if out_dtype is DataType.BOOL else "ℤ"
    lines += [
        "abbrev pub row_over : List ℕ → ℕ → Type 0",
        f"row_over bytes row = {over_name} {args}",
        "",
        "abbrev pub row_null : List ℕ → ℕ → Bool",
        f"row_null bytes row = {null_name} {args}",
        "",
        f"abbrev pub row_val : List ℕ → ℕ → {row_ty}",
        f"row_val bytes row = {val_name} {args}",
        "",
        "abbrev pub header_ok : List ℕ → Bool",
        "header_ok bytes = leb 12 (length bytes) && eqb (byte_at bytes 0) 82 && eqb (byte_at bytes 1) 83 && eqb (byte_at bytes 2) 75 && eqb (byte_at bytes 3) 49 && eqb (le32 bytes 8) "
        + str(len(project.inputs)),
        "",
        "abbrev pub well_formed : List ℕ → Bool",
        "well_formed bytes = header_ok bytes" + "".join(f" && {name}" for name in col_ok),
        "",
        "abbrev pub some_overflow : List ℕ → Type 0",
        "some_overflow bytes = (row : ℕ) × (ltb row (nrows_of bytes) ≡ true) × row_over bytes row",
        "",
        "abbrev pub no_overflow : List ℕ → Type 0",
        "no_overflow bytes = (row : ℕ) → (ltb row (nrows_of bytes) ≡ true) → ¬ row_over bytes row",
        "",
        "abbrev pub no_overflow_before : List ℕ → ℕ → Type 0",
        "no_overflow_before bytes row = (j : ℕ) → (ltb j row ≡ true) → ¬ row_over bytes j",
        "",
    ]
    zeros = {
        DataType.BOOL: "0 ∷ []",
        DataType.INT32: "0 ∷ 0 ∷ 0 ∷ 0 ∷ []",
        DataType.INT64: "0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ []",
    }[out_dtype]
    width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[out_dtype]
    bits = {DataType.BOOL: None, DataType.INT32: 32, DataType.INT64: 64}[out_dtype]
    if out_dtype is DataType.BOOL:
        payload = "cond (row_val bytes row) (1 ∷ []) (0 ∷ [])"
    else:
        payload = f"little_endian {width} (unsigned {bits} (row_val bytes row))"
    lines += [
        "abbrev pub row_bytes : List ℕ → ℕ → List ℕ",
        f"row_bytes bytes row = cond (row_null bytes row) ({zeros}) ({payload})",
        "",
        "abbrev pub values_upto : List ℕ → ℕ → List ℕ",
        "values_upto bytes zero = []",
        "values_upto bytes (suc row) = values_upto bytes row ++ row_bytes bytes row",
        "",
        "abbrev pub validity_upto : List ℕ → ℕ → List ℕ",
        "validity_upto bytes zero = replicate (vlen (nrows_of bytes)) 0",
        "validity_upto bytes (suc row) = cond (row_null bytes row) (validity_upto bytes row) (with_bit (validity_upto bytes row) row)",
        "",
        "abbrev pub success_encoding : List ℕ → List ℕ",
        "success_encoding bytes = (82 ∷ 83 ∷ 79 ∷ 49 ∷ []) ++ little_endian 4 0 ++ little_endian 4 (nrows_of bytes) ++ ("
        + str(out_code)
        + " ∷ []) ++ validity_upto bytes (nrows_of bytes) ++ values_upto bytes (nrows_of bytes)",
        "",
    ]
    lines += [
        "abbrev pub overflow_encoding : List ℕ",
        "overflow_encoding = 82 ∷ 83 ∷ 79 ∷ 49 ∷ 1 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ []",
        "",
        "abbrev pub batch_agrees : Result (List ℕ) ℕ → List ℕ → Type 0",
        "batch_agrees result bytes =",
        "    ((well_formed bytes ≡ false) → (result ≡ Err 4))",
        "    × ((well_formed bytes ≡ true) → some_overflow bytes → (result ≡ Ok overflow_encoding))",
        "    × ((well_formed bytes ≡ true) → no_overflow bytes → (result ≡ Ok (success_encoding bytes)))",
        "",
    ]
    return lines


def generate_invariants() -> str:
    """Loop invariant for the generated `run_batch` row loop."""
    return """from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.kernel.crate.given use run_batch-given
from Rattle.kernel.specs use no_overflow_before, validity_upto, values_upto, vlen, well_formed
from Prim.Native.Nat use ◌≤◌
from native.List use length
from RattleGenerated.Prelude use true
from std.Path use ◌≡◌

abbrev pub run_batch {𝓁} : run_batch-given {𝓁, _}
run_batch = record {
  loop-row = λ now.
    (now.row ≤ now.nrows)
    × (length now.validity ≡ vlen now.nrows)
    × (now.validity ≡ validity_upto now.bytes.now now.row)
    × (now.out ≡ values_upto now.bytes.now now.row)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now now.row;
}
"""


def _cmp(expr: Compare, left: str, right: str, binders: str) -> str:
    lv = f"({left} {binders})"
    rv = f"({right} {binders})"
    op = expr.op
    if expr.left.dtype is DataType.BOOL:
        same = f"cond ({lv}) ({rv}) (cond ({rv}) false true)"
        less = f"cond ({lv}) false ({rv})"
        greater = f"cond ({rv}) false ({lv})"
        if op == "eq":
            return same
        if op == "neq":
            return f"not ({same})"
        if op == "lt":
            return less
        if op == "gt":
            return greater
        if op == "le":
            return f"cond ({same}) true ({less})"
        if op == "ge":
            return f"cond ({same}) true ({greater})"
        raise ValueError(op)
    if op == "eq":
        return f"eqb_ℤ {lv} {rv}"
    if op == "neq":
        return f"not (eqb_ℤ {lv} {rv})"
    if op == "lt":
        return f"ltb_ℤ {lv} {rv}"
    if op == "le":
        return f"leb_ℤ {lv} {rv}"
    if op == "gt":
        return f"ltb_ℤ {rv} {lv}"
    if op == "ge":
        return f"leb_ℤ {rv} {lv}"
    raise ValueError(op)
