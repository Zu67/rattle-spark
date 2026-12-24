"""Generate full functional AnTT contracts for a Milestone 1 expression.

The contract is a biconditional. On ANSI overflow, `eval_row` must return
`Err 1`. Otherwise it must return exactly the specified null flag and value,
including the zero placeholder stored for a NULL result. A body that returns
a constant does not satisfy the contract.
"""

from __future__ import annotations

from rattle_core.helpers import (
    HelperPlan,
    aligned_plans,
    all_expression_spec_names,
    unfolding_names,
    _number_process_children,
)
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
)
from rattle_core.batch_proofs import (
    column_spec_imports,
    generate_invariants_record,
    generate_loop_proofs,
    loop_goal_imports,
)
from rattle_core.planner import current_decomposition, plan_simd_decomposition
from rattle_core.simd_lowering import (
    dag_bridge_lemma_names,
    effective_variant,
    filter_simd_spec_reuse,
    generate_tile8_part_specs,
    generate_tile8_proof,
    generate_tile8_spec,
    uses_simd,
)
from rattle_core.idents import col_ident
from rattle_core.types import DataType, OverflowMode
from rattle_core.variants import DEFAULT_VARIANT, KernelVariant

PROOFS = """from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where

from Rattle.core.specs.Lemmas.Auto use with_elements, with_powers
from Rattle.core.specs.Lemmas.Traits.Clone use equal_clones
from native.List use
    drop, drop-append_of_le, drop-drop, drop-eq-get_or-cons, drop-length, drop-replicate, drop-set-add, drop-set_of_lt, drop-take, drop_left, get_or,
    take-append_of_le, take-replicate, take-set, take-set_of_le,
    get_or-drop, get_or-take, get_or-replicate, get_or-set_same, get_or-set-ne, ext_get_or, length, length-append, length-drop, length-replicate, length-set, length-take_of_le,
    replicate, set, set-eq-take-append-cons-drop, take, take-append-drop, take-take, take_left
from Rattle.core.specs.Numbers.Bits use little_endian, of_little_endian
from Rattle.core.specs.Numbers.Int use Fits, signed, unsigned, wrapped
from Rattle.core.specs.Sequences.Slice use between
from Rattle.kernel.crate.needs use
    eval_row-returns-goal, eval_row-returns-then-overflow-goal, load_i32-returns-goal, load_i64-returns-goal, read_u32-returns-goal,
    window4-returns-goal, window8-returns-goal,
    run_batch-loop-row-init-goal, run_batch-loop-row-preserved-goal,
    run_batch-returns-goal, run_batch-returns-in-Err-goal,
    store_bool-returns-goal, store_i32-returns-goal, store_i64-returns-goal
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌%◌, ◌/◌, ◌^◌
from RattleLanguage.Target use address_space, word_bytes
from Rattle.kernel.specs use
    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64,
    bit_set, no_overflow, no_overflow_before, nrows_of, overflow_encoding, put_bool, put_byte, put_bytes, put_i32, put_i64, row_null, row_val, some_overflow,
    row_bytes, row_over, stamp_header, success_encoding, validity_upto, values_upto, vlen, well_formed, window, with_bit
from Prim.Native.Nat use ◌*◌
from RattleGenerated.Prelude use List, Ok, Err, Result, Bool, ℤ, [], bit_and, bit_or, cond, eqb, false, leb, not, true, ltb, pos, ◌∷◌, ◌++◌, ◌⊎◌, ◌≢◌, ◌&&◌
from Prim.Native.Nat use ◌-◌, ◌<◌, ◌≤◌
from std.Logic use inl, inr
from std.List use append-nil, append_assoc
from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌

pub ruleset default_tactic = (with_elements, with_powers)

pub window-length : (bytes : List ℕ) (at width : ℕ) → at + width ≤ length bytes → length (drop at (take (at + width) bytes)) ≡ width
window-length bytes at width bound =
  let taken : length (take (at + width) bytes) ≡ at + width = length-take_of_le (at + width) bytes bound in
  let dropped : length (drop at (take (at + width) bytes)) ≡ length (take (at + width) bytes) - at =
    length-drop at (take (at + width) bytes) in
  grind only (taken, dropped, bound)

pub bytes-window4 : (bytes : List ℕ) (at : ℕ) → at + 4 ≤ length bytes →
    drop at (take (at + 4) bytes)
      ≡ get_or bytes at 0 ∷ get_or bytes (at + 1) 0 ∷ get_or bytes (at + 2) 0 ∷ get_or bytes (at + 3) 0 ∷ []
bytes-window4 bytes at bound =
  let prefix = take (at + 4) bytes in
  let plen : length prefix ≡ at + 4 = length-take_of_le (at + 4) bytes bound in
  let d0 : drop at prefix ≡ get_or prefix at 0 ∷ drop (suc at) prefix =
    drop-eq-get_or-cons prefix at 0 (grind only (plen)) in
  let d1 : drop (suc at) prefix ≡ get_or prefix (suc at) 0 ∷ drop (suc (suc at)) prefix =
    drop-eq-get_or-cons prefix (suc at) 0 (grind only (plen)) in
  let d2 : drop (suc (suc at)) prefix ≡ get_or prefix (suc (suc at)) 0 ∷ drop (suc (suc (suc at))) prefix =
    drop-eq-get_or-cons prefix (suc (suc at)) 0 (grind only (plen)) in
  let d3 : drop (suc (suc (suc at))) prefix ≡ get_or prefix (suc (suc (suc at))) 0 ∷ drop (suc (suc (suc (suc at)))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc at))) 0 (grind only (plen)) in
  let done : drop (at + 4) prefix ≡ [] = grind only (plen, drop-length prefix) in
  let g0 : get_or prefix at 0 ≡ get_or bytes at 0 = get_or-take (at + 4) bytes at 0 (grind only (plen)) in
  let g1 : get_or prefix (at + 1) 0 ≡ get_or bytes (at + 1) 0 = get_or-take (at + 4) bytes (at + 1) 0 (grind only (plen)) in
  let g2 : get_or prefix (at + 2) 0 ≡ get_or bytes (at + 2) 0 = get_or-take (at + 4) bytes (at + 2) 0 (grind only (plen)) in
  let g3 : get_or prefix (at + 3) 0 ≡ get_or bytes (at + 3) 0 = get_or-take (at + 4) bytes (at + 3) 0 (grind only (plen)) in
  grind only (d0, d1, d2, d3, done, g0, g1, g2, g3, plen)

pub bytes-window8 : (bytes : List ℕ) (at : ℕ) → at + 8 ≤ length bytes →
    drop at (take (at + 8) bytes)
      ≡ get_or bytes at 0 ∷ get_or bytes (at + 1) 0 ∷ get_or bytes (at + 2) 0 ∷ get_or bytes (at + 3) 0
        ∷ get_or bytes (at + 4) 0 ∷ get_or bytes (at + 5) 0 ∷ get_or bytes (at + 6) 0 ∷ get_or bytes (at + 7) 0 ∷ []
bytes-window8 bytes at bound =
  let prefix = take (at + 8) bytes in
  let plen : length prefix ≡ at + 8 = length-take_of_le (at + 8) bytes bound in
  let d0 : drop at prefix ≡ get_or prefix at 0 ∷ drop (suc at) prefix =
    drop-eq-get_or-cons prefix at 0 (grind only (plen)) in
  let d1 : drop (suc at) prefix ≡ get_or prefix (suc at) 0 ∷ drop (suc (suc at)) prefix =
    drop-eq-get_or-cons prefix (suc at) 0 (grind only (plen)) in
  let d2 : drop (suc (suc at)) prefix ≡ get_or prefix (suc (suc at)) 0 ∷ drop (suc (suc (suc at))) prefix =
    drop-eq-get_or-cons prefix (suc (suc at)) 0 (grind only (plen)) in
  let d3 : drop (suc (suc (suc at))) prefix ≡ get_or prefix (suc (suc (suc at))) 0 ∷ drop (suc (suc (suc (suc at)))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc at))) 0 (grind only (plen)) in
  let d4 : drop (suc (suc (suc (suc at)))) prefix ≡ get_or prefix (suc (suc (suc (suc at)))) 0 ∷ drop (suc (suc (suc (suc (suc at))))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc (suc at)))) 0 (grind only (plen)) in
  let d5 : drop (suc (suc (suc (suc (suc at))))) prefix ≡ get_or prefix (suc (suc (suc (suc (suc at))))) 0 ∷ drop (suc (suc (suc (suc (suc (suc at)))))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc (suc (suc at))))) 0 (grind only (plen)) in
  let d6 : drop (suc (suc (suc (suc (suc (suc at)))))) prefix ≡ get_or prefix (suc (suc (suc (suc (suc (suc at)))))) 0 ∷ drop (suc (suc (suc (suc (suc (suc (suc at))))))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc (suc (suc (suc at)))))) 0 (grind only (plen)) in
  let d7 : drop (suc (suc (suc (suc (suc (suc (suc at))))))) prefix ≡ get_or prefix (suc (suc (suc (suc (suc (suc (suc at))))))) 0 ∷ drop (suc (suc (suc (suc (suc (suc (suc (suc at)))))))) prefix =
    drop-eq-get_or-cons prefix (suc (suc (suc (suc (suc (suc (suc at))))))) 0 (grind only (plen)) in
  let done : drop (at + 8) prefix ≡ [] = grind only (plen, drop-length prefix) in
  let g0 : get_or prefix at 0 ≡ get_or bytes at 0 = get_or-take (at + 8) bytes at 0 (grind only (plen)) in
  let g1 : get_or prefix (at + 1) 0 ≡ get_or bytes (at + 1) 0 = get_or-take (at + 8) bytes (at + 1) 0 (grind only (plen)) in
  let g2 : get_or prefix (at + 2) 0 ≡ get_or bytes (at + 2) 0 = get_or-take (at + 8) bytes (at + 2) 0 (grind only (plen)) in
  let g3 : get_or prefix (at + 3) 0 ≡ get_or bytes (at + 3) 0 = get_or-take (at + 8) bytes (at + 3) 0 (grind only (plen)) in
  let g4 : get_or prefix (at + 4) 0 ≡ get_or bytes (at + 4) 0 = get_or-take (at + 8) bytes (at + 4) 0 (grind only (plen)) in
  let g5 : get_or prefix (at + 5) 0 ≡ get_or bytes (at + 5) 0 = get_or-take (at + 8) bytes (at + 5) 0 (grind only (plen)) in
  let g6 : get_or prefix (at + 6) 0 ≡ get_or bytes (at + 6) 0 = get_or-take (at + 8) bytes (at + 6) 0 (grind only (plen)) in
  let g7 : get_or prefix (at + 7) 0 ≡ get_or bytes (at + 7) 0 = get_or-take (at + 8) bytes (at + 7) 0 (grind only (plen)) in
  grind only (d0, d1, d2, d3, d4, d5, d6, d7, done, g0, g1, g2, g3, g4, g5, g6, g7, plen)

pub window4-returns {𝓁} : window4-returns-goal {𝓁}
unfolding window
window4-returns known =
  let rest : known.split_at_unchecked-rest.result.1.now ≡ drop known.args.at known.args.bytes.now =
    grind only (known.split_at_unchecked-rest.ensures.rest) in
  let front : known.split_at_unchecked.result.0.now ≡ take 4 known.split_at_unchecked-rest.result.1.now =
    grind only (known.split_at_unchecked.ensures.front) in
  let shifted : drop known.args.at (take (known.args.at + 4) known.args.bytes.now)
      ≡ take ((known.args.at + 4) - known.args.at) (drop known.args.at known.args.bytes.now) =
    drop-take known.args.at (known.args.at + 4) known.args.bytes.now in
  let width : (known.args.at + 4) - known.args.at ≡ 4 = omega in
  front ∙ ap (take 4) rest ∙ ap (λ n. take n (drop known.args.at known.args.bytes.now)) (sym width) ∙ sym shifted

pub window8-returns {𝓁} : window8-returns-goal {𝓁}
unfolding window
window8-returns known =
  let rest : known.split_at_unchecked-rest.result.1.now ≡ drop known.args.at known.args.bytes.now =
    grind only (known.split_at_unchecked-rest.ensures.rest) in
  let front : known.split_at_unchecked.result.0.now ≡ take 8 known.split_at_unchecked-rest.result.1.now =
    grind only (known.split_at_unchecked.ensures.front) in
  let shifted : drop known.args.at (take (known.args.at + 8) known.args.bytes.now)
      ≡ take ((known.args.at + 8) - known.args.at) (drop known.args.at known.args.bytes.now) =
    drop-take known.args.at (known.args.at + 8) known.args.bytes.now in
  let width : (known.args.at + 8) - known.args.at ≡ 8 = omega in
  front ∙ ap (take 8) rest ∙ ap (λ n. take n (drop known.args.at known.args.bytes.now)) (sym width) ∙ sym shifted

pub read_u32-returns {𝓁} : read_u32-returns-goal {𝓁}
unfolding window
read_u32-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 4) known.args.bytes.now)) ≡ 4 =
    window-length known.args.bytes.now known.args.at 4 known.requires in
  let picked : known.window4-window.result.now ≡ drop known.args.at (take (known.args.at + 4) known.args.bytes.now) =
    grind only (known.window4-window.ensures.value) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.window4-window.ensures.value,
        bytes-window4 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.window4-window.result.now ≢ 4 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub load_i32-returns {𝓁} : load_i32-returns-goal {𝓁}
unfolding window i32_at le32
load_i32-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 4) known.args.bytes.now)) ≡ 4 =
    window-length known.args.bytes.now known.args.at 4 known.requires in
  let picked : known.window4-window.result.now ≡ drop known.args.at (take (known.args.at + 4) known.args.bytes.now) =
    grind only (known.window4-window.ensures.value) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.window4-window.ensures.value,
        bytes-window4 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.window4-window.result.now ≢ 4 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub load_i64-returns {𝓁} : load_i64-returns-goal {𝓁}
unfolding window i64_at le64
load_i64-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 8) known.args.bytes.now)) ≡ 8 =
    window-length known.args.bytes.now known.args.at 8 known.requires in
  let picked : known.window8-window.result.now ≡ drop known.args.at (take (known.args.at + 8) known.args.bytes.now) =
    grind only (known.window8-window.ensures.value) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.window8-window.ensures.value,
        bytes-window8 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.window8-window.result.now ≢ 8 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub store_i32-returns {𝓁} : store_i32-returns-goal {𝓁}
unfolding put_i32 put_bytes
store_i32-returns known =
  let encoded : known.to_le_bytes-word.result ≡ little_endian 4 (unsigned 32 known.args.value) =
    grind only (known.to_le_bytes-word.ensures.value) in
  let encoded_len : length known.to_le_bytes-word.result ≡ 4 = known.to_le_bytes-word.range-length in
  let copied : known.split_at_mut_unchecked-slot.result.0.new ≡ known.to_le_bytes-word.result =
    grind only (known.copy_from_slice.ensures.value, known.end-slot, known.borrow-copy_from_slice) in
  let tail : known.split_at_mut_unchecked-slot.result.1.new ≡ drop 4 (drop known.args.at known.args.out.old) =
    grind only (
      known.split_at_mut_unchecked-slot.ensures.rest, known.split_at_mut_unchecked-opened.ensures.rest,
      known.end-rest, known.end-value-field-1, known.borrow-split_at_mut_unchecked-2,
      drop-drop 4 known.args.at known.args.out.old
    ) in
  let rest_new : known.split_at_mut_unchecked-opened.result.1.new
      ≡ known.to_le_bytes-word.result ++ drop 4 (drop known.args.at known.args.out.old) =
    grind only (known.split_at_mut_unchecked-slot.ensures.writes_back, known.end-rest, copied, tail) in
  let front_new : known.split_at_mut_unchecked-opened.result.0.new ≡ take known.args.at known.args.out.old =
    grind only (known.split_at_mut_unchecked-opened.ensures.front, known.end-opened-field-0) in
  let whole : known.args.out.new
      ≡ take known.args.at known.args.out.old
        ++ (known.to_le_bytes-word.result ++ drop (known.args.at + 4) known.args.out.old) =
    grind only (
      known.split_at_mut_unchecked-opened.ensures.writes_back, known.end-out, front_new, rest_new,
      drop-drop 4 known.args.at known.args.out.old
    ) in
  let shaped : known.args.out.new
      ≡ (take known.args.at known.args.out.old ++ known.to_le_bytes-word.result)
        ++ drop (known.args.at + 4) known.args.out.old =
    whole ∙ sym (append_assoc (take known.args.at known.args.out.old) known.to_le_bytes-word.result (drop (known.args.at + 4) known.args.out.old)) in
  let placed : drop (known.args.at + length known.to_le_bytes-word.result) known.args.out.old
      ≡ drop (known.args.at + 4) known.args.out.old =
    ap (λ n. drop (known.args.at + n) known.args.out.old) encoded_len in
  grind only (shaped, encoded, encoded_len, placed)

pub store_i64-returns {𝓁} : store_i64-returns-goal {𝓁}
unfolding put_i64 put_bytes
store_i64-returns known =
  let encoded : known.to_le_bytes-word.result ≡ little_endian 8 (unsigned 64 known.args.value) =
    grind only (known.to_le_bytes-word.ensures.value) in
  let encoded_len : length known.to_le_bytes-word.result ≡ 8 = known.to_le_bytes-word.range-length in
  let copied : known.split_at_mut_unchecked-slot.result.0.new ≡ known.to_le_bytes-word.result =
    grind only (known.copy_from_slice.ensures.value, known.end-slot, known.borrow-copy_from_slice) in
  let tail : known.split_at_mut_unchecked-slot.result.1.new ≡ drop 8 (drop known.args.at known.args.out.old) =
    grind only (
      known.split_at_mut_unchecked-slot.ensures.rest, known.split_at_mut_unchecked-opened.ensures.rest,
      known.end-rest, known.end-value-field-1, known.borrow-split_at_mut_unchecked-2,
      drop-drop 8 known.args.at known.args.out.old
    ) in
  let rest_new : known.split_at_mut_unchecked-opened.result.1.new
      ≡ known.to_le_bytes-word.result ++ drop 8 (drop known.args.at known.args.out.old) =
    grind only (known.split_at_mut_unchecked-slot.ensures.writes_back, known.end-rest, copied, tail) in
  let front_new : known.split_at_mut_unchecked-opened.result.0.new ≡ take known.args.at known.args.out.old =
    grind only (known.split_at_mut_unchecked-opened.ensures.front, known.end-opened-field-0) in
  let whole : known.args.out.new
      ≡ take known.args.at known.args.out.old
        ++ (known.to_le_bytes-word.result ++ drop (known.args.at + 8) known.args.out.old) =
    grind only (
      known.split_at_mut_unchecked-opened.ensures.writes_back, known.end-out, front_new, rest_new,
      drop-drop 8 known.args.at known.args.out.old
    ) in
  let shaped : known.args.out.new
      ≡ (take known.args.at known.args.out.old ++ known.to_le_bytes-word.result)
        ++ drop (known.args.at + 8) known.args.out.old =
    whole ∙ sym (append_assoc (take known.args.at known.args.out.old) known.to_le_bytes-word.result (drop (known.args.at + 8) known.args.out.old)) in
  let placed : drop (known.args.at + length known.to_le_bytes-word.result) known.args.out.old
      ≡ drop (known.args.at + 8) known.args.out.old =
    ap (λ n. drop (known.args.at + n) known.args.out.old) encoded_len in
  grind only (shaped, encoded, encoded_len, placed)
pub store_bool-returns {𝓁} : store_bool-returns-goal {𝓁}
unfolding put_bool put_bytes
store_bool-returns known =
  elim known.if-value.branch [
    inl way ↦
      let one : ℕ = 1 in
      let zero : ℕ = 0 in
      let written : known.args.out.new ≡ set known.args.out.old known.args.at one =
        grind in
      let opened : set known.args.out.old known.args.at one
          ≡ take known.args.at known.args.out.old ++ one ∷ drop (suc known.args.at) known.args.out.old =
        set-eq-take-append-cons-drop known.args.out.old known.args.at one known.requires in
      let next : suc known.args.at ≡ known.args.at + 1 = omega in
      let chunk : cond known.args.value (one ∷ []) (zero ∷ []) ≡ one ∷ [] =
        grind only (way.if-value.is) in
      let joined : one ∷ drop (suc known.args.at) known.args.out.old
          ≡ (one ∷ []) ++ drop (known.args.at + 1) known.args.out.old =
        grind only (next) in
      let wide : length (cond known.args.value (one ∷ []) (zero ∷ [])) ≡ 1 =
        grind only (chunk) in
      written
        ∙ opened
        ∙ ap (λ tail. take known.args.at known.args.out.old ++ tail) joined
        ∙ sym (append_assoc (take known.args.at known.args.out.old) (one ∷ []) (drop (known.args.at + 1) known.args.out.old))
        ∙ ap (λ piece. (take known.args.at known.args.out.old ++ piece) ++ drop (known.args.at + 1) known.args.out.old) (sym chunk)
        ∙ ap (λ n. (take known.args.at known.args.out.old ++ cond known.args.value (one ∷ []) (zero ∷ [])) ++ drop n known.args.out.old) (grind only (wide))
  | inr way ↦
      let one : ℕ = 1 in
      let zero : ℕ = 0 in
      let written : known.args.out.new ≡ set known.args.out.old known.args.at zero =
        grind in
      let opened : set known.args.out.old known.args.at zero
          ≡ take known.args.at known.args.out.old ++ zero ∷ drop (suc known.args.at) known.args.out.old =
        set-eq-take-append-cons-drop known.args.out.old known.args.at zero known.requires in
      let next : suc known.args.at ≡ known.args.at + 1 = omega in
      let chunk : cond known.args.value (one ∷ []) (zero ∷ []) ≡ zero ∷ [] =
        grind only (way.if-value.is) in
      let joined : zero ∷ drop (suc known.args.at) known.args.out.old
          ≡ (zero ∷ []) ++ drop (known.args.at + 1) known.args.out.old =
        grind only (next) in
      let wide : length (cond known.args.value (one ∷ []) (zero ∷ [])) ≡ 1 =
        grind only (chunk) in
      written
        ∙ opened
        ∙ ap (λ tail. take known.args.at known.args.out.old ++ tail) joined
        ∙ sym (append_assoc (take known.args.at known.args.out.old) (zero ∷ []) (drop (known.args.at + 1) known.args.out.old))
        ∙ ap (λ piece. (take known.args.at known.args.out.old ++ piece) ++ drop (known.args.at + 1) known.args.out.old) (sym chunk)
        ∙ ap (λ n. (take known.args.at known.args.out.old ++ cond known.args.value (one ∷ []) (zero ∷ [])) ++ drop n known.args.out.old) (grind only (wide))
  ]

pub row-width : (bytes : List ℕ) (row : ℕ) → length (row_bytes bytes row) ≡ 4
unfolding row_bytes little_endian
row-width bytes row =
  let zero : ℕ = 0 in
  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 4 = refl in
  let encoded : length (little_endian 4 (unsigned 32 (row_val bytes row))) ≡ 4 = refl in
  grind only (zeros, encoded)

pub values-length : (bytes : List ℕ) (row : ℕ) → length (values_upto bytes row) ≡ row * 4
unfolding values_upto
values-length bytes zero = refl
values-length bytes (suc row) =
  grind only (values-length bytes row, row-width bytes row, length-append (values_upto bytes row) (row_bytes bytes row))

pub put-length : (out chunk : List ℕ) (at : ℕ) → at + length chunk ≤ length out → length (put_bytes out at chunk) ≡ length out
unfolding put_bytes
put-length out chunk at bound =
  let opened : put_bytes out at chunk ≡ take at out ++ chunk ++ drop (at + length chunk) out = grind in
  let front : length (take at out) ≡ at = length-take_of_le at out (grind only (bound)) in
  let back : length (drop (at + length chunk) out) ≡ length out - (at + length chunk) =
    length-drop (at + length chunk) out in
  let measured : length (take at out ++ chunk ++ drop (at + length chunk) out) ≡ length out =
    grind only (front, back, bound, length-append (take at out ++ chunk) (drop (at + length chunk) out), length-append (take at out) chunk) in
  ap length opened ∙ measured

pub fill-step :
    (out prefix chunk : List ℕ) (rest : ℕ) →
    out ≡ prefix ++ replicate (rest + 4) 0 →
    length chunk ≡ 4 →
    put_bytes out (length prefix) chunk ≡ prefix ++ chunk ++ replicate rest 0
unfolding put_bytes
fill-step out prefix chunk rest filled wide =
  let front : take (length prefix) out ≡ prefix =
    grind only (filled, take_left prefix (replicate (rest + 4) 0)) in
  let tail : drop (length prefix) out ≡ replicate (rest + 4) 0 =
    grind only (filled, drop_left prefix (replicate (rest + 4) 0)) in
  let zero : ℕ = 0 in
  let after : drop (length prefix + 4) out ≡ replicate rest zero =
    grind only (tail, drop-drop 4 (length prefix) out, drop-replicate 4 (rest + 4) zero) in
  grind only (front, after, wide)

pub bits-length : (bytes : List ℕ) (row : ℕ) → length (validity_upto bytes row) ≡ vlen (nrows_of bytes)
unfolding validity_upto with_bit
bits-length bytes zero =
  let zero : ℕ = 0 in
  length-replicate (vlen (nrows_of bytes)) zero
bits-length bytes (suc row) =
  let kept : length (validity_upto bytes row) ≡ vlen (nrows_of bytes) = bits-length bytes row in
  grind only (kept, length-set)

pub take-bit : (rest : List ℕ) (width row : ℕ) → row / 8 < width → take width (with_bit rest row) ≡ with_bit (take width rest) row
unfolding with_bit
take-bit rest width row inside =
  let same : get_or (take width rest) (row / 8) 0 ≡ get_or rest (row / 8) 0 =
    get_or-take width rest (row / 8) 0 inside in
  take-set width rest (row / 8) (bit_or (get_or rest (row / 8) 0) (2 ^ (row % 8)))
    ∙ ap (λ b. set (take width rest) (row / 8) (bit_or b (2 ^ (row % 8)))) (sym same)

pub drop-bit : (rest : List ℕ) (width row : ℕ) → row / 8 < width → drop width (with_bit rest row) ≡ drop width rest
unfolding with_bit
drop-bit rest width row inside =
  drop-set_of_lt width rest (row / 8) (bit_or (get_or rest (row / 8) 0) (2 ^ (row % 8))) inside

pub take-put-after :
    (rest chunk : List ℕ) (width at : ℕ) →
    width ≤ at → at ≤ length rest →
    take width (put_bytes rest at chunk) ≡ take width rest
unfolding put_bytes
take-put-after rest chunk width at before wide =
  let opened : put_bytes rest at chunk ≡ take at rest ++ chunk ++ drop (at + length chunk) rest = grind in
  let front : take width (take at rest) ≡ take width rest =
    grind only (before, take-take width at rest) in
  let taken : length (take at rest) ≡ at = length-take_of_le at rest wide in
  let room : width ≤ length (take at rest) = grind only (before, taken) in
  let assoc : (take at rest ++ chunk) ++ drop (at + length chunk) rest ≡ take at rest ++ (chunk ++ drop (at + length chunk) rest) =
    append_assoc (take at rest) chunk (drop (at + length chunk) rest) in
  let kept : take width (take at rest ++ (chunk ++ drop (at + length chunk) rest)) ≡ take width (take at rest) =
    take-append_of_le width (take at rest) (chunk ++ drop (at + length chunk) rest) room in
  ap (take width) opened ∙ ap (take width) assoc ∙ kept ∙ front

pub drop-put-after :
    (rest chunk : List ℕ) (width at : ℕ) →
    width + at + length chunk ≤ length rest →
    drop width (put_bytes rest (width + at) chunk) ≡ put_bytes (drop width rest) at chunk
unfolding put_bytes
drop-put-after rest chunk width at room =
  let opened : put_bytes rest (width + at) chunk ≡ take (width + at) rest ++ chunk ++ drop (width + at + length chunk) rest = grind in
  let front_len : length (take (width + at) rest) ≡ width + at =
    length-take_of_le (width + at) rest (grind only (room)) in
  let room_front : width ≤ length (take (width + at) rest) = grind only (front_len) in
  let assoc : (take (width + at) rest ++ chunk) ++ drop (width + at + length chunk) rest
      ≡ take (width + at) rest ++ (chunk ++ drop (width + at + length chunk) rest) =
    append_assoc (take (width + at) rest) chunk (drop (width + at + length chunk) rest) in
  let dropped : drop width (take (width + at) rest ++ (chunk ++ drop (width + at + length chunk) rest))
      ≡ drop width (take (width + at) rest) ++ (chunk ++ drop (width + at + length chunk) rest) =
    drop-append_of_le width (take (width + at) rest) (chunk ++ drop (width + at + length chunk) rest) room_front in
  let head_raw : drop width (take (width + at) rest) ≡ take ((width + at) - width) (drop width rest) =
    drop-take width (width + at) rest in
  let at_is : (width + at) - width ≡ at = omega in
  let head : drop width (take (width + at) rest) ≡ take at (drop width rest) =
    head_raw ∙ ap (λ n. take n (drop width rest)) at_is in
  let same_at : width + (at + length chunk) ≡ width + at + length chunk = grind in
  let tail : drop (width + at + length chunk) rest ≡ drop (at + length chunk) (drop width rest) =
    ap (λ n. drop n rest) (sym same_at) ∙ sym (drop-drop (at + length chunk) width rest) in
  let shaped : drop width (put_bytes rest (width + at) chunk) ≡ take at (drop width rest) ++ chunk ++ drop (at + length chunk) (drop width rest) =
    ap (drop width) opened ∙ ap (drop width) assoc ∙ dropped
      ∙ ap (λ h. h ++ (chunk ++ drop (width + at + length chunk) rest)) head
      ∙ ap (λ t. take at (drop width rest) ++ (chunk ++ t)) tail
      ∙ sym (append_assoc (take at (drop width rest)) chunk (drop (at + length chunk) (drop width rest))) in
  let back : put_bytes (drop width rest) at chunk ≡ (take at (drop width rest) ++ chunk) ++ drop (at + length chunk) (drop width rest) = grind in
  shaped ∙ sym back

pub header-length : (nrows : ℕ) → length (header_bytes nrows) ≡ 13
unfolding header_bytes little_endian
header-length nrows =
  let zero : ℕ = 0 in
  let status : length (little_endian 4 0) ≡ 4 = refl in
  let count : length (little_endian 4 nrows) ≡ 4 = refl in
  grind only (status, count, length-append (82 ∷ 83 ∷ 79 ∷ 49 ∷ []) (little_endian 4 0 ++ little_endian 4 nrows ++ (1 ∷ [])),
    length-append (little_endian 4 0) (little_endian 4 nrows ++ (1 ∷ [])),
    length-append (little_endian 4 nrows) (1 ∷ []))

pub bit-byte : (row : ℕ) → (104 + row) / 8 ≡ 13 + row / 8
bit-byte row = grind

pub bit-place : (row : ℕ) → (104 + row) % 8 ≡ row % 8
bit-place row = grind

pub take-header-bit : (buf : List ℕ) (row : ℕ) → 13 ≤ (104 + row) / 8 → take 13 (with_bit buf (104 + row)) ≡ take 13 buf
unfolding with_bit
take-header-bit buf row past =
  take-set_of_le 13 buf ((104 + row) / 8) (bit_or (get_or buf ((104 + row) / 8) 0) (2 ^ ((104 + row) % 8))) past

pub drop-header-bit : (buf : List ℕ) (row : ℕ) → drop 13 (with_bit buf (104 + row)) ≡ with_bit (drop 13 buf) row
unfolding with_bit
drop-header-bit buf row =
  let slot : (104 + row) / 8 ≡ 13 + row / 8 = bit-byte row in
  let shifted : drop 13 (set buf ((104 + row) / 8) (bit_or (get_or buf ((104 + row) / 8) 0) (2 ^ ((104 + row) % 8))))
      ≡ set (drop 13 buf) (row / 8) (bit_or (get_or buf ((104 + row) / 8) 0) (2 ^ ((104 + row) % 8))) =
    ap (λ i. drop 13 (set buf i (bit_or (get_or buf ((104 + row) / 8) 0) (2 ^ ((104 + row) % 8))))) slot
      ∙ drop-set-add 13 buf (row / 8) (bit_or (get_or buf ((104 + row) / 8) 0) (2 ^ ((104 + row) % 8))) in
  let same_byte : get_or buf ((104 + row) / 8) 0 ≡ get_or (drop 13 buf) (row / 8) 0 =
    ap (λ i. get_or buf i 0) slot ∙ sym (get_or-drop 13 buf (row / 8) 0) in
  let same_mod : (104 + row) % 8 ≡ row % 8 = bit-place row in
  shifted
    ∙ ap (λ b. set (drop 13 buf) (row / 8) (bit_or b (2 ^ ((104 + row) % 8)))) same_byte
    ∙ ap (λ m. set (drop 13 buf) (row / 8) (bit_or (get_or (drop 13 buf) (row / 8) 0) (2 ^ m))) same_mod
"""


def generate_specs(project: Project, impl_project: Project | None = None) -> str:
    if len(project.outputs) != 1:
        raise ValueError("Milestone 1 contracts cover one output expression")
    _, expr = project.outputs[0]
    impl_project = impl_project or project
    if len(impl_project.outputs) != 1:
        raise ValueError("Milestone 1 contracts cover one output expression")
    _, impl_expr = impl_project.outputs[0]
    params = _params(project)
    _impl_plan, plan = aligned_plans(impl_expr, expr)
    lines = [
        "from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌%◌, ◌^◌, ◌<◌",
        "from native.Bits use test_bit",
        "from RattleIntegers.Integer use eqb_ℤ, leb_ℤ, ltb_ℤ, negsuc",
        "from RattleGenerated.Prelude use Bool, Err, Ok, Result, bit_and, bit_or, eqb, false, leb, ltb, true, not, pos, ℤ, ◌+ℤ◌, ◌-ℤ◌, ◌*ℤ◌, ◌≡◌, ◌⊎◌, ◌&&◌",
        "from Rattle.core.specs.Numbers.Int use Fits, signed, unsigned, wrapped",
        "from Rattle.core.specs.Numbers.Bits use little_endian, of_little_endian",
        "from native.List use drop, get_or, length, replicate, set, take",
        "from std.List use List, [], ◌++◌, ◌∷◌",
        "from std.Bool use cond",
        "",
    ]
    emitter = _Spec(params, plan)
    null_name, val_name, over_name = emitter.emit(expr)
    lines.extend(emitter.lines)
    if emitter.next_id != len(plan.nodes):
        raise RuntimeError("spec numbering drifted from the helper plan")
    result_ty = _result_type(expr.dtype)
    lines.append("")
    for node in plan.extra_helpers():
        ident = plan.ident(node.index)
        helper_ty = _result_type(node.expr.dtype)
        lines.append(
            f"abbrev pub {ident}_agrees : Result (Bool × {helper_ty}) ℕ → {params.types} → Type 0"
        )
        lines.append(f"{ident}_agrees result {params.names} =")
        lines.append(f"    (({ident}_over {params.names}) → (result ≡ Err 1))")
        lines.append(
            f"    × ((¬ {ident}_over {params.names}) → (result ≡ Ok ({ident}_null {params.names}, {ident}_val {params.names})))"
        )
        lines.append("")
    lines.append(f"abbrev pub agrees : Result (Bool × {result_ty}) ℕ → {params.types} → Type 0")
    lines.append(f"agrees result {params.names} =")
    lines.append(f"    (({over_name} {params.names}) → (result ≡ Err 1))")
    lines.append(
        f"    × ((¬ {over_name} {params.names}) → (result ≡ Ok ({null_name} {params.names}, {val_name} {params.names})))"
    )
    lines.append("")
    lines.extend(_batch_specs(project, null_name, val_name, over_name))
    lines.append("")
    lines.append(generate_tile8_spec(project))
    ident_of = {node.index: _impl_plan.ident(node.index) for node in _impl_plan.nodes}
    simd_plan = filter_simd_spec_reuse(
        plan_simd_decomposition(
            impl_expr, current_decomposition(), ident_of=ident_of
        ),
        plan,
    )
    if not simd_plan.monolithic:
        declared: set[str] = set()
        for line in emitter.lines:
            for prefix in ("abbrev pub ", "unfoldable pub ", "pub "):
                if line.startswith(prefix) and " :" in line:
                    declared.add(line[len(prefix) :].split(" :", 1)[0].strip())
                    break
        extra = generate_tile8_part_specs(
            project, simd_plan, declared=declared, spec_plan=plan
        )
        if extra.strip():
            lines.append(extra)
    return "\n".join(lines)


class _Params:
    def __init__(self, project: Project):
        self.fields = project.inputs
        names = []
        types = []
        for index, field in enumerate(project.inputs):
            ident = col_ident(index)
            names.append(f"{ident}_null")
            names.append(f"{ident}_val")
            types.append("Bool")
            types.append("Bool" if field.dtype is DataType.BOOL else "ℤ")
        self.names = " ".join(names)
        self.types = " → ".join(types) if types else "⊤"


class _Spec:
    def __init__(self, params: _Params, plan: HelperPlan):
        self.params = params
        self.plan = plan
        self.lines: list[str] = []
        self.next_id = 0

    def fresh(self) -> str:
        name = self.plan.ident(self.next_id)
        self.next_id += 1
        return name

    def emit(self, expr: Expr) -> tuple[str, str, str]:
        """Pre-order idents, post-order abbrevs. Explicit stack; no Python recursion."""
        frames: list[
            tuple[Expr, str, tuple[Expr, ...], list[tuple[str, str, str]], int]
        ] = []
        node = expr
        ident = self.fresh()
        children = _number_process_children(node)
        child_vals: list[tuple[str, str, str]] = []
        child_i = 0
        binders = self.params.names
        tys = self.params.types
        while True:
            if child_i < len(children):
                frames.append((node, ident, children, child_vals, child_i + 1))
                node = children[child_i]
                ident = self.fresh()
                children = _number_process_children(node)
                child_vals = []
                child_i = 0
                continue
            result = self._emit_node(ident, node, child_vals, binders, tys)
            if not frames:
                return result
            node, ident, children, child_vals, child_i = frames.pop()
            child_vals.append(result)

    def _emit_node(
        self,
        ident: str,
        expr: Expr,
        child_vals: list[tuple[str, str, str]],
        binders: str,
        tys: str,
    ) -> tuple[str, str, str]:
        val_ty = "Bool" if expr.dtype is DataType.BOOL else "ℤ"
        if isinstance(expr, Column):
            col = col_ident(expr.index)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{col}_null")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, f"{col}_val")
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
            child = child_vals[0]
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "false")
            self._abbrev(f"{ident}_val", tys, "Bool", binders, f"{child[0]} {binders}")
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, IsNotNull):
            child = child_vals[0]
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
            child = child_vals[0]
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
            self._logic(ident, expr, binders, tys, True, child_vals[0], child_vals[1])
        elif isinstance(expr, Or):
            self._logic(ident, expr, binders, tys, False, child_vals[0], child_vals[1])
        elif isinstance(expr, Compare):
            left, right = child_vals[0], child_vals[1]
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
                # F-046: left-NULL skips right-child overflow (Spark left-to-right).
                f"({left[2]} {binders}) ⊎ "
                f"((({left[0]} {binders}) ≡ false) × ({right[2]} {binders}))",
            )
        elif isinstance(expr, Arith):
            self._arith(ident, expr, binders, tys, child_vals[0], child_vals[1])
        elif isinstance(expr, Cast):
            self._cast(ident, expr, binders, tys, child_vals[0])
        elif isinstance(expr, CaseWhen):
            self._case(ident, expr, binders, tys, val_ty, child_vals)
        else:
            raise TypeError(type(expr))
        return f"{ident}_null", f"{ident}_val", f"{ident}_over"

    def _logic(
        self,
        ident: str,
        expr: And | Or,
        binders: str,
        tys: str,
        is_and: bool,
        left: tuple[str, str, str],
        right: tuple[str, str, str],
    ) -> None:
        # FALSE AND and TRUE OR skip the right operand, matching Spark and the kernel.
        skip = (
            f"cond ({left[0]} {binders}) false (cond ({left[1]} {binders}) false true)"
            if is_and
            else f"cond ({left[0]} {binders}) false ({left[1]} {binders})"
        )
        self._abbrev(f"{ident}_skip", tys, "Bool", binders, skip)
        if is_and:
            # A known FALSE makes AND false. Otherwise a NULL operand makes AND null.
            null_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) true "
                f"(cond ({right[1]} {binders}) "
                f"(cond ({left[0]} {binders}) true false) false))"
            )
            val_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({left[0]} {binders}) false "
                f"(cond ({left[1]} {binders}) "
                f"(cond ({right[0]} {binders}) false ({right[1]} {binders})) false))"
            )
        else:
            # A known TRUE makes OR true. Otherwise a NULL operand makes OR null.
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

    def _arith(
        self,
        ident: str,
        expr: Arith,
        binders: str,
        tys: str,
        left: tuple[str, str, str],
        right: tuple[str, str, str],
    ) -> None:
        op = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}[expr.op]
        bits = 32 if expr.dtype is DataType.INT32 else 64
        raw = f"(({left[1]} {binders}) {op} ({right[1]} {binders}))"
        null_body = f"cond ({left[0]} {binders}) true ({right[0]} {binders})"
        if expr.overflow.wraps:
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
            # F-046: left_over ⊎ ((¬left_null) × (right_over ⊎ op_over)).
            f"({left[2]} {binders}) ⊎ ((({left[0]} {binders}) ≡ false) × "
            f"(({right[2]} {binders}) ⊎ "
            f"((({right[0]} {binders}) ≡ false) × ({over_extra}))))",
        )

    def _cast(
        self,
        ident: str,
        expr: Cast,
        binders: str,
        tys: str,
        child: tuple[str, str, str],
    ) -> None:
        self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{child[0]} {binders}")
        if expr.dtype is DataType.INT32 and expr.child.dtype is DataType.INT64:
            if expr.overflow.wraps:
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

    def _case(
        self,
        ident: str,
        expr: CaseWhen,
        binders: str,
        tys: str,
        val_ty: str,
        child_vals: list[tuple[str, str, str]],
    ) -> None:
        # Fold branches from the end so each abbreviation names the remaining CASE.
        # child_vals follows `_number_process_children`: otherwise (if any), then
        # reversed branches as (cond, value) pairs.
        rest_null = f"{ident}_else_null"
        rest_val = f"{ident}_else_val"
        rest_over = f"{ident}_else_over"
        pos = 0
        if expr.otherwise is None:
            self._abbrev(rest_null, tys, "Bool", binders, "true")
            self._abbrev(rest_val, tys, val_ty, binders, _zero(expr.dtype))
            self._abbrev(rest_over, tys, "Type 0", binders, "⊥")
        else:
            otherwise = child_vals[pos]
            pos += 1
            self._abbrev(rest_null, tys, "Bool", binders, f"{otherwise[0]} {binders}")
            self._abbrev(rest_val, tys, val_ty, binders, f"{otherwise[1]} {binders}")
            self._abbrev(rest_over, tys, "Type 0", binders, f"{otherwise[2]} {binders}")

        for index, (_cond, _value) in reversed(list(enumerate(expr.branches))):
            c = child_vals[pos]
            v = child_vals[pos + 1]
            pos += 2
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
        self._abbrev(
            f"{ident}_val",
            tys,
            val_ty,
            binders,
            f"cond ({ident}_null {binders}) ({_zero(expr.dtype)}) ({rest_val} {binders})",
        )
        self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{rest_over} {binders}")

    def _abbrev(self, name: str, tys: str, result: str, binders: str, body: str) -> None:
        # Helper-root null/val/over stay opaque to callers. Everything inlined
        # into a function stays `abbrev` so auto-prover and `run_batch` can see
        # a ≤5-op cone without a handwritten unfolding line on every lemma.
        keyword = "unfoldable pub" if self._opaque_root(name, body) else "abbrev pub"
        self.lines.append(f"{keyword} {name} : {tys} → {result}")
        self.lines.append(f"{name} {binders} = {body}")
        self.lines.append("")

    def _opaque_root(self, name: str, body: str = "") -> bool:
        # Root `e0_null` / `e0_val` stay opaque so `run_batch-loop-chunk-preserved`
        # elaborates in size independent of IR depth (unfold `eval_tile8_post`).
        if name in ("e0_null", "e0_val"):
            return True
        # Nested `⊎` overflow types must not auto-unfold in SIMD `n*_ovf`
        # annotations (AnTT 64-deep cliff). Leaf `= ⊥` must stay `abbrev` so
        # `zero_ovf`'s `⊥` matches without an unfolding line.
        if name.endswith("_over"):
            return body.strip() != "⊥"
        for index in self.plan.helper_indices:
            ident = self.plan.ident(index)
            if name in (f"{ident}_null", f"{ident}_val"):
                return True
        return False


def _bool_and_tree(terms: list[str]) -> str:
    """Balanced `&&` tree so AnTT type nesting stays O(log N) (F-074)."""
    if not terms:
        return "true"
    if len(terms) == 1:
        return terms[0]
    mid = (len(terms) + 1) // 2
    left = _bool_and_tree(terms[:mid])
    right = _bool_and_tree(terms[mid:])
    if len(terms) == 2:
        return f"{left} && {right}"
    return f"({left}) && ({right})"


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
    return antt_int(int(expr.value))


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
        "unfoldable pub i32_at : List ℕ → ℕ → ℤ",
        "i32_at bytes at = signed 32 (le32 bytes at)",
        "",
        "abbrev pub le64 : List ℕ → ℕ → ℕ",
        "le64 bytes at = of_little_endian (byte_at bytes at ∷ byte_at bytes (at + 1) ∷ byte_at bytes (at + 2) ∷ byte_at bytes (at + 3) ∷ byte_at bytes (at + 4) ∷ byte_at bytes (at + 5) ∷ byte_at bytes (at + 6) ∷ byte_at bytes (at + 7) ∷ [])",
        "",
        "unfoldable pub i64_at : List ℕ → ℕ → ℤ",
        "i64_at bytes at = signed 64 (le64 bytes at)",
        "",
        "abbrev pub with_bit : List ℕ → ℕ → List ℕ",
        "with_bit bytes index = set bytes (index / 8) (bit_or (get_or bytes (index / 8) 0) (2 ^ (index % 8)))",
        "",
        "abbrev pub bit_set : List ℕ → ℕ → ℕ → Bool",
        "bit_set bytes start index = not (eqb (bit_and (byte_at bytes (start + index / 8)) (2 ^ (index % 8))) 0)",
        "",
        "abbrev pub put_bytes : List ℕ → ℕ → List ℕ → List ℕ",
        "put_bytes bytes at chunk = take at bytes ++ chunk ++ drop (at + length chunk) bytes",
        "",
        "unfoldable pub put_i32 : List ℕ → ℕ → ℤ → List ℕ",
        "put_i32 bytes at value = put_bytes bytes at (little_endian 4 (unsigned 32 value))",
        "",
        "unfoldable pub put_i64 : List ℕ → ℕ → ℤ → List ℕ",
        "put_i64 bytes at value = put_bytes bytes at (little_endian 8 (unsigned 64 value))",
        "",
        "unfoldable pub put_bool : List ℕ → ℕ → Bool → List ℕ",
        "put_bool bytes at value = put_bytes bytes at (cond value (1 ∷ []) (0 ∷ []))",
        "",
        "abbrev pub window : List ℕ → ℕ → ℕ → List ℕ",
        "window bytes at width = drop at (take (at + width) bytes)",
        "",
        "abbrev pub put_byte : List ℕ → ℕ → ℕ → List ℕ",
        "put_byte bytes at value = set bytes at value",
        "",
        "abbrev pub header_bytes : ℕ → List ℕ",
        "header_bytes nrows = (82 ∷ 83 ∷ 79 ∷ 49 ∷ []) ++ little_endian 4 0 ++ little_endian 4 nrows ++ ("
        + str(out_code)
        + " ∷ [])",
        "",
        "abbrev pub stamp_header : List ℕ → ℕ → List ℕ",
        "stamp_header bytes nrows = header_bytes nrows ++ drop 13 bytes",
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
            f"unfoldable pub c{index}_ok : List ℕ → Bool",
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
        "unfoldable pub row_over : List ℕ → ℕ → Type 0",
        f"row_over bytes row = {over_name} {args}",
        "",
        "abbrev pub row_null : List ℕ → ℕ → Bool",
        f"row_null bytes row = {null_name} {args}",
        "",
        f"abbrev pub row_val : List ℕ → ℕ → {row_ty}",
        f"row_val bytes row = {val_name} {args}",
        "",
        "unfoldable pub header_ok : List ℕ → Bool",
        "header_ok bytes = "
        + _bool_and_tree(
            [
                "leb 12 (length bytes)",
                "eqb (byte_at bytes 0) 82",
                "eqb (byte_at bytes 1) 83",
                "eqb (byte_at bytes 2) 75",
                "eqb (byte_at bytes 3) 49",
                "eqb (le32 bytes 8) " + str(len(project.inputs)),
            ]
        ),
        "",
        "abbrev pub well_formed : List ℕ → Bool",
        "well_formed bytes = " + _bool_and_tree(["header_ok bytes", *col_ok]),
        "",
        "abbrev pub some_overflow : List ℕ → Type 0",
        "some_overflow bytes = (row : ℕ) × (ltb row (nrows_of bytes) ≡ true) × row_over bytes row",
        "",
        "abbrev pub no_overflow : List ℕ → Type 0",
        "no_overflow bytes = (row : ℕ) → (ltb row (nrows_of bytes) ≡ true) → ¬ row_over bytes row",
        "",
        "unfoldable pub no_overflow_before : List ℕ → ℕ → Type 0",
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
        "unfoldable pub values_upto : List ℕ → ℕ → List ℕ",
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


def _coerce_proof_variant(variant: KernelVariant | str | None) -> KernelVariant:
    if variant is None:
        return DEFAULT_VARIANT
    if isinstance(variant, KernelVariant):
        return variant
    return KernelVariant(variant)


def generate_proofs(
    project: Project,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    """Specialize shared lemmas, then emit N-column / chunked loop proofs."""
    spec_project = spec_project or project
    variant = effective_variant(project, _coerce_proof_variant(variant))
    text = PROOFS
    out = project.outputs[0][1].dtype
    if out is not DataType.INT32:
        width = {DataType.BOOL: 1, DataType.INT64: 8}[out]
        helpers, marker, tail = text.partition("pub row-width")
        if not marker:
            raise ValueError("batch proof is missing row-width")
        batch = marker + tail
        if out is DataType.BOOL:
            batch = batch.replace(
                """pub row-width : (bytes : List ℕ) (row : ℕ) → length (row_bytes bytes row) ≡ 4
unfolding row_bytes little_endian
row-width bytes row =
  let zero : ℕ = 0 in
  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 4 = refl in
  let encoded : length (little_endian 4 (unsigned 32 (row_val bytes row))) ≡ 4 = refl in
  grind only (zeros, encoded)""",
                """pub row-width : (bytes : List ℕ) (row : ℕ) → length (row_bytes bytes row) ≡ 1
unfolding row_bytes
row-width bytes row =
  let zero : ℕ = 0 in
  let one : ℕ = 1 in
  let zeros : length (zero ∷ []) ≡ 1 = refl in
  let ones : length (one ∷ []) ≡ 1 = refl in
  grind only (zeros, ones)""",
            )
        else:
            batch = batch.replace(
                """  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 4 = refl in
  let encoded : length (little_endian 4 (unsigned 32 (row_val bytes row))) ≡ 4 = refl in""",
                """  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 8 = refl in
  let encoded : length (little_endian 8 (unsigned 64 (row_val bytes row))) ≡ 8 = refl in""",
            )
            batch = batch.replace("length (row_bytes bytes row) ≡ 4", "length (row_bytes bytes row) ≡ 8")
        batch = batch.replace(" * 4", f" * {width}")
        batch = batch.replace(") + 4", f") + {width}")
        batch = batch.replace("rest + 4", f"rest + {width}")
        batch = batch.replace("length chunk ≡ 4", f"length chunk ≡ {width}")
        batch = batch.replace("drop-drop 4 ", f"drop-drop {width} ")
        batch = batch.replace("drop-replicate 4 ", f"drop-replicate {width} ")
        batch = batch.replace("length prefix + 4", f"length prefix + {width}")
        text = helpers + batch
    impl_expr = project.outputs[0][1]
    spec_expr = spec_project.outputs[0][1]
    plan, spec_plan = aligned_plans(impl_expr, spec_expr)
    branchless = variant.branchless
    helper_goals: list[str] = []
    for node in plan.extra_helpers():
        fn = plan.helper_fn(node.index)
        n_over = plan.overflow_return_site_count(node.index, branchless=branchless)
        helper_goals.append(f"{fn}-returns-goal")
        helper_goals.extend(_overflow_goal_names(fn, n_over))
        helper_goals.extend(_err_goal_names(fn, plan.helper_call_count(node.index)))
    eval_over = plan.overflow_return_site_count(0, branchless=branchless)
    if eval_over > 1:
        # The first eval_row-returns-then-overflow-goal is already in PROOFS.
        helper_goals.extend(_overflow_goal_names("eval_row", eval_over)[1:])
    helper_goals.extend(_err_goal_names("eval_row", plan.helper_call_count(0)))
    simd_part_posts: list[str] = []
    simd_plan = None
    if uses_simd(project, variant):
        helper_goals.append("eval_tile8-returns-goal")
        ident_of = {node.index: plan.ident(node.index) for node in plan.nodes}
        simd_plan = filter_simd_spec_reuse(
            plan_simd_decomposition(
                impl_expr, current_decomposition(), ident_of=ident_of
            ),
            spec_plan,
        )
        for chunk in simd_plan.unique_helpers():
            helper_goals.append(f"{chunk.fn_name}-returns-goal")
            simd_part_posts.append(f"{chunk.fn_name}_post")
    if helper_goals:
        text = text.replace(
            "    eval_row-returns-goal, eval_row-returns-then-overflow-goal, load_i32-returns-goal,",
            "    eval_row-returns-goal, eval_row-returns-then-overflow-goal, "
            + ", ".join(helper_goals)
            + ", load_i32-returns-goal,",
        )
    spec_names = all_expression_spec_names(spec_plan)
    if uses_simd(project, variant):
        spec_names.extend(
            [
                "eval_tile8_post",
                "tile_bit",
                "tile_lane",
                *simd_part_posts,
                *(dag_bridge_lemma_names(simd_plan) if simd_plan is not None else ()),
            ]
        )
    col_imports = column_spec_imports(project)
    col_part = f"{col_imports}, " if col_imports else ""
    spec_line = (
        f"    batch_agrees, byte_at, {col_part}header_bytes, i32_at, i64_at, le32, le64,"
    )
    text = text.replace(
        "    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64,",
        spec_line,
    )
    text = text.replace(
        spec_line,
        "    " + ", ".join(spec_names) + ",\n" + spec_line,
    )
    loop_goals = loop_goal_imports(variant, project)
    text = text.replace(
        "    run_batch-loop-row-init-goal, run_batch-loop-row-preserved-goal,\n"
        "    run_batch-returns-goal, run_batch-returns-in-Err-goal,",
        "    " + ",\n    ".join(loop_goals.split(", ")) + ",",
    )
    if uses_simd(project, variant):
        from rattle_core.simd_lowering import generate_eval_tile8

        _src, used_posts = generate_eval_tile8(project, spec_project=spec_project)
        text = text.replace(
            "from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌\n",
            "from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌\n"
            "from native.Bits use bit_not, bit_not_of_lt, test_bit, test_bit-bit_and, test_bit-bit_or, test_bit-bit_not, test_bit-two-pow, test_bit-two-pow-sub-one, zero-test_bit, one-test_bit, eq_of_test_bit-eq, eq_of_test_bit-eq_of_lt, bit_and-two-pow, bit_and-le_right, bit_or-lt-two-pow\n"
            "from native.List use get_elem?\n"
            "from std.Option use some\n"
            "from RattleGenerated.Prelude use ◌+ℤ◌, ◌-ℤ◌, ◌*ℤ◌, ◌&&◌, ◌||◌\n"
            "from Rattle.rattle_simd_lib.specs use\n"
            "    lane_z, eqb_z, fits_i32, fits_i64, kleene_and_val, kleene_and_valid,\n"
            "    kleene_or_val, kleene_or_valid,\n"
            "    v_add_i32_checked_post, v_sub_i32_checked_post, v_mul_i32_checked_post,\n"
            "    v_add_i64_checked_post, v_sub_i64_checked_post, v_mul_i64_checked_post,\n"
            "    v_add_i32_wrapping_post, v_sub_i32_wrapping_post, v_mul_i32_wrapping_post,\n"
            "    v_add_i64_wrapping_post, v_sub_i64_wrapping_post, v_mul_i64_wrapping_post,\n"
            "    v_cmp_lt_post, v_cmp_gt_post, v_cmp_eq_post, v_select_post,\n"
            "    v_select_overflow_post, tile_effective_overflow_post,\n"
            "    v_kleene_and_post, v_kleene_or_post, v_kleene_not_post, bit_at\n",
        )
    text += "\n" + generate_loop_proofs(project, variant)
    if uses_simd(project, variant):
        tile8 = generate_tile8_proof(
            project, used_posts=used_posts, extra_unfold=spec_names
        )
        text += tile8
        if "negsuc" in tile8 and "from RattleIntegers.Integer use negsuc" not in text:
            text = text.replace(
                "from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌\n",
                "from std.Path use ap, refl, sym, ◌≡◌, ◌∙◌\n"
                "from RattleIntegers.Integer use negsuc\n",
                1,
            )
    text += _returns_proofs(plan, spec_plan, branchless=branchless)
    return text


def _numbered_stems(stem: str, n: int) -> list[str]:
    return [stem if index == 0 else f"{stem}-{index + 1}" for index in range(n)]


def _err_goal_names(fn: str, n_calls: int) -> list[str]:
    return [f"{fn}-{stem}-goal" for stem in _numbered_stems("returns-in-Err", n_calls)]


def _overflow_goal_names(fn: str, n_sites: int) -> list[str]:
    return [f"{fn}-{stem}-goal" for stem in _numbered_stems("returns-then-overflow", n_sites)]


def _returns_proofs(
    plan: HelperPlan,
    spec_plan: HelperPlan | None = None,
    *,
    branchless: bool = False,
) -> str:
    """Open only the inlined cone of each helper so grind stays under five ops."""
    chunks = ["\n"]

    def emit(fn: str, root_index: int, err_calls: int = 0) -> None:
        opened = " ".join(unfolding_names(plan, root_index, spec_plan=spec_plan))
        n_over = plan.overflow_return_site_count(root_index, branchless=branchless)
        suffixes = ["returns"]
        suffixes.extend(_numbered_stems("returns-then-overflow", n_over))
        suffixes.extend(_numbered_stems("returns-in-Err", err_calls))
        for suffix in suffixes:
            chunks.append(f"pub {fn}-{suffix} {{𝓁}} : {fn}-{suffix}-goal {{𝓁}}\n")
            chunks.append(f"unfolding {opened}\n")
            tactic = "grind_qf" if "in-Err" in suffix else "grind"
            chunks.append(f"{fn}-{suffix} known = {tactic}\n\n")

    for node in plan.extra_helpers():
        emit(plan.helper_fn(node.index), node.index, plan.helper_call_count(node.index))
    emit("eval_row", 0, plan.helper_call_count(0))
    return "".join(chunks)


def generate_invariants(
    project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    """Loop invariants for the generated `run_batch` loops.

    The RSO1 buffer is allocated once. Each write reborrows that buffer, so
    the loop state is the buffer itself. After `row` (or `8 * chunk`)
    iterations the first 13 bytes are the header, the next bytes hold
    `validity_upto processed`, the values hold `values_upto processed`, and
    the unread value tail is still zeros.
    """
    variant = _coerce_proof_variant(variant)
    if project is not None:
        variant = effective_variant(project, variant)
    if project is None:
        project = Project(
            (),
            (("result", Literal(dtype=DataType.INT32, nullable=False, value=0)),),
            OverflowMode.ANSI,
        )
    return generate_invariants_record(project, variant)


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
