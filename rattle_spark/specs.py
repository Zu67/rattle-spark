"""Generate full functional AnTT contracts for a Milestone 1 expression.

The contract is a biconditional. On ANSI overflow, `eval_row` must return
`Err 1`. Otherwise it must return exactly the specified null flag and value,
including the zero placeholder stored for a NULL result. A body that returns
a constant does not satisfy the contract.
"""

from __future__ import annotations

from rattle_spark.helpers import (
    HelperPlan,
    aligned_plans,
    all_expression_spec_names,
    unfolding_names,
)
from rattle_spark.variants import KernelVariant, coerce_variant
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
from native.List use
    drop, drop-append_of_le, drop-drop, drop-eq-get_or-cons, drop-length, drop-replicate, drop-set-add, drop-set_of_lt, drop-take, drop_left, get_or,
    take-append_of_le, take-replicate, take-set, take-set_of_le,
    get_or-drop, get_or-take, length, length-append, length-drop, length-replicate, length-set, length-take_of_le,
    replicate, set, set-eq-take-append-cons-drop, take, take-append-drop, take-take, take_left
from Rattle.core.specs.Numbers.Bits use little_endian, of_little_endian
from Rattle.core.specs.Numbers.Int use signed, unsigned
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
    bit_set, c0_null, c1_null, no_overflow, no_overflow_before, nrows_of, put_bool, put_bytes, put_i32, put_i64, row_null, row_val, some_overflow,
    row_bytes, row_over, stamp_header, success_encoding, validity_upto, values_upto, vlen, well_formed, window, with_bit
from Prim.Native.Nat use ◌*◌
from RattleGenerated.Prelude use Bool, List, Ok, [], bit_and, bit_or, cond, eqb, false, not, true, ltb, ℤ, ◌∷◌, ◌++◌, ◌⊎◌, ◌≢◌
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
unfolding window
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
unfolding window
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

pub run_batch-loop-row-init {𝓁} : run_batch-loop-row-init-goal {𝓁}
unfolding validity_upto values_upto stamp_header
run_batch-loop-row-init known =
  let zero : ℕ = 0 in
  let bound : 0 ≤ known.nrows.result = grind in
  let zeros : known.vec!from_zero-encoded.result ≡ replicate (13 + known.vlen.result + known.nrows.result * 4) 0 =
    known.vec!from_zero-encoded.ensures.elements in
  let slice_old : known.as_mut_slice.result.old ≡ known.vec!from_zero-encoded.result =
    known.as_mut_slice.ensures.before in
  let stamped : known.borrow.new ≡ stamp_header known.as_mut_slice.result.old (known.nrows.result % 2 ^ 32) =
    grind only (known.write_header.ensures.value) in
  let count_fits : known.nrows.result % 2 ^ 32 ≡ known.nrows.result =
    grind only (known.nrows.is, known.read_u32.range) in
  let written : known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result ++ drop 13 known.vec!from_zero-encoded.result =
    grind only (known.as_mut_slice.ensures.after, known.end-value, stamped, slice_old, count_fits) in
  let wide : 13 ≤ 13 + known.vlen.result + known.nrows.result * 4 = grind in
  let tail : drop 13 known.vec!from_zero-encoded.result ≡ replicate (known.vlen.result + known.nrows.result * 4) 0 =
    ap (drop 13) zeros ∙ drop-replicate 13 (13 + known.vlen.result + known.nrows.result * 4) zero
      ∙ ap (λ n. replicate n zero) (grind only (wide)) in
  let shaped : known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result ++ replicate (known.vlen.result + known.nrows.result * 4) 0 =
    written ∙ ap (λ rest. header_bytes known.nrows.result ++ rest) tail in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now = grind in
  let header_len : length (header_bytes known.nrows.result) ≡ 13 = header-length known.nrows.result in
  let buf_len : length known.borrow-as_mut_slice.new ≡ 13 + vlen known.nrows.result + known.nrows.result * 4 =
    grind only (shaped, header_len, vlen_is, length-append (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * 4) 0),
      length-replicate (known.vlen.result + known.nrows.result * 4) zero) in
  let header : take 13 known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result =
    grind only (shaped, header_len, take_left (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * 4) 0)) in
  let rest : drop 13 known.borrow-as_mut_slice.new ≡ replicate (known.vlen.result + known.nrows.result * 4) 0 =
    grind only (shaped, header_len, drop_left (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * 4) 0)) in
  let bits : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice.new) ≡ validity_upto known.args.bytes.now 0 =
    grind only (rest, vlen_is, counted, take-replicate known.vlen.result (known.vlen.result + known.nrows.result * 4) zero) in
  let values : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice.new
      ≡ values_upto known.args.bytes.now 0 ++ replicate ((known.nrows.result - 0) * 4) 0 =
    grind only (rest, vlen_is, drop-drop known.vlen.result 13 known.borrow-as_mut_slice.new,
      drop-replicate known.vlen.result (known.vlen.result + known.nrows.result * 4) zero) in
  let formed : well_formed known.args.bytes.now ≡ true = grind in
  let quiet : no_overflow_before known.args.bytes.now 0 = grind in
  (bound, buf_len, header, bits, values, formed, quiet)

pub run_batch-loop-row-preserved {𝓁} : run_batch-loop-row-preserved-goal {𝓁}
unfolding put_i32 row_bytes values_upto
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
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
  let next_row : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≡ suc known.loop-row.row =
    grind only (
      known.wide_words.address_space, known.nrows.range, known.loop-row-test.is,
      known.ranges-loop-row.row
    ) in
  let wide : length (row_bytes known.args.bytes.now known.loop-row.row) ≡ 4 =
    row-width known.args.bytes.now known.loop-row.row in
  let prefix : length (values_upto known.args.bytes.now known.loop-row.row) ≡ known.loop-row.row * 4 =
    values-length known.args.bytes.now known.loop-row.row in
  elim known.if-not-is_null.branch [
    inl way ↦
      let bit_old : way.as_mut_slice-then-not-is_null.result.old ≡ known.loop-row.encoded =
        way.as_mut_slice-then-not-is_null.ensures.before in
      let bit_written : way.borrow-2.new ≡ with_bit way.as_mut_slice-then-not-is_null.result.old (104 + known.loop-row.row) =
        grind only (way.set_bit.ensures.value) in
      let bit_vec : way.borrow-as_mut_slice-then-not-is_null.new ≡ way.as_mut_slice-then-not-is_null.result.new =
        way.as_mut_slice-then-not-is_null.ensures.after in
      let updated : known.if-not-is_null.encoded ≡ with_bit known.loop-row.encoded (104 + known.loop-row.row) =
        grind only (way.encoded-is, bit_vec, way.end-value-2, bit_written, bit_old) in
      let kept_len : length known.if-not-is_null.encoded ≡ length known.loop-row.encoded =
        grind only (updated, length-set) in
      let next_bits : validity_upto known.args.bytes.now (suc known.loop-row.row) ≡ with_bit (validity_upto known.args.bytes.now known.loop-row.row) known.loop-row.row =
        grind only (same_null, way.if-not-is_null.is) in
      let inside : known.loop-row.row / 8 < vlen known.nrows.result =
        grind only (known.loop-row-test.is, known.vlen.is) in
      let past : 13 ≤ (104 + known.loop-row.row) / 8 = grind only (bit-byte known.loop-row.row) in
      let header_kept : take 13 known.if-not-is_null.encoded ≡ header_bytes known.nrows.result =
        grind only (updated, known.loop-row.invariant, take-header-bit known.loop-row.encoded known.loop-row.row past) in
      let bits_now : take (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (updated, next_bits, next_row, known.loop-row.invariant, counted,
          drop-header-bit known.loop-row.encoded known.loop-row.row,
          take-bit (drop 13 known.loop-row.encoded) (vlen known.nrows.result) known.loop-row.row inside,
          bits-length known.args.bytes.now known.loop-row.row) in
      let vals_kept : drop (13 + vlen known.nrows.result) known.if-not-is_null.encoded ≡ drop (13 + vlen known.nrows.result) known.loop-row.encoded =
        grind only (updated, inside, vlen_is,
          drop-drop (vlen known.nrows.result) 13 known.if-not-is_null.encoded,
          drop-drop (vlen known.nrows.result) 13 known.loop-row.encoded,
          drop-header-bit known.loop-row.encoded known.loop-row.row,
          drop-bit (drop 13 known.loop-row.encoded) (vlen known.nrows.result) known.loop-row.row inside) in
      let store_old : known.as_mut_slice-in-Ok.result.old ≡ known.if-not-is_null.encoded =
        known.as_mut_slice-in-Ok.ensures.before in
      let stored : known.borrow-2.new ≡ put_i32 known.as_mut_slice-in-Ok.result.old (13 + known.vlen.result + known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.store_i32.ensures.value) in
      let row_bytes_now : row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (same_null, same_val, way.if-not-is_null.is) in
      let final : known.borrow-as_mut_slice-in-Ok.new ≡ put_i32 known.if-not-is_null.encoded (13 + known.vlen.result + known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.as_mut_slice-in-Ok.ensures.after, known.end-value-2, stored, store_old) in
      let header_len : length (header_bytes known.nrows.result) ≡ 13 = header-length known.nrows.result in
      let room_at : 13 ≤ 13 + known.vlen.result + known.loop-row.row * 4 = grind in
      let wide_buf : 13 + known.vlen.result + known.loop-row.row * 4 ≤ length known.if-not-is_null.encoded =
        grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is) in
      let header_stored : take 13 known.borrow-as_mut_slice-in-Ok.new ≡ header_bytes known.nrows.result =
        grind only (final, header_kept, row_bytes_now,
          take-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (13 + known.vlen.result + known.loop-row.row * 4) room_at wide_buf) in
      let bits_stored : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-in-Ok.new)
          ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (final, bits_now, vlen_is, known.loop-row.invariant, known.loop-row-test.is, wide, row_bytes_now, kept_len,
          drop-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (known.vlen.result + known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now)),
          take-put-after (drop 13 known.if-not-is_null.encoded) (row_bytes known.args.bytes.now known.loop-row.row) (vlen known.nrows.result) (known.vlen.result + known.loop-row.row * 4)
            (grind only (vlen_is)) (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is))) in
      let filled : drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
        grind only (vals_kept, known.loop-row.invariant, vlen_is, drop-drop (vlen known.nrows.result) 13 known.if-not-is_null.encoded) in
      let room : (known.nrows.result - known.loop-row.row) * 4 ≡ ((known.nrows.result - known.loop-row.row - 1) * 4) + 4 =
        grind only (known.loop-row-test.is, known.loop-row.invariant) in
      let filled_rest : drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate (((known.nrows.result - known.loop-row.row - 1) * 4) + 4) 0 =
        grind only (filled, room) in
      let stepped : put_bytes (drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)) (known.loop-row.row * 4) (row_bytes known.args.bytes.now known.loop-row.row)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row - 1) * 4) 0 =
        grind only (
          fill-step (drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)) (values_upto known.args.bytes.now known.loop-row.row) (row_bytes known.args.bytes.now known.loop-row.row) ((known.nrows.result - known.loop-row.row - 1) * 4) filled_rest wide,
          prefix, known.loop-row-test.is, known.loop-row.invariant
        ) in
      let vals_stored : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-in-Ok.new
          ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)
            ++ replicate ((known.nrows.result - ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)) * 4) 0 =
        grind only (final, stepped, vlen_is, row_bytes_now, next_row, known.loop-row.invariant, known.loop-row-test.is, kept_len,
          drop-drop (vlen known.nrows.result) 13 known.borrow-as_mut_slice-in-Ok.new,
          drop-drop (vlen known.nrows.result) 13 known.if-not-is_null.encoded,
          drop-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (known.vlen.result + known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now)),
          drop-put-after (drop 13 known.if-not-is_null.encoded) (row_bytes known.args.bytes.now known.loop-row.row) (vlen known.nrows.result) (known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now))) in
      let buf_len : length known.borrow-as_mut_slice-in-Ok.new ≡ 13 + vlen known.nrows.result + known.nrows.result * 4 =
        grind only (final, kept_len, known.loop-row.invariant, wide, row_bytes_now, vlen_is,
          put-length known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) (13 + known.vlen.result + known.loop-row.row * 4)
            (grind only (known.at-store_i32-requires, wide, row_bytes_now))) in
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
            inl before ↦ known.loop-row.invariant.6 j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ known.loop-row.row = grind only (below, later, next_row) in
              quiet_here (grind only (same_j, over))
          ] in
      let next_bound : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≤ known.nrows.result =
        grind only (next_row, known.loop-row-test.is, known.loop-row.invariant) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind only (known.loop-row.invariant) in
      (next_bound, buf_len, header_stored, bits_stored, vals_stored, formed_next, quiet_next)
  | inr way ↦
      let kept : known.if-not-is_null.encoded ≡ known.loop-row.encoded =
        grind only (way.encoded-is) in
      let kept_len : length known.if-not-is_null.encoded ≡ length known.loop-row.encoded =
        grind only (kept) in
      let next_bits : validity_upto known.args.bytes.now (suc known.loop-row.row) ≡ validity_upto known.args.bytes.now known.loop-row.row =
        grind only (same_null, way.if-not-is_null.is) in
      let header_kept : take 13 known.if-not-is_null.encoded ≡ header_bytes known.nrows.result =
        grind only (kept, known.loop-row.invariant) in
      let bits_now : take (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (kept, next_bits, next_row, known.loop-row.invariant) in
      let store_old : known.as_mut_slice-in-Ok.result.old ≡ known.if-not-is_null.encoded =
        known.as_mut_slice-in-Ok.ensures.before in
      let stored : known.borrow-2.new ≡ put_i32 known.as_mut_slice-in-Ok.result.old (13 + known.vlen.result + known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.store_i32.ensures.value) in
      let row_bytes_now : row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (same_null, same_val, way.if-not-is_null.is) in
      let final : known.borrow-as_mut_slice-in-Ok.new ≡ put_i32 known.if-not-is_null.encoded (13 + known.vlen.result + known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.as_mut_slice-in-Ok.ensures.after, known.end-value-2, stored, store_old) in
      let room_at : 13 ≤ 13 + known.vlen.result + known.loop-row.row * 4 = grind in
      let wide_buf : 13 + known.vlen.result + known.loop-row.row * 4 ≤ length known.if-not-is_null.encoded =
        grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is) in
      let header_stored : take 13 known.borrow-as_mut_slice-in-Ok.new ≡ header_bytes known.nrows.result =
        grind only (final, header_kept, row_bytes_now,
          take-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (13 + known.vlen.result + known.loop-row.row * 4) room_at wide_buf) in
      let bits_stored : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-in-Ok.new)
          ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (final, bits_now, vlen_is, known.loop-row.invariant, known.loop-row-test.is, wide, row_bytes_now, kept_len,
          drop-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (known.vlen.result + known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now)),
          take-put-after (drop 13 known.if-not-is_null.encoded) (row_bytes known.args.bytes.now known.loop-row.row) (vlen known.nrows.result) (known.vlen.result + known.loop-row.row * 4)
            (grind only (vlen_is)) (grind only (kept_len, known.loop-row.invariant, vlen_is))) in
      let filled : drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
        grind only (kept, known.loop-row.invariant, vlen_is, drop-drop (vlen known.nrows.result) 13 known.if-not-is_null.encoded) in
      let room : (known.nrows.result - known.loop-row.row) * 4 ≡ ((known.nrows.result - known.loop-row.row - 1) * 4) + 4 =
        grind only (known.loop-row-test.is, known.loop-row.invariant) in
      let filled_rest : drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate (((known.nrows.result - known.loop-row.row - 1) * 4) + 4) 0 =
        grind only (filled, room) in
      let stepped : put_bytes (drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)) (known.loop-row.row * 4) (row_bytes known.args.bytes.now known.loop-row.row)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row - 1) * 4) 0 =
        grind only (
          fill-step (drop (vlen known.nrows.result) (drop 13 known.if-not-is_null.encoded)) (values_upto known.args.bytes.now known.loop-row.row) (row_bytes known.args.bytes.now known.loop-row.row) ((known.nrows.result - known.loop-row.row - 1) * 4) filled_rest wide,
          prefix, known.loop-row-test.is, known.loop-row.invariant
        ) in
      let vals_stored : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-in-Ok.new
          ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)
            ++ replicate ((known.nrows.result - ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)) * 4) 0 =
        grind only (final, stepped, vlen_is, row_bytes_now, next_row, known.loop-row.invariant, known.loop-row-test.is, kept_len,
          drop-drop (vlen known.nrows.result) 13 known.borrow-as_mut_slice-in-Ok.new,
          drop-drop (vlen known.nrows.result) 13 known.if-not-is_null.encoded,
          drop-put-after known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) 13 (known.vlen.result + known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now)),
          drop-put-after (drop 13 known.if-not-is_null.encoded) (row_bytes known.args.bytes.now known.loop-row.row) (vlen known.nrows.result) (known.loop-row.row * 4)
            (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, wide, row_bytes_now))) in
      let buf_len : length known.borrow-as_mut_slice-in-Ok.new ≡ 13 + vlen known.nrows.result + known.nrows.result * 4 =
        grind only (final, kept_len, known.loop-row.invariant, wide, row_bytes_now, vlen_is,
          put-length known.if-not-is_null.encoded (row_bytes known.args.bytes.now known.loop-row.row) (13 + known.vlen.result + known.loop-row.row * 4)
            (grind only (known.at-store_i32-requires, wide, row_bytes_now))) in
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
            inl before ↦ known.loop-row.invariant.6 j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ known.loop-row.row = grind only (below, later, next_row) in
              quiet_here (grind only (same_j, over))
          ] in
      let next_bound : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≤ known.nrows.result =
        grind only (next_row, known.loop-row-test.is, known.loop-row.invariant) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind only (known.loop-row.invariant) in
      (next_bound, buf_len, header_stored, bits_stored, vals_stored, formed_next, quiet_next)
  ]

pub run_batch-returns-in-Err {𝓁} : run_batch-returns-in-Err-goal {𝓁}
run_batch-returns-in-Err known = grind

pub run_batch-returns {𝓁} : run_batch-returns-goal {𝓁}
unfolding success_encoding header_bytes replicate
run_batch-returns known =
  let formed : well_formed known.args.bytes.now ≡ true =
    grind only (known.loop-row.invariant) in
  let same_row : known.loop-row.row ≡ known.nrows.result =
    grind only (known.loop-row.is-between, known.loop-row-test.is) in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
  let quiet : no_overflow known.args.bytes.now =
    λ row below over.
      known.loop-row.invariant.6 row (grind only (below, same_row, counted)) over in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
  let header : take 13 known.loop-row.encoded ≡ header_bytes known.nrows.result =
    grind only (known.loop-row.invariant) in
  let bits : take (vlen known.nrows.result) (drop 13 known.loop-row.encoded)
      ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (known.loop-row.invariant, same_row, counted) in
  let filled : drop (13 + vlen known.nrows.result) known.loop-row.encoded
      ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
    grind only (known.loop-row.invariant) in
  let zero : ℕ = 0 in
  let empty_tail : replicate ((known.nrows.result - known.loop-row.row) * 4) zero ≡ [] =
    grind only (same_row) in
  let values : drop (13 + vlen known.nrows.result) known.loop-row.encoded
      ≡ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (filled, empty_tail, same_row, counted, append-nil (values_upto known.args.bytes.now known.loop-row.row)) in
  let rest_now : drop 13 known.loop-row.encoded
      ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now)
        ++ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    sym (take-append-drop (vlen known.nrows.result) (drop 13 known.loop-row.encoded))
      ∙ ap (λ front. front ++ drop (vlen known.nrows.result) (drop 13 known.loop-row.encoded)) bits
      ∙ ap (λ back. validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) ++ back)
          (drop-drop (vlen known.nrows.result) 13 known.loop-row.encoded ∙ values) in
  let encoded : known.loop-row.encoded ≡ success_encoding known.args.bytes.now =
    sym (take-append-drop 13 known.loop-row.encoded)
      ∙ ap (λ front. front ++ drop 13 known.loop-row.encoded) header
      ∙ ap (λ back. header_bytes known.nrows.result ++ back) rest_now
      ∙ ap (λ n. header_bytes n ++ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) ++ values_upto known.args.bytes.now (nrows_of known.args.bytes.now)) counted in
  ( (λ malformed. absurd (grind only (formed, malformed)))
  , (λ _ overflow. absurd (quiet overflow.0 overflow.1 overflow.2))
  , (λ _ _. grind only (encoded, counted))
  )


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
        "from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌-◌, ◌*◌, ◌/◌, ◌%◌, ◌^◌",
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
    lines.extend(_chunk8_specs(project, null_name, val_name, over_name))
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
        keyword = "unfoldable pub" if self._opaque_root(name) else "abbrev pub"
        self.lines.append(f"{keyword} {name} : {tys} → {result}")
        self.lines.append(f"{name} {binders} = {body}")
        self.lines.append("")

    def _opaque_root(self, name: str) -> bool:
        for index in self.plan.helper_indices:
            ident = self.plan.ident(index)
            if name in (f"{ident}_null", f"{ident}_val", f"{ident}_over"):
                return True
        return False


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
        "abbrev pub put_bytes : List ℕ → ℕ → List ℕ → List ℕ",
        "put_bytes bytes at chunk = take at bytes ++ chunk ++ drop (at + length chunk) bytes",
        "",
        "abbrev pub put_i32 : List ℕ → ℕ → ℤ → List ℕ",
        "put_i32 bytes at value = put_bytes bytes at (little_endian 4 (unsigned 32 value))",
        "",
        "abbrev pub put_i64 : List ℕ → ℕ → ℤ → List ℕ",
        "put_i64 bytes at value = put_bytes bytes at (little_endian 8 (unsigned 64 value))",
        "",
        "abbrev pub put_bool : List ℕ → ℕ → Bool → List ℕ",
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


def _chunk8_specs(project: Project, null_name: str, val_name: str, over_name: str) -> list[str]:
    """Per-lane 8-row helper contract. Root `agrees` / `batch_agrees` stay above.

    Unused by scalar variants A/B. Shared across A–D so the generated spec
    file remains byte-identical.
    """
    if len(project.inputs) != 2:
        return []
    if any(field.dtype is DataType.BOOL for field in project.inputs):
        return []
    if project.outputs[0][1].dtype is DataType.BOOL:
        return []
    f0, f1 = project.inputs[0].name, project.inputs[1].name
    binders = " ".join(
        [f"{f0}{i}" for i in range(8)] + [f"{f1}{i}" for i in range(8)] + ["m"]
    )
    tys = " → ".join(["ℤ"] * 16 + ["ℕ"])
    overs = []
    vals = []
    for i in range(8):
        live = f"(not (eqb (bit_and m (2 ^ {i})) 0))"
        overs.append(
            f"(({live} ≡ true) × ({over_name} false {f0}{i} false {f1}{i}))"
        )
        vals.append(
            f"(cond ({live}) ({val_name} false {f0}{i} false {f1}{i}) (pos 0))"
        )
    over_body = " ⊎ ".join(overs)
    val_body = " ∷ ".join(vals) + " ∷ []"
    return [
        f"abbrev pub chunk8_over : {tys} → Type 0",
        f"chunk8_over {binders} =",
        f"    {over_body}",
        "",
        f"abbrev pub chunk8_vals : {tys} → List ℤ",
        f"chunk8_vals {binders} =",
        f"    {val_body}",
        "",
        f"abbrev pub chunk8_agrees : Result (List ℤ) ℕ → {tys} → Type 0",
        f"chunk8_agrees result {binders} =",
        f"    ((chunk8_over {binders}) → (result ≡ Err 1))",
        f"    × ((¬ chunk8_over {binders}) → (result ≡ Ok (chunk8_vals {binders})))",
        "",
    ]


def generate_proofs(
    project: Project,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    """Specialize the batch proof to this kernel's input loads and output width."""
    spec_project = spec_project or project
    variant = coerce_variant(variant)
    text = PROOFS
    load_for = {
        DataType.BOOL: "load_bool",
        DataType.INT32: "load_i32",
        DataType.INT64: "load_i64",
    }
    for field in project.inputs:
        text = text.replace(f"load_i32-{field.name}_val", f"{load_for[field.dtype]}-{field.name}_val")
    out = project.outputs[0][1].dtype
    if out is not DataType.INT32:
        width = {DataType.BOOL: 1, DataType.INT64: 8}[out]
        helpers, marker, tail = text.partition("pub row-width")
        if not marker:
            raise ValueError("batch proof is missing row-width")
        batch = marker + tail
        if out is DataType.BOOL:
            batch = batch.replace("known.store_i32", "known.store_bool")
            batch = batch.replace("known.at-store_i32-requires", "known.at-store_bool-requires")
            batch = batch.replace("unfolding put_i32", "unfolding put_bool")
            batch = batch.replace("put_i32 known.", "put_bool known.")
            batch = batch.replace(
                "known.loop-row.row * 4",
                "known.loop-row.row",
            )
            batch = batch.replace(
                "length (values_upto known.args.bytes.now known.loop-row.row) ≡ known.loop-row.row",
                "length (values_upto known.args.bytes.now known.loop-row.row) ≡ known.loop-row.row * 1",
            )
            batch = batch.replace(
                "row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1)",
                "row_bytes known.args.bytes.now known.loop-row.row ≡ cond known.in-Ok.field-0.1 (1 ∷ []) (0 ∷ [])",
            )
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
            batch = batch.replace("known.store_i32", "known.store_i64")
            batch = batch.replace("known.at-store_i32-requires", "known.at-store_i64-requires")
            batch = batch.replace("unfolding put_i32", "unfolding put_i64")
            batch = batch.replace("put_i32 known.", "put_i64 known.")
            batch = batch.replace(
                "little_endian 4 (unsigned 32 known.in-Ok.field-0.1)",
                "little_endian 8 (unsigned 64 known.in-Ok.field-0.1)",
            )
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
        batch = batch.replace("(length prefix) chunk) (rest + 4)", f"(length prefix) chunk) (rest + {width})")
        batch = batch.replace("drop-drop 4 ", f"drop-drop {width} ")
        batch = batch.replace("drop-replicate 4 ", f"drop-replicate {width} ")
        batch = batch.replace("length prefix + 4", f"length prefix + {width}")
        batch = batch.replace(
            f"length (row_bytes known.args.bytes.now known.loop-row.row) ≡ 4",
            f"length (row_bytes known.args.bytes.now known.loop-row.row) ≡ {width}",
        )
        text = helpers + batch
    impl_expr = project.outputs[0][1]
    spec_expr = spec_project.outputs[0][1]
    plan, spec_plan = aligned_plans(impl_expr, spec_expr)
    helper_goals: list[str] = []
    for node in plan.extra_helpers():
        fn = plan.helper_fn(node.index)
        helper_goals.extend([f"{fn}-returns-goal", f"{fn}-returns-then-overflow-goal"])
        helper_goals.extend(_err_goal_names(fn, plan.helper_call_count(node.index)))
    if helper_goals:
        text = text.replace(
            "    eval_row-returns-goal, eval_row-returns-then-overflow-goal, load_i32-returns-goal,",
            "    eval_row-returns-goal, eval_row-returns-then-overflow-goal, "
            + ", ".join(helper_goals)
            + ", load_i32-returns-goal,",
        )
    spec_names = all_expression_spec_names(spec_plan)
    text = text.replace(
        "    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64,",
        "    "
        + ", ".join(spec_names)
        + ",\n    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64,",
    )
    text += _returns_proofs(plan, spec_plan)
    if variant.chunked:
        text = _patch_chunked_proofs(text, spec_names)
    return text


def _err_goal_names(fn: str, n_calls: int) -> list[str]:
    names = []
    for index in range(n_calls):
        suffix = "returns-in-Err" if index == 0 else f"returns-in-Err-{index + 1}"
        names.append(f"{fn}-{suffix}-goal")
    return names


def _returns_proofs(plan: HelperPlan, spec_plan: HelperPlan | None = None) -> str:
    """Open only the inlined cone of each helper so grind stays under five ops."""
    chunks = ["\n"]

    def emit(fn: str, root_index: int, err_calls: int = 0) -> None:
        opened = " ".join(unfolding_names(plan, root_index, spec_plan=spec_plan))
        suffixes = ["returns", "returns-then-overflow"]
        for index in range(err_calls):
            suffixes.append("returns-in-Err" if index == 0 else f"returns-in-Err-{index + 1}")
        for suffix in suffixes:
            chunks.append(f"pub {fn}-{suffix} {{𝓁}} : {fn}-{suffix}-goal {{𝓁}}\n")
            chunks.append(f"unfolding {opened}\n")
            chunks.append(f"{fn}-{suffix} known = grind\n\n")

    for node in plan.extra_helpers():
        emit(plan.helper_fn(node.index), node.index, plan.helper_call_count(node.index))
    emit("eval_row", 0)
    return "".join(chunks)


def _adapt_eval_chunk8_loop_row(src: str) -> str:
    """Reuse the proved scalar loop-row-preserved proof inside `eval_chunk8`."""
    text = src.replace("run_batch-loop-row-preserved", "eval_chunk8-loop-row-preserved")
    text = text.replace("known.nrows.result", "known.args.nrows")
    text = text.replace("known.vlen.result", "known.args.vlen")
    text = text.replace("known.a_vals.result", "known.args.a_vals")
    text = text.replace("known.b_vals.result", "known.args.b_vals")
    text = text.replace("known.a_valid.result", "known.args.a_valid")
    text = text.replace("known.b_valid.result", "known.args.b_valid")
    text = text.replace("known.a_end.is", "known.requires")
    text = text.replace("known.a_valid.is", "known.requires")
    text = text.replace("known.b_valid.is", "known.requires")
    text = text.replace("known.a_vals.is", "known.requires")
    text = text.replace("known.b_vals.is", "known.requires")
    text = text.replace("known.vlen.is", "known.requires")
    text = text.replace("known.nrows.is, known.read_u32.ensures.value", "known.requires")
    text = text.replace("known.nrows.range", "known.requires")
    text = text.replace(
        "≤ known.args.nrows =",
        "≤ (8 * known.args.bi + 8) =",
    )
    text = text.replace("known.borrow-2.new", "known.borrow-store_i32.new")
    text = text.replace("known.borrow-as_mut_slice-in-Ok.new", "known.borrow-store_i32.new")
    text = text.replace(
        "known.as_mut_slice-in-Ok.result.old ≡ known.if-not-is_null.encoded =\n        known.as_mut_slice-in-Ok.ensures.before",
        "known.if-not-is_null.encoded ≡ known.if-not-is_null.encoded =\n        grind",
    )
    text = text.replace("known.as_mut_slice-in-Ok.ensures.after, known.end-value-2, stored, store_old", "stored")
    text = text.replace("way.borrow-2.new", "way.borrow-set_bit.new")
    text = text.replace("way.borrow-as_mut_slice-then-not-is_null.new", "way.borrow-set_bit.new")
    text = text.replace("way.as_mut_slice-then-not-is_null.result.new", "way.borrow-set_bit.new")
    text = text.replace(
        "way.as_mut_slice-then-not-is_null.result.old ≡ known.loop-row.encoded =\n        way.as_mut_slice-then-not-is_null.ensures.before",
        "known.loop-row.encoded ≡ known.loop-row.encoded =\n        grind",
    )
    text = text.replace(
        "way.encoded-is, bit_vec, way.end-value-2, bit_written, bit_old",
        "way.encoded-is, bit_written",
    )
    text = text.replace(
        "way.as_mut_slice-then-not-is_null.ensures.after",
        "grind",
    )
    text = text.replace(
        "known.wide_words.address_space, known.requires, known.loop-row-test.is,\n      known.ranges-loop-row.row",
        "known.wide_words.address_space, known.requires, known.loop-row-test.is,\n      known.loop-row.invariant, known.base.is, known.ranges-loop-row.row",
    )
    text = text.replace(
        "way.as_mut_slice-then-not-is_null.result.old",
        "known.loop-row.encoded",
    )
    text = text.replace("known.as_mut_slice-in-Ok.result.old", "known.if-not-is_null.encoded")
    text = text.replace(
        "known.loop-row-test.is",
        "known.loop-row-test.is, known.base.is, known.requires",
    )
    text = text.replace(
        "(grind only (vlen_is)) (grind only (kept_len, known.loop-row.invariant, vlen_is))",
        "(grind only (vlen_is)) (grind only (kept_len, known.loop-row.invariant, vlen_is, known.loop-row-test.is, known.base.is, known.requires, wide, row_bytes_now))",
    )
    marker = "let next_row : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≡ suc known.loop-row.row ="
    idx = text.find(marker)
    if idx >= 0:
        end = text.find(" in\n  let wide", idx)
        if end > idx:
            text = (
                text[:idx]
                + marker
                + "\n    grind only (known.loop-row-test.is, known.base.is, known.requires,\n"
                "      known.wide_words.address_space, known.ranges-loop-row.row) steps 12800000"
                + text[end:]
            )
    return text


def _patch_chunked_proofs(text: str, spec_names: list[str] | None = None) -> str:
    """Name `loop-bi` / `eval_chunk8` lemmas that the scalar `loop-row` file omits."""
    text = text.replace(
        "    run_batch-loop-row-init-goal, run_batch-loop-row-preserved-goal,\n",
        "    eval_chunk8-returns-goal, eval_chunk8-returns-in-Err-goal,\n"
        "    eval_chunk8-loop-row-init-goal, eval_chunk8-loop-row-preserved-goal,\n"
        "    run_batch-loop-bi-init-goal, run_batch-loop-bi-preserved-goal,\n"
        "    run_batch-loop-row-init-goal, run_batch-loop-row-preserved-goal,\n"
        "    run_batch-returns-in-Err-2-goal,\n",
    )
    text = text.replace(
        "    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64,",
        "    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, header_bytes, i32_at, i64_at, le32, le64, put_byte, overflow_encoding,",
    )
    init_start = "pub run_batch-loop-row-init {𝓁} : run_batch-loop-row-init-goal {𝓁}"
    preserved_start = "pub run_batch-loop-row-preserved {𝓁} : run_batch-loop-row-preserved-goal {𝓁}"
    start = text.find(init_start)
    end = text.find(preserved_start)
    if start < 0 or end < 0 or end <= start:
        raise ValueError("chunked proof patch could not find loop-row-init")
    init_block = text[start:end]
    bi_init = init_block.replace("run_batch-loop-row-init", "run_batch-loop-bi-init")
    bi_init = bi_init.replace(
        "let bound : 0 ≤ known.nrows.result = grind in",
        "let bound : 0 ≤ known.nchunks.result = grind in",
    )
    tail_init = """pub run_batch-loop-row-init {𝓁} : run_batch-loop-row-init-goal {𝓁}
run_batch-loop-row-init known =
  grind only (known.loop-bi.invariant, known.loop-bi-test.is, known.nchunks.is)

"""
    returns_mark = "pub run_batch-returns-in-Err {𝓁}"
    returns_at = text.find(returns_mark, end)
    if returns_at < 0:
        raise ValueError("chunked proof patch could not find run_batch-returns-in-Err")
    chunk_row_preserved = _adapt_eval_chunk8_loop_row(text[end:returns_at])
    rest = text[end:]
    rest = rest.replace("known.in-Ok.", "known.in-Ok-eval_row.")
    rest = rest.replace("known.in-Ok.is", "known.in-Ok-eval_row.is")
    rest = rest.replace(
        "grind only (known.loop-row.is-between, known.loop-row-test.is) in",
        "grind only (known.loop-row.is-between, known.loop-row-test.is, known.nchunks.is) in",
        1,
    )
    opened = " ".join(spec_names or [])
    rest = rest.replace(
        "run_batch-returns-in-Err known = grind\n",
        "unfolding batch_agrees some_overflow overflow_encoding row_over replicate "
        + opened
        + "\n"
        "run_batch-returns-in-Err known = grind steps 12800000\n",
        1,
    )
    text = text[:start] + bi_init + tail_init + rest
    opened_specs = " ".join(spec_names or [])
    text += """
pub take-header-set : (buf : List ℕ) (bi m : ℕ) → take 13 (set buf (13 + bi) m) ≡ take 13 buf
take-header-set buf bi m =
  take-set_of_le 13 buf (13 + bi) m (grind)

pub drop-header-set : (buf : List ℕ) (bi m : ℕ) → drop 13 (set buf (13 + bi) m) ≡ set (drop 13 buf) bi m
drop-header-set buf bi m =
  drop-set-add 13 buf bi m

pub eval_chunk8-loop-row-init {𝓁} : eval_chunk8-loop-row-init-goal {𝓁}
eval_chunk8-loop-row-init known =
  grind only (known.requires, known.base.is)

"""
    text += chunk_row_preserved
    text += """
pub eval_chunk8-returns {𝓁} : eval_chunk8-returns-goal {𝓁}
unfolding replicate put_byte SPECS_PLACEHOLDER
eval_chunk8-returns known =
  let done : known.loop-row.row ≡ 8 * known.args.bi + 8 =
    grind only (known.loop-row.invariant, known.loop-row-test.is, known.base.is) in
  grind only (
    known.loop-row.invariant, done, known.requires, known.base.is,
    known.put_byte.ensures.value, known.m.is,
    known.read_byte.ensures.value, known.read_byte-2.ensures.value,
    take-header-set known.loop-row.encoded known.args.bi known.m.result,
    drop-header-set known.loop-row.encoded known.args.bi known.m.result,
    known.ranges.encoded-last_length
  ) steps 12800000

pub eval_chunk8-returns-in-Err {𝓁} : eval_chunk8-returns-in-Err-goal {𝓁}
unfolding some_overflow row_over
eval_chunk8-returns-in-Err known =
  grind only (
    known.eval_row.ensures.value, known.in-Err.is,
    known.eval_row.range-variants.Ok,
    known.ranges-loop-row.encoded-items,
    known.ranges.bytes-items,
    known.loop-row.invariant, known.loop-row-test.is, known.base.is, known.requires
  ) steps 12800000

pub run_batch-returns-in-Err-2 {𝓁} : run_batch-returns-in-Err-2-goal {𝓁}
run_batch-returns-in-Err-2 known = grind steps 12800000

pub run_batch-loop-bi-preserved {𝓁} : run_batch-loop-bi-preserved-goal {𝓁}
run_batch-loop-bi-preserved known =
  grind only (
    known.eval_chunk8.ensures.value, known.in-Ok.is,
    known.loop-bi.invariant, known.loop-bi-test.is, known.nchunks.is,
    known.nrows.is, known.vlen.is
  ) steps 12800000
"""
    opened_specs = " ".join(spec_names or [])
    text = text.replace("SPECS_PLACEHOLDER", opened_specs, 1)
    text = text.replace(
        "pub eval_chunk8-loop-row-preserved {𝓁} : eval_chunk8-loop-row-preserved-goal {𝓁}\n"
        "unfolding put_i32 row_bytes values_upto\n",
        "pub eval_chunk8-loop-row-preserved {𝓁} : eval_chunk8-loop-row-preserved-goal {𝓁}\n"
        f"unfolding put_i32 row_bytes values_upto replicate {opened_specs}\n",
        1,
    )
    text = text.replace(
        "pub eval_chunk8-returns-in-Err {𝓁} : eval_chunk8-returns-in-Err-goal {𝓁}\n"
        "unfolding some_overflow row_over\n",
        "pub eval_chunk8-returns-in-Err {𝓁} : eval_chunk8-returns-in-Err-goal {𝓁}\n"
        f"unfolding some_overflow row_over replicate {opened_specs}\n",
        1,
    )
    text = text.replace(
        "pub run_batch-loop-bi-preserved {𝓁} : run_batch-loop-bi-preserved-goal {𝓁}\n",
        "pub run_batch-loop-bi-preserved {𝓁} : run_batch-loop-bi-preserved-goal {𝓁}\n"
        f"unfolding replicate {opened_specs}\n",
        1,
    )
    return text


def generate_invariants(
    project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    """Loop invariant for the generated `run_batch` row loop.

    The RSO1 buffer is allocated once. Each write reborrows that buffer, so
    the loop state is the buffer itself. After `row` iterations the first 13
    bytes are the header, the next bytes hold `validity_upto row`, the values
    hold `values_upto row`, and the unread value tail is still zeros.
    Chunked variants add `loop-bi` for the 8-row helper; the tail keeps `loop-row`.
    """
    width = 4
    if project is not None:
        width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[project.outputs[0][1].dtype]
    variant = coerce_variant(variant)
    row_inv = f"""    loop-row = λ now.
    (now.row ≤ now.nrows)
    × (length now.encoded ≡ 13 + vlen now.nrows + now.nrows * {width})
    × (take 13 now.encoded ≡ header_bytes now.nrows)
    × (take (vlen now.nrows) (drop 13 now.encoded) ≡ validity_upto now.bytes.now now.row)
    × (drop (13 + vlen now.nrows) now.encoded ≡ values_upto now.bytes.now now.row ++ replicate ((now.nrows - now.row) * {width}) 0)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now now.row;"""
    if variant.chunked:
        loops = f"""    loop-bi = λ now.
    (now.bi ≤ now.nchunks)
    × (length now.encoded ≡ 13 + vlen now.nrows + now.nrows * {width})
    × (take 13 now.encoded ≡ header_bytes now.nrows)
    × (take (vlen now.nrows) (drop 13 now.encoded) ≡ validity_upto now.bytes.now (now.bi * 8))
    × (drop (13 + vlen now.nrows) now.encoded ≡ values_upto now.bytes.now (now.bi * 8) ++ replicate ((now.nrows - now.bi * 8) * {width}) 0)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now (now.bi * 8);
{row_inv}"""
        chunk_inv = f"""
abbrev pub eval_chunk8 {{𝓁}} : eval_chunk8-given {{𝓁, _}}
eval_chunk8 = record {{
  loop-row = λ now.
    (now.row ≤ 8 * now.bi + 8)
    × (length now.encoded.old ≡ 13 + vlen now.nrows + now.nrows * {width})
    × (take 13 now.encoded.old ≡ header_bytes now.nrows)
    × (take (vlen now.nrows) (drop 13 now.encoded.old) ≡ validity_upto now.bytes.now now.row)
    × (drop (13 + vlen now.nrows) now.encoded.old ≡ values_upto now.bytes.now now.row ++ replicate ((now.nrows - now.row) * {width}) 0)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now now.row;
}}
"""
        given_use = "run_batch-given, eval_chunk8-given"
    else:
        loops = row_inv
        chunk_inv = ""
        given_use = "run_batch-given"
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.kernel.crate.given use {given_use}
from Rattle.kernel.specs use header_bytes, no_overflow_before, validity_upto, values_upto, vlen, well_formed
from Prim.Native.Nat use ◌*◌, ◌-◌, ◌≤◌
from native.List use drop, length, replicate, set, take
from Prim.Native.Nat use ◌+◌
from RattleGenerated.Prelude use true, ◌++◌
from std.Path use ◌≡◌

abbrev pub run_batch {{𝓁}} : run_batch-given {{𝓁, _}}
run_batch = record {{
{loops}
}}
{chunk_inv}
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
