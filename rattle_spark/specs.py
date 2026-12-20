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
from native.List use
    drop, drop-append_of_le, drop-drop, drop-eq-get_or-cons, drop-length, drop-replicate, drop_left, get_or,
    get_or-take, length, length-append, length-drop, length-replicate, length-set, length-take_of_le,
    replicate, set, set-eq-take-append-cons-drop, take, take-take, take_left
from Rattle.core.specs.Numbers.Bits use little_endian, of_little_endian
from Rattle.core.specs.Numbers.Int use signed, unsigned
from Rattle.core.specs.Sequences.Slice use between
from Rattle.kernel.crate.needs use
    load_i32-returns-goal, load_i64-returns-goal, read_u32-returns-goal,
    run_batch-loop-row-preserved-goal, run_batch-returns-goal,
    store_bool-returns-goal, store_i32-returns-goal, store_i64-returns-goal
from Prim.Native.Nat use suc, zero, ℕ, ◌+◌, ◌%◌, ◌^◌
from RattleLanguage.Target use word_bytes
from Rattle.kernel.specs use
    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, i32_at, i64_at, le32, le64,
    no_overflow, nrows_of, put_bool, put_bytes, put_i32, put_i64, row_null, row_val,
    row_bytes, row_over, success_encoding, validity_upto, values_upto, vlen, well_formed, with_bit
from Prim.Native.Nat use ◌*◌
from RattleGenerated.Prelude use List, Ok, [], cond, true, ltb, ◌∷◌, ◌++◌, ◌⊎◌, ◌≢◌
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

pub window4 : (bytes : List ℕ) (at : ℕ) → at + 4 ≤ length bytes →
    drop at (take (at + 4) bytes)
      ≡ get_or bytes at 0 ∷ get_or bytes (at + 1) 0 ∷ get_or bytes (at + 2) 0 ∷ get_or bytes (at + 3) 0 ∷ []
window4 bytes at bound =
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

pub window8 : (bytes : List ℕ) (at : ℕ) → at + 8 ≤ length bytes →
    drop at (take (at + 8) bytes)
      ≡ get_or bytes at 0 ∷ get_or bytes (at + 1) 0 ∷ get_or bytes (at + 2) 0 ∷ get_or bytes (at + 3) 0
        ∷ get_or bytes (at + 4) 0 ∷ get_or bytes (at + 5) 0 ∷ get_or bytes (at + 6) 0 ∷ get_or bytes (at + 7) 0 ∷ []
window8 bytes at bound =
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

pub read_u32-returns {𝓁} : read_u32-returns-goal {𝓁}
read_u32-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 4) known.args.bytes.now)) ≡ 4 =
    window-length known.args.bytes.now known.args.at 4 known.requires in
  let picked : known.checked_subslice-window.result.now ≡ drop known.args.at (take (known.args.at + 4) known.args.bytes.now) =
    grind only (known.checked_subslice-window.ensures.picks) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.checked_subslice-window.ensures.picks,
        window4 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.checked_subslice-window.result.now ≢ 4 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub load_i32-returns {𝓁} : load_i32-returns-goal {𝓁}
load_i32-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 4) known.args.bytes.now)) ≡ 4 =
    window-length known.args.bytes.now known.args.at 4 known.requires in
  let picked : known.checked_subslice-window.result.now ≡ drop known.args.at (take (known.args.at + 4) known.args.bytes.now) =
    grind only (known.checked_subslice-window.ensures.picks) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.checked_subslice-window.ensures.picks,
        window4 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.checked_subslice-window.result.now ≢ 4 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub load_i64-returns {𝓁} : load_i64-returns-goal {𝓁}
load_i64-returns known =
  let wide : length (drop known.args.at (take (known.args.at + 8) known.args.bytes.now)) ≡ 8 =
    window-length known.args.bytes.now known.args.at 8 known.requires in
  let picked : known.checked_subslice-window.result.now ≡ drop known.args.at (take (known.args.at + 8) known.args.bytes.now) =
    grind only (known.checked_subslice-window.ensures.picks) in
  elim known.match-try_from.branch [
    inl way ↦
      grind only (
        wide, picked, way.in-Ok.is, way.value-is, way.from_le_bytes.ensures.value,
        known.try_from.ensures.value, known.checked_subslice-window.ensures.picks,
        window8 known.args.bytes.now known.args.at known.requires
      )
  | inr way ↦
      let short : length known.checked_subslice-window.result.now ≢ 8 =
        grind only (wide, picked, way.in-Err.is, known.try_from.ensures.value) in
      absurd (short (grind only (wide, picked)))
  ]

pub store_i32-returns {𝓁} : store_i32-returns-goal {𝓁}
unfolding put_i32 put_bytes
store_i32-returns known =
  let encoded : known.to_le_bytes-word.result ≡ little_endian 4 (unsigned 32 known.args.value) =
    grind only (known.to_le_bytes-word.ensures.value) in
  let encoded_len : length known.to_le_bytes-word.result ≡ 4 = known.to_le_bytes-word.range-length in
  let lent : known.borrow-checked_subslice.new
      ≡ (take known.args.at (take (known.args.at + 4) known.args.out.old) ++ known.checked_subslice-slot.result.new)
        ++ drop (known.args.at + 4) known.args.out.old =
    grind only (known.checked_subslice-slot.ensures.picks) in
  let copied : known.checked_subslice-slot.result.new ≡ known.to_le_bytes-word.result =
    grind only (known.copy_from_slice.ensures.value, known.end-slot) in
  let whole : known.args.out.new
      ≡ (take known.args.at known.args.out.old ++ known.to_le_bytes-word.result)
        ++ drop (known.args.at + 4) known.args.out.old =
    grind only (lent, copied, known.end-out, take-take known.args.at (known.args.at + 4) known.args.out.old, known.requires) in
  grind only (whole, encoded, encoded_len)

pub store_i64-returns {𝓁} : store_i64-returns-goal {𝓁}
unfolding put_i64 put_bytes
store_i64-returns known =
  let encoded : known.to_le_bytes-word.result ≡ little_endian 8 (unsigned 64 known.args.value) =
    grind only (known.to_le_bytes-word.ensures.value) in
  let encoded_len : length known.to_le_bytes-word.result ≡ 8 = known.to_le_bytes-word.range-length in
  let lent : known.borrow-checked_subslice.new
      ≡ (take known.args.at (take (known.args.at + 8) known.args.out.old) ++ known.checked_subslice-slot.result.new)
        ++ drop (known.args.at + 8) known.args.out.old =
    grind only (known.checked_subslice-slot.ensures.picks) in
  let copied : known.checked_subslice-slot.result.new ≡ known.to_le_bytes-word.result =
    grind only (known.copy_from_slice.ensures.value, known.end-slot) in
  let whole : known.args.out.new
      ≡ (take known.args.at known.args.out.old ++ known.to_le_bytes-word.result)
        ++ drop (known.args.at + 8) known.args.out.old =
    grind only (lent, copied, known.end-out, take-take known.args.at (known.args.at + 8) known.args.out.old, known.requires) in
  grind only (whole, encoded, encoded_len)

pub store_bool-returns {𝓁} : store_bool-returns-goal {𝓁}
unfolding put_bool put_bytes
store_bool-returns known =
  elim known.if-value.branch [
    inl way ↦
      let one : ℕ = 1 in
      let zero : ℕ = 0 in
      let written : known.args.out.new ≡ set known.args.out.old known.args.at one =
        grind only (way.value-is, known.end-out) in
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
        grind only (way.value-is, known.end-out) in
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
  elim known.if-not-is_null.branch [
    inl way ↦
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
      let stored : known.borrow-deref_mut-in-Ok.new ≡ put_i32 known.loop-row.out (known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.store_i32.ensures.value, known.deref_mut-in-Ok.ensures.before, known.deref_mut-in-Ok.ensures.after) in
      let row_bytes_now : row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (same_null, same_val, way.if-not-is_null.is) in
      let wide : length (row_bytes known.args.bytes.now known.loop-row.row) ≡ 4 =
        row-width known.args.bytes.now known.loop-row.row in
      let prefix : length (values_upto known.args.bytes.now known.loop-row.row) ≡ known.loop-row.row * 4 =
        values-length known.args.bytes.now known.loop-row.row in
      let filled : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
        grind only (known.loop-row.invariant) in
      let room : (known.nrows.result - known.loop-row.row) * 4 ≡ ((known.nrows.result - known.loop-row.row - 1) * 4) + 4 =
        grind only (known.loop-row-test.is, known.loop-row.invariant) in
      let filled_rest : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate (((known.nrows.result - known.loop-row.row - 1) * 4) + 4) 0 =
        grind only (filled, room) in
      let stepped : put_bytes known.loop-row.out (known.loop-row.row * 4) (row_bytes known.args.bytes.now known.loop-row.row)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row - 1) * 4) 0 =
        grind only (
          fill-step known.loop-row.out (values_upto known.args.bytes.now known.loop-row.row) (row_bytes known.args.bytes.now known.loop-row.row) ((known.nrows.result - known.loop-row.row - 1) * 4) filled_rest wide,
          prefix, known.loop-row-test.is, known.loop-row.invariant
        ) in
      let next_vals : values_upto known.args.bytes.now (suc known.loop-row.row) ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row =
        grind only (same_null, same_val, way.if-not-is_null.is, row_bytes_now) in
      let out_now : known.borrow-deref_mut-in-Ok.new ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) ++ replicate ((known.nrows.result - ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)) * 4) 0 =
        grind only (stored, stepped, next_vals, next_row, row_bytes_now, known.loop-row.invariant, known.loop-row-test.is) in
      let out_len : length known.borrow-deref_mut-in-Ok.new ≡ known.nrows.result * 4 =
        grind only (
          stored, known.loop-row.invariant, wide, row_bytes_now,
          put-length known.loop-row.out (row_bytes known.args.bytes.now known.loop-row.row) (known.loop-row.row * 4)
            (grind only (known.at-store_i32-requires, wide, row_bytes_now, prefix))
        ) in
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
      grind only (
        same_null, same_val, bits_now, same_len, out_now, out_len, quiet_next, length-set,
        way.if-not-is_null.is, way.validity-is,
        known.loop-row.invariant, known.loop-row-test.is, known.wide_words,
        counted
      )
  | inr way ↦
      let next_bits : validity_upto known.args.bytes.now (suc known.loop-row.row) ≡ validity_upto known.args.bytes.now known.loop-row.row =
        grind only (same_null, way.if-not-is_null.is) in
      let next_row : (known.loop-row.row + 1) % 256 ^ word_bytes known.target ≡ suc known.loop-row.row =
        grind only (
          known.wide_words.address_space, known.nrows.range, known.loop-row-test.is,
          known.ranges-loop-row.row
        ) in
      let bits_now : known.if-not-is_null.validity ≡ validity_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) =
        grind only (next_bits, next_row, way.validity-is, known.loop-row.invariant) in
      let stored : known.borrow-deref_mut-in-Ok.new ≡ put_i32 known.loop-row.out (known.loop-row.row * 4) known.in-Ok.field-0.1 =
        grind only (known.store_i32.ensures.value, known.deref_mut-in-Ok.ensures.before, known.deref_mut-in-Ok.ensures.after) in
      let row_bytes_now : row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1) =
        grind only (same_null, same_val, way.if-not-is_null.is) in
      let wide : length (row_bytes known.args.bytes.now known.loop-row.row) ≡ 4 =
        row-width known.args.bytes.now known.loop-row.row in
      let prefix : length (values_upto known.args.bytes.now known.loop-row.row) ≡ known.loop-row.row * 4 =
        values-length known.args.bytes.now known.loop-row.row in
      let filled : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
        grind only (known.loop-row.invariant) in
      let room : (known.nrows.result - known.loop-row.row) * 4 ≡ ((known.nrows.result - known.loop-row.row - 1) * 4) + 4 =
        grind only (known.loop-row-test.is, known.loop-row.invariant) in
      let filled_rest : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate (((known.nrows.result - known.loop-row.row - 1) * 4) + 4) 0 =
        grind only (filled, room) in
      let stepped : put_bytes known.loop-row.out (known.loop-row.row * 4) (row_bytes known.args.bytes.now known.loop-row.row)
          ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row - 1) * 4) 0 =
        grind only (
          fill-step known.loop-row.out (values_upto known.args.bytes.now known.loop-row.row) (row_bytes known.args.bytes.now known.loop-row.row) ((known.nrows.result - known.loop-row.row - 1) * 4) filled_rest wide,
          prefix, known.loop-row-test.is, known.loop-row.invariant
        ) in
      let next_vals : values_upto known.args.bytes.now (suc known.loop-row.row) ≡ values_upto known.args.bytes.now known.loop-row.row ++ row_bytes known.args.bytes.now known.loop-row.row =
        grind only (same_null, same_val, way.if-not-is_null.is, row_bytes_now) in
      let out_now : known.borrow-deref_mut-in-Ok.new ≡ values_upto known.args.bytes.now ((known.loop-row.row + 1) % 256 ^ word_bytes known.target) ++ replicate ((known.nrows.result - ((known.loop-row.row + 1) % 256 ^ word_bytes known.target)) * 4) 0 =
        grind only (stored, stepped, next_vals, next_row, row_bytes_now, known.loop-row.invariant, known.loop-row-test.is) in
      let out_len : length known.borrow-deref_mut-in-Ok.new ≡ known.nrows.result * 4 =
        grind only (
          stored, known.loop-row.invariant, wide, row_bytes_now,
          put-length known.loop-row.out (row_bytes known.args.bytes.now known.loop-row.row) (known.loop-row.row * 4)
            (grind only (known.at-store_i32-requires, wide, row_bytes_now, prefix))
        ) in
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
      grind only (
        same_null, same_val, bits_now, out_now, out_len, quiet_next,
        way.if-not-is_null.is, way.validity-is,
        known.loop-row.invariant, known.loop-row-test.is, known.wide_words,
        counted
      )
  ]

pub run_batch-returns {𝓁} : run_batch-returns-goal {𝓁}
unfolding replicate
run_batch-returns known =
  let formed : well_formed known.args.bytes.now ≡ true =
    grind only (known.loop-row.invariant) in
  let same_row : known.loop-row.row ≡ known.nrows.result =
    grind only (known.loop-row.is-between, known.loop-row-test.is) in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
  let quiet : no_overflow known.args.bytes.now =
    grind only (known.loop-row.invariant, same_row, counted) in
  let status : known.to_le_bytes.result ≡ little_endian 4 0 =
    grind only (known.to_le_bytes.ensures.value) in
  let counted_bytes : known.to_le_bytes-2.result ≡ little_endian 4 (nrows_of known.args.bytes.now) =
    grind only (known.to_le_bytes-2.ensures.value, known.read_u32.range, known.nrows.is, counted) in
  let validity_bytes : known.deref.result.now ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (known.deref.ensures.value, known.loop-row.invariant, same_row, counted) in
  let filled : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row ++ replicate ((known.nrows.result - known.loop-row.row) * 4) 0 =
    grind only (known.loop-row.invariant) in
  let zero : ℕ = 0 in
  let empty_tail : replicate ((known.nrows.result - known.loop-row.row) * 4) zero ≡ [] =
    grind only (same_row) in
  let same_out : known.deref-2.result.now ≡ known.loop-row.out =
    grind only (known.deref-2.ensures.value) in
  let closed : known.loop-row.out ≡ values_upto known.args.bytes.now known.loop-row.row =
    grind only (filled, empty_tail, append-nil (values_upto known.args.bytes.now known.loop-row.row)) in
  let value_bytes : known.deref-2.result.now ≡ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (same_out, closed, same_row, counted) in
  let magic : known.extend_from_slice.ensures.value.0 ≡ 82 ∷ 83 ∷ 79 ∷ 49 ∷ [] =
    equal_clones (82 ∷ 83 ∷ 79 ∷ 49 ∷ []) known.extend_from_slice.ensures.value.0 known.extend_from_slice.ensures.value.1 in
  let status_clones : known.extend_from_slice-2.ensures.value.0 ≡ known.to_le_bytes.result =
    equal_clones known.to_le_bytes.result known.extend_from_slice-2.ensures.value.0 known.extend_from_slice-2.ensures.value.1 in
  let count_clones : known.extend_from_slice-3.ensures.value.0 ≡ known.to_le_bytes-2.result =
    equal_clones known.to_le_bytes-2.result known.extend_from_slice-3.ensures.value.0 known.extend_from_slice-3.ensures.value.1 in
  let validity_clones : known.extend_from_slice-4.ensures.value.0 ≡ known.deref.result.now =
    equal_clones known.deref.result.now known.extend_from_slice-4.ensures.value.0 known.extend_from_slice-4.ensures.value.1 in
  let value_clones : known.extend_from_slice-5.ensures.value.0 ≡ known.deref-2.result.now =
    equal_clones known.deref-2.result.now known.extend_from_slice-5.ensures.value.0 known.extend_from_slice-5.ensures.value.1 in
  let encoded : known.borrow-extend_from_slice-5.new ≡ success_encoding known.args.bytes.now =
    grind only (
      magic, status, status_clones, counted_bytes, count_clones,
      validity_bytes, validity_clones, value_bytes, value_clones,
      known.with_capacity-encoded.ensures.value,
      known.extend_from_slice.ensures.value.2,
      known.extend_from_slice-2.ensures.value.2,
      known.extend_from_slice-3.ensures.value.2,
      known.push.ensures.value,
      known.extend_from_slice-4.ensures.value.2,
      known.extend_from_slice-5.ensures.value.2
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
        "from native.List use drop, get_or, length, replicate, set, take",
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


def generate_proofs(project: Project) -> str:
    """Specialize the batch proof to this kernel's input loads and output width."""
    text = PROOFS
    load_for = {
        DataType.BOOL: "load_bool",
        DataType.INT32: "load_i32",
        DataType.INT64: "load_i64",
    }
    for field in project.inputs:
        text = text.replace(f"load_i32-{field.name}_val", f"{load_for[field.dtype]}-{field.name}_val")
    out = project.outputs[0][1].dtype
    if out is DataType.INT32:
        return text
    width = {DataType.BOOL: 1, DataType.INT64: 8}[out]
    if out is DataType.BOOL:
        text = text.replace("known.store_i32", "known.store_bool")
        text = text.replace("known.at-store_i32-requires", "known.at-store_bool-requires")
        text = text.replace("unfolding put_i32", "unfolding put_bool")
        text = text.replace("put_i32 known.loop-row", "put_bool known.loop-row")
        text = text.replace(
            "known.loop-row.row * 4",
            "known.loop-row.row",
        )
        text = text.replace(
            "row_bytes known.args.bytes.now known.loop-row.row ≡ little_endian 4 (unsigned 32 known.in-Ok.field-0.1)",
            "row_bytes known.args.bytes.now known.loop-row.row ≡ cond known.in-Ok.field-0.1 (1 ∷ []) (0 ∷ [])",
        )
        text = text.replace(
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
        text = text.replace("known.store_i32", "known.store_i64")
        text = text.replace("known.at-store_i32-requires", "known.at-store_i64-requires")
        text = text.replace("unfolding put_i32", "unfolding put_i64")
        text = text.replace("put_i32 known.loop-row", "put_i64 known.loop-row")
        text = text.replace(
            "little_endian 4 (unsigned 32 known.in-Ok.field-0.1)",
            "little_endian 8 (unsigned 64 known.in-Ok.field-0.1)",
        )
        text = text.replace(
            """  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 4 = refl in
  let encoded : length (little_endian 4 (unsigned 32 (row_val bytes row))) ≡ 4 = refl in""",
            """  let zeros : length (zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ zero ∷ []) ≡ 8 = refl in
  let encoded : length (little_endian 8 (unsigned 64 (row_val bytes row))) ≡ 8 = refl in""",
        )
        text = text.replace("length (row_bytes bytes row) ≡ 4", "length (row_bytes bytes row) ≡ 8")
    text = text.replace(" * 4", f" * {width}")
    text = text.replace(") + 4", f") + {width}")
    text = text.replace("rest + 4", f"rest + {width}")
    if out is DataType.BOOL:
        text = text.replace(" * 1", "")
    text = text.replace("length chunk ≡ 4", f"length chunk ≡ {width}")
    text = text.replace("(length prefix) chunk) (rest + 4)", f"(length prefix) chunk) (rest + {width})")
    text = text.replace("drop-drop 4 ", f"drop-drop {width} ")
    text = text.replace("drop-replicate 4 ", f"drop-replicate {width} ")
    text = text.replace("length prefix + 4", f"length prefix + {width}")
    text = text.replace(
        f"length (row_bytes known.args.bytes.now known.loop-row.row) ≡ 4",
        f"length (row_bytes known.args.bytes.now known.loop-row.row) ≡ {width}",
    )
    if out is DataType.BOOL:
        text = text.replace(
            "    load_i32-returns-goal, load_i64-returns-goal, read_u32-returns-goal,",
            "    eval_row-returns-goal, load_i32-returns-goal, load_i64-returns-goal, read_u32-returns-goal,",
        )
        text = text.replace(
            "    batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals, i32_at, i64_at, le32, le64,",
            "    agrees, batch_agrees, byte_at, c0_valid, c0_vals, c1_valid, c1_vals,\n"
            "    e0_null, e0_over, e0_skip, e0_val, e1_null, e1_over, e1_val, e2_null, e2_over, e2_val,\n"
            "    i32_at, i64_at, le32, le64,",
        )
        text += """
pub eval_row-returns {𝓁} : eval_row-returns-goal {𝓁}
unfolding agrees e0_null e0_val e0_over e0_skip e1_null e1_val e1_over e2_null e2_val e2_over
eval_row-returns known = grind
"""
    return text


def generate_invariants(project: Project | None = None) -> str:
    """Loop invariant for the generated `run_batch` row loop.

    The output buffer is allocated once at `nrows * width` zero bytes.
    After `row` iterations, the written prefix is `values_upto row` and the
    unread tail is still zeros.
    """
    width = 4
    if project is not None:
        width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[project.outputs[0][1].dtype]
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.kernel.crate.given use run_batch-given
from Rattle.kernel.specs use no_overflow_before, validity_upto, values_upto, vlen, well_formed
from Prim.Native.Nat use ◌*◌, ◌-◌, ◌≤◌
from native.List use length, replicate
from RattleGenerated.Prelude use true, ◌++◌
from std.Path use ◌≡◌

abbrev pub run_batch {{𝓁}} : run_batch-given {{𝓁, _}}
run_batch = record {{
  loop-row = λ now.
    (now.row ≤ now.nrows)
    × (length now.validity ≡ vlen now.nrows)
    × (now.validity ≡ validity_upto now.bytes.now now.row)
    × (length now.out ≡ now.nrows * {width})
    × (now.out ≡ values_upto now.bytes.now now.row ++ replicate ((now.nrows - now.row) * {width}) 0)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now now.row;
}}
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
