# `rattle_simd_lib` — Frozen API & Proof Contract (Milestone G1)

**Status:** Frozen & Formally Verified (zero `axiom` / `admit` / `sorry` / `postulate` / `unsafe` / `trusted`)
**Target Processor:** `x86-64-v4+vbmi2+vnni+vpopcntdq` (AVX-512F + AVX-512VL + AVX-512DQ + AVX2)
**Crate Name:** `rattle_simd_lib`
**Crate Root:** `rattle_simd_lib/src/lib.rt`
**AnTT Spec Module (for callers):** `from Rattle.rattle_simd_lib.specs use ...`

---

## 1. Shared 8-Lane Nullable Tile Contract (`K = 8`)

All primitives operate on fixed-width 8-lane tiles matching Arrow's LSB-first validity bitmap layout (`bit k` of a `u8` mask corresponds to lane `k ∈ [0, 7]`, `1 = valid / true`, `0 = NULL / false`):

| Tile Kind | Representation | Semantics |
|---|---|---|
| `i32` tile | `(vals: [i32; 8], valid_mask: u8, overflow_mask: u8)` | Lane `k` is valid iff `test_bit valid_mask k ≡ true`; ANSI overflow iff `test_bit overflow_mask k ≡ true`. |
| `i64` tile | `(vals: [i64; 8], valid_mask: u8, overflow_mask: u8)` | Same as `i32` tile with 64-bit signed lanes. |
| `bool` tile | `(bits: u8, valid_mask: u8)` | 3-valued SQL Kleene logic per lane: `valid=0 → NULL`, `valid=1 ∧ bit=1 → TRUE`, `valid=1 ∧ bit=0 → FALSE`. |

**Poisoned-NULL Immunity:** Every `*_checked` primitive takes `valid_mask: u8` and returns `raw_overflow_mask & valid_mask`. Garbage `INT32_MAX`/`INT32_MIN`/`INT64_MAX`/`INT64_MIN` values sitting in NULL lanes **never** trigger false ANSI overflow.

---

## 2. Exported Functions (25 Total: 17 `asm fn` + 8 Pure-Rattle)

All functions are `#[total]` and `#[never_panics]`.

### Group 1 — Wrapping Arithmetic (Spark LEGACY Mode, `asm fn`)

| Function | Signature | Machine Code | `ensures` Spec (`Rattle.rattle_simd_lib.specs`) |
|---|---|---|---|
| `v_add_i32_wrapping` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8])` | `vmovdqu32` + `vpaddd` (`ymm`) | `v_add_i32_wrapping_post a.now b.now out.new` |
| `v_sub_i32_wrapping` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8])` | `vmovdqu32` + `vpsubd` (`ymm`) | `v_sub_i32_wrapping_post a.now b.now out.new` |
| `v_mul_i32_wrapping` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8])` | `vmovdqu32` + `vpmulld` (`ymm`) | `v_mul_i32_wrapping_post a.now b.now out.new` |
| `v_add_i64_wrapping` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8])` | `vmovdqu64` + `vpaddq` (`zmm`) | `v_add_i64_wrapping_post a.now b.now out.new` |
| `v_sub_i64_wrapping` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8])` | `vmovdqu64` + `vpsubq` (`zmm`) | `v_sub_i64_wrapping_post a.now b.now out.new` |
| `v_mul_i64_wrapping` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8])` | `vmovdqu64` + `vpmullq` (`zmm`) | `v_mul_i64_wrapping_post a.now b.now out.new` |

### Group 2 — Checked Arithmetic (Spark ANSI Mode, Poisoned-NULL Immune)

| Function | Signature | Implementation | `ensures` Spec (`Rattle.rattle_simd_lib.specs`) |
|---|---|---|---|
| `v_add_i32_checked` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8` | `asm fn`: `vpaddd` + `vpxord`/`vpandd` + `vpmovd2m` + `and rax rcx` | `v_add_i32_checked_post a.now b.now valid_mask out.new result` |
| `v_sub_i32_checked` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8` | `asm fn`: `vpsubd` + `vpxord`/`vpandd` + `vpmovd2m` + `and rax rcx` | `v_sub_i32_checked_post a.now b.now valid_mask out.new result` |
| `v_mul_i32_checked` | `(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8` | `asm fn`: `vpmovsxdq` + `vpmullq` + `vpmovqd` + `vpmovsxdq` + `vpcmpneqq` + `and rax rcx` | `v_mul_i32_checked_post a.now b.now valid_mask out.new result` |
| `v_add_i64_checked` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8` | `asm fn`: `vpaddq` + `vpxorq`/`vpandq` + `vpmovq2m` + `and rax rcx` | `v_add_i64_checked_post a.now b.now valid_mask out.new result` |
| `v_sub_i64_checked` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8` | `asm fn`: `vpsubq` + `vpxorq`/`vpandq` + `vpmovq2m` + `and rax rcx` | `v_sub_i64_checked_post a.now b.now valid_mask out.new result` |
| `v_mul_i64_checked` | `(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8` | Pure unrolled branchless Rattle (`i64::overflowing_mul` → hardware `imul`+`OF` under `-O3`) | `v_mul_i64_checked_post a.now b.now valid_mask out.new result` |

### Group 3 — Signed Comparisons (Strict Signedness, Zero Unsigned Bugs)

| Function | Signature | Implementation | `ensures` Spec (`Rattle.rattle_simd_lib.specs`) |
|---|---|---|---|
| `v_cmp_lt_i32` | `(a: &[i32; 8], b: &[i32; 8]) -> u8` | `asm fn`: `vpcmpltd` + `kmovq` | `v_cmp_lt_post a.now b.now result` |
| `v_cmp_gt_i32` | `(a: &[i32; 8], b: &[i32; 8]) -> u8` | Calls `v_cmp_lt_i32(b, a)` | `v_cmp_gt_post a.now b.now result` |
| `v_cmp_eq_i32` | `(a: &[i32; 8], b: &[i32; 8]) -> u8` | `asm fn`: `vpcmpeqd` + `kmovq` | `v_cmp_eq_post a.now b.now result` |
| `v_cmp_lt_i64` | `(a: &[i64; 8], b: &[i64; 8]) -> u8` | `asm fn`: `vpcmpltq` + `kmovq` | `v_cmp_lt_post a.now b.now result` |
| `v_cmp_gt_i64` | `(a: &[i64; 8], b: &[i64; 8]) -> u8` | Calls `v_cmp_lt_i64(b, a)` | `v_cmp_gt_post a.now b.now result` |
| `v_cmp_eq_i64` | `(a: &[i64; 8], b: &[i64; 8]) -> u8` | `asm fn`: `vpcmpeqq` + `kmovq` | `v_cmp_eq_post a.now b.now result` |

### Group 4 — Masked Select (`CASE WHEN`) & Overflow Masking

| Function | Signature | Implementation | `ensures` Spec (`Rattle.rattle_simd_lib.specs`) |
|---|---|---|---|
| `v_select_i32` | `(out: &mut [i32; 8], cond_mask: u8, t: &[i32; 8], f: &[i32; 8])` | `asm fn`: `kmovq k1 rsi` + `vpblendmd` | `v_select_post cond_mask t.now f.now out.new` |
| `v_select_i64` | `(out: &mut [i64; 8], cond_mask: u8, t: &[i64; 8], f: &[i64; 8])` | `asm fn`: `kmovq k1 rsi` + `vpblendmq` | `v_select_post cond_mask t.now f.now out.new` |
| `v_select_overflow` | `(cond_mask: u8, t_over: u8, f_over: u8) -> u8` | Pure Rattle: `(cond_mask & t_over) \| (!cond_mask & f_over)` | `v_select_overflow_post cond_mask t_over f_over result` |
| `tile_effective_overflow` | `(overflow_mask: u8, valid_mask: u8) -> u8` | Pure Rattle: `overflow_mask & valid_mask` | `tile_effective_overflow_post overflow_mask valid_mask result` |

### Group 5 — 3-Valued SQL Kleene Logic (Bitmask-Level)

| Function | Signature | `ensures` Spec (`Rattle.rattle_simd_lib.specs`) |
|---|---|---|
| `v_kleene_and` | `(a_bits: u8, a_valid: u8, b_bits: u8, b_valid: u8) -> (u8, u8)` | `v_kleene_and_post a_bits a_valid b_bits b_valid result.0 result.1` |
| `v_kleene_or` | `(a_bits: u8, a_valid: u8, b_bits: u8, b_valid: u8) -> (u8, u8)` | `v_kleene_or_post a_bits a_valid b_bits b_valid result.0 result.1` |
| `v_kleene_not` | `(a_bits: u8, a_valid: u8) -> (u8, u8)` | `v_kleene_not_post a_bits a_valid result.0 result.1` |

---

## 3. Public AnTT Helpers & Spec Structure (`Rattle.rattle_simd_lib.specs`)

Callers import from `Rattle.rattle_simd_lib.specs`:
- **Helpers (`abbrev pub`):**
  - `bit_at : ℕ → ℕ → Bool` (`test_bit`)
  - `lane_z : List ℤ → ℕ → ℤ` (`get_or xs k (pos 0)`)
  - `eqb_z : ℤ → ℤ → Bool`
  - `fits_i32 : ℤ → Bool` (`-2^31 ≤ x < 2^31`)
  - `fits_i64 : ℤ → Bool` (`-2^63 ≤ x < 2^63`)
  - `kleene_and_val`, `kleene_and_valid`, `kleene_or_val`, `kleene_or_valid`
- **Postcondition tuple projections (after `unfolding <post>`):**
  - `v_{add,sub,mul}_i{32,64}_wrapping_post`: `(k : ℕ) → k < 8 → lane_z out k ≡ wrapped W (ak op bk)`
  - `v_{add,sub,mul}_i{32,64}_checked_post`:
    - `.0`: `(k : ℕ) → k < 8 → lane_z out k ≡ wrapped W (ak op bk)`
    - `.1`: `ovf < 256`
    - `.2`: `(k : ℕ) → k < 8 → bit_at ovf k ≡ bit_at valid_mask k && not (fits_iW (ak op bk))`
  - `v_cmp_{lt,gt,eq}_post`:
    - `.0`: `res < 256`
    - `.1`: `(k : ℕ) → k < 8 → bit_at res k ≡ cmp (lane_z a k) (lane_z b k)`
  - `v_select_post`: `(k : ℕ) → k < 8 → lane_z out k ≡ cond (bit_at cond_mask k) (lane_z t k) (lane_z f k)`
  - `v_select_overflow_post`: `.0 : res < 256`, `.1 : (k : ℕ) → k < 8 → bit_at res k ≡ cond (bit_at cond_mask k) (bit_at t_over k) (bit_at f_over k)`
  - `tile_effective_overflow_post`: `.0 : res < 256`, `.1 : (k : ℕ) → k < 8 → bit_at res k ≡ bit_at overflow_mask k && bit_at valid_mask k`
  - `v_kleene_{and,or}_post`: `.0 : res.0 < 256`, `.1 : res.1 < 256`, `.2 : bit_at res.0 k ≡ kleene_*_val ...`, `.3 : bit_at res.1 k ≡ kleene_*_valid ...`
  - `v_kleene_not_post`: `.0 : res.0 < 256`, `.1 : res.1 < 256`, `.2 : bit_at res.0 k ≡ not (bit_at a_bits k)`, `.3 : bit_at res.1 k ≡ bit_at a_valid k`

---

## 4. Zero-Assembly Composition Pattern (for `rattle-spark` `HelperPlan`)

See `rattle_simd_lib/harness/src/main.rt` + `rattle_simd_lib/harness/proofs/Lib.antt` for the complete working example proving:
```sql
CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END
```
with 3VL Kleene logic, ANSI overflow tracking, poisoned-NULL immunity, and dead-branch overflow immunity in ~35 lines of AnTT with **zero** `RattleAssembly` imports.

---

## 5. One-Line Reproducibility Command

```bash
python3 rattle_simd_lib/verify_simd_lib.py --mutations
```
