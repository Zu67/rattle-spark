# Verified Superoptimization Search

Offline variant search for Milestone 1 CASE and INT32 ANSI add. Every
selectable candidate is a different Rattle body for the same expression,
checked against a **fixed, independent pre-optimization** `.antt` root spec
(`agrees` / `batch_agrees`). Winning binaries are `rattle verdict -O3`
static-PIE ELFs (`rattle-run --proved --release`). No `axiom` / `admit` /
`sorry`.

Reproduction:

```
PYTHONPATH=. python3 -m pytest tests/test_superopt.py
PYTHONPATH=. python3 -m rattle_spark.check
PYTHONPATH=. python3 -m rattle_spark.gate
PYTHONPATH=. python3 scripts/run_superopt.py
```

Harness: `rattle_spark/superopt.py`, `rattle_spark/variants.py`,
`scripts/run_superopt.py`. Raw samples:
`experiments/superopt/raw_samples.json`. Summary:
`experiments/superopt/summary.json`.

## 1. Setup (and retractions)

- **Base:** `Zu67/rattle-spark` `main` `dcce316e`.
- **Rattle pin:** `3237c1496bb7566637d2bacf51c67d8c984d4e56`
- **Root spec:** `agrees` / `batch_agrees` generated once from the pre-opt IR
  and **byte-identical across A–D**. Shared `chunk8_*` abbrevs sit *after*
  `batch_agrees` so the full spec file SHA is now
  `f1e4d5ffda6ac876dbc0928349c02114823f2a46d0afccf1a144f33d5983195e` (CASE)
  and `0c2be9608884f651974af1fb4141feff4c7fd3103c6545335a336a50c81e10d7`
  (INT32 add). Those extra abbrevs do not change the frozen root contracts.
- **Batches:** seed `12345`, `/dev/shm`, periodic and signed non-periodic
  random-NULL, 200k and 1M rows. Interleaved, order-rotated **5 trials × 9
  repeats** after one warmup. `--time` read/loop/write splits are a
  **separate untimed pass** (F-033); zero timed samples carry `--time`.
- **C baselines (F-031, unhandicapped):** `gcc` and `clang`
  `-O3 -march=native -static`. Syscall I/O (`open` / `fstat` / one `read`,
  one `write`). **One packed RSO1 buffer** (`13 + valid_len + nrows * 4`);
  the kernel writes header, validity, and values in place. No second
  malloc, no 4.1 MB `memcpy`, no `fopen` / `fseek` / `ftell` / `fread` /
  `fwrite`. SIMD C runs **masked 8-wide AVX2 on every 8-row chunk**,
  including mixed-NULL (`m = valid0[bi] & valid1[bi]`; overflow bits
  AND-masked so `INT32_MAX` / `INT32_MIN` in NULL lanes cannot false-fire).
  `-static` **succeeded on this VM**. Equality vs the reference evaluator
  holds on seeded batches, edge rows, overflow rows, and poisoned-NULL
  lanes.
- **Copy baseline:** Python `read`+`write` of the same `/dev/shm` payload.

**Retraction 1.** The first report compared Rattle static-PIE to
**dynamically linked** stdio C (`fopen` / 6×`fwrite`). Withdrawn.

**Retraction 2.** The second report compiled C `-static` but still
handicapped it: a second RSO1 malloc plus a 4.1 MB `memcpy`, and SIMD that
fell back to scalar on 69–82% of mixed-NULL chunks. Those “beats static
scalar C” / “within 3% of SIMD” numbers are **invalid and withdrawn**.
The tables below are the unhandicapped numbers.

## 2. Variants

| ID | Body | `eval_row` | `run_batch` | Status |
|---|---|---|---|---|
| A | baseline unchecked RSO1 row loop | short-circuit CASE / ANSI add | `for row in 0..nrows` | **proved** |
| B | branchless / cmov-friendly CASE | always-eval overflow-free predicates; live-arm overflow gating | same row loop as A | **proved** |
| C | 8-row masked chunk helper (mixed-NULL, one-byte validity) | same as A | `nchunks` × `eval_chunk8` + scalar tail | **rejected** (unproved) |
| D | unrolled branchless + masked 8-row chunk helper | same as B | C's chunk loop | **rejected** (unproved) |

C no longer uses the rejected `0xFF` dense path. `eval_chunk8` is a
standalone helper (`base = 8*bi`, lanes `0..8`):

- `m = read_byte(valid0+bi) & read_byte(valid1+bi)` then one
  `put_byte(encoded, 13+bi, m)` after the eight lanes.
- Mixed-NULL chunks stay on this path (no scalar fallback).
- Each lane loads `a_null = !bit_is_set(...)` so `INT32_MAX` /
  `INT32_MIN` in NULL slots cannot trip ANSI overflow.
- Inner `for row in base..(base+8)` is `eval_chunk8-loop-row`, not a
  nested `run_batch` loop. A scalar tail covers `8*(nrows/8)..nrows`.

Zero `axiom` / `admit` / `sorry`. `kernel::main` does not call
`core::panicking::abort`. Frozen `agrees` / `batch_agrees` match A.

`rattle verdict -O3` still rejects C. The nested-loop naming failure is
gone; five AnTT lemmas remain grind-split after cloning A's
`loop-row-preserved` into the helper: `run_batch-returns-in-Err`,
`eval_chunk8-loop-row-preserved` (`row+1` usize wrap),
`eval_chunk8-returns` (post-loop `put_byte` vs `validity_upto`),
`eval_chunk8-returns-in-Err`, `run_batch-loop-bi-preserved`. Velocity
cap: those goals were not closed by further grind micro-opts.

## 3. Verification

`rattle-run --proved --release` (`rattle verdict -O3`) on this VM.

| Kernel | Variant | Verdict | Static-PIE | Seconds |
|---|---|---|---|---|
| CASE | A | proved-batch-contract | yes | 7.631 |
| CASE | B | proved-batch-contract | yes | 5.943 |
| CASE | C | rejected (5 grind-split lemmas) | unproved `-O3` static-PIE exists | 15.8 |
| CASE | D | rejected | — | 3.822 |
| INT32 add | A | proved-batch-contract | yes | 5.992 |
| INT32 add | B | proved-batch-contract | yes | 6.346 |
| INT32 add | C | rejected (same helper lemmas; not re-closed) | — | — |
| INT32 add | D | rejected | — | 3.207 |

Negative mutation (skip `a_null = !bit_is_set(...)`) against the same frozen
root spec. `run_negative_mutation` requires a proof/contract failure
(`FAIL_THEOREM` / tactic / `found N error`) and raises `RuntimeError` on
toolchain or invocation errors (F-032).

| Kernel | Mutated variant | `rattle theorem` | Seconds |
|---|---|---|---|
| CASE | A (winner) | **FAIL_THEOREM** (rejected) | 6.318 |
| INT32 add | A (winner) | **FAIL_THEOREM** (rejected) | 6.333 |

Bit-for-bit equality held for every **proved** variant, unhandicapped static
scalar C, masked AVX2 SIMD C, and the reference evaluator on all four
seeded batches, edge / NULL / threshold rows, ANSI overflow rows, and
poisoned-NULL lanes (`INT32_MAX` / `INT32_MIN` in invalid slots).
Unproved C was not entered in the winner table or the file-to-file suite.

### LLVM autovectorization (`objdump -d kernel::main`, unproved `-O3`)

`eval_chunk8` is inlined into `kernel::main`. The 8-row body is a
**scalar unroll**, not AVX2 arithmetic:

- eight copies of `testb` (validity bits `0x01`..`0x80`), `cmp $0x64` /
  `cmp $0x32`, scalar `add`/`sub` with `jo`/`jno`;
- after the eight lanes, `and %r10d,%eax` then
  `mov %al, 0xd(%r9,%r8,1)` — the one-byte `m` store;
- **no** `vpaddd` / `paddd` / `pcmpgtd` / `vpblend` / `pblendvb` in the
  CASE kernel;
- `vmovups %ymm*` copies are RSO1 buffer memcpy, not lane arithmetic.

Rattle's compiler flags (`rattle-run --release` = `-O3`) plus the
branchy `eval_row` / `set_bit` inner body do not autovectorize this
helper. `-C target-cpu=native` and `[i32; 8]` were not applied: native
Rattle `Simd<T,N>` is deferred. Closing that 2.27× gap needs either a
proved SIMD IR or LLVM actually emitting `vpaddd` from a branchless
fixed-length array body — neither landed here.

Portability (F-034): `proof_execroot()` uses
`_bazel_{getpass.getuser()}` and checks `RATTLE_PROOF_EXECROOT` then
`RATTLE_ROOT`. `rattle_ready()` and the mutation skip guard honor those
variables as well as `RATTLE_HOME`.

## 4. 1-row startup / linkage probe

50-run median on a 1-row `/dev/shm` payload. `delta_vs_rattle` is C −
Rattle A. Positive means C is slower to start.

**CASE**

| Engine | Median | Δ vs Rattle A |
|---|---|---|
| rattle A (static-PIE) | 205 µs | 0 |
| rattle B (static-PIE) | 208 µs | +3 µs |
| fused_c gcc `-static` | 280 µs | +75 µs |
| fused_c clang `-static` | 270 µs | +65 µs |
| simd_c gcc `-static` | 276 µs | +71 µs |
| simd_c clang `-static` | 266 µs | +61 µs |

**INT32 add:** Rattle A 181 µs; gcc static scalar +123 µs; gcc static SIMD
+131 µs.

Rattle static-PIE still starts faster than static glibc C by ~60–130 µs.
That is not the 1M story (7–16 ms file-to-file).

## 5. Unhandicapped file-to-file (median seconds)

45 samples per engine per batch (5×9, order-rotated). All C binaries are
`-static`, single-buffer RSO1, syscall I/O. SIMD C is masked AVX2 on
**every** 8-row chunk. Delta is `(rattle A − C) / C`. **Positive means
Rattle is slower.**

**Milestone 1 CASE — winner A**

| Batch | gcc scalar | clang scalar | gcc SIMD | clang SIMD | rattle A | A vs gcc scalar | A vs gcc SIMD |
|---|---|---|---|---|---|---|---|
| periodic 200k | **0.001985** | 0.002005 | 0.001560 | 0.001556 | 0.002011 | +1.3% | **+28.9%** |
| signed random-NULL 200k | **0.003030** | 0.003110 | 0.001588 | 0.001565 | 0.003177 | +4.8% | **+100.1%** |
| periodic 1M | 0.008807 | **0.008599** | 0.006582 | 0.006645 | 0.009313 | +5.7% | **+41.5%** |
| signed random-NULL 1M | **0.014802** | 0.015096 | 0.006975 | 0.006780 | 0.015817 | +6.9% | **+126.8%** |

CASE signed-1M gcc splits (separate `--time` pass): scalar loop 8.71 ms
of 14.80 ms; SIMD gcc loop **2.37 ms** of 6.97 ms. Write dropped to
~1.9 ms after removing the extra `memcpy` (was ~3.1–3.6 ms in the
handicapped static run). Rattle A is **2.27×** the SIMD gcc file-to-file
time on this batch.

**INT32 ANSI add — winner A**

| Batch | gcc scalar | clang scalar | gcc SIMD | clang SIMD | rattle A | A vs gcc scalar | A vs gcc SIMD |
|---|---|---|---|---|---|---|---|
| periodic 200k | 0.001887 | 0.001855 | **0.001684** | 0.001700 | 0.001855 | −1.7% | **+10.2%** |
| signed random-NULL 200k | 0.002372 | 0.002179 | **0.001635** | 0.001663 | 0.002253 | −5.0% | **+37.8%** |
| periodic 1M | 0.009234 | 0.008273 | 0.008009 | **0.007222** | 0.008554 | −7.4% | +6.8% |
| signed random-NULL 1M | 0.011003 | 0.010597 | **0.006954** | 0.007427 | 0.010759 | −2.2% | **+54.7%** |

Proved B remains slower than A on every CASE batch (always-eval of both
ANSI arms). C/D are not in the table.

## 6. Conclusions

- F-031 is now the unhandicapped C comparison: single-buffer RSO1 and
  masked AVX2 on mixed-NULL chunks. F-032–F-034 stay closed.
- The dynamic-stdio table and the handicapped-static table are both
  **retracted**. They made C slower than a fair baseline.
- Against **unhandicapped `-static` scalar C**, proved CASE A is
  **behind on all four batches** (+1.3% to +6.9% vs gcc). INT32 add A
  still edges gcc scalar (−1.7% to −7.4%) and is mixed vs clang scalar.
- Against **unhandicapped `-static` masked AVX2 C**, Rattle A is behind
  on every batch. The honest CASE signed-1M gap is **+126.8% vs SIMD gcc**
  (0.015817 s vs 0.006975 s), i.e. **2.27×**. Variant C now has the
  modular mixed-NULL helper the SIMD C baseline uses, but it is **not
  proved**, so it is not a selectable winner. Unproved `-O3` `objdump`
  shows an 8-lane scalar unroll plus a one-byte `m` store — not `vpaddd`.
- Startup is not the 1M story: ~0.18–0.21 ms Rattle vs ~0.27–0.31 ms
  static C.

Never claimed: C/D are verified; B is faster; CASE or add beats unhandicapped
SIMD C; CASE A beats unhandicapped scalar C; LLVM autovectorized the 8-row
helper; the previous two C tables still hold.
