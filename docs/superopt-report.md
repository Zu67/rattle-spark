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

## 1. Setup (and retraction)

- **Base:** `Zu67/rattle-spark` `main` `34bc5515` (includes PR #1), merged
  into this branch.
- **Rattle pin:** `3237c1496bb7566637d2bacf51c67d8c984d4e56`
- **Root spec:** generated once from the pre-opt IR; SHA-256
  `212d4b2309ad7a5f21c83e2537c9d1e5fce8710cae70323d07cb761d35d4df36` (CASE)
  and `f03a18481a5ae3c8670daecf3f9f2653a00901dc160612316ccf26dc04ea9038`
  (INT32 add). Byte-identical across A–D.
- **Batches:** seed `12345`, `/dev/shm`, periodic and signed non-periodic
  random-NULL, 200k and 1M rows. Interleaved, order-rotated **5 trials × 9
  repeats** after one warmup. `--time` read/loop/write splits are a
  **separate untimed pass** (F-033); zero timed samples carry `--time`.
- **C baselines (F-031):** `gcc` and `clang` `-O3 -march=native -static`,
  syscall I/O (`open` / `fstat` / one `read`, one packed `write`). No
  `fopen` / `fseek` / `ftell` / `fread` / `fwrite`. `-static` **succeeded
  on this VM** for gcc and clang (glibc static). Scalar and 8-wide AVX2
  SIMD kernels both linked statically. Fallback to dynamic linkage exists
  and prints a warning; it was not taken here.
- **Copy baseline:** Python `read`+`write` of the same `/dev/shm` payload.

**Retraction.** The first superopt report compared Rattle static-PIE to
**dynamically linked** fused C that used stdio (`fopen` / 6×`fwrite`). Those
file-to-file deltas are not apples-to-apples and are **withdrawn**. The
tables below replace them with `-static` scalar C and `-static` AVX2 SIMD C
using the same syscall I/O shape as Rattle.

## 2. Variants

| ID | Body | `eval_row` | `run_batch` | Status |
|---|---|---|---|---|
| A | baseline unchecked RSO1 row loop | short-circuit CASE / ANSI add | `for row in 0..nrows` | **proved** |
| B | branchless / cmov-friendly CASE | always-eval overflow-free predicates; live-arm overflow gating | same row loop as A | **proved** |
| C | 8-row `0xFF` validity fast path | same as A | `nchunks` dense path + sparse fallback | **rejected** (unproved) |
| D | unrolled branchless + chunked hybrid | same as B | 8-row unroll on C's loop | **rejected** (unproved) |

C and D keep the frozen root spec. They fail `rattle theorem` because
`run_batch` grows nested loops (`loop-chunk`, `loop-i`) that the existing
`loop-row` lemmas do not name.

## 3. Verification

`rattle-run --proved --release` (`rattle verdict -O3`) on this VM.

| Kernel | Variant | Verdict | Static-PIE | Seconds |
|---|---|---|---|---|
| CASE | A | proved-batch-contract | yes | 7.631 |
| CASE | B | proved-batch-contract | yes | 5.943 |
| CASE | C | rejected | — | 2.418 |
| CASE | D | rejected | — | 3.319 |
| INT32 add | A | proved-batch-contract | yes | 5.992 |
| INT32 add | B | proved-batch-contract | yes | 6.346 |
| INT32 add | C | rejected | — | 2.366 |
| INT32 add | D | rejected | — | 2.900 |

Negative mutation (skip `a_null = !bit_is_set(...)`) against the same frozen
root spec. `run_negative_mutation` now requires a proof/contract failure
(`FAIL_THEOREM` / tactic / `found N error`) and raises `RuntimeError` on
toolchain or invocation errors (F-032).

| Kernel | Mutated variant | `rattle theorem` | Seconds |
|---|---|---|---|
| CASE | A (winner) | **FAIL_THEOREM** (rejected) | 6.542 |
| INT32 add | A (winner) | **FAIL_THEOREM** (rejected) | 6.426 |

Bit-for-bit equality held for every proved variant, static scalar C, static
SIMD C, and the reference evaluator on all four seeded batches plus edge /
NULL / threshold rows and ANSI overflow rows.

Portability (F-034): `proof_execroot()` uses
`_bazel_{getpass.getuser()}` and checks `RATTLE_PROOF_EXECROOT` then
`RATTLE_ROOT`. `rattle_ready()` and the mutation skip guard honor those
variables as well as `RATTLE_HOME`.

## 4. 1-row startup / linkage probe

50-run median on a 1-row `/dev/shm` payload (process spawn + static
linkage + tiny I/O). `delta_vs_rattle` is C − Rattle A. Positive means C
is slower to start.

**CASE**

| Engine | Median (s) | Δ vs Rattle A |
|---|---|---|
| rattle A (static-PIE) | 0.000174 | 0 |
| rattle B (static-PIE) | 0.000187 | +0.000012 |
| fused_c gcc `-static` | 0.000445 | +0.000270 |
| fused_c clang `-static` | 0.000302 | +0.000127 |
| simd_c gcc `-static` | 0.000289 | +0.000114 |
| simd_c clang `-static` | 0.000285 | +0.000110 |

**INT32 add:** Rattle A 0.000170 s; gcc static scalar +0.000115 s; gcc
static SIMD +0.000081 s.

On this VM, **Rattle static-PIE starts faster than static glibc C** by
~110–270 µs. That gap is small next to 1M file-to-file time (9–17 ms) and
does not by itself explain the 200k/1M deltas. It does show that linking
C dynamically in the first report mixed a different loader into the
comparison.

## 5. Apples-to-apples file-to-file (median seconds)

45 samples per engine per batch (5×9, order-rotated). All C binaries are
`-static`. Delta is `(rattle A − C) / C`. Negative means Rattle is faster.

**Milestone 1 CASE — winner A**

| Batch | gcc static scalar | clang static scalar | gcc static SIMD | clang static SIMD | rattle A | A vs gcc scalar | A vs gcc SIMD |
|---|---|---|---|---|---|---|---|
| periodic 200k | 0.002215 | 0.002187 | 0.002197 | 0.002088 | **0.001978** | **−10.7%** | **−10.0%** |
| signed random-NULL 200k | 0.003373 | 0.003454 | **0.003202** | 0.003261 | 0.003270 | −3.1% | +2.1% |
| periodic 1M | 0.010703 | 0.009809 | 0.009881 | 0.009341 | **0.009268** | **−13.4%** | **−6.2%** |
| signed random-NULL 1M | 0.016857 | 0.016313 | **0.015217** | 0.015212 | 0.015620 | −7.3% | +2.6% |

gcc static scalar CASE 1M signed split (separate `--time` pass): read
4.18 ms, loop 8.69 ms, write 3.08 ms. SIMD gcc loop 7.83 ms.

**INT32 ANSI add — winner A**

| Batch | gcc static scalar | clang static scalar | gcc static SIMD | clang static SIMD | rattle A | A vs gcc scalar | A vs gcc SIMD |
|---|---|---|---|---|---|---|---|
| periodic 200k | 0.001964 | 0.001959 | 0.001874 | 0.001842 | **0.001635** | **−16.8%** | **−12.8%** |
| signed random-NULL 200k | 0.002433 | 0.002320 | 0.002294 | 0.002286 | **0.002118** | **−12.9%** | **−7.7%** |
| periodic 1M | 0.009422 | 0.008990 | 0.008265 | 0.008392 | **0.007578** | **−19.6%** | **−8.3%** |
| signed random-NULL 1M | 0.013943 | 0.012825 | **0.011785** | 0.012534 | 0.011803 | −15.3% | +0.2% |

Proved B remains slower than A on every CASE batch (always-eval of both
ANSI arms). C/D are not in the table.

## 6. Conclusions

- F-031–F-034 are addressed: static syscall C, AVX2 SIMD C, 1-row startup
  probe, strict `FAIL_THEOREM` mutation, separate `--time` pass, portable
  `_bazel_{getpass.getuser()}` plus `RATTLE_PROOF_EXECROOT` / `RATTLE_ROOT`.
- The first report’s dynamic-linkage “beats C” / “behind C” numbers are
  **invalid and retracted**.
- Against **`-static` scalar C** with matched syscall I/O, proved CASE A
  and INT32 add A are faster on all four seeded batches (CASE −3% to −13%
  vs gcc; add −13% to −20% vs gcc).
- Against **`-static` 8-wide AVX2 C**, CASE A still wins periodic 200k and
  1M, and is **+2.1% / +2.6% behind SIMD gcc** on signed random-NULL 200k
  and 1M. INT32 add A is tied with SIMD gcc on signed 1M (+0.2%) and ahead
  on the other three batches.
- Startup is not the 1M story: ~0.17 ms Rattle vs ~0.28–0.45 ms static C,
  against 9–17 ms file-to-file. Remaining CASE signed-1M time is the row
  loop (gcc scalar 8.7 ms of 16.9 ms); a proved 8-row `0xFF` path (variant
  C) is still the likely compute lever once nested-loop lemmas exist.

Never claimed: C/D are verified; B is faster; the old dynamic-C table
still holds; CASE signed-1M beats AVX2 SIMD C.
