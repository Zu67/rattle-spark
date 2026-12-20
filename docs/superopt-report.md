# Verified Superoptimization Search

Offline variant search for Milestone 1 CASE and INT32 ANSI add. Every
selectable candidate is a different Rattle body for the same expression,
checked against a **fixed, independent pre-optimization** `.antt` root spec
(`agrees` / `batch_agrees`). Winning binaries are `rattle verdict -O3`
static-PIE ELFs (`rattle-run --proved --release`). No `axiom` / `admit` /
`sorry`.

Reproduction:

```
PYTHONPATH=. python3 -m unittest tests.test_superopt
PYTHONPATH=. python3 scripts/run_superopt.py
```

Harness: `rattle_spark/superopt.py`, `rattle_spark/variants.py`,
`scripts/run_superopt.py`. Raw samples:
`experiments/superopt/raw_samples.json`. Summary:
`experiments/superopt/summary.json`.

## 1. Setup

- **Base:** `Zu67/rattle-spark` `main` `94a14a376e064c889887109153426ce90633b8c8`
- **Rattle pin:** `3237c1496bb7566637d2bacf51c67d8c984d4e56`
- **Root spec:** generated once from the pre-opt IR; SHA-256
  `212d4b2309ad7a5f21c83e2537c9d1e5fce8710cae70323d07cb761d35d4df36` (CASE)
  and `f03a18481a5ae3c8670daecf3f9f2653a00901dc160612316ccf26dc04ea9038`
  (INT32 add). Byte-identical across A–D.
- **Batches:** seed `12345`, `/dev/shm`, periodic and signed non-periodic
  random-NULL, 200k and 1M rows. Interleaved, order-rotated **5 trials × 9
  repeats** after one warmup.
- **Fused C:** `gcc -O3 -march=native` and `clang -O3 -march=native`, same
  RSK1/RSO1 files, `--time` splits read / row loop / write.
- **Copy baseline:** `read_bytes` + `write_bytes` on the same payloads
  (median) so file-to-file time can be split into I/O vs compute.

## 2. Variants

| ID | Body | `eval_row` | `run_batch` | Status |
|---|---|---|---|---|
| A | baseline unchecked RSO1 row loop (`main`) | short-circuit CASE / ANSI add | `for row in 0..nrows` | **proved** |
| B | branchless / cmov-friendly CASE | always-eval overflow-free predicates; live-arm overflow gating; `if` selects | same row loop as A | **proved** |
| C | 8-row `0xFF` validity fast path | same as A | `nchunks` dense path + sparse fallback | **rejected** (unproved) |
| D | unrolled branchless + chunked hybrid | same as B | 8-row unroll on C's loop | **rejected** (unproved) |

C and D keep the frozen root spec. They fail `rattle theorem` because
`run_batch` grows nested loops (`loop-chunk`, `loop-i`,
`loop-i-else-a_bits-eq255`) that the existing `loop-row` lemmas do not
name. That is a missing invariant, not a timeout. Per Velocity Policy they
are marked unproved after one attempt (~2.4–3.5s) rather than a 20-minute
speculative lemma rewrite.

B does not `return Err` from a helper the Spark spec would have skipped:
overflow-free helper `Err` is propagated only while no earlier CASE arm has
been taken. Overflowing add/sub stay inlined; the shared `overflow` flag is
restored on a dead arm.

## 3. Verification

`rattle-run --proved --release` (`rattle verdict -O3`) on this VM. Cache
hits reuse the first successful verdict time.

| Kernel | Variant | Verdict | Static-PIE | Seconds |
|---|---|---|---|---|
| CASE | A | proved-batch-contract | yes | 6.203 |
| CASE | B | proved-batch-contract | yes | 6.485 |
| CASE | C | rejected | — | 2.476 |
| CASE | D | rejected | — | 3.477 |
| INT32 add | A | proved-batch-contract | yes | 6.054 |
| INT32 add | B | proved-batch-contract | yes | 5.898 |
| INT32 add | C | rejected | — | 2.388 |
| INT32 add | D | rejected | — | 3.057 |

Negative mutation (skip `a_null = !bit_is_set(...)`) against the **same
frozen root spec**:

| Kernel | Mutated variant | `rattle theorem` | Seconds |
|---|---|---|---|
| CASE | A (winner) | **FAIL_THEOREM** (rejected) | 6.481 |
| INT32 add | A (winner) | **FAIL_THEOREM** (rejected) | 6.032 |

Bit-for-bit equality held for every proved variant, fused C (gcc and
clang), and the reference evaluator on all four seeded batches plus edge /
NULL / threshold rows and ANSI overflow rows. Zero mismatches.

## 4. I/O vs compute

Fused C `--time` medians (seconds). Copy is a Python `read`+`write` of the
same `/dev/shm` payload.

**CASE**

| Batch | gcc read | gcc loop | gcc write | copy |
|---|---|---|---|---|
| periodic 200k | 0.000568 | 0.000689 | 0.000283 | 0.000727 |
| signed 200k | 0.000565 | 0.001726 | 0.000300 | 0.000711 |
| periodic 1M | 0.003704 | 0.003583 | 0.001821 | 0.003755 |
| signed 1M | 0.003378 | 0.009006 | 0.001869 | 0.003732 |

On signed 1M, the gcc **row loop is 61%** of file-to-file time (9.0 ms of
14.7 ms). Periodic 1M is much closer to I/O-bound (loop 3.6 ms, read 3.7
ms). Rattle kernels report file-to-file only; subtract copy to bound
compute-plus-runtime overhead.

**INT32 add**

| Batch | gcc read | gcc loop | gcc write | copy |
|---|---|---|---|---|
| periodic 200k | 0.000568 | 0.000452 | 0.000280 | 0.000717 |
| signed 200k | 0.000542 | 0.000840 | 0.000285 | 0.000695 |
| periodic 1M | 0.002750 | 0.002282 | 0.001644 | 0.003682 |
| signed 1M | 0.003488 | 0.004370 | 0.001800 | 0.003674 |

## 5. Apples-to-apples file-to-file (median seconds)

45 samples per engine per batch (5×9, order-rotated). Delta is
`(rattle − gcc) / gcc`. Negative means Rattle is faster.

**Milestone 1 CASE**

| Batch | gcc | clang | rattle A | rattle B | A vs gcc | A vs clang |
|---|---|---|---|---|---|---|
| periodic 200k | 0.002086 | 0.002058 | **0.001993** | 0.003019 | **−4.5%** | −3.2% |
| signed random-NULL 200k | 0.003114 | 0.003159 | 0.003144 | 0.004548 | +1.0% | −0.5% |
| periodic 1M | 0.008725 | **0.008331** | 0.009341 | 0.014246 | +7.1% | +12.1% |
| signed random-NULL 1M | **0.014675** | 0.014863 | 0.015390 | 0.023341 | +4.9% | +3.5% |

**INT32 ANSI add**

| Batch | gcc | clang | rattle A | rattle B | A vs gcc | A vs clang |
|---|---|---|---|---|---|---|
| periodic 200k | 0.001831 | 0.001793 | **0.001600** | 0.001865 | **−12.6%** | −10.8% |
| signed random-NULL 200k | 0.002183 | 0.002125 | **0.002068** | 0.002249 | **−5.3%** | −2.7% |
| periodic 1M | **0.007430** | 0.007441 | 0.007593 | 0.008616 | +2.2% | +2.0% |
| signed random-NULL 1M | 0.010375 | **0.009511** | 0.010158 | 0.011375 | **−2.1%** | +6.8% |

## 6. Conclusions

- The search is real: four distinct bodies, one frozen spec, only proved
  static-PIE ELFs are selectable, and a skip-null mutation is
  `FAIL_THEOREM` against that spec.
- **Winner is variant A** (baseline unchecked row loop) on mean median
  file-to-file time. Proved B is correct and slower: always evaluating both
  ANSI CASE arms (add and sub) costs more than it saves in branch
  misprediction on this VM. C/D are generated and spec-stable but
  **unproved**.
- **INT32 ANSI add A beats gcc `-O3 -march=native` on three of four
  batches** (both 200k shapes and signed 1M) and beats clang on both 200k
  shapes. Periodic 1M is +2.2% behind gcc, inside a mostly I/O window.
- **CASE A beats gcc and clang on periodic 200k** (−4.5% / −3.2%) and is
  tied within 1% on signed 200k. On 1M rows it remains behind fused C
  (+4.9% signed vs gcc, +7.1% periodic vs gcc). That is better than the
  Milestone 1 signed-1M gap (+6.4% to +19.5%) but it is **not** a 1M CASE
  win.
- Remaining CASE 1M time is a mix of compute and I/O. gcc's signed-1M row
  loop is 9.0 ms of 14.7 ms; a proved 8-row `0xFF` fast path (C) is the
  likely next lever once nested-loop lemmas exist.

Never claimed: C/D are verified; B is faster; CASE 1M beats fused C.
