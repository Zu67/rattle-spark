# Milestone 1 report

All numbers below come from runs on this VM. Spark means local Apache Spark
4.3.0 with `spark.sql.ansi.enabled=true` unless a legacy test says otherwise.

The published repository is the private Origin repo
`https://origin.cursor.com/git/zubair-dev/rattle-spark.git`.

Track B adds a pre-extraction Catalyst-vs-IR checker, pre-optimization
`.antt` specs, and a ~5 ms adversarial gate (2s budget). Both the checker
and the gate are bounded differential semantic regression checks on sampled
rows: they are not SMT checks and they do not run `rattle theorem`,
`rattle verdict`, or compiled kernels. It does not rerun the 200k/1M
row kernel sweeps.

## What works

The driver accepts a Spark SQL projection, extracts a typed IR, applies
optimizer rewrites, and generates a specialized Rattle program. The example
CASE query, NULL rows, and ANSI overflow failures ran through that path.

Before extraction, the driver freezes the optimized Catalyst tree as Spark
class names (`GreaterThan`, `And`, `CaseWhen`, ...). An independent
interpreter of that snapshot is checked against the extracted IR on a
bounded domain. The checker rejects the three known escape classes with
concrete witnesses: `a > 100` extracted as `a >= 100` (`a = 100`), signed
compares evaluated unsigned (a negative row), and a dropped `b < 50`
(`a = 101`, `b = 50`). Those witnesses are regression tests in
`tests/test_extract_check.py` and `python3 -m rattle_spark.check`.

Generated AnTT root contracts (`agrees` / `batch_agrees`) come from the
pre-optimization IR. The kernel body is still emitted from the optimized
IR. Helper functions are planned on that body and bound to the pre-opt spec
tree by subtree origin (F-036) falling back to structural identity (F-025),
so a dead CASE fold does not drift `e3`/`e8` in the spec against
`h_e2`/`h_e7` in the body, and constant folding inside a surviving helper
still maps onto the original spec node. A rewrite that changed spec and
impl together can no longer pass `rattle theorem`.

Each generated kernel contains `eval_row` and `run_batch`. `eval_row` keeps
the biconditional row contract. `run_batch` parses the `RSK1` batch, walks
every row, packs LSB-first validity bits, and returns the `RSO1` encoding.
On ANSI overflow it returns the overflow encoding. `main` still reads and
writes files with unconfined `std::fs`, so the functional batch contract
sits on `run_batch`.

`run_batch` allocates one `RSO1` buffer, writes the header into it, and
stores each validity bit and value directly into that buffer. Loads and
stores use `get_unchecked`, `get_unchecked_mut`, `split_at_unchecked`, and
`split_at_mut_unchecked`. Those calls keep a `requires` bound and, in this
Rust-dialect module, do not emit the dialect's panicking bounds check. The
`eval_row` and `run_batch` contracts were not weakened.

Proved builds under `rattle verdict -O3` produced static-PIE executables for
the INT32 ANSI add kernel, the Milestone 1 CASE kernel, BOOL AND, BOOL OR,
INT64 ANSI add, INT64 legacy add, a 12-op ANSI add chain, a 20-op ANSI add
chain, nested CASE, and four dead-CASE-before-12-add kernels. The original
six matched local Spark 4.3.0 and fused C on 200,000 rows and on 1,000,000
rows. The combined dead-CASE 12-add kernel matched Spark 4.3.0 on NULL,
boundary, and overflow rows (EXT-01).

The AND contract matches Spark three-valued logic: `NULL AND FALSE` is
FALSE, and `NULL AND NULL` is NULL.

## What was measured

Unit and differential tests passed, including the BOOL and INT64 cases.
The six proved kernels also matched Spark and fused C on the 200,000-row
and 1,000,000-row batches. The Catalyst-vs-IR checker and the adversarial
gate are sampled-row differential checks; they run without Spark, without
Rattle, and without compiling kernels. Reproduction:

```
PYTHONPATH=. python3 -m rattle_spark.check
PYTHONPATH=. python3 -m rattle_spark.gate
PYTHONPATH=. python3 scripts/prove_kernels.py
```

The checker budget is 0.2s (a few milliseconds here). The gate budget is 2s
and typically finishes in ~5 ms. Both cover sampled rows only. The gate
exercises negatives, INT64_MIN/INT64_MAX, exact `>` vs `>=` thresholds, NULL
three-valued logic, and every CASE branch.

On this VM:

| Command | Time | Budget |
|---|---|---|
| `PYTHONPATH=. python3 -m rattle_spark.check` | 0.0021 s | 0.2 s |
| `PYTHONPATH=. python3 -m rattle_spark.gate` | 0.0047 s | 2.0 s |
| `python3 -m pytest tests/test_extract_check.py tests/test_adversarial.py tests/test_preopt_specs.py tests/test_eval_optimize.py tests/test_codegen.py -q` | 0.07 s | 2.0 s |

`PYTHONPATH=. python3 scripts/prove_kernels.py` with the unofficial prebuilt whose compiler SHA-256 is `f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0` proved every Milestone 1 kernel, the 12-op and 20-op helper kernels, nested CASE, and four F-025 dead-CASE kernels against pre-optimization root specs. `rattle-run --proved --release` is `rattle verdict -O3`. Each output was a static-PIE ELF.

| Kernel | `rattle-run --proved --release` |
|---|---|
| INT32 ANSI add | 6.797 s |
| Milestone 1 CASE | 7.333 s |
| BOOL AND | 6.113 s |
| BOOL OR | 5.999 s |
| INT64 ANSI add | 6.130 s |
| INT64 legacy add | 6.074 s |
| 12-op ANSI add | 9.736 s |
| 20-op ANSI add | 11.193 s |
| Nested CASE | 6.685 s |
| Dead FALSE overflow ELSE 12-add | 10.181 s |
| Dead NULL overflow ELSE 12-add | 9.788 s |
| Dead FALSE overflow before live 12-add WHEN | 6.946 s |
| TRUE 12-add THEN, dead overflow ELSE | 9.892 s |

EXT-01: the dead-FALSE-overflow ELSE 12-add kernel matched Spark 4.3.0 and
the reference evaluator on 7 NULL/boundary rows; ANSI overflow of
`(2000000000, 2000000000)` returned status 1. Mutating a live helper to
`Ok((false, 0i32))` with the pre-opt root spec fixed made `rattle theorem`
reject `h_e8-returns` in 6.974 s.

File-to-file medians of 9 repeats, same batch files, after one warmup.
`ebe6dfc6` is the previous proved CASE kernel. `proved` is the kernel that
writes the `RSO1` buffer with unchecked accesses.

| Batch | Copy | Fused C `-O3 -march=native` | `ebe6dfc6` | Proved |
|---|---|---|---|---|
| 200,000 rows, `/dev/shm` | 0.00158 s | 0.00203 s | 0.00227 s | 0.00183 s |
| 200,000 rows, disk | 0.00237 s | 0.00221 s | 0.00293 s | 0.00290 s |
| 1,000,000 rows, `/dev/shm` | 0.00599 s | 0.00828 s | 0.01026 s | 0.00844 s |
| 1,000,000 rows, disk | 0.01306 s | 0.01058 s | 0.01326 s | 0.01100 s |

The same CASE query on the same materialized columns:

| Rows | PyArrow | Spark `collect` |
|---|---|---|
| 200,000 | 0.00458 s | 0.36908 s |
| 1,000,000 | 0.02149 s | 1.87557 s |

PyArrow times the expression on an already materialized Arrow table. Spark
`collect` includes Spark SQL execution and result collection. The kernel
times are file to file.

A direct CLI proved compile of the CASE kernel, using library theorems and
checked logic that were already built, took 5.261 s. The theorem took
1.971 s and the verdict took 2.602 s.

The verdict assembly of `kernel::main` contains no `core::panicking::abort`
call. In the CASE row loop, validity bytes and INT32 values are loaded with
plain indexed loads, and the result is stored with `or` into the validity
byte and `mov` into the value slot of the same buffer. The only compare that
closes the loop is the row index against `nrows`. The BOOL AND loop and the
INT64 ANSI add loop have the same shape: unchecked loads and stores, then
the row-count compare. After the loop, `main` writes that buffer. The
earlier kernel's per-row length compares, which jumped to panic stubs, are
gone.

## What was formally established

Assurance is not uniform. Each claim below uses the labels from the project
specification.

- INT32 ANSI add, the Milestone 1 CASE kernel, BOOL AND, BOOL OR, INT64
  ANSI add, and INT64 legacy add: specific formal properties established
  for `eval_row` and for `run_batch`. The batch contract covers malformed
  input, overflow, LSB-first validity bits, and the success encoding. Each
  program also received an end-to-end `rattle verdict -O3` as a static-PIE
  executable.
- `main` calls unconfined `std::fs::read` and `std::fs::write`. The verdict
  covers memory safety of that program. It does not give `main` a functional
  `ensures` clause.
- Negative checks: flipping the BOOL AND output byte, leaving a BOOL OR
  validity bit clear, replacing an INT64 ANSI output value with zero, and
  leaving an INT64 legacy validity bit clear each made `rattle theorem`
  reject the kernel. On the extractor, mutating `>` to `>=`, rewriting
  integer compares as unsigned, or dropping `b < 50` each made the
  Catalyst-vs-IR checker emit a concrete witness (`a = 100`, a negative
  row, and `a = 101, b = 50`).
- Track B re-ran `rattle verdict -O3` (`rattle-run --proved --release`)
  with specs generated from the pre-optimization IR after merging 5-op
  helpers. All six Milestone 1 kernels, the 12-op and 20-op chains, nested
  CASE, and four dead-CASE-before-12-add kernels proved as static-PIE
  executables. Helper contracts follow the body tree; `agrees` stays on
  the original pre-opt CASE (F-025). EXT-01 rejected a mutated live helper.
- The verdict command includes `-O3` and `--bodies`. The output is a
  static-PIE ELF.
- Library `add_i32`: crate-level contracts, theorem, and typing succeeded.
  That is not an end-to-end verdict. `rattle verdict --image` refused the
  export, and the `.so` was linked with `--unproved`.
- Unproved executables: no Rattle theorem. Their results were differentially
  tested against Spark and against the fused C baseline.
- Optimizer rewrites: the kernel is proved against the pre-optimization
  spec, so a rewrite must preserve that spec to pass `rattle theorem`.
  Rewrites are still also differentially tested.
- Spark extraction, Arrow conversion, and the Python driver: outside the
  Rattle proof. Extraction is bounded-checked against a frozen Catalyst
  snapshot; a verdict on the executable does not prove end-to-end
  equivalence with Spark SQL.

## What failed

- A source bootstrap of Rattle did not finish on this VM. The compiler used
  here is the unofficial prebuilt whose hashes are recorded in the Phase Zero
  note.
- `rattle verdict` does not accept the exported C function, with or without
  `--image`.
- `std::os::linux::mmap` is not available.
- Parquet/Snappy failed to load in this Spark environment, so the benchmark
  used a cached temporary view.
- On 200,000 disk rows the new proved kernel took 0.00290 s and the
  `ebe6dfc6` kernel took 0.00293 s. Removing the per-row checks did not
  change that file-to-file time. Fused C took 0.00221 s on the same files.
- The previous AND contract was wrong for `NULL AND FALSE` and `NULL AND
  NULL`. The generated kernel already matched Spark. The contract was
  corrected and the affected kernels were reproved.
- Track B did not rerun the 200k/1M-row kernel sweeps. The file-to-file
  numbers above are from the unchecked-RSO1 pass on `main`.

## What remains unproven

- That Catalyst extraction preserves Spark semantics for every supported
  expression, not only the bounded domain the checker samples. The three
  known escape classes are rejected on that domain; the checker is not a
  full SMT proof of the extractor.
- That each optimizer rewrite preserves the IR semantics independently of
  the generated kernel. Pre-opt specs make a shared spec+impl bug fail
  `rattle theorem`. The rewrites are still not separately machine-checked.
- That `main`'s file reads and writes preserve the bytes `run_batch` returns.
  Those calls are unconfined.
- That every supported expression's generated contract will be accepted.
  The kernels named above were proved. Other generated kernels were executed
  unproved.
- An AVX-512 implementation of the Spark row loop.
- Any Databricks, Photon, or distributed execution claim.

## What the next highest-value experiment is

Split the new CASE kernel's file-to-file time into read, row loop, and
write, and compare that row-loop time with fused C on the same buffers.
On 1,000,000 `/dev/shm` rows the proved kernel took 0.00844 s and fused C
took 0.00828 s. On 200,000 disk rows the proved kernel stayed at 0.00290 s
while fused C took 0.00221 s. The assembly no longer shows per-row bounds
checks or a second encoding copy, so the next measurement should show
whether the remaining gap is the row loop or the file I/O around it.
