# Milestone 1 report

All numbers below come from runs on this VM. Spark means local Apache Spark
4.3.0 with `spark.sql.ansi.enabled=true` unless a legacy test says otherwise.

The published repository is the private Origin repo
`https://origin.cursor.com/git/zubair-dev/rattle-spark.git`.

## What works

The driver accepts a Spark SQL projection, extracts a typed IR, applies
optimizer rewrites, and generates a specialized Rattle program. The example
CASE query, NULL rows, and ANSI overflow failures ran through that path.

Each generated kernel now contains `eval_row` and `run_batch`. `eval_row`
keeps the biconditional row contract. `run_batch` parses the `RSK1` batch,
walks every row, packs LSB-first validity bits, writes little-endian output
values, and returns the `RSO1` encoding. On ANSI overflow it returns the
overflow encoding. `main` still reads and writes files with unconfined
`std::fs`, so the functional batch contract sits on `run_batch`.

A proved build of the generated ANSI add kernel and the Milestone 1 CASE
kernel produced static-PIE executables under `rattle verdict -O3`. The add
kernel reproduced the two-row sample, including a NULL. The CASE kernel
matched the fused C baseline on a five-row sample, on 200,000 rows, and on
1,000,000 rows.

## What was measured

Unit and differential tests: 13 evaluator, optimizer, and codegen tests
passed, and 12 Spark extraction and differential tests passed.

The earlier 0.0502 s kernel figure included Python writing the batch file,
starting the process, reading the result, and decoding it. The same engine
timer on this run was 0.0481 s. That timer is not the kernel process.

File-to-file medians on the 200,000-row CASE batch:

| Path | Median seconds | What the time includes |
|---|---|---|
| Fused C, `gcc -O3 -march=native`, benchmark temp files | 0.00299 | same `RSK1` file in, same `RSO1` file out |
| Proved Rattle CASE kernel, same files | 0.00341 | same files, `rattle verdict -O3` |
| Unproved Rattle CASE kernel, same files | 0.00550 | same files, unproved build |
| PyArrow | 0.00360 | expression on the already materialized Arrow table |
| Unproved Rattle warm end-to-end | 0.315 | Spark Arrow load, encode, cached kernel, decode |
| Spark `collect` | 0.435 | Spark SQL result collection |
| Proved Rattle warm cache hit | 0.302 | end-to-end, verdict already cached |

On `/dev/shm`, the same 200,000-row file comparison was 0.00203 s for fused
C, 0.00288 s for the previous O3 Rattle kernel, and 0.00237 s for the new
proved kernel. A C program that only reads the input and writes those bytes
back took 0.00167 s. On 1,000,000 rows the tmpfs medians were 0.00674 s for
that copy, 0.00867 s for fused C, 0.01316 s for the previous kernel, and
0.01074 s for the new proved kernel. The 1,000,000-row outputs matched.

The warm end-to-end Rattle path was faster than Spark `collect` on this
local query. That comparison includes Spark's Arrow conversion on the Rattle
side.

A direct CLI proved compile of the CASE kernel, using library theorems and
checked logic that were already built, took 6.07 s. The theorem step was
2.98 s and the verdict step was 2.49 s. The earlier cold Bazel workspace
took 432.6 s because it also checked the logic.

A persistent C worker reading the 200,000-row batch from a pipe had a median
of 0.0022 s. One-shot fused C on the tmpfs file was 0.0020 s. Writing and
reading that payload through `memfd` took 0.00066 s; the same round trip
through a `/dev/shm` file took 0.00067 s. On this batch, the pipe worker did
not reduce warm latency.

`--whole-program` with the proved CASE verdict left the tmpfs median at
0.0023 s.

## What was formally established

Assurance is not uniform. Each claim below uses the labels from the project
specification.

- Generated ANSI add and the Milestone 1 CASE kernel: specific formal
  properties established for `eval_row` and for `run_batch`. The batch
  contract covers malformed input, ANSI overflow, LSB-first validity bits,
  and the success encoding. Both programs also received an end-to-end
  `rattle verdict -O3` as static-PIE executables.
- `main` calls unconfined `std::fs::read` and `std::fs::write`. The verdict
  covers memory safety of that program. It does not give `main` a functional
  `ensures` clause.
- Negative checks: a `set_bit` body that leaves the validity byte unchanged
  made `rattle theorem` reject the contract. Replacing the row value with
  zero also made `rattle theorem` reject it. The earlier `eval_row` mutation
  to `Ok((false, 0))` remains a rejected case.
- The verdict command includes `-O3` and `--bodies`. The output is a
  static-PIE ELF.
- Library `add_i32`: crate-level contracts, theorem, and typing succeeded.
  That is not an end-to-end verdict. `rattle verdict --image` refused the
  export, and the `.so` was linked with `--unproved`.
- Rattle's AVX-512 assembly test received a theorem and a verdict with
  `--processor x86-64-v4+vbmi2+vnni+vpopcntdq`, and the binary printed the
  expected sums. The same theorem was rejected by a verdict without that
  processor flag. The Spark kernels in this experiment are scalar. Passing
  the v4 flag to the CASE verdict left the binary unchanged.
- Unproved executables: no Rattle theorem. Their results were differentially
  tested against Spark and against the fused C baseline.
- Optimizer rewrites: differentially tested, not machine-checked.
- Spark extraction, Arrow conversion, and the Python driver: outside the
  Rattle proof. A verdict on the executable does not prove end-to-end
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
- The proved Rattle kernel is still slower than the fused C baseline on the
  same batch files. On the 200,000-row tmpfs measurement the remaining
  difference was 0.00237 s versus 0.00203 s.
- A pipe worker and a `memfd` round trip did not beat the tmpfs file path
  for this batch.

## What remains unproven

- That Catalyst extraction preserves Spark semantics.
- That each optimizer rewrite preserves the IR semantics. The rewrites were
  tested, not proved.
- That `main`'s file reads and writes preserve the bytes `run_batch` returns.
  Those calls are unconfined.
- Batch contracts for BOOL and INT64 outputs. The proved batch kernels in
  this experiment write INT32 values.
- That every supported expression's generated contract will be accepted.
  The ANSI add kernel and the Milestone 1 CASE kernel were proved. Other
  generated kernels were executed unproved.
- An AVX-512 implementation of the Spark row loop.
- Any Databricks, Photon, or distributed execution claim.

## What the next highest-value experiment is

Keep the `run_batch` contract and replace the per-byte loads and per-row
`extend_from_slice` with a wider proved load and a reserved output buffer.
On 200,000 rows, file copy already accounts for most of the wall time, and
the remaining gap to fused C is inside the kernel. The next measurement
should show whether that change moves the proved kernel to the C time
without weakening the batch contract.
