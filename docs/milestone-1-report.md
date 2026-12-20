# Milestone 1 report

All numbers below come from runs on this VM. Spark means local Apache Spark
4.3.0 with `spark.sql.ansi.enabled=true` unless a legacy test says otherwise.

The published repository is the private Origin repo
`https://origin.cursor.com/git/zubair-dev/rattle-spark.git`.

## What works

The driver accepts a Spark SQL projection, extracts a typed IR, applies
optimizer rewrites, and generates a specialized Rattle program. The example
CASE query, NULL rows, and ANSI overflow failures ran through that path.

Each generated kernel contains `eval_row` and `run_batch`. `eval_row` keeps
the biconditional row contract. `run_batch` parses the `RSK1` batch, walks
every row, packs LSB-first validity bits, and returns the `RSO1` encoding.
On ANSI overflow it returns the overflow encoding. `main` still reads and
writes files with unconfined `std::fs`, so the functional batch contract
sits on `run_batch`.

`run_batch` now loads integer values through a 4-byte or 8-byte window and
`from_le_bytes`, allocates the output buffer once at `nrows * width`, and
writes each row with an indexed store. BOOL values stay one byte. The
`eval_row` and `run_batch` contracts were not weakened.

Proved builds under `rattle verdict -O3` produced static-PIE executables for
the INT32 ANSI add kernel, the Milestone 1 CASE kernel, BOOL AND, BOOL OR,
INT64 ANSI add, and INT64 legacy add. The CASE kernel matched the fused C
baseline on 200,000 rows and on 1,000,000 rows. The BOOL and INT64 kernels
matched Spark on NULLs, the nine three-valued AND/OR combinations, INT64
boundary values, ANSI overflow, and legacy wrapping.

The AND contract now matches Spark three-valued logic: `NULL AND FALSE` is
FALSE, and `NULL AND NULL` is NULL. The earlier AND formula disagreed with
the generated kernel on those rows. The CASE kernel was reproved against
the corrected formula.

## What was measured

Unit and differential tests: the evaluator, optimizer, codegen, Spark
extraction, and differential suite passed, including the new BOOL and
INT64 cases.

File-to-file medians of 9 repeats, same batch files, after one warmup.
`before` is the previous proved CASE kernel. `after` is the widened,
preallocated kernel. Both matched fused C byte for byte.

| Batch | Copy | Fused C `-O3 -march=native` | Before | After |
|---|---|---|---|---|
| 200,000 rows, `/dev/shm` | 0.00166 s | 0.00210 s | 0.00247 s | 0.00225 s |
| 200,000 rows, disk | 0.00359 s | 0.00310 s | 0.00354 s | 0.00337 s |
| 1,000,000 rows, `/dev/shm` | 0.00635 s | 0.00873 s | 0.01137 s | 0.01104 s |
| 1,000,000 rows, disk | 0.01335 s | 0.01187 s | 0.01362 s | 0.01331 s |

The same CASE query on the same materialized columns:

| Rows | PyArrow | Spark `collect` |
|---|---|---|
| 200,000 | 0.00392 s | 0.51343 s |
| 1,000,000 | 0.01635 s | 1.98334 s |

PyArrow times the expression on an already materialized Arrow table. Spark
`collect` includes Spark SQL execution and result collection. The kernel
times are file to file.

A direct CLI proved compile of the CASE kernel, using library theorems and
checked logic that were already built, took 8.81 s. Contracts took 0.89 s,
the theorem took 4.35 s, bodies took 0.02 s, and the verdict took 3.56 s.

The verdict assembly of the new CASE kernel uses 32-bit indexed loads and
stores. The row loop still checks bounds on every row. The finished value
buffer is still copied into the `RSO1` encoding.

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
  reject the kernel. Earlier INT32 mutations remain rejected cases.
- The verdict command includes `-O3` and `--bodies`. The output is a
  static-PIE ELF.
- Library `add_i32`: crate-level contracts, theorem, and typing succeeded.
  That is not an end-to-end verdict. `rattle verdict --image` refused the
  export, and the `.so` was linked with `--unproved`.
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
- The wider loads and the preallocated buffer narrowed the gap to fused C.
  They did not close it. On 1,000,000 `/dev/shm` rows the proved kernel took
  0.01104 s and fused C took 0.00873 s.
- The previous AND contract was wrong for `NULL AND FALSE` and `NULL AND
  NULL`. The generated kernel already matched Spark. The contract was
  corrected and the affected kernels were reproved.

## What remains unproven

- That Catalyst extraction preserves Spark semantics.
- That each optimizer rewrite preserves the IR semantics. The rewrites were
  tested, not proved.
- That `main`'s file reads and writes preserve the bytes `run_batch` returns.
  Those calls are unconfined.
- That every supported expression's generated contract will be accepted.
  The kernels named above were proved. Other generated kernels were executed
  unproved.
- An AVX-512 implementation of the Spark row loop.
- Any Databricks, Photon, or distributed execution claim.

## What the next highest-value experiment is

Keep both contracts and remove the remaining per-row work that the verdict
assembly still performs: the bounds checks inside the row loop, and the copy
from the value buffer into the `RSO1` encoding. On 1,000,000 rows that
kernel is still about 0.0023 s behind fused C on the same `/dev/shm` files.
The next measurement should show whether writing the encoded result in place
moves the proved kernel to the C time.
