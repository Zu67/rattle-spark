# Architecture

## Pipeline

1. Spark analyzes a SQL query.
2. The driver walks the analyzed Catalyst plan and either extracts a
   `rattle-spark-ir/1` projection or falls back to Spark.
3. The reference evaluator defines the IR semantics.
4. The optimizer applies rewrites with explicit applicability conditions.
5. The code generator emits a specialized Rattle program and full functional
   contracts for `eval_row` and `run_batch`. The kernel body is produced by
   walking the IR.
6. Rattle compiles the program. An unproved build is the development path. A
   proved build requires `rattle verdict` and fails if the verdict is missing.
7. The driver materializes the input columns, encodes a columnar batch, runs
   the Rattle executable, and returns the output column to the caller.
8. The compiled executable is stored in a persistent cache keyed by the
   canonical IR, overflow mode, proof mode, and compiler identity.

## Execution boundary

The Milestone 1 execution architecture is a standalone static-PIE Rattle
program that owns `main`, reads a batch file, and writes a result file.
Spark, the JVM, Arrow conversion, and the Python driver stay outside the
Rattle proof boundary.

A proved build first calls the Rattle CLI directly when an existing Bazel
execroot already holds the library theorems and checked logic. If that
execroot is missing, the build asks Bazel for `rattle_binary` with
`o3 = True`. The verdict command measured on this machine includes `-O3` and
`--bodies`. The resulting file is a static-PIE ELF. That verdict covers the
MIR of that program, including the stated contracts on `eval_row` and
`run_batch`. `main` uses unconfined file I/O, so it has no functional
`ensures` clause. The verdict does not prove that Spark extraction or the
optimizer match Spark SQL. Those claims remain differentially tested.

## Shared-library boundary

A Rattle library with `#[unsafe(no_mangle)] pub extern "C"` exports can be
linked into a `.so` with `rattle bodies`, `rattle object -O3 --whole-program`
on the crate and std `.rtb` files, then `rattle link --unproved --image`.
Crate-level
`contracts`, `theorem`, and `typing` can succeed for such a library.
`rattle verdict --image` refuses the exported function, because foreign
callers are not held to its `requires`. A `.so` produced by
`rattle link --unproved` is therefore not an end-to-end `rattle verdict`
artifact. Never report such a library as `rattle verdict` unless Rattle
actually accepted that binary under `rattle verdict`.

The in-process C-ABI harness (`rattle_spark.abi.ArrowHarness`) loads that
unproved `.so` through ctypes and passes Arrow/NumPy validity and value
buffer pointers into `rattle_run_buffers`. Compute then runs on memory
buffers and does not encode `RSK1` or decode `RSO1`. That path is for
timing and differential tests. Verified execution remains the static-PIE
produced by `rattle verdict -O3`.

`compile_library(..., proved=True)` is rejected in Python. The two
artifacts use separate cache keys, separate source files (`main.rt` vs
`lib.rt`), and separate labels (`proved-batch-contract` vs `unproved-so`).

## Binary fixtures

`rattle_spark.fixtures.FixtureCache` stores pre-generated `RSK1` batches
keyed by dataset name, schema, row count, codec version, and a content
hash of the column values. CLI
benchmarks and tests reuse those files instead of re-serializing hundreds
of thousands of rows in Python on every run. Fixture reuse is an I/O
optimization of the file kernel path. It does not move that path inside
the Rattle proof.

## Fallback

Unsupported expressions, unsupported plans, and a missing Rattle toolchain
keep the original Spark execution path. A requested proved build that fails
verification raises an error. It does not silently run an unproved binary.

## Cache

Cache entries live under the cache root and contain the generated source, the
executable, the generated specs, and, for a proved build, `kernel.verdict`.
A proved cache hit requires that verdict file. Unproved `.so` entries store
`kernel.so`, `lib.rt`, and `abi.json`, and they are never treated as a
verdict. `RSK1` fixtures live under `fixtures/` in the same cache root.
