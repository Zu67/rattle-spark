# Architecture

## Pipeline

1. Spark analyzes and optimizes a SQL query.
2. The driver freezes a snapshot of the optimized Catalyst tree
   (`QueryExecution.optimizedPlan()`), then extracts a `rattle-spark-ir/1`
   projection or falls back to Spark. Filter, Join, Sort, Limit, Range, and
   other non-leaf operators in that plan still fail closed.
3. An independent checker interprets the frozen Catalyst snapshot and the
   extracted IR on a bounded domain (NULL, signs, type bounds, and every
   compare threshold), comparing every output's name and value. This is a
   fast bounded differential semantic regression check, not
   an SMT proof and not `rattle theorem` / `rattle verdict` or compiled
   kernels. `CheckResult.domain_mode` records how the row domain was built
   (`exhaustive`, `reduced_exhaustive`, or `sampled`) along with
   `domain_rows`. A disagreement is a hard extraction error, not a Spark fallback.
   The checker is the `python3 -m rattle_spark.check` command; typical
   runtime is a few milliseconds (budget 0.2s) for the Milestone 1 CASE
   kernel and the three known escape-class mutations. The pre-push
   adversarial gate (`python3 -m rattle_spark.gate`) is the same class of
   check (~5 ms typical, 2s budget).
4. The reference evaluator defines the IR semantics.
5. The optimizer applies rewrites with explicit applicability conditions.
6. The code generator emits a specialized Rattle program from the optimized
   IR. Subtrees larger than five operators become helper functions.
   Helper-root `eN_null` / `eN_val` / `eN_over` are `unfoldable pub`.
   Callers stop unfolding at callee helper boundaries so those opaque
   specs never leak into `eval_row`.
   Helper contracts are bound to the kernel body by pre-opt subtree origin
   (F-036) so a semantics-preserving rewrite such as constant folding
   inside a surviving helper still maps onto the original spec node, falling
   back to structural identity (F-025). The top-level `eval_row` /
   `run_batch` root spec (`agrees`) stays on the original pre-optimization
   expression so an optimizer rewrite cannot introduce a shared spec+impl
   bug that passes `rattle theorem`.
   Variant E SIMD lowering keeps small kernels as a single `eval_tile8`.
   Large kernels are split into coarse `eval_tile8_part_i` helpers (default
   8–16 operators) under `rattle_core.planner.DecompositionStrategy` A–F.
   The default hybrid (`F`) adds canonical-DAG sub-lemma reuse. Helper posts
   are stated on the existing `eN_*` spec functions; they do not weaken ANSI
   overflow, NULL masks, evaluation order, or 8-lane bit-exact behaviour.
   Scalar 5-op helpers are unchanged unless a config sets `apply_to_scalar`.
7. Rattle compiles the program. An unproved build is the development path. A
8. The driver materializes the input columns, encodes a columnar batch, runs
   the Rattle executable, and returns the output column to the caller.
9. The compiled executable is stored in a persistent cache keyed by the
   implementation IR, the pre-opt spec IR, overflow mode, proof mode, and
   compiler identity.

## Execution boundary

The Milestone 1 execution architecture is a standalone static-PIE Rattle
program that owns `main`, reads a batch file, and writes a result file.
Spark, the JVM, Arrow conversion, and the Python driver stay outside the
Rattle proof boundary. Phase 3 prep adds an unconfined `main --worker`
loop over two FIFOs so a live `rattle verdict -O3` process can serve many
batches without per-batch `fork/exec`. `run_batch` stays the proved kernel;
the worker I/O is the same class of unconfined `main` as the one-shot
`std::fs::read` / `std::fs::write` path. See `docs/phase3_bottleneck_analysis.md`.

A proved build first calls the Rattle CLI directly when an existing Bazel
execroot already holds the library theorems and checked logic. If that
execroot is missing, the build uses `rattle-run --proved --release`, which is
`rattle verdict -O3` with library proofs, and only then asks Bazel for
`rattle_binary` with `o3 = True`. The verdict command measured on this machine
includes `-O3` and `--bodies`. The resulting file is a static-PIE ELF. That
verdict covers the MIR of that program, including the stated contracts on
`eval_row` and `run_batch`. `main` uses unconfined file I/O, so it has no
functional `ensures` clause. The verdict does not prove that Spark extraction
or the optimizer match Spark SQL. Extraction is bounded-checked against a
frozen Catalyst snapshot before compile. Optimizer preservation is the
pre-optimization spec plus differential tests. Superoptimization variants
change only the generated body; `agrees` / `batch_agrees` stay on the frozen
pre-optimization IR.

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
buffers and does not encode `RSK1` or decode `RSO1`. Output is a zero-copy
`pyarrow.Array.from_buffers` / NumPy view of those buffers; the Python
`values` list is lazy. That path is for timing and differential tests.
Verified execution remains the static-PIE produced by `rattle verdict -O3`.
See `docs/c-abi-proof-bridge.md` for the later persistent-worker / C-ABI
proof bridge. It does not make the `.so` a verdict artifact.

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
keep the original Spark execution path. A Catalyst-vs-IR checker mismatch
is not a fallback; it is an extraction error. A requested proved build that
fails verification raises an error. It does not silently run an unproved binary.

## Cache

Cache entries live under the cache root and contain the generated source, the
executable, the generated specs, and, for a proved build, `kernel.verdict`.
A proved cache hit requires that verdict file. The cache key includes both
the optimized implementation IR and the pre-optimization spec IR. Unproved
`.so` entries store `kernel.so`, `lib.rt`, and `abi.json`, and they are
never treated as a verdict. `RSK1` fixtures live under `fixtures/` in the
same cache root.
