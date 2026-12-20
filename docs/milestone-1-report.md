# Milestone 1 report

All numbers below come from runs on this VM. Spark means local Apache Spark
4.3.0 with `spark.sql.ansi.enabled=true` unless a legacy test says otherwise.

## What works

The driver accepts a Spark SQL projection, extracts a typed IR, applies
optimizer rewrites, and generates a specialized Rattle program. The example
CASE query, an unseen multiply, legacy wrapping add, BIGINT/boolean CASE,
NULL rows, and ANSI overflow failures all ran through that path.
`SELECT CAST(a AS STRING)` fell back to Spark.

The generated `eval_row` carries a biconditional contract: ANSI overflow must
return `Err 1`, and every other row must return the specified NULL flag and
value. The optimizer rewrite `conditional-simplification:case-else-only`
dropped a dead `WHEN false THEN a + 2147483647` branch, and the result still
matched Spark, including a NULL input row.

A proved build of the generated CASE kernel produced a static-PIE executable
and a verdict. On six rows, including NULLs and `2147483647 - 0`, the proved
executable matched Spark.

## What was measured

Unit and differential tests: 16 evaluator, optimizer, codegen, and extraction
tests passed, and 9 Spark differential tests passed.

Phase Zero probes are in `experiments/phase_zero/results.json` and
`experiments/phase_zero/proof_boundary.json`.

Benchmark, 200000 rows, same CASE query, five repeats. Full JSON:
`experiments/milestone1/benchmark.json`.

| Path | Median seconds | What the time includes |
|---|---|---|
| Fused C, `gcc -O3 -march=native` | 0.00320 | same RSK1 file in, same RSO1 file out |
| PyArrow | 0.00366 | expression on the already materialized Arrow table |
| Unproved Rattle kernel | 0.0502 | same files as the C baseline |
| Unproved Rattle warm end-to-end | 0.324 | Spark Arrow load, encode, cached kernel, decode |
| Spark `collect` | 0.467 | Spark SQL result collection |
| Proved Rattle warm cache hit | 0.308 | end-to-end, verdict already cached |

Unproved cold end-to-end was 0.402 s, of which unproved compile was 0.0207 s
and the kernel was 0.0523 s. The C, PyArrow, Rattle, and Spark results matched.

The first proved compile through the project pipeline, in a fresh Bazel
workspace, took 432.6 s and then matched Spark. After that workspace was warm,
a proved CASE compile took 1.19 s. The earlier warm-workspace verdicts for the
generated add and CASE kernels took 4.449 s and 4.629 s. Generated ANSI
multiply and legacy add also received verdicts; those two builds together took
6.688 s in the warm workspace.

The Rattle kernel is slower than the fused C baseline on the same files. The
warm end-to-end Rattle path was faster than Spark `collect` on this local
query, and that comparison includes Spark's Arrow conversion on the Rattle
side.

## What was formally established

Assurance is not uniform. Each claim below uses the labels from the project
specification.

- Generated ANSI add, ANSI multiply, legacy add, and the Milestone 1 CASE
  kernel: specific formal property established for `eval_row`, and end-to-end
  `rattle verdict` for the static-PIE executable that contains that function.
  The contract is the biconditional in `specs.agrees`.
- Negative checks: changing the generated add body or the generated CASE body
  to `Ok((false, 0))` made `rattle theorem` reject `eval_row`.
- The verdict command for the O3 worker includes `-O3` and `--bodies`. The
  output is a static-PIE ELF.
- Library `add_i32`: crate-level contracts, theorem, and typing succeeded.
  That is not an end-to-end verdict. `rattle verdict --image` refused the
  export, and the `.so` was linked with `--unproved`.
- Unproved Milestone 1 executables: no Rattle theorem. Their results were
  differentially tested against Spark.
- Optimizer rewrites: differentially tested, not machine-checked.
- Spark extraction, Arrow conversion, the `RSK1`/`RSO1` codec, and the Python
  driver: outside the Rattle proof. A verdict on the executable does not prove
  end-to-end equivalence with Spark SQL.

## What failed

- A source bootstrap of Rattle did not finish on this VM. The compiler used
  here is the unofficial prebuilt whose hashes are recorded in the Phase Zero
  note.
- `rattle verdict` does not accept the exported C function, with or without
  `--image`.
- `std::os::linux::mmap` is not available.
- Parquet/Snappy failed to load in this Spark environment, so the benchmark
  used a cached temporary view.
- The verified and unproved Rattle kernels are both slower than the fused C
  baseline on the same batch files.

## What remains unproven

- That Catalyst extraction preserves Spark semantics.
- That each optimizer rewrite preserves the IR semantics. The rewrites were
  tested, not proved.
- That the file codec and the `main` loop implement `eval_row` for every row.
  `main` has no functional contract.
- That every supported expression's generated contract will be accepted by the
  default tactic. Add, multiply, legacy add, and the CASE example were proved.
  Other generated kernels were executed unproved.
- Any Databricks, Photon, or distributed execution claim.

## What the next highest-value experiment is

Prove the codec and `main` loop against the `eval_row` contract, and replace
the byte-at-a-time file reader with a kernel whose measured time can be
compared with the fused C baseline without changing the proof boundary. The
current verdict covers `eval_row`, and the measured kernel is about 15 times
slower than C on the same files.
