# 5-op helpers and opaque specs

This pass switches `eval_row` codegen off a single transparent `abbrev`
tree. Subtrees larger than five IR operators become helper functions.
Each helper-root `eN_null` / `eN_val` / `eN_over` is `unfoldable pub`, so
callers and `run_batch` see an opaque predicate instead of a 12-op overflow
formula. Inlined cones stay `abbrev`. `agrees` and `*_agrees` stay `abbrev`
biconditionals. Helper `*-returns` lemmas unfold only their inlined cone.

No 200k/1M-row file-to-file sweeps were run.

Reproduction:

```
RATTLE_ROOT=/tmp/rattle/rattle PYTHONPATH=. python3 scripts/prove_kernels.py
```

## What works

`plan_helpers` splits an expression so each function inlines at most five IR
operators. Extra helpers are emitted before `eval_row`, take the same column
parameters, and propagate `Err(code)`. Nested CASE uses a fresh `tN_taken`
flag per CASE, so an inner CASE no longer clobbers the outer one. A NULL
result returns a zero placeholder, matching `row_bytes`.

Unit tests for planning, codegen, the Python evaluator, and a source-level
mutation of the first 5-op helper all passed. Spark extract tests were not
run here (`pyspark` is not installed).

## What was measured

`rattle-run --proved --release` (`rattle verdict -O3`) after merging onto
Track B pre-opt specs. Helpers are planned on the kernel body and bound to
the pre-opt spec tree by subtree origin (F-036) falling back to structural
identity (F-025). Times are wall-clock on this VM.

| Kernel | Ops | Helpers | Verdict `-O3` |
|---|---|---|---|
| INT32 ANSI add | 1 | 0 | 6.797 s |
| Milestone 1 CASE | 9 | 2 | 7.333 s |
| BOOL AND | 1 | 0 | 6.113 s |
| BOOL OR | 1 | 0 | 5.999 s |
| INT64 ANSI add | 1 | 0 | 6.130 s |
| INT64 legacy add | 1 | 0 | 6.074 s |
| 12-op ANSI add chain | 12 | 2 | 9.736 s |
| 20-op ANSI add chain | 20 | 3 | 11.193 s |
| Nested CASE + arith | 14 | 2 | 6.685 s |
| Dead FALSE THEN overflow ELSE 12-add | 14 | 2 | 10.181 s |
| Dead NULL THEN overflow ELSE 12-add | 14 | 2 | 9.788 s |
| Dead FALSE overflow before live 12-add WHEN | 15 | 2 | 6.946 s |
| TRUE 12-add THEN, dead overflow ELSE | 14 | 2 | 9.892 s |

EXT-01 on the combined dead-FALSE-overflow ELSE 12-add kernel: the proved
binary matched Spark 4.3.0 ANSI and the reference evaluator on NULL,
boundary, and overflow rows. Mutating a live helper to `Ok((false, 0i32))`
while keeping the pre-opt root spec made `rattle theorem` reject
`h_e8-returns` in 6.974 s.

Each verdict binary is `ELF 64-bit LSB pie executable, x86-64, static-pie
linked`.

## What was formally established

- The six Milestone 1 kernels still have biconditional `eval_row` and
  `run_batch` contracts and received `rattle theorem` plus
  `rattle verdict -O3`.
- A 12-op ANSI add chain, a 20-op ANSI add chain, and a nested CASE with an
  arithmetic chain (14 ops) received the same theorem and verdict. Those
  expressions previously sat on the 10-op `rattle theorem` /
  `run_batch-returns-in-Err` cliff.
- Helper-root `eN_null` / `eN_val` / `eN_over` are opaque to callers. The
  handwritten `h_eN-returns`, `h_eN-returns-then-overflow` (and
  `returns-then-overflow-2`, … when a body has several
  `if overflow { return Err(1); }` sites), and (when the helper calls
  another helper) `h_eN-returns-in-Err` lemmas unfold only the callee's
  five-op cone.
- The 12-op helper mutation is a rejected case: `rattle theorem` fails.
- F-025: four dead-CASE-before-12-add kernels prove against the original
  pre-opt `agrees` after the optimizer drops the dead overflowing branch.
  Helper names follow the pre-opt else-chain (`h_e3`/`h_e8`), not the
  post-fold body indices (`h_e2`/`h_e7`).
- EXT-01: the combined kernel matches Spark 4.3.0 on NULL/boundary rows,
  reports ANSI overflow, and `rattle theorem` rejects a mutated live helper.

## What failed

- Making every expression predicate `unfoldable pub`, including `e0_*`,
  broke `run_batch-loop-row-preserved` and `eval_row-returns-then-overflow`
  on the 1-op INT32 add. `grind only` could not see `e0_null` / `e0_val`.
  Helper-root specs stayed opaque; the eval_row cone stayed `abbrev`.
- Nested CASE first failed because both CASE nodes used one `taken` flag.
  The inner `let mut taken` hid the outer flag, so the outer ELSE always
  ran. Each CASE now gets `tN_taken`.
- Copying Bazel's `kernel.verdict` left a mode-0555 file. A later CLI
  verdict could not overwrite it until the compiler chmod'd the marker.

## What remains unproven

- That Catalyst extraction or the optimizer matches Spark. Nested CASE was
  checked against the Python reference evaluator, not Spark, in this pass.
- That `main`'s unconfined file I/O preserves `run_batch` bytes.
- That every generated expression above 20 ops will be accepted. The 12-op
  and 20-op add chains and one nested CASE were proved.
- Shared helper identities across CSE. CSE remains per-function `let`s.
- Any 200k/1M-row performance claim for the helper split.

## What the next highest-value experiment is

Measure the 20-op and nested CASE kernels file-to-file against fused C and
the previous monolithic kernel on 200k and 1M rows. The proof split is
linear; it is not yet known whether extra helper calls show up in the
`-O3` assembly on those batches.
