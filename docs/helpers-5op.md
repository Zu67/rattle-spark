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

`rattle theorem` after a warm proof execroot, then `rattle verdict -O3`.
Times are wall-clock for that kernel on this VM.

| Kernel | Ops | Helpers | Theorem | Verdict `-O3` |
|---|---|---|---|---|
| INT32 ANSI add | 1 | 0 | 3.84 s | 6.71 s |
| Milestone 1 CASE | 9 | 2 | 1.99 s | 7.26 s |
| BOOL AND | 1 | 0 | 2.01 s | 5.52 s |
| BOOL OR | 1 | 0 | 2.61 s | 5.64 s |
| INT64 ANSI add | 1 | 0 | 2.86 s | 6.78 s |
| INT64 legacy add | 1 | 0 | 2.48 s | 5.71 s |
| 12-op ANSI add chain | 12 | 2 | 2.02 s | 11.07 s |
| 20-op ANSI add chain | 20 | 3 | 3.02 s | 12.28 s |
| Nested CASE + arith | 14 | 2 | 1.98 s | 6.68 s |

Mutating the first 5-op helper of the 12-op chain to `Ok((false, 0i32))`
made `rattle theorem` reject `h_e7-returns` in 2.07 s.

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
  handwritten `h_eN-returns`, `h_eN-returns-then-overflow`, and (when the
  helper calls another helper) `h_eN-returns-in-Err` lemmas unfold only the
  callee's five-op cone.
- The 12-op helper mutation is a rejected case: `rattle theorem` fails.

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
