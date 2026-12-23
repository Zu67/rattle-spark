# Verified Python & SQL decomposition equivalence

This document is the design and soundness contract for high-performance
Python and SQL decompositions that Rattle can prove equivalent to the
original specification (`orig == decomp`).

Reproduce (no Rattle required for unit / differential / codegen tests):

```
PYTHONPATH=. python3 -m unittest tests.test_decompositions -v
PYTHONPATH=. python3 -m rattle_core.decompositions --out /tmp/decomp-packages
PYTHONPATH=. python3 scripts/run_decompositions.py
PYTHONPATH=. python3 -m rattle_spark.check
PYTHONPATH=. python3 -m rattle_spark.gate
```

Live `rattle verdict -O3` (Rattle box, `RATTLE_BIN` set — these tests do
**not** skip when that env var is present):

```
RATTLE_BIN=/path/to/rattle PYTHONPATH=. python3 -m unittest tests.test_decompositions.LiveRattleDecompositionTests -v
RATTLE_BIN=/path/to/rattle PYTHONPATH=. python3 -m rattle_core.decompositions --verdict --out /tmp/decomp-packages
```

Pin: `anthropics/rattle` commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`.
Generated `.rt` / `.antt` text uses the same dialect as
`rattle_core/codegen.py` and `rattle_core/specs.py`.

## What is proved vs what is checked

| Layer | Mechanism | Covers |
|---|---|---|
| Domain check | sampled rows: values, `NULL`, overflow | orig IR vs decomp IR on a bounded interesting domain (same class as `rattle_spark.gate`) |
| CPython | exec the Python source | when IR succeeds, CPython matches; IR overflow may diverge (CPython `int` is unbounded) |
| Cross-language | `ir_equivalent` / `semantic_canonical` | Python CHECKED ≡ SQL ANSI after overflow-mode aliasing |
| Rattle orig==decomp | `contract_bundle(decomp, spec_project=orig)` | `eval_row` implements the decomposed body; `agrees` / helper `*_agrees` are the **original** spec (value, NULL bit, overflow `Err 1`). Not AST identity. |
| Compositional stages | 5-op `unfoldable pub` helpers | each `h_eN` cone ≤5 IR ops; `eval_row` proves `agrees` against the un-split spec |
| Negative controls | domain witness + helper mutation | unsound rewrites **must** disagree; a mutated helper body must fail `rattle theorem` |

When `RATTLE_BIN` is unset (or the toolchain is not ready), unit tests
generate `.rt` / `.antt` and run domain checks without claiming a verdict.
When `RATTLE_BIN` is set, live tests (`skipUnless(RATTLE_BIN or
libraries_ready())`) run `rattle theorem` / `rattle verdict -O3` with zero
skips.

Unproved `.so` timings are never reported. Proxy numbers (IR evaluator /
CPython) are labeled `PROXY`. The runner's verified-PIE sample is tagged
`smoke_check: True` and is not a throughput benchmark.

## Architecture

```
 Python function                 SQL expression
 (python_frontend)               (sql_frontend)
         \                           /
          v                         v
           rattle-spark-ir/1  (orig spec)
                    |
         decompose(): optimize
           + sound algebraic / CASE rewrites
           + 5-op helper plan (codegen)
                    |
                    v
         decomp IR  ---- contract_bundle ---->  src/main.rt
         (body)     <--- spec = orig -------->  specs/Lib.antt
                                                proofs/Lib.antt
                                                proofs/Invariants.antt
                    |
                    v
         rattle theorem / rattle verdict -O3
```

`decompose()` stamps `_origin` on the original tree (F-036), applies
`optimize()` (dead CASE, const-fold, boolean, overflow-free CSE notes),
then the algebraic catalog. Helper functions are planned on the body and
bound to the orig spec by origin, falling back to structural identity
(F-025). Identity rewrites (`add-zero`, `sub-zero`, `mul-one`, `and-same`
after `not-compare`) lift the helper onto the *outer* spec node they
replaced, so `Fits 32 (x +ℤ 0)` is proved inside `h_e5` rather than
`eval_row`. Nested CASE nodes are helper roots; remaining cones whose
spec unfolding exceeds `_SPLIT_UNFOLD_NAMES` (70) split one more child,
with a grind ceiling of `MAX_UNFOLD_NAMES` (80) so `boolean:and-same`
can open both orig copies of a callee. If
a rewrite would leave a helper root with no spec match, it is dropped
(`align:drop-algebraic-unmatched-helpers`).

## Sound rewrites

Applicability is local. A rewrite does not fire if it could change a
successful value, a `NULL`, or an ANSI/CHECKED overflow.

| Name | Rewrite | Soundness boundary |
|---|---|---|
| add-zero | `x+0` / `0+x` → `x` | non-null 0; NULL/overflow of `x` kept |
| sub-zero | `x-0` → `x` | `0-x` is negation, not rewritten |
| mul-one | `x*1` / `1*x` → `x` | non-null 1 |
| mul-two | `x*2` / `2*x` → `x+x` | `2x` overflows iff `x+x` under `Fits` or wrap; NULL kept. **Only** when `op_count(x) <= 2` (leaf/tiny cone) so large subtrees are never duplicated |
| sub-self-zero | `x-x` → `0` | **only** if `x` is non-null **and** overflow-free (`NULL-NULL` is NULL) |
| and-true | `x AND TRUE` / `TRUE AND x` → `x` | Kleene: `NULL AND TRUE` is NULL. Overflow of `x` is evaluated |
| or-false | `x OR FALSE` / `FALSE OR x` → `x` | Kleene: `NULL OR FALSE` is NULL. Overflow of `x` is evaluated |
| double-not | `NOT (NOT x)` → `x` | `NOT NULL` is NULL (`NOT (NOT NULL) = NULL`) |
| not-compare | `NOT (a op b)` → negated op | NULL comparisons and `NOT NULL` are both NULL. **Guarded to INT32/INT64/BOOL** so a later float/double dtype cannot introduce a NaN bug (`NOT (NaN <= x)` is True, `NaN > x` is False) |
| not-is-null | `NOT (x IS NULL)` → `x IS NOT NULL` (and the dual) | `IS NULL` never yields NULL and never overflows; overflow of `x` is kept |
| flatten-nested-case | ELSE CASE → multi-WHEN | NULL/FALSE outer WHEN is not taken. Inner CASE heavier than 5 ops stays nested (helper boundary) |
| case-false-drop | `WHEN FALSE` / `WHEN NULL` dropped | `CASE WHEN FALSE THEN a ELSE b` → `b`; `CASE WHEN NULL THEN a ELSE b` → `b`. Untaken THEN overflow is skipped |
| case-true-collapse | leading `WHEN TRUE THEN a` → `a` | `CASE WHEN TRUE THEN a ELSE b` → `a`; later TRUE becomes ELSE so earlier WHENs still run |
| case-same-branches | `CASE WHEN c THEN v ELSE v END` → `v` | **only** when every `c` is overflow-free (column/literal/compare/`IS NULL` with no checked arith). Dropping an overflowing `c` is unsound |
| and-same / or-same | `x AND x` → `x` | left-to-right of the same cone |
| optimize() | dead branch, const-fold, boolean, IS NULL of non-null | already Milestone 1 |
| 5-op helpers | split cones behind `unfoldable pub` | avoids the ~10-op SMT cliff; same IR tree |
| codegen CSE | `let` for overflow-free repeated nodes | overflowing CSE is **not** applied (would move traps) |

Associativity of `+`, distributivity of `*`, `(a+b)-b → a`, `x*0 → 0`,
`x AND FALSE → FALSE` (drops overflow of `x`), `x OR TRUE → TRUE` (drops
overflow of `x`), `x * (-1)` (INT32_MIN overflow; grind needs a lemma),
`0 - x → x` (drops negation and INT32_MIN overflow), `-(-x) → x`
(`0-(0-x)` overflows on the inner negation at INT_MIN), and collapsing
`CASE WHEN overflowing-cond THEN v ELSE v` to `v` are **not** in this
catalog. They are negative controls or explicit omissions.

`COALESCE(a, b, …)` (SQL) and `a if a is not None else b` (Python) lower
to the same IR: `CASE WHEN a IS NOT NULL THEN a ELSE b END`. `b` is **not**
evaluated when `a` is non-NULL, so an overflowing fallback is skipped.
The result is nullable only when every argument is nullable. Optional
Python parameters are allowed solely for this identity-check / COALESCE
pattern; `Optional[T] ==` and `Optional[T] +` are still F-097.

`x AND FALSE → FALSE` is **not** a NULL bug: `NULL AND FALSE` is FALSE in
SQL 3VL. It is unsound because `x` is evaluated first and ANSI overflow of
`x` must still trap. `FALSE AND x → FALSE` *is* sound (left FALSE
short-circuits). See `docs/semantics.md`.

## Unsound rewrites (must be rejected)

| Case | Why it is wrong | Witness |
|---|---|---|
| `(a+b)-b → a` | drops ANSI overflow of `a+b` | `a=INT32_MAX, b=1` |
| `a*(b+c) → a*b+a*c` | different overflow | `a=2^30, b=2, c=-1` |
| `(a+b)+c → a+(b+c)` | checked `+` is not associative | `a=INT32_MAX, b=1, c=-1` |
| `x*0 → 0` | `NULL * 0` is NULL | `x=NULL` |
| `x-x → 0` on nullable `x` | `NULL-NULL` is NULL | `x=NULL` |
| drop `IS NULL` WHEN | NULL condition is not TRUE, later WHEN must run | `a=NULL` |
| `>` vs `>=` | boundary | `a=100` |
| `x AND FALSE → FALSE` | drops ANSI overflow of `x` (`x` evaluated first) | `a=INT32_MAX, b=1` |
| `x OR TRUE → TRUE` | drops ANSI overflow of `x` | `a=INT32_MAX, b=1` |
| `TRUE AND x → TRUE` | drops overflow of `x`; sound form is `→ x` | `a=INT32_MAX, b=1` |
| `NOT (a > b) → a < b` | equality; must be `a <= b` | `a=b=100` |
| `x * (-1) → 0` | drops values and `INT32_MIN` overflow | `a=INT32_MIN` |
| `CASE WHEN (a+b)>0 THEN v ELSE v END → v` | drops ANSI overflow of the cond | `a=INT32_MAX, b=1` |
| `0 - x → x` | drops negation and `INT32_MIN` overflow | `a=INT32_MIN` |
| `0-(0-x) → x` | inner `0-x` overflows at `INT32_MIN` | `a=INT32_MIN` |
| `COALESCE(a, b) → a` | drops the fallback when `a` is NULL | `a=NULL` |
| eager COALESCE fallback | evaluates overflowing `b` even when `a` is non-NULL | `a=5, b=INT32_MAX` |
| flip COALESCE `IS NOT NULL` | NULL primary returns NULL instead of `b` | `a=NULL` |
| mutated `h_eN` body | helper no longer matches orig spec | `rattle theorem` fails |

## Workloads

Python, SQL, and cross-language pairs live in
`rattle_core/decompositions/workloads.py`. Deep pipelines (`deep_arith` is
a 12-op add chain; `deep_case` is if-elif / multi-WHEN plus a long THEN)
are sized to sit on the helper-split / 10-op cliff. `pricing` / `score`
cover repeated subexpressions and compound predicates. `tax_bracket` (4-tier
progressive CASE), `risk_score` (weighted score + negated comparisons +
clamp), and `clamped_kpi` (bounded KPI, nested CASE, dead FALSE branch) are
15–25+ op analytics cones. `fee_schedule` and `credit_limit` exercise `*1`,
`-0`, and same-branch CASE on overflow-free predicates. `coalesce_fallback`
and `commission_tier` exercise `COALESCE` / `is not None`, constant-CASE,
`AND TRUE` / `OR FALSE`, and double-NOT. Catalog: 18 named workloads /
14 cross-language pairs / 32 `name.python`+`name.sql` refs.
`sql_null_pred` / `sql_pricing_null` cover SQL
3VL; Python still refuses `nullable=True` and Optional equality/arith
(F-097), but allows `Optional[T]` parameters for COALESCE.

Cross-language: a Python function and a SQL expression lower to IR that
matches after `semantic_canonical` (ANSI≡CHECKED). Their decompositions
must remain equivalent.

## Proof class

| `proof_class` | Meaning |
|---|---|
| `identity` | orig tree == decomp tree, no extra helpers |
| `helpers` | same tree; 5-op helpers in codegen / AnTT |
| `f025` | trees differ (optimize / algebraic); helpers bind to orig spec |
| `unaligned` / `supplied` | caller-supplied pair (negatives) |

The Rattle obligation is always: body = decomp, `agrees` = orig. A
strength reduction such as `x*2 → x+x` is differentially checked on this
VM. Live grind may still need an integer `n*2 = n+n` lemma; the package
is still the F-025 orig-spec / decomp-body crate, not a second dialect.

## CLI

```
python3 -m rattle_core.decompositions [--out DIR] [--prove] [--verdict] [--json]
python3 scripts/bench_decompositions.py --rows 100000 [--workloads ...] [--repeats 3] [--out FILE] [--json] [--spark]
```

`--prove` / `--verdict` run `rattle theorem` / `rattle verdict -O3` when
Rattle is present. On a Rattle box the runner proves by default. Timings
from the IR evaluator are `PROXY-ir-evaluator`. The runner's verified-PIE
sample goes through `require_verified_pie` + `run_fileio_oneshot` (F-109),
asserts exit 0, decodes `.rso1` against `eval_project(orig)` on non-overflow
rows, and is labeled `smoke_check: True`. A `.so` is refused.

`run_workload` checks orig==decomp on the full `sample_rows` domain unioned
with any explicit `workload.rows`.

The batch harness (`rattle_core/decompositions/bench.py`) times CPython
row-loop (an interpreted Python baseline, not a verdict), verified PIE
one-shot (F-109), and verified PIE persistent FIFO `--worker`
(`worker_ipc` / `worker_decode` / `worker_total = ipc+decode` per F-110,
with `encode_input` printed beside `worker_total`)
on 100k/1M deterministic in-range rows with bit-for-bit `.rso1` parity.
The columnar NumPy worker path (`encode_input_numpy` → FIFO →
`decode_output_numpy`) is timed as `columnar_encode_s` / `columnar_ipc_s` /
`columnar_decode_s` / `columnar_total_s` and checked 100% SHA-256 against
the reference, including NULLs. It also microbenches `decode_output`
(Python list) and `decode_output_numpy` (read-only columnar NumPy views).
It never claims a verdict when `RATTLE_BIN` is unset, and never reports
unproved `.so` timings.

## Vectorized `.rsi1` / `.rso1` codec

`rattle_core/codec.py` keeps the frozen `RSK1` / `RSO1` wire format.
`encode_input` / `decode_output` use NumPy buffer views when `numpy` is
installed (`array.array` / `memoryview` otherwise). `decode_output` still
returns a Python `list` (bit-identical to the row loop). `decode_output_numpy`
/ `encode_input_numpy` are the zero-copy columnar APIs for Arrow/NumPy
callers. BOOL encoding compares `!= 0` **before** a `uint8` cast so wide
ints such as `256` encode as `True`. Truncated `RSO1`/`RSK1` payloads and
unknown type codes raise `ValueError` on both the NumPy path and the
pure-Python fallback (matching `validate_rso1_reply`). Arrays returned by
`decode_output_numpy` are marked read-only; a `memoryview(bytearray)` still
aliases the underlying buffer.

Overflow-return site counts in `proofs/Lib.antt` are taken from
`_Emit.overflow_return_sites` / `HelperPlan.overflow_return_site_count`,
not from string-searching generated Rust.
