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

This VM: **rattle is not installed**. Unit tests generate `.rt` / `.antt` and
run domain checks. They do not claim a verdict. Live tests are
`skipUnless(RATTLE_BIN or libraries_ready())`, so a Rattle box with
`RATTLE_BIN` set runs them with zero skips.

Unproved `.so` timings are never reported. Proxy numbers (IR evaluator /
CPython) are labeled `PROXY`.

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
(F-025). If a rewrite would leave a helper root with no spec match, it is
dropped (`align:drop-algebraic-unmatched-helpers`).

## Sound rewrites

Applicability is local. A rewrite does not fire if it could change a
successful value, a `NULL`, or an ANSI/CHECKED overflow.

| Name | Rewrite | Soundness boundary |
|---|---|---|
| add-zero | `x+0` / `0+x` → `x` | non-null 0; NULL/overflow of `x` kept |
| sub-zero | `x-0` → `x` | `0-x` is negation, not rewritten |
| mul-one | `x*1` / `1*x` → `x` | non-null 1 |
| mul-two | `x*2` / `2*x` → `x+x` | `2x` overflows iff `x+x` under `Fits` or wrap; NULL kept |
| sub-self-zero | `x-x` → `0` | **only** if `x` is non-null **and** overflow-free (`NULL-NULL` is NULL) |
| flatten-nested-case | ELSE CASE → multi-WHEN | NULL/FALSE outer WHEN is not taken |
| and-same / or-same | `x AND x` → `x` | left-to-right of the same cone |
| optimize() | dead branch, const-fold, boolean, IS NULL of non-null | already Milestone 1 |
| 5-op helpers | split cones behind `unfoldable pub` | avoids the ~10-op SMT cliff; same IR tree |
| codegen CSE | `let` for overflow-free repeated nodes | overflowing CSE is **not** applied (would move traps) |

Associativity of `+`, distributivity of `*`, `(a+b)-b → a`, and `x*0 → 0`
are **not** in this catalog. They are negative controls.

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
| mutated `h_eN` body | helper no longer matches orig spec | `rattle theorem` fails |

## Workloads

Python, SQL, and cross-language pairs live in
`rattle_core/decompositions/workloads.py`. Deep pipelines (`deep_arith` is
a 12-op add chain; `deep_case` is if-elif / multi-WHEN plus a long THEN)
are sized to sit on the helper-split / 10-op cliff. `pricing` / `score`
cover repeated subexpressions and compound predicates. `sql_null_pred` /
`sql_pricing_null` cover SQL 3VL; Python frontends still refuse
`nullable=True` (F-097).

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
```

`--prove` / `--verdict` run `rattle theorem` / `rattle verdict -O3` when
Rattle is present. On a Rattle box the runner proves by default. Timings
from the IR evaluator are `PROXY-ir-evaluator`. Timings from a static-PIE
go through `require_verified_pie` + `run_fileio_oneshot` (F-109) and are
labeled `verified-pie-rattle-verdict-O3`. A `.so` is refused.
