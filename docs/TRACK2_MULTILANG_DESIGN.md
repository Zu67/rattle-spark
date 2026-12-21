# Track 2: Multi-Language Compiler Core (rattle_core) — Design & Semantics (Pending Live Rattle Verdict)

This document is the feasibility assessment and semantics contract for
`rattle_core/` plus three experimental frontends (Python, JS/TS, C-like)
and a Spark-free SQL expression frontend used for cross-language IR
equivalence. It does **not** claim a Rattle verdict, a benchmark, or a
Spark measurement unless the corresponding tool actually ran. Live
`rattle verdict` proofs for Track 2 have **not** run.

Reproduce:

```
PYTHONPATH=. python3 scripts/demo_multilang.py
PYTHONPATH=. python3 -m unittest tests.test_track2_multilang -v
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## Feasibility

The existing Milestone 1 pipeline is already an IR → Rattle → AnTT → SIMD
compiler. Spark/SQL is one frontend. Factoring that compiler into
`rattle_core/` and keeping `rattle_spark/` as a re-exporting Spark
frontend is feasible without changing `rattle-spark-ir/1`.

What is **not** claimed:

- Source-language semantics are not proved. Parsers are TCB.
- This VM generated `.rt`, AnTT, and SIMD-tile **text**. It did **not**
  run `rattle`, `rattle theorem`, or `rattle verdict`.
- PySpark was **not** present. SQL lowering used `rattle_core.frontends.sql_frontend`,
  not Catalyst extraction.

## Architecture

```
 Python AST          JS/TS parser         C-like parser        SQL subset
 (ast module)        (recursive desc.)    (recursive desc.)    (no Spark)
        \                  |                    |                  /
         \                 |                    |                 /
          v                v                    v                v
                 rattle_core IR  (rattle-spark-ir/1)
                 types / overflow / nullability
                 optimizer (same rewrites)
                              |
              +---------------+----------------+
              |               |                |
              v               v                v
        Rattle .rt      AnTT proofs      SIMD tile
        codegen         (generate_specs) (rattle_simd_lib)
              |
              v
        rattle_spark/   Spark extract + execute_sql  (unchanged imports)
```

`rattle_spark/*.py` modules that used to hold the compiler now re-export
`rattle_core` so every historical import path keeps working. `Column` from
`rattle_spark.ir` **is** `rattle_core.ir.Column`.

## Strict language semantics

Overflow names `ANSI`/`LEGACY` are SQL. Language-independent names are
`CHECKED`/`WRAPPING`. Codegen treats `ANSI≡CHECKED` (trap) and
`LEGACY≡WRAPPING` (two's-complement wrap). Cross-language IR comparison
uses `semantic_canonical()`, which rewrites overflow-mode *positions*
(`Project` / `Arith` / `Cast`) `ansi→checked` and `legacy→wrapping`.
Column names are not rewritten: a column named `ansi` does not collide
with `checked`. Frontends **reject** using SQL `LEGACY` as a silent
default for Python, JS, or C.

| | Python | JS/TS | C-like | SQL (Milestone 1) |
|---|---|---|---|---|
| Widths | `int` → configured `i64`/`i32` (**fixed-width checked subset of Python**, not CPython arbitrary-precision) | explicit `i32`/`i64` | `int32_t`/`int64_t` | `INT`/`BIGINT` |
| Overflow | **CHECKED only** (fixed-width trap; wrapping would lie) | i32 default **CHECKED** (trap); explicit **WRAPPING** opt-in (`overflow="wrapping"`, `Math.imul` / `x\|0`); **i64 WRAPPING rejected** | **CHECKED** (signed overflow is UB; never SQL LEGACY wrap) | ANSI trap / LEGACY wrap |
| NULL | reject dynamic `None`, `Optional[T]`, `T \| None`, and `nullable=True` (**F-097**) | reject `null`/`undefined` and `nullable=True` (**F-097**) | reject `NULL` and `nullable=True` (**F-097**) | Kleene 3VL when columns are nullable |
| Equality | `==` / `!=` same type | **`===` / `!==` only** | `==` / `!=` same width | `=` / `<>` (3VL) |
| Rejected | `/` `//` `%` float str loops mutation calls untyped params chained cmp Optional SQL 3VL | loose `==` `!=` `/` `%` BigInt objects closures loops `++` `--` `nullable=True` | pointers arrays unsigned `/` `%` shifts mixed-width side effects loops `NULL` bare `int` `nullable=True` | `/` `%` strings floats joins aggs |

Python `//` is floor division. The shared IR has no division operator; the
frontend refuses rather than substituting C/SQL truncating division.

**F-097:** `nullable=True` is not a Python/JS/C model. CPython `None == None`
is `True` and `None + 1` raises `TypeError`. The shared IR's nullable
columns use SQL 3VL (`NULL == NULL` is NULL, `NULL + 1` is NULL). Those
frontends raise `SemanticsError` (`sql-3vl-null`) instead of lowering
Optional/None onto SQL NULL. SQL 3VL remains available only on the SQL
frontend when the schema marks columns nullable.

JS i32 **CHECKED** (the default) was differentially tested against **plain
Node.js `Number`** with no `|0` wrapper: in-range results match, overflow
(e.g. `2147483647 + 1`, `65536 * 65536`) traps rather than silently wrapping.
JS i32 **WRAPPING** is an explicit opt-in and was tested against Node
`x|0` / `Math.imul`. JS checked i64 uses a Node **BigInt** oracle (JS
`Number` is not an i64-checked model). C checked i32 was differentially
tested against gcc using `int64_t` widening, not `-fwrapv`.

## TCB and proof boundary

| Layer | In the TCB? | What is proved (when Rattle runs) |
|---|---|---|
| Python/JS/C/SQL parsers | **Yes** | Nothing. Wrong parse → wrong IR. |
| Spark Catalyst extract (`rattle_spark.extract`) | **Yes** | Bounded Catalyst-vs-IR check, not SMT. |
| IR evaluator (`rattle_core.evaluate`) | Spec of the IR | Used as the differential oracle. |
| Optimizer | Preservation is tested, not proved | Pre-opt AnTT specs stay on the original tree. |
| Rattle `.rt` + AnTT | No (generated from IR) | `eval_row` / `run_batch` contracts when `rattle theorem` / `rattle verdict` actually run |
| SIMD `rattle_simd_lib` | Vendored library | Same as today: kernel proofs import library specs; `.so` is not a verdict |
| Native Python / Node / gcc oracles | Yes (oracles) | They check the IR evaluator, not machine code |

This VM: **rattle was not present**. Generated `.rt` / AnTT / `eval_tile8`
text is not a `rattle verdict`.

## LOC / shared-core reuse

Physical lines (`str.splitlines()`), counted by `rattle_core.loc_metrics`.

Shared core = `rattle_core/*.py` excluding `rattle_core/frontends/`.

| Unit | Physical LOC | reuse% = 100 × shared / (shared + unit) |
|---|---:|---:|
| shared `rattle_core/` | 14060 | — |
| Python frontend | 474 | 96.74% |
| JS/TS frontend | 569 | 96.11% |
| C-like frontend | 517 | 96.45% |
| SQL subset frontend | 411 | 97.16% |
| python+js+c | 1560 | **90.01% overall** |

Re-run `python3 scripts/demo_multilang.py` for the live table if files move.

## Tools executed on the implementation VM

Recorded by `rattle_core.frontends.native.tool_status` and the demo:

| Tool | Present | Executed |
|---|---|---|
| `python3` | yes | yes (frontends, IR eval, tests, demo) |
| `node` | yes (`/exec-daemon/node`) | yes (plain Number CHECKED oracle, wrapping `\|0`, BigInt) |
| `gcc` | yes (`/usr/bin/gcc`) | yes (checked i32 oracle) |
| `rattle` | **no** | **not executed** |
| `pyspark` | **no** | **not executed** |

No benchmark numbers are reported.
