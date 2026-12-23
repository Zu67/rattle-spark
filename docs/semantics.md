# Milestone 1 semantics

IR version: `rattle-spark-ir/1`.

These rules are the contract between Spark extraction, the reference evaluator,
the optimizer, generated Rattle kernels, and the generated AnTT contracts.
They were fixed against Apache Spark 4.3.0 on this machine.

## Scope

Milestone 1 execution and differential testing are limited to local
open-source Apache Spark 4.3.0. Databricks classic, serverless, Unity Catalog,
and Photon are outside that measurement. See `docs/databricks-integration.md`.

## Frozen overflow mode

Spark 4.3.0 defaults to `spark.sql.ansi.enabled=true`. Milestone 1 follows
that configuration and does not mix modes inside one kernel.

| Mode | Config | `INT`/`BIGINT` `+`, `-`, `*` | `BIGINT` to `INT` cast |
|---|---|---|---|
| ANSI, the Milestone 1 default | `spark.sql.ansi.enabled=true` | query fails with `ARITHMETIC_OVERFLOW` | query fails with `CAST_OVERFLOW` when the value is outside `INT` |
| Legacy | `spark.sql.ansi.enabled=false` | two's-complement wrap | two's-complement wrap |

The IR stores the mode on every arithmetic and narrowing-cast node. The
generated Rattle kernel uses `checked_*` in ANSI mode and `wrapping_*` in
legacy mode. The generated contract uses `Fits` and `Err 1` in ANSI mode and
`wrapped` in legacy mode.

Measured on Spark 4.3.0:

- ANSI `CAST(2147483647 AS INT) + 1` raises `ARITHMETIC_OVERFLOW`.
- Legacy `CAST(2147483647 AS INT) + 1` returns `-2147483648`.
- Legacy `CAST(-2147483648 AS INT) - 1` returns `2147483647`.
- Legacy `CAST(2147483647 AS INT) * 2` returns `-2`.
- Legacy `CAST(9223372036854775807 AS BIGINT) + 1` returns `-9223372036854775808`.
- `CAST(NULL AS INT) + 1` returns NULL in both modes.
- ANSI `CAST(CAST(2147483648 AS BIGINT) AS INT)` raises `CAST_OVERFLOW`.
- Legacy `CAST(CAST(2147483648 AS BIGINT) AS INT)` returns `-2147483648`.
- Legacy `CAST(CAST(-2147483649 AS BIGINT) AS INT)` returns `2147483647`.
- `CAST(CAST(42 AS INT) AS BIGINT)` returns `42` in both modes.
- Spark rewrites `BIGINT + 1` as `BIGINT + CAST(1 AS BIGINT)`.
- Catalyst `ReorderAssociativeOperator` rewrites `(b + 1) + a` to `(b + a) + 1`
  in the optimized plan that Spark executes. Extraction uses `optimizedPlan()`,
  so ANSI `(a, b) = (NULL, 2147483647)` returns NULL (no overflow) while
  `(0, 2147483647)` still raises `ARITHMETIC_OVERFLOW`.

## Types

Supported values are SQL `BOOLEAN`, `INT`, and `BIGINT`, each with a NULL bit.
Spark `IntegerType` maps to `int32`. Spark `LongType` maps to `int64`.
Spark `BooleanType` maps to `bool`.

## NULL, three-valued logic, and validity bits

- `IS NULL` and `IS NOT NULL` never return NULL.
- `NOT NULL` is NULL.
- Comparison with a NULL operand returns NULL.
- `NULL = NULL` is NULL.
- `TRUE = NULL` is NULL.
- A NULL arithmetic operand yields NULL. The stored payload for that NULL is 0
  for integers and FALSE for booleans. The validity bit, not the payload, is
  what makes the value NULL.

## Null-intolerant binary ops (F-046 / EXT-05)

Confirmed on live Spark 4.0.1, whole-stage codegen on and off. The
measurement is recorded here. Related Spark notes:
https://github.com/Zu67/rattle-research.

Every null-intolerant binary op (`+`, `-`, `*`, `<`, `<=`, `>`, `>=`, `=`,
`!=`) evaluates left first:

- If the left child overflows, propagate `ARITHMETIC_OVERFLOW`.
- If the left child is NULL, return NULL without evaluating the right child.
  Right-child ANSI overflow is suppressed.
- Only if the left child is a valid non-NULL value is the right child
  evaluated; then right-child overflow and the operator overflow are live.

The frozen overflow formula is
`left_over ⊎ ((left_null ≡ false) × (right_over ⊎ op_over))`.

Measured `(a, b) = (NULL, 2147483647)` in ANSI:

- `a - (b + 1)`, `a < (b + 1)`, `a + (b + 1)`, `a * (b + 1)`, `a = (b + 1)`,
  `a <= (b + 1)` → NULL
- `(b + 1) - a`, `(b + 1) < a` → `ARITHMETIC_OVERFLOW`

`(a, b) = (0, 2147483647)` in ANSI: all eight overflow.

Legacy: all eight return NULL on `(NULL, INT_MAX)` and wrapping / comparison
results on `(0, INT_MAX)`.

Validity bitmaps are LSB-first, matching Arrow: row `i` is valid when bit
`i % 8` of byte `i / 8` is set. The kernel input format `RSK1` and the output
format `RSO1` both use that layout.

## AND / OR evaluation order

Spark 4.3 evaluates the left operand first.

- `FALSE AND x` returns FALSE and does not evaluate `x`.
- `TRUE OR x` returns TRUE and does not evaluate `x`.
- `NULL AND x` evaluates `x`. If `x` overflows under ANSI, the query fails.
- `NULL OR x` evaluates `x`. If `x` overflows under ANSI, the query fails.
- `x AND FALSE` evaluates `x` first. If `x` overflows, the query fails even
  though the result would have been FALSE.
- `x OR TRUE` evaluates `x` first and fails if `x` overflows.

Truth tables when both sides are evaluated and neither overflows:

| left | right | AND | OR |
|---|---|---|---|
| TRUE | TRUE | TRUE | TRUE |
| TRUE | FALSE | FALSE | TRUE |
| TRUE | NULL | NULL | TRUE |
| FALSE | * | FALSE | depends |
| NULL | FALSE | FALSE | NULL |
| NULL | TRUE | NULL | TRUE |
| NULL | NULL | NULL | NULL |

## CASE WHEN

Branches are tested in order. A condition that is FALSE or NULL is not taken.
Only the selected value is evaluated. An untaken branch that would overflow is
not evaluated. If no branch matches and there is no ELSE, the result is NULL.
Measured: `CASE WHEN NULL THEN 1 ELSE 2 END` returns 2.
Measured: `CASE WHEN FALSE THEN 2147483647+1 ELSE 7 END` returns 7 under ANSI.

## Contracts

Each generated `eval_row` carries a biconditional `ensures` clause. If the
expression overflows in ANSI mode, the result must be `Err 1`. Otherwise the
result must be exactly the specified NULL flag and value for that row. A body
that returns a constant does not satisfy the contract.

Each generated `run_batch` carries `specs.batch_agrees`. A malformed `RSK1`
batch must return `Err 4`. A well-formed batch that overflows in ANSI mode
must return the overflow encoding. A well-formed batch with no overflow must
return the `RSO1` encoding whose validity bits are LSB-first and whose values
are the little-endian row results. `main` calls this function and then uses
unconfined file I/O.

## What is out of scope for this IR

Strings, decimals, floating point, arrays, division, filters, joins, and
aggregations are unsupported and must fall back to Spark.
