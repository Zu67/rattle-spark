# Rattle-Spark

Experimental compiler that translates a restricted class of Spark SQL
expressions into Rattle kernels.

This is research software. It is not production ready.

## What this repository contains

- `docs/phase-zero-feasibility.md` — empirical findings about Anthropic Rattle
- `docs/semantics.md` — frozen Milestone 1 SQL semantics
- `docs/architecture.md` — compilation, verdict, and `.so` proof boundary
- `docs/databricks-integration.md` — unmeasured Databricks and Photon constraints
- `docs/milestone-1-report.md` — measured results for the vertical slice
- `docs/superopt-report.md` — verified superoptimization search vs fused C
- `docs/helpers-5op.md` — 5-op helpers and opaque `unfoldable pub` specs
- `rattle_spark/` — extractor, IR, optimizer, contract generator, cache, Spark driver
- `experiments/phase_zero/` — reproducible Phase Zero probes
- `benchmarks/` — Spark, PyArrow, fused C, and Rattle measurements
- `tests/` — evaluator, optimizer, and differential tests

## Semantics

Milestone 1 follows Spark 4.3.0 `spark.sql.ansi.enabled`. The default is ANSI:
integer overflow fails. Legacy wrapping is used only when that setting is
false. NULL validity bits are LSB-first.

## Proof boundary

The verified execution path is a standalone static-PIE Rattle executable.
The proved contract covers `eval_row` and `run_batch`. `main` uses unconfined
file I/O. A shared library linked with `rattle link --unproved --image` can
be called from C, Python, or Java, and it is not an end-to-end
`rattle verdict` artifact.

## Toolchain

Rattle is not vendored. Pin:

```
https://github.com/anthropics/rattle
commit 3237c1496bb7566637d2bacf51c67d8c984d4e56
```

A source build is `rattle/bootstrap.sh`. This repository's measurements used
an unofficial prebuilt compiler for that commit, because the local bootstrap
did not finish. Set `RATTLE_ROOT` to the `rattle/` folder of that checkout,
then build the library interfaces:

```
scripts/build_rattle_libraries.sh
```

## Tests

```
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

Fast pre-push commands, no Spark and no Rattle:

```
PYTHONPATH=. python3 -m rattle_spark.check    # <0.2s Catalyst-vs-IR checker
PYTHONPATH=. python3 -m rattle_spark.gate     # <2s adversarial gate
```

`check` freezes the Milestone 1 CASE Catalyst tree, checks it against the
extracted IR, and rejects the three known escape classes with preserved
witnesses (`a = 100` off-by-one, a negative signed/unsigned row, and
`a = 101, b = 50` for a dropped `b < 50`). `gate` exercises negatives,
`INT64_MIN`/`INT64_MAX`, `>` vs `>=` thresholds, NULL three-valued logic,
and every CASE branch.

Proved Milestone 1 kernels, specs from pre-optimization IR (needs Rattle):

```
PYTHONPATH=. python3 scripts/prove_kernels.py
```

Differential Spark tests require PySpark and a built Rattle compiler.

## Benchmark

```
PYTHONPATH=. python3 benchmarks/run_milestone1.py
```

Verified superoptimization search (variants A–D, `rattle verdict -O3`, Pillar 5
benches vs fused C on `/dev/shm`, seed `12345`):

```
PYTHONPATH=. python3 scripts/run_superopt.py
```
