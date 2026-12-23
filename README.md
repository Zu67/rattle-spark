# Rattle-Spark

Experimental compiler that translates a restricted class of Spark SQL
expressions into Rattle kernels.

This is research software. It is not production ready.

Released under the MIT License. See `LICENSE`.

## Related repositories

- [rattle-research](https://github.com/Zu67/rattle-research) — Spark semantics measurements that this compiler follows
- [rattle-columnar](https://github.com/Zu67/rattle-columnar) — source of the vendored `rattle_simd_lib` crate
- [anthropics/rattle](https://github.com/anthropics/rattle) — pinned compiler (`3237c1496`)

## What this repository contains

- `docs/ci.md` — GitHub-hosted CI vs pinned-Rattle live proofs
- `docs/phase-zero-feasibility.md` — empirical findings about Anthropic Rattle
- `docs/semantics.md` — frozen Milestone 1 SQL semantics
- `docs/architecture.md` — compilation, verdict, and `.so` proof boundary
- `docs/databricks-integration.md` — unmeasured Databricks and Photon constraints
- `docs/milestone-1-report.md` — measured results for the vertical slice
- `docs/superopt-report.md` — verified superoptimization search vs `-static` scalar and AVX2 C
- `docs/track-c-report.md` — binary fixtures and in-process C-ABI harness
- `docs/c-abi-proof-bridge.md` — zero-copy Arrow decode and the unproved `.so` proof boundary
- `docs/helpers-5op.md` — 5-op helpers and opaque `unfoldable pub` specs
- `docs/phase3_bottleneck_analysis.md` — Phase 3 prep: instruction-level gap vs C, low-IPC verified worker, TCB
- `docs/python-sql-decompositions.md` — verified Python/SQL decompositions (`orig == decomp` via Rattle)
- `rattle_spark/` — extractor, IR, optimizer, contract generator, cache, Spark driver, C-ABI harness
- `rattle_core/decompositions/` — rewrite catalog, orig==decomp packages, negative controls
- `experiments/phase_zero/` — reproducible Phase Zero probes
- `benchmarks/` — Spark, PyArrow, fused C, Rattle, and Track C measurements
- `tests/` — evaluator, optimizer, differential, fixture, and C-ABI tests

## Semantics

Milestone 1 follows Spark 4.3.0 `spark.sql.ansi.enabled`. The default is ANSI:
integer overflow fails. Legacy wrapping is used only when that setting is
false. NULL validity bits are LSB-first.

## Proof boundary

The verified execution path is a standalone static-PIE Rattle executable
produced by `rattle verdict -O3`. The proved contract covers `eval_row` and
`run_batch`. `main` uses unconfined file I/O. A shared library linked with
`rattle link --unproved --image` can be called in-process from Python ctypes
on Arrow or NumPy buffer pointers. That `.so` is not an end-to-end
`rattle verdict` artifact: `rattle verdict --image` refuses exported C
functions, and this repository will not claim otherwise.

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
PYTHONPATH=. python3 -m pytest -v -p no:cacheprovider -rs
```

GitHub-hosted CI (`.github/workflows/ci.yml`) runs `compileall`, a
scoped `ruff` syntax check, `rattle_spark.check`, `rattle_spark.gate`,
and pytest with PySpark 4.3 + PyArrow on Python 3.12 / Temurin 17. It
does **not** run `rattle theorem`, `rattle verdict -O3`, or zero-skip
pytest (F-085). Those need the pinned Rattle `3237c1496` compiler via
`RATTLE_BIN`. Details: `docs/ci.md`.

Fast pre-push commands, no Spark and no Rattle:

```
PYTHONPATH=. python3 -m rattle_spark.check    # sampled-row Catalyst-vs-IR check (~ms, budget 0.2s)
PYTHONPATH=. python3 -m rattle_spark.gate     # sampled-row adversarial gate (~5 ms, budget 2s)
```

`check` and `gate` are fast bounded differential semantic regression checks
on sampled rows. They are not SMT checks and they do not run `rattle theorem`,
`rattle verdict`, or compiled kernels. `check` freezes the Milestone 1 CASE
Catalyst tree, compares every output's name and value to the extracted IR,
and rejects the three known escape classes with preserved witnesses
(`a = 100` off-by-one, a negative signed/unsigned row, and `a = 101, b = 50`
for a dropped `b < 50`). `gate` exercises negatives, `INT64_MIN`/`INT64_MAX`,
`>` vs `>=` thresholds, NULL three-valued logic, and every CASE branch.

Verified Python/SQL decompositions (domain checks and `.rt`/`.antt` when
`RATTLE_BIN` is unset; `rattle verdict -O3` when it is set):

```
PYTHONPATH=. python3 -m unittest tests.test_decompositions -v
PYTHONPATH=. python3 -m rattle_core.decompositions --out /tmp/decomp-packages
PYTHONPATH=. python3 scripts/bench_decompositions.py --rows 100000 --json
```

Proved Milestone 1 kernels, specs from pre-optimization IR (needs Rattle):

```
PYTHONPATH=. python3 scripts/prove_kernels.py
```

Differential Spark tests require PySpark and a built Rattle compiler.

## Benchmark

```
PYTHONPATH=. python3 benchmarks/run_milestone1.py
PYTHONPATH=. python3 benchmarks/run_track_c.py --rows 200000 --repeats 5
```

100k/1M-row verified-PIE decomposition bench (CPython row-loop, F-109 one-shot,
F-110 worker `ipc_s`/`decode_s`; never reports unproved `.so`):

```
PYTHONPATH=. python3 scripts/bench_decompositions.py --rows 100000 --repeats 3
PYTHONPATH=. python3 scripts/bench_decompositions.py --rows 1000000 --json --out /tmp/decomp-bench.json
```

Phase 3 verified-executable harness (refuses unproved `.so`; needs a live
`rattle verdict -O3` PIE unless `--skip-rattle-on-vm`):

```
PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py
PYTHONPATH=. python3 -m unittest tests.test_phase3_bench -v
```

`run_track_c.py` times Python `RSK1` encoding against fixture reuse and the
in-process unproved `.so`. `benchmarks/run_f029.py` times end-to-end
`run_arrow` / `run_numpy` against the historical Python `unpack_values`
loop (seed `12345`, interleaved). Pass `--proved-pie` only when a Rattle
execroot with library theorems is available; that flag compiles the
static-PIE with `rattle verdict -O3` and never applies a verdict to the `.so`.

Verified superoptimization search (variants A–D, `rattle verdict -O3`, Pillar 5
benches vs fused C on `/dev/shm`, seed `12345`):

```
PYTHONPATH=. python3 scripts/run_superopt.py
```

## License

MIT. Copyright (c) 2026 Zubair Tahir. See `LICENSE`.
