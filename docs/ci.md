# Continuous integration

There is no official Rattle release binary, and GitHub-hosted runners do
not ship the pinned compiler. CI is therefore split on purpose.

Pinned toolchain:

```
https://github.com/anthropics/rattle
commit 3237c1496bb7566637d2bacf51c67d8c984d4e56
```

Set `RATTLE_ROOT` to that checkout and `RATTLE_BIN` to the built
`rattle` binary (see the Toolchain section in `README.md`).

## GitHub-hosted (`ubuntu-latest`)

Workflow: `.github/workflows/ci.yml`.

Runs on push to `main`, pull requests, and `workflow_dispatch`:

1. `python -m compileall -q rattle_core rattle_spark tests scripts`
2. `ruff check --select E9,F63,F7,F82 rattle_core rattle_spark tests scripts`
   (syntax / undefined-name rules only; a full `ruff check` is not a gate)
3. `python -m rattle_spark.check` — sampled-row Catalyst-vs-IR check
4. `python -m rattle_spark.gate` — sampled-row adversarial gate
5. `python -m pytest -v -p no:cacheprovider -rs` with Python 3.12,
   Temurin 17, `pyspark==4.3.0`, `pyarrow`, and `numpy`

`check` and `gate` are bounded differential semantic regression checks.
They are not SMT, and they do not run `rattle theorem`, `rattle verdict`,
or compiled kernels.

Pytest on hosted runners **skips** live Rattle work when
`libraries_ready()` is false and `RATTLE_BIN` / `RATTLE_ROOT` /
`RATTLE_HOME` are unset. Typical skip reasons:

- `@unittest.skipUnless(RATTLE, ...)` and
  `skipTest("Rattle toolchain is not ready")` — theorems, `rattle
  verdict -O3` static-PIE, compiled kernel execution, C-ABI `.so`
  harness, live demo
- Spark extract / engine tests **do** run (PySpark + JDK 17)
- PyArrow buffer tests **do** run when `pyarrow` is installed

A green hosted job is not a Rattle proof and is not F-085 zero-skip
verification.

## Pinned Rattle on a self-hosted Linux runner (not this workflow)

The following require the pinned `3237c1496` compiler on a self-hosted
Linux runner or a cached `RATTLE_BIN`. They are **not** executed on
GitHub-hosted CI, so they cannot fail a normal PR:

- `rattle theorem`
- `rattle verdict -O3` static-PIE proofs
- full zero-skip `pytest` (F-085)

On a self-hosted Linux runner that already has that pin:

```
export RATTLE_ROOT=/path/to/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
PYTHONPATH=. python3 -m pytest -v -p no:cacheprovider -rs
PYTHONPATH=. python3 scripts/prove_kernels.py
```

This repository does not vendor Rattle and does not download the
unofficial prebuilt from GitHub-hosted runners.
