#!/usr/bin/env bash
# Fast Track C verification: unit/edge tests, 200k sanity timing, optional proved PIE.
set -euo pipefail
export PYTHONPATH="${PYTHONPATH:-.}"
export RATTLE_ROOT="${RATTLE_ROOT:-/tmp/rattle/rattle/rattle}"

python3 -m unittest \
  tests.test_fixtures \
  tests.test_abi_codegen \
  tests.test_abi_harness \
  tests.test_proof_boundary \
  tests.test_codegen \
  tests.test_eval_optimize \
  -v

python3 benchmarks/run_track_c.py --rows 200000 --repeats 5
