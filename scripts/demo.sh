#!/usr/bin/env bash
# One-command G1-B demo: Spark SQL -> verified native SIMD.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-$ROOT}"
export RATTLE_ROOT="${RATTLE_ROOT:-/tmp/rattle/rattle}"
if [[ -x "$RATTLE_ROOT/build/rattle" ]]; then
  export RATTLE_BIN="${RATTLE_BIN:-$RATTLE_ROOT/build/rattle}"
fi
# Prefer the Bazel execroot so logic.hashes covers call_table / checked_logic.
if [[ -z "${RATTLE_PROOF_EXECROOT:-}" && -L "$RATTLE_ROOT/bazel-bin" ]]; then
  _bin="$(readlink -f "$RATTLE_ROOT/bazel-bin")"
  _main="$(dirname "$(dirname "$(dirname "$_bin")")")"
  if [[ -d "$_main/external/+call_table+call_table/src" ]]; then
    export RATTLE_PROOF_EXECROOT="$_main"
  fi
fi
export RATTLE_PROOF_EXECROOT="${RATTLE_PROOF_EXECROOT:-$RATTLE_ROOT}"
exec python3 -m rattle_spark.demo "$@"
