#!/usr/bin/env bash
# Build Rattle library interfaces required by `rattle build`.
set -euo pipefail
ROOT="${RATTLE_ROOT:-/tmp/rattle/rattle}"
cd "$ROOT"
export USE_BAZEL_VERSION="${USE_BAZEL_VERSION:-9.3.1}"
if [[ ! -x build/rattle ]]; then
  echo "Rattle compiler missing at $ROOT/build/rattle" >&2
  exit 1
fi
bazel build --output_groups=code //library/core //library/os //library/access //library/heap //library/global //library/alloc //library/std
for c in core os access heap global alloc std; do
  test -f "bazel-bin/library/$c/$c.rti"
  echo "ready $c"
done
