#!/usr/bin/env python3
"""Run verified superoptimization search for Milestone 1 CASE and INT32 add.

  PYTHONPATH=. python3 scripts/run_superopt.py
  PYTHONPATH=. python3 scripts/run_superopt.py --sizes 200000 --no-prove
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattle_spark.superopt import rattle_ready, search, write_outputs
from rattle_spark.variants import VARIANTS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="200000,1000000")
    parser.add_argument("--kernels", default="milestone_case,int32_ansi_add")
    parser.add_argument("--no-prove", action="store_true")
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    sizes = tuple(int(item.strip()) for item in args.sizes.split(",") if item.strip())
    wanted = {item.strip() for item in args.kernels.split(",") if item.strip()}
    from rattle_spark.superopt import target_projects

    kernels = {name: project for name, project in target_projects().items() if name in wanted}
    prove = not args.no_prove
    if prove and not rattle_ready():
        print(
            "Rattle toolchain is not ready; set RATTLE_HOME, "
            "RATTLE_PROOF_EXECROOT, or RATTLE_ROOT to prove variants."
        )
        return 2
    if prove:
        os.environ.setdefault("RATTLE_HOME", str(Path.home() / ".rattle"))
    print(f"searching {list(kernels)} variants={[v.value for v in VARIANTS]} sizes={sizes} prove={prove}")
    report = search(kernels=kernels, sizes=sizes, prove=prove)
    raw, summary = write_outputs(report)
    print(json.dumps({k: v for k, v in report.items() if k != "raw_samples"}, indent=2))
    print(f"wrote {raw}")
    print(f"wrote {summary}")
    ok = True
    for name, rec in report["kernels"].items():
        if not rec.get("spec_fixed"):
            ok = False
        if prove and not any(info.get("proved") for info in rec.get("variants", {}).values()):
            ok = False
        mutation = rec.get("mutation")
        if prove and mutation is not None and not mutation.get("rejected"):
            ok = False
        if rec.get("equality") and not rec["equality"].get("ok", True):
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
