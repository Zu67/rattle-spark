#!/usr/bin/env python3
"""Prove Milestone 1 kernels and the multi-op helpers.

Runs `rattle theorem` for each kernel, a negative mutation of a 5-op helper,
and `rattle verdict -O3` once at the end. Does not run 200k-row benchmarks.

  RATTLE_ROOT=/tmp/rattle/rattle PYTHONPATH=. python3 scripts/prove_kernels.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from rattle_spark.codegen import generate_program
from rattle_spark.compile import compile_project, run_theorem
from rattle_spark.helpers import op_count, plan_helpers
from rattle_spark.toolchain import libraries_ready

from tests.kernels import MILESTONE_KERNELS, add_chain, nested_case_arith
from tests.test_helpers import _mutate_first_helper

HERE = Path(__file__).resolve().parent.parent


def main() -> int:
    os.environ.setdefault("RATTLE_ROOT", "/tmp/rattle/rattle")
    if not libraries_ready():
        print("Rattle toolchain is not ready. Set RATTLE_ROOT and build libraries.", file=sys.stderr)
        return 2

    os.environ.setdefault(
        "RATTLE_SPARK_PROOF_WS",
        str(HERE / ".rattle-cache" / "proof-workspace"),
    )
    report: dict = {"kernels": {}, "mutation": {}, "verdict": {}}
    started = time.perf_counter()

    kernels = {
        **MILESTONE_KERNELS,
        "add_chain_12": lambda: add_chain(12),
        "add_chain_20": lambda: add_chain(20),
        "nested_case": nested_case_arith,
    }
    theorem_ok = True
    from rattle_spark.cache import KernelCache
    from rattle_spark.compile import proof_execroot

    # First proved compile warms library theorems / checked logic. Later
    # kernels can use the CLI `rattle theorem` path.
    cache = KernelCache(HERE / ".rattle-cache" / "verdict")
    warm = "int32_ansi_add"
    project = kernels[warm]()
    expr = project.outputs[0][1]
    plan = plan_helpers(expr)
    print(f"== verdict -O3 {warm} ops={op_count(expr)} helpers={sorted(plan.helper_indices)} (warm execroot)")
    try:
        result = compile_project(project, cache=cache, proved=True)
        ok = result.proved and result.binary.is_file()
        report["verdict"][warm] = {
            "ok": ok,
            "seconds": round(result.compile_seconds, 3),
            "verdict": result.verdict,
            "cache_hit": result.cache_hit,
        }
        report["kernels"][warm] = {
            "ok": ok,
            "seconds": round(result.compile_seconds, 3),
            "ops": op_count(expr),
            "helpers": sorted(plan.helper_indices),
            "log_tail": (result.log or "")[-4000:],
        }
        print(f"   {result.verdict} in {result.compile_seconds:.2f}s binary={result.binary}")
        if not ok:
            theorem_ok = False
    except Exception as exc:
        report["verdict"][warm] = {"ok": False, "error": str(exc)[-4000:]}
        report["kernels"][warm] = {"ok": False, "error": str(exc)[-4000:]}
        print(f"   FAIL {exc}")
        print(str(exc)[-2000:])

    print(f"   proof_execroot={proof_execroot()}")
    for name, builder in kernels.items():
        if name == warm:
            continue
        project = builder()
        expr = project.outputs[0][1]
        plan = plan_helpers(expr)
        print(f"== theorem {name} ops={op_count(expr)} helpers={sorted(plan.helper_indices)}")
        ok, log, seconds = run_theorem(project, work=HERE / ".rattle-cache" / "theorem")
        report["kernels"][name] = {
            "ok": ok,
            "seconds": round(seconds, 3),
            "ops": op_count(expr),
            "helpers": sorted(plan.helper_indices),
            "log_tail": log[-4000:],
        }
        print(f"   {'ok' if ok else 'FAIL'} in {seconds:.2f}s")
        if not ok:
            theorem_ok = False
            print(log[-2000:])

    project = add_chain(12)
    source = generate_program(project)
    mutated = _mutate_first_helper(source)
    print("== mutation: first 5-op helper returns Ok((false, 0i32))")
    ok, log, seconds = run_theorem(project, source_text=mutated, work=HERE / ".rattle-cache" / "mutation")
    report["mutation"] = {
        "rejected": not ok,
        "seconds": round(seconds, 3),
        "log_tail": log[-4000:],
    }
    print(f"   theorem {'rejected (good)' if not ok else 'ACCEPTED (bad)'} in {seconds:.2f}s")
    if ok:
        theorem_ok = False

    verdict_names = [
        "milestone_case",
        "bool_and",
        "bool_or",
        "int64_ansi_add",
        "int64_legacy_add",
        "add_chain_12",
        "add_chain_20",
        "nested_case",
    ]
    if theorem_ok:
        for name in verdict_names:
            project = kernels[name]()
            print(f"== verdict -O3 {name}")
            try:
                result = compile_project(project, cache=cache, proved=True)
            except Exception as exc:
                report["verdict"][name] = {"ok": False, "error": str(exc)[-4000:]}
                print(f"   FAIL {exc}")
                theorem_ok = False
                continue
            report["verdict"][name] = {
                "ok": result.proved and result.binary.is_file(),
                "seconds": round(result.compile_seconds, 3),
                "verdict": result.verdict,
                "cache_hit": result.cache_hit,
            }
            print(f"   {result.verdict} in {result.compile_seconds:.2f}s binary={result.binary}")

    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    out = HERE / "experiments" / "follow_on" / "helpers-5op.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return 0 if theorem_ok else 1


if __name__ == "__main__":
    sys.exit(main())
