#!/usr/bin/env python3
"""One-command Track 2 demo: Python / JS / C-like / SQL → shared rattle_core IR.

Does not claim Rattle, Node, gcc, or PySpark ran unless this VM actually
executed them. Codegen of ``.rt`` / AnTT / SIMD-tile source does not require
the Rattle compiler.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from textwrap import indent, shorten

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_core.codegen import generate_program
from rattle_core.frontends.native import (
    OVERFLOW,
    calculate_python_ref,
    eval_or_overflow,
    gcc_checked_i32,
    node_checked,
    tool_status,
)
from rattle_core.frontends.workloads import CALCULATE, WORKLOADS, compile_workload, projects_equivalent
from rattle_core.loc_metrics import loc_table
from rattle_core.specs import generate_specs
from rattle_core.types import INT32_MAX, DataType
from rattle_core.variants import KernelVariant


def _banner(title: str) -> None:
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _tools() -> dict:
    status = tool_status()
    _banner("Tools actually present on this VM")
    print(json.dumps({k: v for k, v in status.items()}, indent=2, default=str))
    print()
    print("Honesty: only the tools listed as present were invoked below.")
    print("`.rt` / AnTT / SIMD-tile text is generated in-process by rattle_core")
    print("and does not require `rattle` to be installed.")
    return status


def _workloads() -> None:
    _banner("Workloads (Python / JS / C-like / SQL → shared IR)")
    for workload in WORKLOADS:
        print()
        print(f"--- {workload.name} ---")
        results = compile_workload(workload)
        ok, canons = projects_equivalent(results)
        for lang in ("python", "javascript", "c", "sql"):
            src = results[lang].source.strip()
            print(f"[{lang} overflow={results[lang].overflow.value}]")
            print(indent(src, "  "))
        print("structural equivalence (semantic_canonical):", "PASS" if ok else "FAIL")
        print("IR:", shorten(canons["python"], 140, placeholder=" ..."))
        if not ok:
            for lang, canon in canons.items():
                print(f"  {lang}: {canon}")
            raise SystemExit(f"IR mismatch on workload {workload.name}")


def _artifacts() -> None:
    _banner("Shared backend artifacts for calculate (generated text, not a verdict)")
    results = compile_workload(CALCULATE)
    project = results["python"].project
    rt = generate_program(project)
    antt = generate_specs(project)
    simd = generate_program(project, variant=KernelVariant.E_SIMD)
    print(f"Rattle .rt bytes: {len(rt.encode())}  (checked_mul={('checked_mul' in rt)})")
    print(f"AnTT specs bytes: {len(antt.encode())}  (Fits={('Fits' in antt)})")
    print(
        "SIMD backend:"
        f" eval_tile8={('eval_tile8' in simd)}"
        f" rattle_simd_lib={('rattle_simd_lib' in simd)}"
        f" bytes={len(simd.encode())}"
    )
    print()
    print("----- .rt (first 24 lines) -----")
    print("\n".join(rt.splitlines()[:24]))
    print("----- AnTT (first 16 lines) -----")
    print("\n".join(antt.splitlines()[:16]))
    print("----- SIMD lowering markers -----")
    for line in simd.splitlines():
        if "simd" in line.lower() or "eval_tile8" in line or "rattle_simd_lib" in line:
            print(line)
            break
    print("// ... generated eval_tile8 / rattle_simd_lib kernel follows")


def _differential(status: dict) -> None:
    _banner("Differential tests vs native oracles")
    results = compile_workload(CALCULATE)
    project = results["python"].project
    rows = list(CALCULATE.rows) + [(INT32_MAX, 0), (INT32_MAX, 1)]
    print(f"{'row':<20} {'IR':<12} {'py-ref':<12} {'node':<12} {'gcc':<12}")
    node_ran = False
    gcc_ran = False
    for row in rows:
        ir = eval_or_overflow(project, row)
        py = calculate_python_ref(row[0], row[1], DataType.INT32)
        node_val = "skip"
        gcc_val = "skip"
        if status.get("node"):
            # Checked i32 via BigInt (JS Number cannot be the i32-checked oracle).
            expr = "a > 100n ? a * 3n + b : a - b"
            node_out = node_checked(expr, row[0], row[1], 32)
            node_ran = True
            node_val = "OVERFLOW" if node_out is OVERFLOW else str(node_out)
            if node_out != ir:
                raise SystemExit(f"node mismatch {row}: IR={ir} node={node_out}")
        if status.get("gcc"):
            expr = "a > 100 ? (int64_t)a * 3 + (int64_t)b : (int64_t)a - (int64_t)b"
            gcc_out = gcc_checked_i32(expr, row[0], row[1])
            gcc_ran = True
            gcc_val = "OVERFLOW" if gcc_out is OVERFLOW else str(gcc_out)
            if gcc_out != ir:
                raise SystemExit(f"gcc mismatch {row}: IR={ir} gcc={gcc_out}")
        if py != ir:
            raise SystemExit(f"python-ref mismatch {row}: IR={ir} py={py}")
        def _fmt(v):
            if v is OVERFLOW:
                return "OVERFLOW"
            return str(v)
        print(f"{str(row):<20} {_fmt(ir):<12} {_fmt(py):<12} {node_val:<12} {gcc_val:<12}")
    print()
    print("python3 oracle: executed (fixed-width checked subset reference, not CPython arbitrary-precision)")
    print("node oracle:", "executed (BigInt checked i32)" if node_ran else "NOT INSTALLED — skipped")
    print("gcc/clang oracle:", "executed (int64_t checked i32)" if gcc_ran else "NOT INSTALLED — skipped")
    print("rattle compiler:", "present" if status.get("rattle_bin") else "NOT PRESENT — not executed")
    print("pyspark:", "present" if status.get("pyspark") else "NOT PRESENT — SQL path used rattle_core SQL frontend, not Spark")


def _loc() -> None:
    _banner("LOC and shared-core reuse")
    table = loc_table()
    shared = table["shared_core"]
    print(f"shared rattle_core/ (excl. frontends): {shared['physical']} physical lines")
    print(f"  nonempty={shared['nonempty']}  code={shared['code']}")
    print("files:")
    for name in shared["files"]:
        print(f"  {name}")
    print()
    print(f"{'frontend':<22} {'LOC':>6} {'reuse%':>8}")
    for lang, row in table["per_language_reuse"].items():
        print(f"{lang:<22} {row['frontend_physical']:>6} {row['reuse_pct']:>7.2f}%")
    print()
    print(
        f"three experimental frontends (python+js+c): {table['three_frontends_physical']} LOC"
    )
    print(f"overall shared-core reuse: {table['overall_reuse_pct']:.2f}%")
    print()
    print("Counting method:", table["counting"])


def main() -> int:
    status = _tools()
    _workloads()
    _artifacts()
    _differential(status)
    _loc()
    _banner("Done")
    print("All four languages lowered to the same rattle_core IR.")
    print("No Rattle verdict, benchmark, or Spark measurement is claimed here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
