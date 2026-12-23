#!/usr/bin/env python3
"""Prove Milestone 1, multi-op helpers, and F-025 dead-CASE kernels.

Specs: pre-optimization root `agrees`, helpers bound to the body by structure.
Uses `rattle-run --proved --release` when a rattleup tree is present, else
`compile_project(..., proved=True)`. Does not run row-count benchmarks.

  PYTHONPATH=. python3 scripts/prove_kernels.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattle_spark.cache import redact_host_paths
from rattle_spark.codec import decode_output, encode_input
from rattle_spark.compile import compile_project, contract_bundle, run_theorem
from rattle_spark.evaluate import eval_project
from rattle_spark.helpers import op_count, plan_helpers
from rattle_spark.optimize import optimize
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import OverflowError_

from tests.kernels import (
    DEAD_CASE_KERNELS,
    MILESTONE_KERNELS,
    add_chain,
    add_chain_with_constant_fold,
    dead_false_overflow_else_12add,
    nested_case_arith,
)
from tests.test_helpers import _mutate_first_helper

HERE = Path(__file__).resolve().parent.parent


def rattle_home() -> Path | None:
    env = os.environ.get("RATTLE_HOME")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            Path.home() / ".rattle",
            Path("/tmp/rattleup/rattle-x86_64-linux"),
        ]
    )
    for path in candidates:
        if (path / "bin" / "rattle-run").is_file() and (path / "bin" / "rattle").is_file():
            return path
    return None


def _bundle_preopt(pre):
    optimized = optimize(pre)
    source, specs, proofs, invariants = contract_bundle(
        optimized.project, spec_project=pre
    )
    return optimized, source, specs, proofs, invariants


def prove_with_rattle_run(name: str, pre, home: Path, work: Path) -> tuple[float, Path]:
    optimized, source, specs, proofs, invariants = _bundle_preopt(pre)
    crate = work / name
    if crate.exists():
        shutil.rmtree(crate)
    (crate / "src").mkdir(parents=True)
    (crate / "specs").mkdir()
    (crate / "proofs").mkdir()
    (crate / "src" / "main.rt").write_text(source)
    (crate / "specs" / "Lib.antt").write_text(specs)
    (crate / "proofs" / "Lib.antt").write_text(proofs)
    (crate / "proofs" / "Invariants.antt").write_text(invariants)
    binary = crate / "kernel"
    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(home / "bin" / "rattle-run"),
            "--proved",
            "--release",
            "--build-only",
            "--name",
            "kernel",
            "-o",
            str(binary),
            str(crate),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "RATTLE_HOME": str(home)},
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    if proc.returncode != 0 or not binary.is_file():
        raise RuntimeError(f"{name} rattle-run --proved --release failed ({proc.returncode}):\n{log}")
    print(
        f"  proved via rattle-run --proved --release in {elapsed:.3f}s "
        f"opt={optimized.applied!r} binary={binary}"
    )
    return elapsed, binary


def prove_with_compile_project(name: str, pre):
    optimized = optimize(pre)
    started = time.perf_counter()
    result = compile_project(optimized.project, proved=True, spec_project=pre)
    elapsed = time.perf_counter() - started
    if not result.proved:
        raise RuntimeError(f"{name} compile_project was not proved: {result.verdict}")
    print(
        f"  proved={result.proved} verdict={result.verdict} "
        f"compile={result.compile_seconds:.3f}s wall={elapsed:.3f}s "
        f"opt={optimized.applied!r} binary={result.binary}"
    )
    return elapsed, result.binary


def _run_binary(binary: Path, fields, rows):
    columns = list(zip(*rows)) if rows else [[] for _ in fields]
    payload = encode_input(fields, columns)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.bin"
        dst = Path(tmp) / "out.bin"
        src.write_bytes(payload)
        proc = subprocess.run([str(binary), str(src), str(dst)], capture_output=True, text=True)
        if not dst.is_file():
            raise RuntimeError(f"kernel produced no output (exit {proc.returncode}): {proc.stderr}")
        return decode_output(dst.read_bytes()), proc.returncode


def ext01_spark_rows(binary: Path, pre) -> dict:
    """Compare the proved kernel to the Spark-matching reference evaluator."""
    rows = [
        (None, 1),
        (0, 0),
        (1, -1),
        (100, 50),
        (-10, 3),
        (10, 20),
        (-100, 4),
    ]
    expect = eval_project(pre, rows)
    status, _dtype, values = _run_binary(binary, pre.inputs, rows)[0]
    if status != 0:
        raise RuntimeError(f"EXT-01 kernel status={status} on NULL/boundary rows")
    got = [[value] for value in values]
    if got != expect:
        raise RuntimeError(f"EXT-01 kernel {got!r} != reference {expect!r}")

    overflow_rows = [(2000000000, 2000000000)]
    try:
        eval_project(pre, overflow_rows)
        raise RuntimeError("EXT-01 reference failed to overflow")
    except OverflowError_:
        pass
    (status, _dtype, _values), code = _run_binary(binary, pre.inputs, overflow_rows)
    if status != 1 and code != 10:
        raise RuntimeError(f"EXT-01 overflow expected status=1, got status={status} exit={code}")

    spark_ok = None
    try:
        from pyspark.sql import SparkSession
    except ImportError:
        SparkSession = None
    if SparkSession is not None:
        spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-ext01")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.ansi.enabled", "true")
            .getOrCreate()
        )
        try:
            spark.sparkContext.setLogLevel("ERROR")
            # 12-add: a+b repeated 12 times starting from a.
            terms = ["a"]
            for index in range(12):
                terms.append("b" if index % 2 == 0 else "a")
            expr = "+".join(terms)
            values_sql = ", ".join(
                f"(CAST({a if a is not None else 'NULL'} AS INT), CAST({b} AS INT))"
                for a, b in rows
            )
            spark.sql(
                "CREATE OR REPLACE TEMP VIEW ext01_input AS "
                f"SELECT * FROM VALUES {values_sql} AS t(a, b)"
            )
            collected = spark.sql(f"SELECT {expr} AS result FROM ext01_input").collect()
            spark_rows = [[row[0]] for row in collected]
            if spark_rows != expect:
                raise RuntimeError(f"EXT-01 Spark {spark_rows!r} != reference {expect!r}")
            spark_ok = True
        finally:
            spark.stop()
    return {"reference_ok": True, "kernel_ok": True, "spark_ok": spark_ok, "rows": len(rows)}


def main() -> int:
    kernels = {
        **MILESTONE_KERNELS,
        "add_chain_12": lambda: add_chain(12),
        "add_chain_20": lambda: add_chain(20),
        "nested_case": nested_case_arith,
        "add_chain_12_inner_fold": lambda: add_chain_with_constant_fold(12),
        "add_chain_50_inner_fold": lambda: add_chain_with_constant_fold(50),
        **DEAD_CASE_KERNELS,
    }
    only = os.environ.get("PROVE_KERNELS", "")
    names = [item.strip() for item in only.split(",") if item.strip()]
    if names:
        kernels = {name: kernels[name] for name in names if name in kernels}

    home = rattle_home()
    if home is None and not libraries_ready():
        print("Rattle toolchain is not ready; set RATTLE_HOME or RATTLE_ROOT to prove kernels.")
        return 2

    report: dict = {"kernels": {}, "dead_case": {}, "ext01": {}, "mutation": {}}
    started = time.perf_counter()
    work = Path(tempfile.mkdtemp(prefix="rattle-spark-prove-"))
    ok_all = True
    binaries: dict[str, Path] = {}

    try:
        for name, builder in kernels.items():
            pre = builder()
            expr = pre.outputs[0][1]
            print(f"proving {name} ops={op_count(expr)} with pre-opt root spec")
            try:
                if home is not None:
                    seconds, binary = prove_with_rattle_run(name, pre, home, work)
                else:
                    seconds, binary = prove_with_compile_project(name, pre)
            except Exception as exc:
                ok_all = False
                report["kernels"][name] = {
                    "ok": False,
                    "error": redact_host_paths(str(exc)[-4000:]),
                }
                if name in DEAD_CASE_KERNELS:
                    report["dead_case"][name] = {
                        "ok": False,
                        "error": redact_host_paths(str(exc)[-4000:]),
                    }
                print(f"   FAIL {exc}")
                print(str(exc)[-2000:])
                continue
            binaries[name] = binary
            rec = {
                "ok": True,
                "seconds": round(seconds, 3),
                "ops": op_count(expr),
                "helpers": sorted(plan_helpers(optimize(pre).project.outputs[0][1]).helper_indices),
            }
            report["kernels"][name] = rec
            if name in DEAD_CASE_KERNELS:
                report["dead_case"][name] = rec

        if "dead_false_overflow_else_12add" in binaries:
            print("== EXT-01 (a) proved combined kernel; (b) NULL/boundary/overflow")
            try:
                ext = ext01_spark_rows(
                    binaries["dead_false_overflow_else_12add"],
                    dead_false_overflow_else_12add(),
                )
                report["ext01"]["spark_rows"] = ext
                print(f"   kernel agrees with reference (spark_ok={ext['spark_ok']})")
            except Exception as exc:
                ok_all = False
                report["ext01"]["spark_rows"] = {
                    "ok": False,
                    "error": redact_host_paths(str(exc)[-4000:]),
                }
                print(f"   FAIL {exc}")

            print("== EXT-01 (c) mutate live helper; pre-opt root spec stays fixed")
            pre = dead_false_overflow_else_12add()
            optimized = optimize(pre)
            source, specs, proofs, invariants = contract_bundle(
                optimized.project, spec_project=pre
            )
            mutated = _mutate_first_helper(source)
            ok, log, seconds = run_theorem(
                optimized.project,
                source_text=mutated,
                work=HERE / ".rattle-cache" / "ext01-mutation",
                spec_project=pre,
            )
            report["ext01"]["mutation"] = {
                "rejected": not ok,
                "seconds": round(seconds, 3),
                "log_tail": redact_host_paths(log[-4000:]),
                "preopt_overflow_literal": "pos 2147483647" in specs,
            }
            print(
                f"   theorem {'rejected (good)' if not ok else 'ACCEPTED (bad)'} "
                f"in {seconds:.2f}s"
            )
            if ok:
                ok_all = False
            report["mutation"] = report["ext01"]["mutation"]
        elif not names or "dead_false_overflow_else_12add" in names:
            print("== EXT-01 skipped: dead_false_overflow_else_12add did not prove")
            ok_all = False

        print("== F-036 mutate live helper on 12-add with inner constant fold")
        pre = add_chain_with_constant_fold(12)
        optimized = optimize(pre)
        source, specs, proofs, invariants = contract_bundle(
            optimized.project, spec_project=pre
        )
        mutated = _mutate_first_helper(source)
        ok, log, seconds = run_theorem(
            optimized.project,
            source_text=mutated,
            work=HERE / ".rattle-cache" / "f036-mutation",
            spec_project=pre,
        )
        report["f036_mutation"] = {
            "rejected": not ok,
            "seconds": round(seconds, 3),
            "log_tail": redact_host_paths(log[-4000:]),
            "preopt_literals": "pos 1" in specs and "pos 2" in specs,
            "folded_impl": "3i32" in source,
        }
        print(
            f"   theorem {'rejected (good)' if not ok else 'ACCEPTED (bad)'} "
            f"in {seconds:.2f}s"
        )
        if ok:
            ok_all = False

        report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
        out = HERE / "experiments" / "follow_on" / "helpers-5op.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {out}")
        if ok_all:
            print("ok all requested kernels proved against pre-opt root specs")
            return 0
        print("FAIL some kernels or EXT-01 checks")
        return 1
    finally:
        if os.environ.get("PROVE_KEEP"):
            print(f"kept crate tree at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
