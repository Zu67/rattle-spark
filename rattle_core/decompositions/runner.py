"""CLI / benchmark runner for verified Python & SQL decompositions.

Compares CPython (Python workloads) and the IR evaluator (SQL) against a
``rattle verdict -O3`` static-PIE when Rattle is present. Unproved ``.so``
timings are never substituted. When Rattle is absent, numbers are labeled
``PROXY`` (IR evaluator / CPython only).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

from rattle_core.codec import decode_output, encode_input
from rattle_core.decompositions.domain import (
    DomainResult,
    Outcome,
    Witness,
    capture,
    require_equivalent,
    require_rejected,
    sample_rows,
    union_rows,
)
from rattle_core.decompositions.engine import Decomposition, decompose
from rattle_core.decompositions.negative import NEGATIVE_CASES
from rattle_core.decompositions.packages import (
    ProofPackage,
    emit_package,
    prove_package,
    rattle_available,
    write_package,
)
from rattle_core.decompositions.workloads import (
    CROSS_WORKLOADS,
    PYTHON_WORKLOADS,
    SQL_WORKLOADS,
    DecompWorkload,
    compile_cross,
    compile_python_workload,
    compile_sql_workload,
)
from rattle_core.evaluate import eval_project
from rattle_core.frontends.native import tool_status
from rattle_core.ir import ir_equivalent
from rattle_core.types import DataType, SqlValue, fits_int


@dataclass
class WorkloadReport:
    name: str
    language: str
    proof_class: str
    applied: list[str]
    helper_count: int
    orig_ops: int
    decomp_ops: int
    domain: dict[str, Any]
    dialect_ok: bool
    rattle: str
    notes: list[str] = field(default_factory=list)
    timings: dict[str, Any] = field(default_factory=dict)


def cpython_call(source: str, func: str, args: tuple[int, ...]) -> object:
    """Run the Python source in CPython. This is arbitrary-precision ``int``."""
    ns: dict[str, Any] = {}
    exec(source, ns)
    return ns[func](*args)


def python_func_name(source: str) -> str:
    import ast

    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            return node.name
    raise ValueError("no function in Python source")


def proxy_eval_seconds(project, rows: Sequence[Sequence[SqlValue]], repeats: int = 5) -> dict:
    """IR-evaluator wall time. Always labeled PROXY — not a rattle verdict."""
    from rattle_core.types import OverflowError_

    payload_rows = list(rows)
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        try:
            eval_project(project, payload_rows)
        except OverflowError_:
            pass
        samples.append(time.perf_counter() - started)
    samples.sort()
    return {
        "label": "PROXY-ir-evaluator",
        "repeats": repeats,
        "median_s": samples[len(samples) // 2],
        "rows": len(payload_rows),
        "not_a_verdict": True,
    }


def _non_overflow_rows(project, rows: Sequence[Sequence[SqlValue]]) -> list[tuple[SqlValue, ...]]:
    live: list[tuple[SqlValue, ...]] = []
    for row in rows:
        if capture(project, row).kind != "overflow":
            live.append(tuple(row))
    return live


def verified_oneshot_seconds(binary: Path, project, rows: Sequence[Sequence[SqlValue]]) -> dict:
    """Time a ``rattle verdict -O3`` static-PIE. Refuses unproved ``.so`` files.

    The small sample-row run is a **smoke check**, not a throughput benchmark:
    it is tagged ``smoke_check=True``. Exit code must be 0 and the decoded
    ``.rso1`` must match ``eval_project(orig)`` bit-for-bit on every
    non-overflow row.
    """
    from rattle_spark.verified_exec import require_verified_pie, run_fileio_oneshot

    pie = require_verified_pie(binary)
    live = _non_overflow_rows(project, rows)
    if not live:
        return {
            "label": "verified-pie-rattle-verdict-O3",
            "sha256": pie.sha256,
            "exit": None,
            "seconds": None,
            "rows": 0,
            "not_a_verdict": False,
            "artifact": pie.artifact,
            "smoke_check": True,
            "parity": "skipped-all-overflow",
        }
    expected = eval_project(project, live)
    expected_col = [row[0] for row in expected]
    columns = list(zip(*live))
    payload = encode_input(project.inputs, columns)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.rsk1"
        dst = Path(tmp) / "out.rso1"
        code, encoded, elapsed = run_fileio_oneshot(pie.binary, src, dst, payload)
    if code != 0:
        raise AssertionError(
            f"verified PIE smoke exited {code} (expected 0) sha256={pie.sha256}"
        )
    status, _dtype, values = decode_output(encoded)
    if status != 0:
        raise AssertionError(
            f"verified PIE smoke RSO1 status={status} on non-overflow rows"
        )
    if list(values) != expected_col:
        raise AssertionError(
            "verified PIE smoke .rso1 is not bit-identical to eval_project(orig) "
            f"on {len(live)} non-overflow rows"
        )
    return {
        "label": "verified-pie-rattle-verdict-O3",
        "sha256": pie.sha256,
        "exit": code,
        "seconds": elapsed,
        "rows": len(live),
        "not_a_verdict": False,
        "artifact": pie.artifact,
        "smoke_check": True,
        "parity": "bit-identical-vs-eval_project(orig)",
        "compared_rows": len(live),
    }


def compare_cpython(workload: DecompWorkload, decomp: Decomposition) -> DomainResult:
    """When IR succeeds, CPython must match. Overflow in IR is allowed to diverge."""
    assert workload.python
    func = python_func_name(workload.python)
    rows = workload.rows or tuple(sample_rows(decomp.orig, cap=256))
    dtype = decomp.orig.outputs[0][1].dtype
    for row in rows:
        if any(v is None for v in row):
            continue
        ir = capture(decomp.decomp, row)
        py = cpython_call(workload.python, func, tuple(int(v) for v in row))  # type: ignore[arg-type]
        if ir.kind == "overflow":
            continue
        if ir.kind == "null":
            raise AssertionError(f"Python IR returned NULL on {row}")
        if ir.value != py:
            # CPython matched a different width; still a bug if both in-range.
            if isinstance(py, int) and dtype in (DataType.INT32, DataType.INT64):
                if not fits_int(py, dtype):
                    continue
            return DomainResult(
                False,
                len(rows),
                Witness(tuple(row), ir, Outcome("value", py), "cpython!=ir"),
            )
    return DomainResult(True, len(rows))


def run_workload(
    workload: DecompWorkload,
    language: str,
    *,
    out_dir: Path | None = None,
    prove: bool = False,
    verdict: bool = False,
) -> tuple[Decomposition, ProofPackage, WorkloadReport]:
    if language == "python":
        front = compile_python_workload(workload)
    elif language == "sql":
        front = compile_sql_workload(workload)
    else:
        raise ValueError(language)
    decomp = decompose(front.project, name=f"{workload.name}.{language}", language=language)
    domain_check_rows = union_rows(decomp.orig, workload.rows or None)
    domain = require_equivalent(decomp.orig, decomp.decomp, rows=domain_check_rows)
    package = emit_package(decomp)
    if not package.dialect.ok:
        raise ValueError(f"{decomp.name} dialect: {package.dialect.missing}")
    dest = None
    if out_dir is not None:
        dest = Path(out_dir) / decomp.name
        write_package(package, dest)
    domain_rows = list(workload.rows) if workload.rows else sample_rows(decomp.orig, cap=64)
    rattle_label = "absent-PROXY"
    timings: dict[str, Any] = {
        "orig": proxy_eval_seconds(decomp.orig, domain_rows),
        "decomp": proxy_eval_seconds(decomp.decomp, domain_rows),
    }
    if rattle_available():
        rattle_label = "present"
        if prove or verdict:
            package = prove_package(decomp, work=dest, verdict=verdict)
            rattle_label = "verdict-O3" if package.verdict_claimed else "theorem"
            if package.verified_pie is not None:
                timings["verified_pie"] = verified_oneshot_seconds(
                    package.verified_pie, decomp.orig, domain_rows
                )
    else:
        package.notes.append("PROXY: IR evaluator only; not a rattle verdict -O3 number")
    report = WorkloadReport(
        name=decomp.name,
        language=language,
        proof_class=decomp.proof_class,
        applied=list(decomp.applied),
        helper_count=decomp.helper_count,
        orig_ops=package.orig_ops,
        decomp_ops=package.decomp_ops,
        domain={"equivalent": domain.equivalent, "samples": domain.samples},
        dialect_ok=package.dialect.ok,
        rattle=rattle_label,
        notes=list(package.notes),
        timings=timings,
    )
    return decomp, package, report


def run_suite(
    *,
    out_dir: Path | None = None,
    prove: bool = False,
    verdict: bool = False,
) -> dict[str, Any]:
    tools = tool_status()
    reports: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    cross: list[dict[str, Any]] = []

    for workload in PYTHON_WORKLOADS:
        _decomp, _pkg, report = run_workload(
            workload, "python", out_dir=out_dir, prove=prove, verdict=verdict
        )
        reports.append(report.__dict__)
        if workload.python:
            py_ok = compare_cpython(workload, _decomp)
            reports[-1]["cpython"] = {"equivalent": py_ok.equivalent, "samples": py_ok.samples}

    for workload in SQL_WORKLOADS:
        _decomp, _pkg, report = run_workload(
            workload, "sql", out_dir=out_dir, prove=prove, verdict=verdict
        )
        reports.append(report.__dict__)

    for workload in CROSS_WORKLOADS:
        pair = compile_cross(workload)
        same = ir_equivalent(pair["python"].project, pair["sql"].project)
        py_d = decompose(pair["python"].project, name=f"{workload.name}.python", language="python")
        sql_d = decompose(pair["sql"].project, name=f"{workload.name}.sql", language="sql")
        require_equivalent(py_d.orig, py_d.decomp)
        require_equivalent(sql_d.orig, sql_d.decomp)
        # After overflow-mode canonicalization, Python CHECKED ≡ SQL ANSI.
        cross.append(
            {
                "name": workload.name,
                "ir_equivalent": same,
                "python_proof_class": py_d.proof_class,
                "sql_proof_class": sql_d.proof_class,
            }
        )
        if not same:
            raise AssertionError(
                f"cross-language IR mismatch on {workload.name}: "
                f"python={pair['python'].project.canonical()} "
                f"sql={pair['sql'].project.canonical()}"
            )

    for case in NEGATIVE_CASES:
        witness = require_rejected(case.orig, case.unsound)
        negatives.append(
            {
                "name": case.name,
                "reason": case.reason,
                "rejected": True,
                "witness_row": list(witness.row),
                "orig": {"kind": witness.orig.kind, "value": witness.orig.value},
                "unsound": {"kind": witness.decomp.kind, "value": witness.decomp.value},
            }
        )

    summary = {
        "tools": {k: (v if isinstance(v, (str, int, bool, type(None))) else str(v)) for k, v in tools.items()},
        "rattle_available": rattle_available(),
        "workloads": reports,
        "cross_language": cross,
        "negatives_rejected": negatives,
        "honesty": (
            "PROXY numbers are IR-evaluator / CPython wall times. "
            "Verified executable numbers require rattle verdict -O3. "
            "Unproved .so timings are never reported here."
        ),
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verified Python/SQL decompositions: emit orig==decomp Rattle "
            "packages, reject unsound rewrites, optionally run rattle verdict -O3"
        )
    )
    parser.add_argument("--out", type=Path, default=None, help="write .rt/.antt packages here")
    parser.add_argument(
        "--prove",
        action="store_true",
        help="run rattle theorem when RATTLE_BIN is set (no-op text-only otherwise)",
    )
    parser.add_argument(
        "--verdict",
        action="store_true",
        help="run rattle verdict -O3 when Rattle is present; refuse unproved .so",
    )
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)
    prove = args.prove or args.verdict
    # On a Rattle box, prove by default so live runs do not skip.
    if rattle_available() and not args.prove and not args.verdict:
        prove = True
    started = time.perf_counter()
    summary = run_suite(out_dir=args.out, prove=prove, verdict=args.verdict)
    summary["elapsed_s"] = round(time.perf_counter() - started, 4)
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"rattle: {summary['rattle_available']}")
        print(f"workloads: {len(summary['workloads'])}")
        for row in summary["workloads"]:
            print(
                f"  {row['name']}: class={row['proof_class']} "
                f"ops {row['orig_ops']}→{row['decomp_ops']} "
                f"helpers={row['helper_count']} rattle={row['rattle']} "
                f"domain={row['domain']['samples']}"
            )
        print(f"cross-language pairs: {len(summary['cross_language'])} (all IR-equivalent)")
        print(f"negatives rejected: {len(summary['negatives_rejected'])}")
        for row in summary["negatives_rejected"]:
            print(f"  REJECT {row['name']}: {row['reason']}")
        print(summary["honesty"])
        print(f"elapsed {summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
