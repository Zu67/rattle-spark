#!/usr/bin/env python3
"""Prove Milestone 1 kernels against pre-optimization specs.

Uses `rattle-run --proved --release` when a rattleup tree is present
(RATTLE_HOME, ~/.rattle, or /tmp/rattleup/rattle-x86_64-linux). Otherwise
falls back to `compile_project(..., proved=True)` if RATTLE_ROOT is set.

Specs are generated from the IR before optimizer rewrites. This does not
run row-count benchmarks.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rattle_spark.compile import compile_project, contract_bundle
from rattle_spark.ir import And, Arith, Column, Or, Project
from rattle_spark.milestone import case_ir
from rattle_spark.optimize import optimize
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, Field, OverflowMode


def _bool_project(op) -> Project:
    a = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
    expr = op(dtype=DataType.BOOL, nullable=True, left=a, right=b)
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def _int_add(dtype: DataType, mode: OverflowMode) -> Project:
    a = Column(dtype=dtype, nullable=True, name="a", index=0)
    b = Column(dtype=dtype, nullable=True, name="b", index=1)
    expr = Arith(dtype=dtype, nullable=True, op="add", left=a, right=b, overflow=mode)
    return Project(
        (Field("a", dtype, True), Field("b", dtype, True)),
        (("result", expr),),
        mode,
    )


KERNELS = (
    ("case", case_ir()),
    ("bool-and", _bool_project(And)),
    ("bool-or", _bool_project(Or)),
    ("int32-ansi-add", _int_add(DataType.INT32, OverflowMode.ANSI)),
    ("int64-ansi-add", _int_add(DataType.INT64, OverflowMode.ANSI)),
    ("int64-legacy-add", _int_add(DataType.INT64, OverflowMode.LEGACY)),
)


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


def prove_with_rattle_run(name: str, pre: Project, home: Path, work: Path) -> float:
    optimized = optimize(pre)
    source, specs, proofs, invariants = contract_bundle(optimized.project, spec_project=pre)
    crate = work / name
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
    return elapsed


def prove_with_compile_project(name: str, pre: Project) -> float:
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
    return elapsed


def main() -> int:
    only = os.environ.get("PROVE_KERNELS", "")
    names = [item.strip() for item in only.split(",") if item.strip()]
    kernels = KERNELS if not names else tuple(item for item in KERNELS if item[0] in names)
    home = rattle_home()
    if home is None and not libraries_ready():
        print("Rattle toolchain is not ready; set RATTLE_HOME or RATTLE_ROOT to prove kernels.")
        return 2
    work = Path(tempfile.mkdtemp(prefix="rattle-spark-prove-"))
    try:
        for name, pre in kernels:
            print(f"proving {name} with pre-opt specs")
            if home is not None:
                prove_with_rattle_run(name, pre, home, work)
            else:
                prove_with_compile_project(name, pre)
        print("ok all requested Milestone 1 kernels proved against pre-opt specs")
        return 0
    finally:
        # Keep the crate tree for inspection when PROVE_KEEP is set.
        if os.environ.get("PROVE_KEEP"):
            print(f"kept crate tree at {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
