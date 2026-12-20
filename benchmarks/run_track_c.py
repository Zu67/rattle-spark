"""Track C sanity: fixture reuse vs Python RSK1 encode, plus in-process C-ABI.

This is a short measurement, not a multi-minute sweep.

Times reported:

- ``python_rsk1_encode``: the serialization tax (encode_input of 200k rows).
- ``fixture_reuse``: reading the cached RSK1 bytes, no re-encode.
- ``inprocess_compute``: ctypes call into an unproved ``.so`` on NumPy buffers.
  This path is ``rattle link --unproved --image``. It is not a ``rattle verdict``.
- ``file_kernel_unproved_pie``: subprocess static-PIE on the cached RSK1 file.
  Still unproved unless ``--proved-pie`` is passed.

Optional ``--proved-pie`` runs one ``rattle verdict -O3`` compile of the CASE
static-PIE to confirm that path still exists. It is never applied to the ``.so``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from rattle_spark.abi import ArrowHarness, numpy_case_int32_buffers
from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_PIE,
    PROOF_BOUNDARY_SO,
    VERDICT_UNPROVED_SO,
    describe_artifact,
)
from rattle_spark.cache import KernelCache
from rattle_spark.codec import encode_input
from rattle_spark.compile import compile_library, compile_project
from rattle_spark.fixtures import FixtureCache, case_int32_columns, case_int32_fields, case_int32_fixture
from rattle_spark.kernels import milestone1_case_project
from rattle_spark.toolchain import libraries_ready


def _median(samples: list[float]) -> float:
    return statistics.median(samples) if samples else 0.0


def _time_repeats(fn, repeats: int) -> list[float]:
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--proved-pie", action="store_true", help="also compile the CASE static-PIE with rattle verdict -O3")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()

    if not libraries_ready():
        raise SystemExit("Rattle toolchain is not ready. Set RATTLE_ROOT and build library interfaces.")

    here = Path(__file__).resolve().parent
    out_dir = here / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.TemporaryDirectory()
    cache_root = args.cache or Path(tmp.name)
    kernel_cache = KernelCache(cache_root / "kernels")
    fixture_cache = FixtureCache(cache_root / "fixtures")
    fields = case_int32_fields()
    project = milestone1_case_project()
    rows = args.rows
    repeats = args.repeats

    # --- Python serialization tax, then fixture reuse ---
    columns = None

    def encode_once() -> bytes:
        nonlocal columns
        if columns is None:
            columns = case_int32_columns(rows)
        return encode_input(fields, columns)

    encode_samples = _time_repeats(encode_once, 1)
    # Force a miss then a hit on the fixture cache.
    miss = case_int32_fixture(fixture_cache, rows)
    if miss.cache_hit:
        # The builder still ran if the file was missing; if a prior run filled
        # the cache, drop it so this process reports a true miss/hit pair.
        miss.path.unlink()
        miss = case_int32_fixture(fixture_cache, rows)
    hit_samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        hit = case_int32_fixture(fixture_cache, rows)
        hit_samples.append(time.perf_counter() - started)
        if not hit.cache_hit:
            raise SystemExit("fixture cache missed on reuse")
        if hit.payload != miss.payload:
            raise SystemExit("fixture cache returned different bytes")

    # --- Unproved .so in-process compute ---
    lib = compile_library(project, cache=kernel_cache, proved=False)
    harness = ArrowHarness(lib.shared_object, project)
    arrays, masks = numpy_case_int32_buffers(rows)
    # Warmup so the first ctypes call is not the only sample.
    warm = harness.run_numpy(arrays, masks)
    if not warm.ok:
        raise SystemExit(f"in-process CASE kernel failed status={warm.status}")
    compute_samples = []
    for _ in range(repeats):
        result = harness.run_numpy(arrays, masks)
        compute_samples.append(result.seconds)
        if result.status != warm.status:
            raise SystemExit("in-process result changed across repeats")

    # Spot-check a few rows against the reference evaluator on a tiny slice.
    from rattle_spark.abi import reference_values

    tiny_a = [None if i % 17 == 0 else i % 250 for i in range(32)]
    tiny_b = [None if i % 19 == 0 else i % 80 for i in range(32)]
    tiny = harness.run_columns([tiny_a, tiny_b])
    if tiny.values != reference_values(project, [tiny_a, tiny_b]):
        raise SystemExit("in-process CASE kernel diverged from the reference evaluator")

    # --- File kernel on the cached fixture (unproved static-PIE) ---
    pie = compile_project(project, cache=kernel_cache, proved=False)
    file_samples = []
    with tempfile.TemporaryDirectory() as run_tmp:
        src = Path(run_tmp) / "in.bin"
        dst = Path(run_tmp) / "out.bin"
        src.write_bytes(hit.payload)
        for _ in range(repeats):
            started = time.perf_counter()
            subprocess.run([str(pie.binary), str(src), str(dst)], check=True)
            file_samples.append(time.perf_counter() - started)

    proved_pie = None
    if args.proved_pie:
        started = time.perf_counter()
        proved = compile_project(project, cache=kernel_cache, proved=True)
        elapsed = time.perf_counter() - started
        if not proved.proved:
            raise SystemExit(f"proved static-PIE failed: verdict={proved.verdict}")
        kind = subprocess.run(["file", str(proved.binary)], capture_output=True, text=True).stdout.strip()
        proved_pie = {
            "compile_seconds": elapsed,
            "verdict": proved.verdict,
            "proof_boundary": PROOF_BOUNDARY_PIE,
            "file": kind,
            "proved": True,
        }

    encode_median = miss.encode_seconds if miss.encode_seconds else encode_samples[0]
    compute_median = _median(compute_samples)
    report = {
        "rows": rows,
        "repeats": repeats,
        "python_rsk1_encode_seconds": miss.encode_seconds or encode_samples[0],
        "python_rsk1_encode_repeats": encode_samples,
        "fixture_reuse_seconds": hit_samples,
        "fixture_reuse_median": _median(hit_samples),
        "serialization_tax_removed": compute_median < encode_median / 5,
        "inprocess": {
            "artifact": ARTIFACT_SHARED_LIBRARY,
            "proved": False,
            "verdict": VERDICT_UNPROVED_SO,
            "proof_boundary": PROOF_BOUNDARY_SO,
            "describe": harness.describe(),
            "compile_seconds": lib.compile_seconds,
            "warmup_seconds": warm.seconds,
            "compute_seconds": compute_samples,
            "compute_median": compute_median,
            "not_a_verdict": True,
        },
        "file_kernel_unproved_pie": {
            "artifact": "static-pie",
            "proved": False,
            "verdict": pie.verdict,
            "seconds": file_samples,
            "median": _median(file_samples),
        },
        "proved_static_pie": proved_pie,
        "describe_so": describe_artifact(
            proved=False, kind=ARTIFACT_SHARED_LIBRARY, verdict=VERDICT_UNPROVED_SO
        ),
    }
    (out_dir / "track_c.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    tmp.cleanup()


if __name__ == "__main__":
    main()
