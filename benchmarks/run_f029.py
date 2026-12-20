"""F-029 before/after: Python unpack_values vs zero-copy run_arrow / run_numpy.

Times end-to-end harness calls (including decode wrap) on the Milestone 1
CASE kernel. The historical per-element ``unpack_values`` loop is kept here
as the "before" oracle so the drop is measured on this VM.

The ``.so`` is ``rattle link --unproved --image``. This is not a
``rattle verdict``.

Interleaved ``run_arrow`` / ``run_numpy`` trials, seed 12345, 200k and 1M
rows, periodic CASE nulls (i % 17 / i % 19).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from rattle_spark.abi import (
    ArrowHarness,
    bit_is_set,
    numpy_case_int32_buffers,
    unpack_values,
)
from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    VERDICT_UNPROVED_SO,
)
from rattle_spark.cache import KernelCache
from rattle_spark.compile import compile_library
from rattle_spark.kernels import milestone1_case_project
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType


def _unpack_values_python(dtype, nrows, valid, raw):
    out = []
    for i in range(nrows):
        if not bit_is_set(valid, i):
            out.append(None)
            continue
        value = raw[i]
        if dtype is DataType.BOOL:
            out.append(bool(value))
        else:
            out.append(int(value))
    return out


def _median(samples: list[float]) -> float:
    return statistics.median(samples) if samples else 0.0


def _arrow_table(arrays, masks):
    import pyarrow as pa

    nrows = int(len(arrays[0]))
    a_null = np.unpackbits(masks[0], bitorder="little")[:nrows] == 0
    b_null = np.unpackbits(masks[1], bitorder="little")[:nrows] == 0
    return pa.table(
        {
            "a": pa.array(arrays[0], mask=a_null),
            "b": pa.array(arrays[1], mask=b_null),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[200_000, 1_000_000])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()

    if not libraries_ready():
        raise SystemExit("Rattle toolchain is not ready. Set RATTLE_ROOT.")

    tmp = tempfile.TemporaryDirectory()
    cache = KernelCache(args.cache or Path(tmp.name))
    project = milestone1_case_project()
    lib = compile_library(project, cache=cache, proved=False)
    harness = ArrowHarness(lib.shared_object, project)
    if harness.proved or harness.verdict != VERDICT_UNPROVED_SO:
        raise SystemExit("refusing to time a harness that claims a verdict")

    rng = random.Random(args.seed)
    report = {
        "seed": args.seed,
        "repeats": args.repeats,
        "artifact": ARTIFACT_SHARED_LIBRARY,
        "proved": False,
        "verdict": VERDICT_UNPROVED_SO,
        "proof_boundary": PROOF_BOUNDARY_SO,
        "not_a_verdict": True,
        "describe": harness.describe(),
        "batches": [],
    }

    for nrows in args.rows:
        arrays, masks = numpy_case_int32_buffers(nrows)
        table = _arrow_table(arrays, masks)
        warm_np = harness.run_numpy(arrays, masks)
        warm_ar = harness.run_arrow(table)
        if not warm_np.ok or not warm_ar.ok:
            raise SystemExit(f"kernel failed status numpy={warm_np.status} arrow={warm_ar.status}")
        if warm_np.arrow.to_pylist()[:32] != warm_ar.arrow.to_pylist()[:32]:
            raise SystemExit("numpy/arrow disagreement on first 32 rows")

        # Historical Python unpack on the numpy output buffers.
        unpack_samples = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            _unpack_values_python(
                DataType.INT32, nrows, warm_np.numpy_valid.tobytes(), warm_np.numpy_values
            )
            unpack_samples.append(time.perf_counter() - started)

        vectorized_samples = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            unpack_values(DataType.INT32, nrows, warm_np.numpy_valid, warm_np.numpy_values)
            vectorized_samples.append(time.perf_counter() - started)

        numpy_e2e = []
        numpy_kernel = []
        arrow_e2e = []
        arrow_kernel = []
        order = ["numpy", "arrow"] * args.repeats
        rng.shuffle(order)
        for which in order[: args.repeats * 2]:
            if which == "numpy":
                started = time.perf_counter()
                result = harness.run_numpy(arrays, masks)
                numpy_e2e.append(time.perf_counter() - started)
                numpy_kernel.append(result.seconds)
                if result.arrow is None:
                    raise SystemExit("run_numpy did not attach a zero-copy Arrow array")
            else:
                started = time.perf_counter()
                result = harness.run_arrow(table)
                arrow_e2e.append(time.perf_counter() - started)
                arrow_kernel.append(result.seconds)
                if result.arrow is None:
                    raise SystemExit("run_arrow did not attach a zero-copy Arrow array")

        batch = {
            "rows": nrows,
            "python_unpack_seconds": unpack_samples,
            "python_unpack_median": _median(unpack_samples),
            "vectorized_unpack_seconds": vectorized_samples,
            "vectorized_unpack_median": _median(vectorized_samples),
            "run_numpy_e2e_seconds": numpy_e2e,
            "run_numpy_e2e_median": _median(numpy_e2e),
            "run_numpy_kernel_median": _median(numpy_kernel),
            "run_arrow_e2e_seconds": arrow_e2e,
            "run_arrow_e2e_median": _median(arrow_e2e),
            "run_arrow_kernel_median": _median(arrow_kernel),
        }
        report["batches"].append(batch)
        print(
            f"{nrows} rows: python_unpack={batch['python_unpack_median']*1000:.3f}ms "
            f"numpy_e2e={batch['run_numpy_e2e_median']*1000:.3f}ms "
            f"arrow_e2e={batch['run_arrow_e2e_median']*1000:.3f}ms "
            f"kernel={batch['run_numpy_kernel_median']*1000:.3f}ms "
            f"verdict={VERDICT_UNPROVED_SO}",
            flush=True,
        )

    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "f029.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    tmp.cleanup()


if __name__ == "__main__":
    main()
