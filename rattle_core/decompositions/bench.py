"""100k / 1M-row verified-PIE batch benchmark harness.

Times only a ``rattle verdict -O3`` static-PIE (via ``compile_project(proved=True)``
+ ``require_verified_pie``). Unproved ``.so`` timings are never reported. When
``RATTLE_BIN`` is unset the harness still builds deterministic rows, runs the
CPython / IR-evaluator baselines, and records ``verdict_claimed=False``.

Timing boundaries:
  * CPython row loop — host Python calling the workload function once per row
    (``cpython-row-loop``). Not a verdict.
  * Verified PIE one-shot — ``run_fileio_oneshot`` (F-109): input write + stale
    unlink before ``t0``; subprocess + readback inside ``[t0, t1]``; RSO1
    validate/decode after ``t1``.
  * Verified PIE persistent FIFO ``--worker`` — ``VerifiedWorker`` (F-110):
    ``ipc_s = t1 - t0``; ``decode_s`` is reported separately. Row-list
    ``encode_input`` is printed next to ``worker_total(ipc+dec)``.
  * Columnar NumPy worker — ``encode_input_numpy`` → FIFO →
    ``decode_output_numpy`` (``columnar_encode_s`` / ``columnar_ipc_s`` /
    ``columnar_decode_s`` / ``columnar_total_s``). ``columnar_total`` is
    end-to-end for callers already holding columnar NumPy/Arrow arrays,
    not Python row lists; ``rows_to_numpy_s`` records that conversion.
  * Vectorized NumPy IR baseline (``numpy_vectorized_s``) — columnar vs
    columnar, exact ANSI checked-overflow + 3-valued NULL, SHA-256 vs
    ``eval_project``. Not a verdict.
  * Optional PySpark SQL (``--spark``) — not a verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from rattle_core.codec import (
    decode_output,
    decode_output_numpy,
    encode_input,
    encode_input_numpy,
    encode_output,
    numpy_available,
)
from rattle_core.decompositions.engine import Decomposition, decompose
from rattle_core.decompositions.packages import rattle_available
from rattle_core.decompositions.runner import python_func_name
from rattle_core.decompositions.workloads import (
    DecompWorkload,
    compile_python_workload,
    compile_sql_workload,
    parse_workload_ref,
)
from rattle_core.evaluate import eval_project
from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    Cast,
    CastNull,
    Column,
    Compare,
    Expr,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    Or,
    Project,
)
from rattle_core.types import DataType, OverflowError_, SqlValue, fits_int, wrap_int
from rattle_spark.verified_exec import (
    ONESHOT_TIMING_BOUNDARY,
    VerifiedWorker,
    require_verified_pie,
    run_fileio_oneshot,
    validate_rso1_reply,
)

BENCH_SEED = 12345

DEFAULT_BENCH_WORKLOADS: tuple[str, ...] = (
    "pricing.python",
    "deep_case.python",
    "tax_bracket.python",
    "pricing.sql",
    "deep_case.sql",
    "tax_bracket.sql",
)

HONESTY = (
    "PROXY / cpython-row-loop / pyspark-sql / numpy_vectorized numbers are not "
    "a rattle verdict. cpython-row-loop is an interpreted Python baseline "
    "(not a verdict). numpy_vectorized_s is a columnar NumPy IR baseline with "
    "exact ANSI checked-overflow and 3-valued NULL (not a verdict). "
    "columnar_total (encode+ipc+decode) is end-to-end for callers already "
    "holding columnar NumPy/Arrow arrays, not Python row lists; "
    "rows_to_numpy_s is that conversion and is recorded separately. "
    "Verified PIE numbers require RATTLE_BIN and rattle verdict -O3. "
    "Unproved .so timings are never reported."
)


@dataclass
class BenchWorkload:
    ref: str
    workload: DecompWorkload
    language: str
    decomp: Decomposition


def generate_bench_rows(
    project: Project,
    nrows: int,
    *,
    seed: int = BENCH_SEED,
) -> list[tuple[SqlValue, ...]]:
    """Deterministic in-range rows so ANSI/CHECKED overflow does not fire.

    Magnitudes stay small enough for ``tax_bracket`` / ``clamped_kpi`` doubling.
    Nullable columns insert ``None`` on a sparse cadence (same 17-stride as
    Phase 3); non-nullable Python workloads never see NULL (F-097).
    """
    rows: list[tuple[SqlValue, ...]] = []
    for i in range(nrows):
        row: list[SqlValue] = []
        for j, field in enumerate(project.inputs):
            if field.nullable and nrows >= 8 and i % 17 == 0:
                row.append(None)
                continue
            if field.dtype is DataType.BOOL:
                row.append(bool((i + seed + j) & 1))
            elif field.dtype is DataType.INT64:
                row.append(((i + seed + j * 19) % 200) - 50)
            else:
                row.append(((i + seed + j * 13) % 80) - 10)
        rows.append(tuple(row))
    return rows


def rows_to_columns(
    project: Project, rows: Sequence[Sequence[SqlValue]]
) -> list[tuple[SqlValue, ...]]:
    if not rows:
        return [() for _ in project.inputs]
    return [tuple(col) for col in zip(*rows)]


def rows_to_numpy(project: Project, rows: Sequence[Sequence[SqlValue]]):
    """Columnar NumPy values + NULL masks for ``encode_input_numpy``."""
    np = __import__("numpy")
    columns = rows_to_columns(project, rows)
    arrays = []
    masks = []
    for field, column in zip(project.inputs, columns):
        nulls = np.array([v is None for v in column], dtype=np.bool_)
        if field.dtype is DataType.BOOL:
            values = np.zeros(len(column), dtype=np.bool_)
            for i, value in enumerate(column):
                if value is not None:
                    values[i] = bool(value)
        elif field.dtype is DataType.INT64:
            values = np.zeros(len(column), dtype=np.dtype("<i8"))
            for i, value in enumerate(column):
                if value is not None:
                    values[i] = int(value)
        else:
            values = np.zeros(len(column), dtype=np.dtype("<i4"))
            for i, value in enumerate(column):
                if value is not None:
                    values[i] = int(value)
        arrays.append(values)
        masks.append(nulls)
    return arrays, masks


def eval_project_numpy(project: Project, arrays, masks):
    """Columnar NumPy IR eval with ANSI checked-overflow and 3-valued NULL.

    Short-circuits AND/OR/CASE and F-046 (NULL left skips the right child)
    on an active-row mask so untaken overflowing branches are not evaluated.
    Raises ``OverflowError_`` if any live row traps. Not a rattle verdict.
    """
    if not numpy_available():
        raise ImportError("eval_project_numpy requires numpy")
    np = __import__("numpy")
    nrows = int(len(arrays[0])) if arrays else 0
    active = np.ones(nrows, dtype=np.bool_)
    expr = project.outputs[0][1]
    return _eval_numpy(np, expr, arrays, masks, active)


def _eval_numpy(np, expr: Expr, arrays, masks, active):
    n = int(active.shape[0])
    if isinstance(expr, Column):
        return arrays[expr.index], masks[expr.index]
    if isinstance(expr, Literal):
        nulls = np.zeros(n, dtype=np.bool_)
        if expr.value is None:
            nulls[:] = True
            if expr.dtype is DataType.BOOL:
                values = np.zeros(n, dtype=np.bool_)
            else:
                values = np.zeros(n, dtype=np.int64)
            return values, nulls
        if expr.dtype is DataType.BOOL:
            values = np.full(n, bool(expr.value), dtype=np.bool_)
        else:
            values = np.full(n, int(expr.value), dtype=np.int64)
        return values, nulls
    if isinstance(expr, CastNull):
        nulls = np.ones(n, dtype=np.bool_)
        values = np.zeros(n, dtype=np.bool_ if expr.dtype is DataType.BOOL else np.int64)
        return values, nulls
    if isinstance(expr, Cast):
        child_v, child_n = _eval_numpy(np, expr.child, arrays, masks, active)
        if expr.dtype is DataType.BOOL or expr.child.dtype is DataType.BOOL:
            raise TypeError("boolean casts are outside Milestone 1")
        live = active & ~child_n
        out = np.zeros(n, dtype=np.int64)
        if live.any():
            py = [int(v) for v in child_v[live].tolist()]
            if expr.dtype is expr.child.dtype or expr.dtype is DataType.INT64:
                out[live] = py
            elif expr.overflow.wraps:
                out[live] = [wrap_int(v, expr.dtype) for v in py]
            else:
                for value in py:
                    if not fits_int(value, expr.dtype):
                        raise OverflowError_(f"{expr.dtype.value} cast overflow")
                out[live] = py
        return out, child_n
    if isinstance(expr, IsNull):
        _child_v, child_n = _eval_numpy(np, expr.child, arrays, masks, active)
        return child_n.copy(), np.zeros(n, dtype=np.bool_)
    if isinstance(expr, IsNotNull):
        _child_v, child_n = _eval_numpy(np, expr.child, arrays, masks, active)
        return (~child_n), np.zeros(n, dtype=np.bool_)
    if isinstance(expr, Not):
        child_v, child_n = _eval_numpy(np, expr.child, arrays, masks, active)
        return (~child_v.astype(np.bool_)), child_n
    if isinstance(expr, And):
        left_v, left_n = _eval_numpy(np, expr.left, arrays, masks, active)
        left_false = active & ~left_n & ~left_v.astype(np.bool_)
        right_active = active & ~left_false
        right_v, right_n = _eval_numpy(np, expr.right, arrays, masks, right_active)
        right_false = right_active & ~right_n & ~right_v.astype(np.bool_)
        both_true = (
            active
            & ~left_n
            & left_v.astype(np.bool_)
            & ~right_n
            & right_v.astype(np.bool_)
        )
        out = np.zeros(n, dtype=np.bool_)
        out[both_true] = True
        nulls = active & ~left_false & ~right_false & ~both_true
        return out, nulls
    if isinstance(expr, Or):
        left_v, left_n = _eval_numpy(np, expr.left, arrays, masks, active)
        left_true = active & ~left_n & left_v.astype(np.bool_)
        right_active = active & ~left_true
        right_v, right_n = _eval_numpy(np, expr.right, arrays, masks, right_active)
        right_true = right_active & ~right_n & right_v.astype(np.bool_)
        both_false = (
            active
            & ~left_n
            & ~left_v.astype(np.bool_)
            & ~right_n
            & ~right_v.astype(np.bool_)
        )
        out = np.zeros(n, dtype=np.bool_)
        out[left_true | right_true] = True
        nulls = active & ~left_true & ~right_true & ~both_false
        return out, nulls
    if isinstance(expr, Compare):
        left_v, left_n = _eval_numpy(np, expr.left, arrays, masks, active)
        right_active = active & ~left_n
        right_v, right_n = _eval_numpy(np, expr.right, arrays, masks, right_active)
        nulls = left_n | right_n
        live = active & ~nulls
        out = np.zeros(n, dtype=np.bool_)
        if live.any():
            lv = left_v[live]
            rv = right_v[live]
            if expr.op == "eq":
                out[live] = lv == rv
            elif expr.op == "neq":
                out[live] = lv != rv
            elif expr.op == "lt":
                out[live] = lv < rv
            elif expr.op == "le":
                out[live] = lv <= rv
            elif expr.op == "gt":
                out[live] = lv > rv
            elif expr.op == "ge":
                out[live] = lv >= rv
            else:
                raise ValueError(expr.op)
        return out, nulls
    if isinstance(expr, Arith):
        left_v, left_n = _eval_numpy(np, expr.left, arrays, masks, active)
        right_active = active & ~left_n
        right_v, right_n = _eval_numpy(np, expr.right, arrays, masks, right_active)
        nulls = left_n | right_n
        live = active & ~nulls
        out = np.zeros(n, dtype=np.int64)
        if live.any():
            lv = np.array(left_v[live].tolist(), dtype=object)
            rv = np.array(right_v[live].tolist(), dtype=object)
            if expr.op == "add":
                raw = lv + rv
            elif expr.op == "sub":
                raw = lv - rv
            elif expr.op == "mul":
                raw = lv * rv
            else:
                raise ValueError(expr.op)
            py = [int(v) for v in raw.tolist()]
            if expr.overflow.wraps:
                out[live] = [wrap_int(v, expr.dtype) for v in py]
            else:
                for value in py:
                    if not fits_int(value, expr.dtype):
                        raise OverflowError_(f"{expr.dtype.value} {expr.op} overflow")
                out[live] = py
        return out, nulls
    if isinstance(expr, CaseWhen):
        taken = np.zeros(n, dtype=np.bool_)
        out_nulls = np.ones(n, dtype=np.bool_)
        if expr.dtype is DataType.BOOL:
            out_vals = np.zeros(n, dtype=np.bool_)
        else:
            out_vals = np.zeros(n, dtype=np.int64)
        for cond, value in expr.branches:
            cond_active = active & ~taken
            cond_v, cond_n = _eval_numpy(np, cond, arrays, masks, cond_active)
            this = cond_active & ~cond_n & cond_v.astype(np.bool_)
            val_v, val_n = _eval_numpy(np, value, arrays, masks, this)
            if this.any():
                out_vals[this] = val_v[this]
                out_nulls[this] = val_n[this]
            taken |= this
        rest = active & ~taken
        if expr.otherwise is None:
            out_nulls[rest] = True
        else:
            else_v, else_n = _eval_numpy(np, expr.otherwise, arrays, masks, rest)
            if rest.any():
                out_vals[rest] = else_v[rest]
                out_nulls[rest] = else_n[rest]
        inactive = ~active
        out_nulls[inactive] = True
        return out_vals, out_nulls
    raise TypeError(type(expr))


def time_numpy_vectorized(
    project: Project,
    arrays,
    masks,
    expected: Sequence[SqlValue],
    *,
    repeats: int,
) -> dict[str, Any]:
    """Time ``eval_project_numpy`` and check 100% SHA-256 vs ``eval_project``."""
    samples: list[float] = []
    last_values = None
    last_nulls = None
    for _ in range(repeats):
        started = time.perf_counter()
        last_values, last_nulls = eval_project_numpy(project, arrays, masks)
        samples.append(time.perf_counter() - started)
    got = numpy_column_to_list(project.outputs[0][1].dtype, last_values, last_nulls)
    expect = list(expected)
    if got != expect:
        for i, (left, right) in enumerate(zip(got, expect)):
            if left != right:
                raise AssertionError(
                    f"numpy_vectorized != reference at row {i}: got={left!r} ref={right!r}"
                )
        raise AssertionError(
            f"numpy_vectorized length {len(got)} != reference length {len(expect)}"
        )
    samples.sort()
    return {
        "label": "numpy-vectorized-columnar",
        "not_a_verdict": True,
        "repeats": repeats,
        "numpy_vectorized_s": samples[len(samples) // 2],
        "samples_s": samples,
        "rows": len(expect),
        "sha256": values_fingerprint(got),
        "parity": {
            "rows": len(expect),
            "equal": True,
            "sha256": values_fingerprint(expect),
            "numpy_sha256": values_fingerprint(got),
        },
    }


def time_rows_to_numpy(
    project: Project, rows: Sequence[Sequence[SqlValue]], *, repeats: int
) -> dict[str, Any]:
    samples: list[float] = []
    for _ in range(repeats):
        started = time.perf_counter()
        rows_to_numpy(project, rows)
        samples.append(time.perf_counter() - started)
    samples.sort()
    return {
        "rows_to_numpy_s": samples[len(samples) // 2],
        "samples_s": samples,
        "not_a_verdict": True,
        "note": (
            "row-list → columnar NumPy conversion; not included in columnar_total "
            "(callers already holding arrays skip this)"
        ),
    }


def numpy_column_to_list(dtype: DataType, values, nulls) -> list[SqlValue]:
    """Rebuild a Python column (with NULLs) from columnar NumPy views."""
    if values is None:
        return []
    out: list[SqlValue] = []
    for value, is_null in zip(values.tolist(), nulls.tolist()):
        if is_null:
            out.append(None)
        elif dtype is DataType.BOOL:
            out.append(bool(value))
        else:
            out.append(int(value))
    return out


def encode_rows(project: Project, rows: Sequence[Sequence[SqlValue]]) -> bytes:
    return encode_input(project.inputs, rows_to_columns(project, rows))


def reference_column(project: Project, rows: Sequence[Sequence[SqlValue]]) -> list[SqlValue]:
    """``eval_project`` output column. Bench rows must not overflow."""
    try:
        return [row[0] for row in eval_project(project, rows)]
    except OverflowError_ as exc:
        raise AssertionError(
            "bench rows overflowed the reference evaluator; shrink generate_bench_rows"
        ) from exc


def values_fingerprint(values: Sequence[SqlValue]) -> str:
    digest = hashlib.sha256()
    for value in values:
        if value is None:
            digest.update(b"N")
        else:
            digest.update(b"V")
            digest.update(repr(value).encode("utf-8"))
    return digest.hexdigest()


def assert_pie_parity(
    encoded: bytes,
    payload: bytes,
    expected: Sequence[SqlValue],
    *,
    exit_code: int = 0,
) -> dict[str, Any]:
    """Bit-for-bit ``.rso1`` vs reference column on all N rows."""
    if exit_code != 0:
        raise AssertionError(f"verified PIE exited {exit_code}, expected 0")
    validate_rso1_reply(payload, encoded)
    status, _dtype, values = decode_output(encoded)
    if status != 0:
        raise AssertionError(
            f"verified PIE RSO1 status={status} (overflow) on in-range bench rows"
        )
    got = list(values)
    expect = list(expected)
    if got != expect:
        for i, (left, right) in enumerate(zip(got, expect)):
            if left != right:
                raise AssertionError(
                    f"verified PIE != reference at row {i}: pie={left!r} ref={right!r}"
                )
        raise AssertionError(
            f"verified PIE length {len(got)} != reference length {len(expect)}"
        )
    return {
        "rows": len(expect),
        "equal": True,
        "sha256": values_fingerprint(expect),
        "pie_sha256": values_fingerprint(got),
    }


def time_cpython_row_loop(
    source: str, rows: Sequence[Sequence[SqlValue]], *, repeats: int
) -> dict[str, Any]:
    func = python_func_name(source)
    ns: dict[str, Any] = {}
    exec(source, ns)
    fn = ns[func]
    samples: list[float] = []
    last: list[object] = []
    for _ in range(repeats):
        started = time.perf_counter()
        last = [fn(*row) for row in rows]  # genuine per-row CPython baseline
        samples.append(time.perf_counter() - started)
    samples.sort()
    return {
        "label": "cpython-row-loop",
        "not_a_verdict": True,
        "repeats": repeats,
        "median_s": samples[len(samples) // 2],
        "samples_s": samples,
        "rows": len(rows),
        "sha256": values_fingerprint(last),
    }


def time_ir_evaluator(project: Project, rows: Sequence[Sequence[SqlValue]], *, repeats: int) -> dict[str, Any]:
    samples: list[float] = []
    last: list[SqlValue] = []
    for _ in range(repeats):
        started = time.perf_counter()
        last = [row[0] for row in eval_project(project, rows)]
        samples.append(time.perf_counter() - started)
    samples.sort()
    return {
        "label": "PROXY-ir-evaluator",
        "not_a_verdict": True,
        "repeats": repeats,
        "median_s": samples[len(samples) // 2],
        "samples_s": samples,
        "rows": len(rows),
        "sha256": values_fingerprint(last),
    }


def time_pie_oneshot(
    pie,
    payload: bytes,
    expected: Sequence[SqlValue],
    work: Path,
    *,
    repeats: int,
) -> dict[str, Any]:
    src = work / "in.rsk1"
    dst = work / "out.rso1"
    samples: list[float] = []
    last = b""
    last_code = 0
    for _ in range(repeats):
        code, encoded, elapsed = run_fileio_oneshot(pie.binary, src, dst, payload)
        last, last_code = encoded, code
        samples.append(elapsed)
    parity = assert_pie_parity(last, payload, expected, exit_code=last_code)
    samples.sort()
    return {
        "label": "verified-pie-oneshot-rattle-verdict-O3",
        "not_a_verdict": False,
        "timing_boundary": ONESHOT_TIMING_BOUNDARY,
        "sha256": pie.sha256,
        "artifact": pie.artifact,
        "repeats": repeats,
        "median_s": samples[len(samples) // 2],
        "samples_s": samples,
        "rows": len(expected),
        "parity": parity,
        "smoke_check": False,
    }


def time_pie_worker(
    pie,
    payload: bytes,
    expected: Sequence[SqlValue],
    work: Path,
    *,
    repeats: int,
) -> dict[str, Any]:
    ipc: list[float] = []
    decode: list[float] = []
    last = b""
    with VerifiedWorker.start(pie, work) as worker:
        for _ in range(repeats):
            encoded, times = worker.run_batch(payload)
            last = encoded
            ipc.append(times.ipc_s)
            decode.append(times.decode_s)
    parity = assert_pie_parity(last, payload, expected, exit_code=0)
    ipc.sort()
    decode.sort()
    worker_report = {
        "label": "verified-pie-worker-rattle-verdict-O3",
        "not_a_verdict": False,
        "sha256": pie.sha256,
        "artifact": pie.artifact,
        "repeats": repeats,
        "ipc_s_median": ipc[len(ipc) // 2],
        "ipc_s_samples": ipc,
        "decode_s_median": decode[len(decode) // 2],
        "decode_s_samples": decode,
        "rows": len(expected),
        "parity": parity,
        "f110": "ipc_s is t1-t0 (FIFO round trip); decode_s is RSO1 validation after t1",
        "smoke_check": False,
    }
    worker_report["worker_total_s_median"] = (
        worker_report["ipc_s_median"] + worker_report["decode_s_median"]
    )
    codec = time_codec(last, repeats=max(1, repeats))
    worker_report["decode_list_s_median"] = codec["decode_output_s_median"]
    if "decode_numpy_s_median" in codec:
        worker_report["decode_numpy_s_median"] = codec["decode_numpy_s_median"]
    return worker_report


def time_pie_worker_columnar(
    pie,
    project: Project,
    rows: Sequence[Sequence[SqlValue]],
    expected: Sequence[SqlValue],
    work: Path,
    *,
    repeats: int,
) -> dict[str, Any]:
    """End-to-end ``encode_input_numpy`` → F-110 FIFO → ``decode_output_numpy``."""
    if not numpy_available():
        return {
            "skipped": "numpy not installed; columnar worker path not timed",
            "not_a_verdict": True,
        }
    arrays, masks = rows_to_numpy(project, rows)
    payload = encode_input_numpy(project.inputs, arrays, masks)
    encode_s: list[float] = []
    ipc: list[float] = []
    decode: list[float] = []
    total: list[float] = []
    last_values = None
    last_nulls = None
    last_status = 0
    last_dtype = None
    with VerifiedWorker.start(pie, work) as worker:
        for _ in range(repeats):
            status, dtype, values, nulls, times = worker.eval_batch_numpy(
                project.inputs, arrays, masks
            )
            last_status, last_dtype = status, dtype
            last_values, last_nulls = values, nulls
            encode_s.append(times.encode_s)
            ipc.append(times.ipc_s)
            decode.append(times.decode_s)
            total.append(times.total_s)
    if last_status != 0:
        raise AssertionError(
            f"columnar verified PIE RSO1 status={last_status} on in-range bench rows"
        )
    got = numpy_column_to_list(last_dtype or project.outputs[0][1].dtype, last_values, last_nulls)
    expect = list(expected)
    if got != expect:
        for i, (left, right) in enumerate(zip(got, expect)):
            if left != right:
                raise AssertionError(
                    f"columnar verified PIE != reference at row {i}: pie={left!r} ref={right!r}"
                )
        raise AssertionError(
            f"columnar verified PIE length {len(got)} != reference length {len(expect)}"
        )
    # Structural RSO1 check against the same encoded request.
    from rattle_spark.verified_exec import validate_rso1_reply
    from rattle_core.codec import encode_output as _encode_output

    encoded_out = _encode_output(0, last_dtype, got)
    validate_rso1_reply(payload, encoded_out)
    encode_s.sort()
    ipc.sort()
    decode.sort()
    total.sort()
    return {
        "label": "verified-pie-columnar-numpy-rattle-verdict-O3",
        "not_a_verdict": False,
        "sha256": pie.sha256,
        "artifact": pie.artifact,
        "repeats": repeats,
        "columnar_encode_s": encode_s[len(encode_s) // 2],
        "columnar_encode_s_samples": encode_s,
        "columnar_ipc_s": ipc[len(ipc) // 2],
        "columnar_ipc_s_samples": ipc,
        "columnar_decode_s": decode[len(decode) // 2],
        "columnar_decode_s_samples": decode,
        "columnar_total_s": total[len(total) // 2],
        "columnar_total_s_samples": total,
        "rows": len(expect),
        "parity": {
            "rows": len(expect),
            "equal": True,
            "sha256": values_fingerprint(expect),
            "pie_sha256": values_fingerprint(got),
        },
        "f110": (
            "columnar_encode_s is encode_input_numpy; columnar_ipc_s is t1-t0; "
            "columnar_decode_s is decode_output_numpy; never an unproved .so"
        ),
        "smoke_check": False,
    }


def time_codec(payload: bytes, *, repeats: int) -> dict[str, Any]:
    """Microbench ``decode_output`` (list) and optional ``decode_output_numpy``.

    Not a verdict. ``decode_s`` on the worker path remains the F-110
    validate+decode split; these numbers isolate the Python codec.
    """
    list_samples: list[float] = []
    last_list: list[SqlValue] = []
    for _ in range(repeats):
        started = time.perf_counter()
        status, _dtype, values = decode_output(payload)
        list_samples.append(time.perf_counter() - started)
        last_list = list(values)
    list_samples.sort()
    report: dict[str, Any] = {
        "decode_output_s_median": list_samples[len(list_samples) // 2],
        "decode_output_s_samples": list_samples,
        "decode_s": list_samples[len(list_samples) // 2],
        "status": status,
        "rows": len(last_list),
        "numpy": numpy_available(),
        "not_a_verdict": True,
    }
    if numpy_available():
        np_samples: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            decode_output_numpy(payload)
            np_samples.append(time.perf_counter() - started)
        np_samples.sort()
        report["decode_numpy_s_median"] = np_samples[len(np_samples) // 2]
        report["decode_numpy_s_samples"] = np_samples
        report["decode_numpy_s"] = np_samples[len(np_samples) // 2]
    return report


def time_encode(project: Project, rows: Sequence[Sequence[SqlValue]], *, repeats: int) -> dict[str, Any]:
    samples: list[float] = []
    last = b""
    for _ in range(repeats):
        started = time.perf_counter()
        last = encode_rows(project, rows)
        samples.append(time.perf_counter() - started)
    samples.sort()
    return {
        "encode_input_s_median": samples[len(samples) // 2],
        "encode_input_s_samples": samples,
        "bytes": len(last),
        "not_a_verdict": True,
    }


def time_pyspark_sql(
    sql: str,
    project: Project,
    rows: Sequence[Sequence[SqlValue]],
    *,
    repeats: int,
) -> dict[str, Any]:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import IntegerType, LongType, StructField, StructType

    spark = (
        SparkSession.builder.master("local[1]")
        .appName("rattle-spark-decomp-bench")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    try:
        fields = []
        for field in project.inputs:
            spark_type = LongType() if field.dtype is DataType.INT64 else IntegerType()
            fields.append(StructField(field.name, spark_type, field.nullable))
        schema = StructType(fields)
        data = [tuple(row) for row in rows]
        df = spark.createDataFrame(data, schema=schema)
        df.createOrReplaceTempView("t")
        query = f"SELECT ({sql}) AS result FROM t"
        samples: list[float] = []
        for _ in range(repeats):
            started = time.perf_counter()
            spark.sql(query).collect()
            samples.append(time.perf_counter() - started)
        samples.sort()
        return {
            "label": "pyspark-sql",
            "not_a_verdict": True,
            "repeats": repeats,
            "median_s": samples[len(samples) // 2],
            "samples_s": samples,
            "rows": len(rows),
        }
    finally:
        spark.stop()


def _compile_front(workload: DecompWorkload, language: str):
    if language == "python":
        return compile_python_workload(workload)
    if language == "sql":
        return compile_sql_workload(workload)
    raise ValueError(language)


def load_bench_workload(ref: str) -> BenchWorkload:
    workload, language = parse_workload_ref(ref)
    front = _compile_front(workload, language)
    decomp = decompose(front.project, name=ref, language=language)
    return BenchWorkload(ref=ref, workload=workload, language=language, decomp=decomp)


def bench_one(
    item: BenchWorkload,
    *,
    nrows: int,
    repeats: int,
    spark: bool,
    work: Path,
) -> dict[str, Any]:
    orig = item.decomp.orig
    rows = generate_bench_rows(orig, nrows)
    expected = reference_column(orig, rows)
    report: dict[str, Any] = {
        "name": item.ref,
        "language": item.language,
        "proof_class": item.decomp.proof_class,
        "applied": list(item.decomp.applied),
        "helper_count": item.decomp.helper_count,
        "orig_ops": item.decomp.notes[0] if item.decomp.notes else None,
        "notes": list(item.decomp.notes),
        "nrows": nrows,
        "reference_sha256": values_fingerprint(expected),
        "rattle_available": rattle_available(),
        "verdict_claimed": False,
    }
    if item.language == "python" and item.workload.python:
        py = time_cpython_row_loop(item.workload.python, rows, repeats=repeats)
        report["cpython_row_loop"] = py
        if py["sha256"] != report["reference_sha256"]:
            # CPython is arbitrary-precision; in-range rows must still match IR.
            raise AssertionError(f"{item.ref}: cpython-row-loop != eval_project(orig)")
    report["ir_evaluator"] = time_ir_evaluator(orig, rows, repeats=repeats)
    out_dtype = orig.outputs[0][1].dtype
    synthetic_rso1 = encode_output(0, out_dtype, expected)
    report["codec"] = {
        **time_encode(orig, rows, repeats=repeats),
        **time_codec(synthetic_rso1, repeats=repeats),
    }
    if numpy_available():
        report["rows_to_numpy"] = time_rows_to_numpy(orig, rows, repeats=repeats)
        report["rows_to_numpy_s"] = report["rows_to_numpy"]["rows_to_numpy_s"]
        arrays, masks = rows_to_numpy(orig, rows)
        report["numpy_vectorized"] = time_numpy_vectorized(
            orig, arrays, masks, expected, repeats=repeats
        )
        report["numpy_vectorized_s"] = report["numpy_vectorized"]["numpy_vectorized_s"]
        if report["numpy_vectorized"]["sha256"] != report["reference_sha256"]:
            raise AssertionError(f"{item.ref}: numpy_vectorized != eval_project(orig)")
    else:
        report["rows_to_numpy"] = {
            "skipped": "numpy not installed",
            "not_a_verdict": True,
        }
        report["numpy_vectorized"] = {
            "skipped": "numpy not installed",
            "not_a_verdict": True,
        }

    if spark and item.language == "sql" and item.workload.sql:
        try:
            report["pyspark_sql"] = time_pyspark_sql(
                item.workload.sql, orig, rows, repeats=max(1, repeats)
            )
        except Exception as exc:  # Spark is optional even with --spark
            report["pyspark_sql"] = {"skipped": str(exc), "not_a_verdict": True}

    if not rattle_available():
        report["verified_pie"] = {
            "skipped": "RATTLE_BIN unset; not a rattle verdict -O3 number",
            "not_a_verdict": True,
        }
        return report

    from rattle_core.compile import compile_project

    compiled = compile_project(
        item.decomp.decomp, proved=True, spec_project=item.decomp.orig
    )
    if not compiled.proved:
        raise RuntimeError(
            f"rattle verdict -O3 failed for {item.ref}: {compiled.log[-2000:]}"
        )
    pie = require_verified_pie(compiled.binary)
    payload = encode_rows(orig, rows)
    oneshot_dir = work / "oneshot"
    worker_dir = work / "worker"
    oneshot_dir.mkdir(parents=True, exist_ok=True)
    worker_dir.mkdir(parents=True, exist_ok=True)
    columnar_dir = work / "columnar"
    columnar_dir.mkdir(parents=True, exist_ok=True)
    report["verified_pie"] = {
        "oneshot": time_pie_oneshot(
            pie, payload, expected, oneshot_dir, repeats=repeats
        ),
        "worker": time_pie_worker(
            pie, payload, expected, worker_dir, repeats=repeats
        ),
        "columnar": time_pie_worker_columnar(
            pie, orig, rows, expected, columnar_dir, repeats=repeats
        ),
        "compile_seconds": compiled.compile_seconds,
        "verify_seconds": compiled.verify_seconds,
        "verdict": (compiled.verdict or "")[:500],
        "binary": str(pie.binary),
        "sha256": pie.sha256,
        "not_a_verdict": False,
    }
    report["verdict_claimed"] = True
    return report


def run_bench(
    *,
    nrows: int,
    workloads: Sequence[str],
    repeats: int,
    spark: bool,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    reports: list[dict[str, Any]] = []
    root = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="decomp-bench-"))
    root.mkdir(parents=True, exist_ok=True)
    for ref in workloads:
        item = load_bench_workload(ref)
        reports.append(
            bench_one(item, nrows=nrows, repeats=repeats, spark=spark, work=root / ref)
        )
    summary = {
        "nrows": nrows,
        "repeats": repeats,
        "workloads": reports,
        "rattle_available": rattle_available(),
        "verdict_claimed": any(row.get("verdict_claimed") for row in reports),
        "honesty": HONESTY,
        "elapsed_s": round(time.perf_counter() - started, 4),
        "seed": BENCH_SEED,
        "default_workloads": list(DEFAULT_BENCH_WORKLOADS),
    }
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "100k/1M-row verified-PIE batch benchmark. "
            "Requires RATTLE_BIN for verified numbers; never reports unproved .so."
        )
    )
    parser.add_argument("--rows", type=int, default=100_000, help="row count (e.g. 100000, 1000000)")
    parser.add_argument(
        "--workloads",
        default=",".join(DEFAULT_BENCH_WORKLOADS),
        help="comma-separated name.python / name.sql refs",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None, help="write JSON here (file or directory)")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument(
        "--spark",
        action="store_true",
        help="optional PySpark SQL baseline for SQL workloads (not a verdict)",
    )
    args = parser.parse_args(argv)
    if args.rows <= 0:
        parser.error("--rows must be positive")
    refs = [part.strip() for part in args.workloads.split(",") if part.strip()]
    if not refs:
        parser.error("--workloads is empty")
    out_dir = args.out
    out_file = None
    if out_dir is not None and (out_dir.suffix == ".json" or not out_dir.exists() and str(out_dir).endswith(".json")):
        out_file = out_dir
        out_dir = out_dir.parent if out_dir.parent != Path("") else Path(".")
    summary = run_bench(
        nrows=args.rows, workloads=refs, repeats=args.repeats, spark=args.spark, out_dir=out_dir
    )
    if out_file is not None:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    elif args.out is not None:
        dest = Path(args.out) / f"decomp_bench_{args.rows}.json"
        dest.write_text(json.dumps(summary, indent=2, default=str) + "\n")
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(f"rattle: {summary['rattle_available']}  verdict_claimed: {summary['verdict_claimed']}")
        print(f"rows={summary['nrows']} repeats={summary['repeats']}")
        for row in summary["workloads"]:
            pie = row.get("verified_pie") or {}
            worker = pie.get("worker") if isinstance(pie, dict) else None
            oneshot = (pie.get("oneshot") or {}).get("median_s") if isinstance(pie, dict) else None
            worker_ipc = worker.get("ipc_s_median") if isinstance(worker, dict) else None
            worker_decode = worker.get("decode_s_median") if isinstance(worker, dict) else None
            worker_total = worker.get("worker_total_s_median") if isinstance(worker, dict) else None
            py = (row.get("cpython_row_loop") or {}).get("median_s")
            codec = row.get("codec") or {}
            encode_s = codec.get("encode_input_s_median")
            decode_list = codec.get("decode_output_s_median")
            decode_np = codec.get("decode_numpy_s_median")
            columnar = pie.get("columnar") if isinstance(pie, dict) else None
            col_enc = columnar.get("columnar_encode_s") if isinstance(columnar, dict) else None
            col_ipc = columnar.get("columnar_ipc_s") if isinstance(columnar, dict) else None
            col_dec = columnar.get("columnar_decode_s") if isinstance(columnar, dict) else None
            col_tot = columnar.get("columnar_total_s") if isinstance(columnar, dict) else None
            rows_np = (row.get("rows_to_numpy") or {}).get("rows_to_numpy_s")
            np_vec = (row.get("numpy_vectorized") or {}).get("numpy_vectorized_s")
            print(
                f"  {row['name']}: helpers={row['helper_count']} "
                f"cpython={py} oneshot={oneshot} worker_ipc={worker_ipc} "
                f"worker_decode={worker_decode} worker_total={worker_total} "
                f"encode_input={encode_s} "
                f"rows_to_numpy={rows_np} numpy_vectorized={np_vec} "
                f"columnar_encode={col_enc} columnar_ipc={col_ipc} "
                f"columnar_decode={col_dec} columnar_total={col_tot} "
                f"decode_list={decode_list} decode_numpy={decode_np} "
                f"verdict={row['verdict_claimed']}"
            )
        print(summary["honesty"])
        print(f"elapsed {summary['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
