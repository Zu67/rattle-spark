"""In-process C-ABI / Arrow-buffer harness for unproved Rattle shared libraries.

The harness calls ``rattle_run_buffers`` through ctypes, passing validity
bitmaps and typed value pointers. Compute therefore runs on memory buffers
and does not encode or decode ``RSK1``/``RSO1``.

This path is ``rattle link --unproved --image`` only. It is not an
end-to-end ``rattle verdict`` artifact. See ``rattle_spark.boundary``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from rattle_spark.boundary import (
    ABI_SYMBOL_ABI_VERSION,
    ABI_SYMBOL_PROOF_BOUNDARY,
    ABI_SYMBOL_RUN,
    ABI_VERSION,
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    PROOF_MODE_UNPROVED_SO,
    STATUS_MALFORMED,
    STATUS_OK,
    STATUS_OVERFLOW,
    VERDICT_UNPROVED_SO,
    describe_artifact,
)
from rattle_spark.evaluate import eval_project
from rattle_spark.ir import Project
from rattle_spark.types import DataType, OverflowError_, SqlValue

_CTYPES = {
    DataType.BOOL: ctypes.c_uint8,
    DataType.INT32: ctypes.c_int32,
    DataType.INT64: ctypes.c_int64,
}

_ITEMSIZE = {
    DataType.BOOL: 1,
    DataType.INT32: 4,
    DataType.INT64: 8,
}


def _ctype(dtype: DataType):
    return _CTYPES[dtype]


def validity_len(nrows: int) -> int:
    return (nrows + 7) // 8


def pack_validity(values: Sequence[SqlValue]) -> bytearray:
    bits = bytearray(validity_len(len(values)))
    for i, value in enumerate(values):
        if value is not None:
            bits[i // 8] |= 1 << (i % 8)
    return bits


def pack_values(dtype: DataType, values: Sequence[SqlValue]) -> Any:
    n = len(values)
    array_type = _ctype(dtype) * max(n, 1)
    buf = array_type()
    if dtype is DataType.BOOL:
        for i, value in enumerate(values):
            buf[i] = 1 if value else 0
    else:
        for i, value in enumerate(values):
            buf[i] = 0 if value is None else int(value)
    return buf


def bit_is_set(bits: bytes | bytearray, index: int) -> bool:
    return bool((bits[index // 8] >> (index % 8)) & 1)


def unpack_values(
    dtype: DataType,
    nrows: int,
    valid: bytes | bytearray,
    raw: Any,
) -> list[SqlValue]:
    out: list[SqlValue] = []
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


def _ptr(buf, ctype):
    if isinstance(buf, ctypes.Array):
        return ctypes.cast(buf, ctypes.POINTER(ctype))
    if isinstance(buf, bytearray):
        arr = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        return ctypes.cast(arr, ctypes.POINTER(ctype))
    if isinstance(buf, (bytes, memoryview)):
        arr = (ctypes.c_uint8 * len(buf)).from_buffer_copy(buf)
        return ctypes.cast(arr, ctypes.POINTER(ctype))
    return ctypes.cast(buf, ctypes.POINTER(ctype))


def _numpy_dtype(dtype: DataType):
    import numpy as np

    return {DataType.BOOL: np.uint8, DataType.INT32: np.int32, DataType.INT64: np.int64}[dtype]


def _expected_arrow_type(dtype: DataType):
    import pyarrow as pa

    return {DataType.BOOL: pa.bool_(), DataType.INT32: pa.int32(), DataType.INT64: pa.int64()}[dtype]


def _require_buffer(name: str, buf: Any, nbytes: int, align: int) -> None:
    if buf is None:
        raise ValueError(f"{name} is missing")
    size = int(getattr(buf, "size", 0))
    addr = int(buf.address)
    if size < nbytes:
        raise ValueError(f"{name} buffer is {size} bytes, need at least {nbytes}")
    if align > 1 and addr % align != 0:
        raise ValueError(f"{name} buffer is not {align}-byte aligned")


def _zero_offset_array(column: Any) -> Any:
    """Return a contiguous Arrow array whose ``offset`` is 0.

    Sliced PyArrow arrays keep a non-zero offset into the original buffers.
    The C-ABI kernel reads ``nrows`` validity bits and values from pointer
    0, so a non-zero offset would shift both the bitmap and the values.
    Offsets that are not a multiple of 8 also straddle a validity byte.
    Materializing a copy is the portable fix; ``column.slice(0)`` is a
    no-op and does not reset the offset.
    """
    array = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    if int(getattr(array, "offset", 0)) == 0:
        return array
    import pyarrow as pa

    compacted = pa.concat_arrays([array])
    if int(getattr(compacted, "offset", 0)) != 0:
        compacted = pa.array(array.to_pylist(), type=array.type)
    return compacted


def make_batch_type(project: Project) -> type[ctypes.Structure]:
    out_dtype = project.outputs[0][1].dtype
    fields: list[tuple[str, Any]] = [("nrows", ctypes.c_uint32)]
    for field in project.inputs:
        fields.append((f"{field.name}_valid", ctypes.POINTER(ctypes.c_uint8)))
        fields.append((f"{field.name}_values", ctypes.POINTER(_ctype(field.dtype))))
    fields.append(("out_valid", ctypes.POINTER(ctypes.c_uint8)))
    fields.append(("out_values", ctypes.POINTER(_ctype(out_dtype))))
    return type("RattleBatch", (ctypes.Structure,), {"_fields_": fields})


@dataclass
class HarnessResult:
    status: int
    values: list[SqlValue]
    dtype: DataType
    proved: bool
    verdict: str
    proof_boundary: str
    artifact: str
    seconds: float

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


class ArrowHarness:
    """ctypes caller for one generated unproved ``.so``.

    ``proved`` is always False. Do not treat a successful call as a Rattle
    verdict on the shared library.
    """

    def __init__(self, shared_object: Path, project: Project):
        self.shared_object = Path(shared_object)
        self.project = project
        self.out_dtype = project.outputs[0][1].dtype
        self.batch_type = make_batch_type(project)
        self.proved = False
        self.verdict = VERDICT_UNPROVED_SO
        self.proof_boundary = PROOF_BOUNDARY_SO
        self.artifact = ARTIFACT_SHARED_LIBRARY
        self.lib = ctypes.CDLL(str(self.shared_object))
        self._bind()

    def _bind(self) -> None:
        version = getattr(self.lib, ABI_SYMBOL_ABI_VERSION)
        version.restype = ctypes.c_int32
        version.argtypes = []
        got = int(version())
        if got != ABI_VERSION:
            raise RuntimeError(f"unexpected ABI version {got}, want {ABI_VERSION}")
        boundary = getattr(self.lib, ABI_SYMBOL_PROOF_BOUNDARY)
        boundary.restype = ctypes.c_int32
        boundary.argtypes = []
        mode = int(boundary())
        if mode != PROOF_MODE_UNPROVED_SO:
            raise RuntimeError(
                "shared library claimed a proof mode other than unproved-so; "
                "refusing to treat it as a verdict artifact"
            )
        run = getattr(self.lib, ABI_SYMBOL_RUN)
        run.restype = ctypes.c_int32
        run.argtypes = [ctypes.POINTER(self.batch_type)]
        self._run = run

    def describe(self) -> str:
        return describe_artifact(proved=False, kind=self.artifact, verdict=self.verdict)

    def _empty_ok(self) -> HarnessResult:
        """Skip the native entry for ``nrows == 0``; empty pointers are UB."""
        return HarnessResult(
            status=STATUS_OK,
            values=[],
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=0.0,
        )

    def run_columns(self, columns: Sequence[Sequence[SqlValue]]) -> HarnessResult:
        import time

        if len(columns) != len(self.project.inputs):
            raise ValueError("column count mismatch")
        nrows = len(columns[0]) if columns else 0
        for column in columns:
            if len(column) != nrows:
                raise ValueError("column length mismatch")
        if nrows == 0:
            return self._empty_ok()
        valid_bufs = [pack_validity(col) for col in columns]
        value_bufs = [
            pack_values(field.dtype, col)
            for field, col in zip(self.project.inputs, columns)
        ]
        vlen = validity_len(nrows)
        out_valid = (ctypes.c_uint8 * max(vlen, 1))()
        out_values = (_ctype(self.out_dtype) * max(nrows, 1))()
        keep: list[Any] = [valid_bufs, value_bufs, out_valid, out_values]
        batch = self.batch_type()
        batch.nrows = nrows
        for field, valid, values in zip(self.project.inputs, valid_bufs, value_bufs):
            valid_arr = (ctypes.c_uint8 * max(len(valid), 1)).from_buffer(valid)
            keep.append(valid_arr)
            setattr(batch, f"{field.name}_valid", ctypes.cast(valid_arr, ctypes.POINTER(ctypes.c_uint8)))
            setattr(batch, f"{field.name}_values", ctypes.cast(values, ctypes.POINTER(_ctype(field.dtype))))
        batch.out_valid = ctypes.cast(out_valid, ctypes.POINTER(ctypes.c_uint8))
        batch.out_values = ctypes.cast(out_values, ctypes.POINTER(_ctype(self.out_dtype)))
        keep.append(batch)
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        keep.append(status)
        decoded = unpack_values(self.out_dtype, nrows, bytes(out_valid), out_values)
        if status == STATUS_OVERFLOW:
            decoded = []
        return HarnessResult(
            status=status,
            values=decoded,
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=elapsed,
        )

    def run_numpy(self, arrays: Sequence[Any], masks: Sequence[Any] | None = None) -> HarnessResult:
        """Zero-copy path: pass NumPy value arrays and LSB-first validity bytes."""
        import time

        import numpy as np

        if len(arrays) != len(self.project.inputs):
            raise ValueError("column count mismatch")
        lengths = [int(len(array)) for array in arrays]
        if any(n != lengths[0] for n in lengths):
            raise ValueError(f"column length mismatch: {lengths}")
        nrows = lengths[0]
        if nrows == 0:
            return self._empty_ok()
        vlen = validity_len(nrows)
        if masks is None:
            valid_bufs = [np.full(vlen, 0xFF, dtype=np.uint8) for _ in arrays]
        else:
            valid_bufs = []
            for mask in masks:
                bits = np.asarray(mask, dtype=np.uint8)
                if bits.shape != (vlen,):
                    raise ValueError("validity bitmap length mismatch")
                valid_bufs.append(np.ascontiguousarray(bits))
        value_bufs = []
        for field, array in zip(self.project.inputs, arrays):
            expected = np.dtype(_numpy_dtype(field.dtype))
            arr = np.asarray(array)
            if arr.dtype != expected:
                raise TypeError(
                    f"column {field.name} dtype {arr.dtype} does not match kernel {expected}"
                )
            value_bufs.append(np.ascontiguousarray(arr, dtype=expected))
        out_valid = np.zeros(max(vlen, 1), dtype=np.uint8)
        out_np = {
            DataType.BOOL: np.uint8,
            DataType.INT32: np.int32,
            DataType.INT64: np.int64,
        }[self.out_dtype]
        out_values = np.zeros(max(nrows, 1), dtype=out_np)
        batch = self.batch_type()
        batch.nrows = nrows
        for field, valid, values in zip(self.project.inputs, valid_bufs, value_bufs):
            setattr(batch, f"{field.name}_valid", valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            setattr(
                batch,
                f"{field.name}_values",
                values.ctypes.data_as(ctypes.POINTER(_ctype(field.dtype))),
            )
        batch.out_valid = out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        batch.out_values = out_values.ctypes.data_as(ctypes.POINTER(_ctype(self.out_dtype)))
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        decoded = unpack_values(self.out_dtype, nrows, out_valid.tobytes(), out_values)
        if status == STATUS_OVERFLOW:
            decoded = []
        return HarnessResult(
            status=status,
            values=decoded,
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=elapsed,
        )

    def run_arrow_table(self, table) -> HarnessResult:
        """Pass Arrow validity and value buffer addresses when the offset is 0."""
        import time

        if table.num_columns != len(self.project.inputs):
            raise ValueError("column count mismatch")
        nrows = int(table.num_rows)
        if nrows == 0:
            return self._empty_ok()
        vlen = validity_len(nrows)
        keep_alive: list[Any] = []
        batch = self.batch_type()
        batch.nrows = nrows
        for field in self.project.inputs:
            column = _zero_offset_array(table.column(field.name))
            keep_alive.append(column)
            expected = _expected_arrow_type(field.dtype)
            if column.type != expected:
                raise TypeError(
                    f"column {field.name} type {column.type} does not match kernel {expected}"
                )
            buffers = column.buffers()
            if column.null_count == 0 or buffers[0] is None:
                valid = (ctypes.c_uint8 * max(vlen, 1))()
                for i in range(vlen):
                    valid[i] = 0xFF
                keep_alive.append(valid)
                valid_ptr = _ptr(valid, ctypes.c_uint8)
            else:
                _require_buffer(f"{field.name} validity", buffers[0], vlen, 1)
                addr = buffers[0].address
                valid_ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint8))
                keep_alive.append(buffers[0])
            if field.dtype is DataType.BOOL:
                values = pack_values(DataType.BOOL, column.to_pylist())
                keep_alive.append(values)
                value_ptr = _ptr(values, ctypes.c_uint8)
            else:
                data = buffers[1]
                itemsize = _ITEMSIZE[field.dtype]
                _require_buffer(f"{field.name} values", data, nrows * itemsize, itemsize)
                keep_alive.append(data)
                value_ptr = ctypes.cast(data.address, ctypes.POINTER(_ctype(field.dtype)))
            setattr(batch, f"{field.name}_valid", valid_ptr)
            setattr(batch, f"{field.name}_values", value_ptr)
        out_valid = (ctypes.c_uint8 * max(vlen, 1))()
        out_values = (_ctype(self.out_dtype) * max(nrows, 1))()
        keep_alive.extend([out_valid, out_values, batch])
        batch.out_valid = _ptr(out_valid, ctypes.c_uint8)
        batch.out_values = _ptr(out_values, _ctype(self.out_dtype))
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        decoded = unpack_values(self.out_dtype, nrows, bytes(out_valid), out_values)
        if status == STATUS_OVERFLOW:
            decoded = []
        return HarnessResult(
            status=status,
            values=decoded,
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=elapsed,
        )


def raise_if_overflow(result: HarnessResult) -> list[SqlValue]:
    if result.status == STATUS_OVERFLOW:
        raise OverflowError("Rattle C-ABI kernel reported ANSI arithmetic overflow")
    if result.status == STATUS_MALFORMED:
        raise RuntimeError("Rattle C-ABI kernel rejected the buffer batch")
    if result.status != STATUS_OK:
        raise RuntimeError(f"Rattle C-ABI kernel failed status={result.status}")
    return result.values


def reference_values(project: Project, columns: Sequence[Sequence[SqlValue]]) -> list[SqlValue]:
    nrows = len(columns[0]) if columns else 0
    rows = [[columns[c][r] for c in range(len(columns))] for r in range(nrows)]
    try:
        return [row[0] for row in eval_project(project, rows)]
    except OverflowError_:
        raise OverflowError("reference evaluator reported ANSI arithmetic overflow")


def numpy_case_int32_buffers(nrows: int) -> tuple[list[Any], list[Any]]:
    """Materialize the Milestone 1 CASE columns as NumPy arrays plus bitmaps."""
    import numpy as np

    ids = np.arange(nrows, dtype=np.int32)
    a_valid_bool = (ids % 17) != 0
    b_valid_bool = (ids % 19) != 0
    a_vals = np.where(a_valid_bool, ids % 250, 0).astype(np.int32)
    b_vals = np.where(b_valid_bool, ids % 80, 0).astype(np.int32)
    return [a_vals, b_vals], [validity_from_mask(a_valid_bool), validity_from_mask(b_valid_bool)]


def validity_from_mask(valid: Any) -> Any:
    """Pack a boolean validity mask into an LSB-first Arrow bitmap.

    ``True`` means the row is valid. Empty input yields an empty ``uint8``
    array so ``nrows == 0`` does not allocate a dummy byte.
    """
    import numpy as np

    mask = np.asarray(valid, dtype=bool).reshape(-1)
    if mask.size == 0:
        return np.zeros(0, dtype=np.uint8)
    return np.ascontiguousarray(np.packbits(mask, bitorder="little"))
