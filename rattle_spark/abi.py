"""In-process C-ABI / Arrow-buffer harness for unproved Rattle shared libraries.

The harness calls ``rattle_run_buffers`` through ctypes, passing validity
bitmaps and typed value pointers. Compute therefore runs on memory buffers
and does not encode or decode ``RSK1``/``RSO1``.

Output is a zero-copy Arrow/NumPy view of the kernel buffers
(``pa.Array.from_buffers`` / ``np.frombuffer``). Python list materialization
is lazy and is not on the timed hot path. See
``docs/c-abi-proof-bridge.md``.

This path is ``rattle link --unproved --image`` only. It is not an
end-to-end ``rattle verdict`` artifact. See ``rattle_spark.boundary``.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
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
from rattle_spark.idents import col_ident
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


def _uint8_view(buf: Any, nbytes: int):
    """Zero-copy ``uint8`` view of ``nbytes`` from a bitmap or Arrow buffer."""
    import numpy as np

    if nbytes <= 0:
        return np.zeros(0, dtype=np.uint8)
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf.reshape(-1), dtype=np.uint8)
        if arr.size < nbytes:
            raise ValueError(f"validity bitmap is {arr.size} bytes, need at least {nbytes}")
        return arr[:nbytes]
    if isinstance(buf, ctypes.Array):
        arr = np.ctypeslib.as_array(buf)
        return np.ascontiguousarray(arr, dtype=np.uint8)[:nbytes]
    try:
        view = np.frombuffer(buf, dtype=np.uint8, count=nbytes)
        return view
    except (TypeError, ValueError, BufferError):
        pass
    address = getattr(buf, "address", None)
    if address is not None:
        raw = (ctypes.c_uint8 * nbytes).from_address(int(address))
        return np.ctypeslib.as_array(raw)
    return np.frombuffer(memoryview(buf), dtype=np.uint8, count=nbytes)


def _value_view(dtype: DataType, nrows: int, raw: Any):
    """Zero-copy typed view of ``nrows`` values."""
    import numpy as np

    expected = np.dtype(_numpy_dtype(dtype))
    if nrows <= 0:
        return np.zeros(0, dtype=expected)
    if isinstance(raw, np.ndarray):
        arr = raw.reshape(-1)[:nrows]
        if arr.dtype != expected:
            arr = np.asarray(arr, dtype=expected)
        return np.ascontiguousarray(arr)
    if isinstance(raw, ctypes.Array):
        return np.ctypeslib.as_array(raw)[:nrows]
    try:
        return np.frombuffer(raw, dtype=expected, count=nrows)
    except (TypeError, ValueError, BufferError):
        pass
    address = getattr(raw, "address", None)
    if address is not None:
        ctype = _ctype(dtype)
        ptr = ctypes.cast(int(address), ctypes.POINTER(ctype))
        return np.ctypeslib.as_array(ptr, shape=(nrows,))
    return np.frombuffer(memoryview(raw), dtype=expected, count=nrows)


def validity_mask(valid: Any, nrows: int):
    """LSB-first validity bits as a length-``nrows`` boolean array."""
    import numpy as np

    if nrows <= 0:
        return np.zeros(0, dtype=bool)
    bits = _uint8_view(valid, validity_len(nrows))
    return np.unpackbits(bits, bitorder="little")[:nrows].astype(bool, copy=False)


def unpack_values(
    dtype: DataType,
    nrows: int,
    valid: Any,
    raw: Any,
) -> list[SqlValue]:
    """Decode validity + values into Python objects.

    The Arrow/NumPy hot path does not call this. It builds a zero-copy
    ``pyarrow.Array`` / NumPy view instead. The implementation is a single
    vectorized NumPy pass so tests that still want a Python list stay
    bit-for-bit equal to the historical per-element loop.
    """
    import numpy as np

    if nrows <= 0:
        return []
    mask = validity_mask(valid, nrows)
    values = _value_view(dtype, nrows, raw)
    out = np.empty(nrows, dtype=object)
    if dtype is DataType.BOOL:
        out[:] = values.astype(bool, copy=False)
    else:
        out[:] = values
    if not bool(mask.all()):
        out[~mask] = None
    return out.tolist()


def array_from_numpy_buffers(
    dtype: DataType,
    nrows: int,
    valid: Any,
    values: Any,
    keep: list[Any] | None = None,
):
    """Zero-copy Arrow array over NumPy validity and value buffers.

    INT32/INT64 value buffers are ``pa.Array.from_buffers`` views of the
    same memory. BOOL is one ``np.packbits(..., bitorder="little")`` because
    the C-ABI stores one byte per bool while Arrow stores one bit.
    """
    import numpy as np
    import pyarrow as pa

    pa_type = _expected_arrow_type(dtype)
    if nrows <= 0:
        return pa.array([], type=pa_type)
    valid_u8 = np.ascontiguousarray(np.asarray(valid).reshape(-1), dtype=np.uint8)
    if valid_u8.size < validity_len(nrows):
        raise ValueError("validity bitmap is truncated")
    valid_u8 = valid_u8[: validity_len(nrows)]
    if dtype is DataType.BOOL:
        packed = np.packbits(
            np.ascontiguousarray(np.asarray(values).reshape(-1)[:nrows], dtype=np.uint8).astype(
                bool, copy=False
            ),
            bitorder="little",
        )
        data_np = np.ascontiguousarray(packed, dtype=np.uint8)
    else:
        expected = np.dtype(_numpy_dtype(dtype))
        data_np = np.ascontiguousarray(np.asarray(values).reshape(-1)[:nrows], dtype=expected)
    valid_buf = pa.py_buffer(valid_u8)
    data_buf = pa.py_buffer(data_np)
    if keep is not None:
        keep.extend([valid_u8, data_np, valid_buf, data_buf])
    return pa.Array.from_buffers(pa_type, int(nrows), [valid_buf, data_buf])


def _bool_bytes_from_arrow(column: Any, nrows: int):
    """Expand an Arrow bit-packed boolean column into C-ABI ``uint8`` 0/1 bytes."""
    import numpy as np

    if nrows <= 0:
        return np.zeros(0, dtype=np.uint8)
    buffers = column.buffers()
    data = buffers[1] if len(buffers) > 1 else None
    vlen = validity_len(nrows)
    if data is None:
        return np.zeros(max(nrows, 1), dtype=np.uint8)
    _require_buffer("bool values", data, vlen, 1)
    bits = _uint8_view(data, vlen)
    unpacked = np.unpackbits(bits, bitorder="little")[:nrows]
    return np.ascontiguousarray(unpacked, dtype=np.uint8)


def _all_valid_bitmap(nrows: int):
    import numpy as np

    vlen = validity_len(nrows)
    return np.full(max(vlen, 1), 0xFF, dtype=np.uint8)


def _allocate_output(dtype: DataType, nrows: int):
    import numpy as np

    vlen = validity_len(nrows)
    out_valid = np.zeros(max(vlen, 1), dtype=np.uint8)
    out_values = np.zeros(max(nrows, 1), dtype=_numpy_dtype(dtype))
    return out_valid, out_values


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
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        fields.append((f"{ident}_valid", ctypes.POINTER(ctypes.c_uint8)))
        fields.append((f"{ident}_values", ctypes.POINTER(_ctype(field.dtype))))
    fields.append(("out_valid", ctypes.POINTER(ctypes.c_uint8)))
    fields.append(("out_values", ctypes.POINTER(_ctype(out_dtype))))
    return type("RattleBatch", (ctypes.Structure,), {"_fields_": fields})


@dataclass
class HarnessResult:
    """Result of one unproved ``.so`` call.

    ``arrow`` / ``numpy_values`` / ``numpy_valid`` are zero-copy views of the
    kernel's output buffers. ``values`` materializes a Python list lazily and
    is not on the timed Arrow/NumPy hot path.
    """

    status: int
    dtype: DataType
    proved: bool
    verdict: str
    proof_boundary: str
    artifact: str
    seconds: float
    arrow: Any = None
    numpy_values: Any = None
    numpy_valid: Any = None
    _values: list[SqlValue] | None = field(default=None, repr=False)
    _keep: Any = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    @property
    def values(self) -> list[SqlValue]:
        if self._values is not None:
            return self._values
        if self.arrow is not None:
            self._values = self.arrow.to_pylist()
            return self._values
        if self.numpy_values is not None:
            nrows = int(len(self.numpy_values))
            valid = self.numpy_valid if self.numpy_valid is not None else b""
            self._values = unpack_values(self.dtype, nrows, valid, self.numpy_values)
            return self._values
        self._values = []
        return self._values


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
        import numpy as np

        arrow = None
        try:
            arrow = array_from_numpy_buffers(self.out_dtype, 0, np.zeros(0, dtype=np.uint8), np.zeros(0))
        except ImportError:
            pass
        return HarnessResult(
            status=STATUS_OK,
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=0.0,
            arrow=arrow,
            numpy_values=np.zeros(0, dtype=_numpy_dtype(self.out_dtype)),
            numpy_valid=np.zeros(0, dtype=np.uint8),
            _values=[],
        )

    def _result(
        self,
        status: int,
        elapsed: float,
        nrows: int,
        out_valid: Any,
        out_values: Any,
        keep: list[Any] | None = None,
    ) -> HarnessResult:
        if status == STATUS_OVERFLOW:
            return HarnessResult(
                status=status,
                dtype=self.out_dtype,
                proved=False,
                verdict=self.verdict,
                proof_boundary=self.proof_boundary,
                artifact=self.artifact,
                seconds=elapsed,
                _values=[],
                _keep=keep,
            )
        keep = list(keep or [])
        values_view = out_values[:nrows] if nrows else out_values[:0]
        valid_view = out_valid[: validity_len(nrows)]
        keep.extend([out_valid, out_values, values_view, valid_view])
        arrow = None
        try:
            arrow = array_from_numpy_buffers(self.out_dtype, nrows, valid_view, values_view, keep)
        except ImportError:
            pass
        return HarnessResult(
            status=status,
            dtype=self.out_dtype,
            proved=False,
            verdict=self.verdict,
            proof_boundary=self.proof_boundary,
            artifact=self.artifact,
            seconds=elapsed,
            arrow=arrow,
            numpy_values=values_view,
            numpy_valid=valid_view,
            _keep=keep,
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
        out_valid, out_values = _allocate_output(self.out_dtype, nrows)
        keep: list[Any] = [valid_bufs, value_bufs, out_valid, out_values]
        batch = self.batch_type()
        batch.nrows = nrows
        for index, (field, valid, values) in enumerate(
            zip(self.project.inputs, valid_bufs, value_bufs)
        ):
            ident = col_ident(index)
            valid_arr = (ctypes.c_uint8 * max(len(valid), 1)).from_buffer(valid)
            keep.append(valid_arr)
            setattr(batch, f"{ident}_valid", ctypes.cast(valid_arr, ctypes.POINTER(ctypes.c_uint8)))
            setattr(batch, f"{ident}_values", ctypes.cast(values, ctypes.POINTER(_ctype(field.dtype))))
        batch.out_valid = out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        batch.out_values = out_values.ctypes.data_as(ctypes.POINTER(_ctype(self.out_dtype)))
        keep.append(batch)
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        return self._result(status, elapsed, nrows, out_valid, out_values, keep)

    def run_numpy(self, arrays: Sequence[Any], masks: Sequence[Any] | None = None) -> HarnessResult:
        """Zero-copy path: pass NumPy value arrays and LSB-first validity bytes.

        Output is a NumPy/Arrow buffer view. The Python ``values`` list is
        materialized only if a caller asks for it.
        """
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
        out_valid, out_values = _allocate_output(self.out_dtype, nrows)
        keep: list[Any] = [valid_bufs, value_bufs, out_valid, out_values]
        batch = self.batch_type()
        batch.nrows = nrows
        for index, (field, valid, values) in enumerate(
            zip(self.project.inputs, valid_bufs, value_bufs)
        ):
            ident = col_ident(index)
            setattr(batch, f"{ident}_valid", valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
            setattr(
                batch,
                f"{ident}_values",
                values.ctypes.data_as(ctypes.POINTER(_ctype(field.dtype))),
            )
        batch.out_valid = out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        batch.out_values = out_values.ctypes.data_as(ctypes.POINTER(_ctype(self.out_dtype)))
        keep.append(batch)
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        return self._result(status, elapsed, nrows, out_valid, out_values, keep)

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
        for index, field in enumerate(self.project.inputs):
            ident = col_ident(index)
            column = _zero_offset_array(table.column(field.name))
            keep_alive.append(column)
            expected = _expected_arrow_type(field.dtype)
            if column.type != expected:
                raise TypeError(
                    f"column {field.name} type {column.type} does not match kernel {expected}"
                )
            buffers = column.buffers()
            if column.null_count == 0 or buffers[0] is None:
                valid = _all_valid_bitmap(nrows)
                keep_alive.append(valid)
                valid_ptr = valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            else:
                _require_buffer(f"{field.name} validity", buffers[0], vlen, 1)
                addr = buffers[0].address
                valid_ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_uint8))
                keep_alive.append(buffers[0])
            if field.dtype is DataType.BOOL:
                values = _bool_bytes_from_arrow(column, nrows)
                keep_alive.append(values)
                value_ptr = values.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            else:
                data = buffers[1]
                itemsize = _ITEMSIZE[field.dtype]
                _require_buffer(f"{field.name} values", data, nrows * itemsize, itemsize)
                keep_alive.append(data)
                value_ptr = ctypes.cast(data.address, ctypes.POINTER(_ctype(field.dtype)))
            setattr(batch, f"{ident}_valid", valid_ptr)
            setattr(batch, f"{ident}_values", value_ptr)
        out_valid, out_values = _allocate_output(self.out_dtype, nrows)
        keep_alive.extend([out_valid, out_values, batch])
        batch.out_valid = out_valid.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        batch.out_values = out_values.ctypes.data_as(ctypes.POINTER(_ctype(self.out_dtype)))
        started = time.perf_counter()
        status = int(self._run(ctypes.byref(batch)))
        elapsed = time.perf_counter() - started
        return self._result(status, elapsed, nrows, out_valid, out_values, keep_alive)

    def run_arrow(self, table) -> HarnessResult:
        """Alias for :meth:`run_arrow_table`."""
        return self.run_arrow_table(table)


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
