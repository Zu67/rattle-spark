"""Columnar batch codec shared by the Spark driver and generated Rattle kernels.

``.rsi1`` / ``.rso1`` (``RSK1`` / ``RSO1``) wire layout is frozen. Encode and
decode use NumPy structured views when ``numpy`` is installed, and a
``array.array`` / ``memoryview`` fallback otherwise. ``decode_output`` still
returns a Python ``list``; ``decode_output_numpy`` is the zero-copy columnar
API for Arrow/NumPy callers.
"""

from __future__ import annotations

import array
import struct
from typing import Any, Optional, Sequence

from rattle_core.types import DataType, Field, SqlValue, bounds

TYPE_CODE = {DataType.INT32: 1, DataType.INT64: 2, DataType.BOOL: 3}
CODE_TYPE = {code: dtype for dtype, code in TYPE_CODE.items()}
_WIDTH = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}

_NP: Any = None
_NP_TRIED = False


def _numpy():
    """Return the ``numpy`` module, or ``None`` if it is not installed."""
    global _NP, _NP_TRIED
    if not _NP_TRIED:
        _NP_TRIED = True
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            _NP = None
        else:
            _NP = np
    return _NP


def numpy_available() -> bool:
    return _numpy() is not None


def encode_arrow_table(fields: Sequence[Field], table) -> bytes:
    """Encode a PyArrow table into the kernel input format.

    Integer columns copy Arrow's data and validity buffers. Boolean columns are
    expanded from Arrow's bit packing into one byte per row, which is the layout
    the generated kernel reads. Null slots keep a zero payload.
    """
    if table.num_columns != len(fields):
        raise ValueError("column count mismatch")
    nrows = table.num_rows
    out = bytearray()
    out.extend(b"RSK1")
    out.extend(struct.pack("<II", nrows, len(fields)))
    for field in fields:
        column = table.column(field.name).combine_chunks()
        if column.offset != 0:
            column = column.slice(0)
        out.append(TYPE_CODE[field.dtype])
        out.extend(_arrow_validity(column, nrows))
        out.extend(_arrow_values(field.dtype, column, nrows))
    return bytes(out)


def _arrow_validity(column, nrows: int) -> bytes:
    if column.null_count == 0 or column.buffers()[0] is None:
        bits = bytearray((nrows + 7) // 8)
        for i in range(nrows):
            bits[i // 8] |= 1 << (i % 8)
        return bytes(bits)
    raw = column.buffers()[0].to_pybytes()
    need = (nrows + 7) // 8
    # Spark Arrow batches start at offset 0 in this driver.
    return raw[:need].ljust(need, b"\x00")


def _arrow_values(dtype: DataType, column, nrows: int) -> bytes:
    if dtype is DataType.BOOL:
        out = bytearray(nrows)
        for i in range(nrows):
            value = column[i].as_py()
            out[i] = 1 if value else 0
        return bytes(out)
    width = 4 if dtype is DataType.INT32 else 8
    data = column.buffers()[1]
    if data is None:
        return bytes(nrows * width)
    raw = bytearray(data.to_pybytes()[: nrows * width])
    if len(raw) < nrows * width:
        raw.extend(b"\x00" * (nrows * width - len(raw)))
    # Null payloads are ignored by the kernel, but zero them so the batch is canonical.
    if column.null_count:
        for i in range(nrows):
            if not column[i].is_valid:
                start = i * width
                raw[start : start + width] = b"\x00" * width
    return bytes(raw)


def encode_input(fields: Sequence[Field], columns: Sequence[Sequence[SqlValue]]) -> bytes:
    if len(fields) != len(columns):
        raise ValueError("column count mismatch")
    nrows = len(columns[0]) if columns else 0
    for column in columns:
        if len(column) != nrows:
            raise ValueError("column length mismatch")
    out = bytearray()
    out.extend(b"RSK1")
    out.extend(struct.pack("<II", nrows, len(fields)))
    np = _numpy()
    for field, column in zip(fields, columns):
        out.append(TYPE_CODE[field.dtype])
        if np is not None:
            validity, values = _encode_column_numpy(
                np, field.dtype, column, nrows, column_name=field.name
            )
        else:
            validity = _validity(column)
            values = _values(field.dtype, column)
        out.extend(validity)
        out.extend(values)
    return bytes(out)


def encode_input_numpy(
    fields: Sequence[Field],
    columns: Sequence[Any],
    nulls: Optional[Sequence[Any]] = None,
) -> bytes:
    """Encode NumPy (or Arrow-backed) columns into ``RSK1`` without a Python row loop.

    ``columns[i]`` is a 1-d array of values. ``nulls[i]``, when given, is a
    boolean mask with ``True`` = NULL (validity bit 0). Null slots are stored
    as a zero payload, matching ``encode_input``.
    """
    np = _numpy()
    if np is None:
        raise ImportError("encode_input_numpy requires numpy")
    if len(fields) != len(columns):
        raise ValueError("column count mismatch")
    nrows = int(len(columns[0])) if columns else 0
    if nulls is not None and len(nulls) != len(fields):
        raise ValueError("nulls length mismatch")
    out = bytearray()
    out.extend(b"RSK1")
    out.extend(struct.pack("<II", nrows, len(fields)))
    for i, field in enumerate(fields):
        arr = np.asarray(columns[i])
        if arr.shape != (nrows,):
            raise ValueError("column length mismatch")
        raw_null = None if nulls is None else nulls[i]
        # ``nulls=[mask, None, None]``: a None entry means that column is all-non-null.
        mask = None if raw_null is None else np.asarray(raw_null, dtype=np.bool_)
        if mask is not None and mask.shape != (nrows,):
            raise ValueError("nulls length mismatch")
        out.append(TYPE_CODE[field.dtype])
        out.extend(_validity_from_null_mask(np, mask, nrows))
        out.extend(
            _values_from_numpy(
                np, field.dtype, arr, mask, nrows, column_name=field.name
            )
        )
    return bytes(out)


def decode_input(payload: bytes) -> tuple[int, list[tuple[DataType, list[SqlValue]]]]:
    """Decode an RSK1 batch. Used by fixture tests, not by the compute kernel."""
    if len(payload) < 12 or payload[:4] != b"RSK1":
        raise ValueError("bad kernel input header")
    nrows, ncols = struct.unpack_from("<II", payload, 4)
    at = 12
    vlen = (nrows + 7) // 8
    columns: list[tuple[DataType, list[SqlValue]]] = []
    np = _numpy()
    for _ in range(ncols):
        if at >= len(payload):
            raise ValueError("truncated RSK1 column")
        code = payload[at]
        dtype = CODE_TYPE.get(code)
        if dtype is None:
            raise ValueError(f"unknown RSK1 type code {code}")
        at += 1
        width = _WIDTH[dtype]
        need = vlen + nrows * width
        if at + need > len(payload):
            raise ValueError("truncated RSK1 payload")
        validity = payload[at : at + vlen]
        at += vlen
        values_buf = payload[at : at + nrows * width]
        at += nrows * width
        if np is not None:
            values = _decode_column_numpy(np, dtype, validity, values_buf, nrows)
        else:
            values = _decode_column_py(dtype, validity, values_buf, nrows)
        columns.append((dtype, values))
    return nrows, columns


def encode_output(status: int, dtype: DataType | None, values: Sequence[SqlValue]) -> bytes:
    """Pack a Python column into ``RSO1``. Overflow is a 12-byte status-1 header."""
    if status != 0:
        return b"RSO1" + struct.pack("<II", status, 0)
    if dtype is None:
        raise ValueError("success RSO1 requires a dtype")
    nrows = len(values)
    out = bytearray()
    out.extend(b"RSO1")
    out.extend(struct.pack("<II", 0, nrows))
    out.append(TYPE_CODE[dtype])
    np = _numpy()
    if np is not None:
        validity, packed = _encode_column_numpy(np, dtype, values, nrows, column_name=None)
    else:
        validity = _validity(values)
        packed = _values(dtype, values)
    out.extend(validity)
    out.extend(packed)
    return bytes(out)


def decode_output(payload: bytes) -> tuple[int, DataType | None, list[SqlValue]]:
    parsed = _parse_rso1(payload)
    if parsed is None:
        status, _nrows = struct.unpack_from("<II", payload, 4)
        return status, None, []
    status, dtype, validity, values_buf, nrows = parsed
    np = _numpy()
    if np is not None:
        values = _decode_column_numpy(np, dtype, validity, values_buf, nrows)
    else:
        values = _decode_column_py(dtype, validity, values_buf, nrows)
    return status, dtype, values


def decode_output_numpy(
    payload: bytes,
) -> tuple[int, DataType | None, Any, Any]:
    """Columnar ``.rso1`` decode: ``(status, dtype, values, nulls)``.

    ``values`` is a 1-d NumPy array (``int32`` / ``int64`` / ``bool``).
    ``nulls`` is a boolean mask with ``True`` = NULL. Null slots keep the
    canonical zero payload. Requires ``numpy``. Overflow status returns
    ``(status, None, None, None)``.

    Returned arrays are marked read-only (``setflags(write=False)``) so a
    caller cannot silently mutate a zero-copy ``frombuffer`` view. If
    ``payload`` is a ``memoryview`` of a ``bytearray``, those views still
    *alias* the underlying buffer: mutating the ``bytearray`` (or a writable
    memoryview of it) would change the arrays. Copy if you need isolation.
    """
    np = _numpy()
    if np is None:
        raise ImportError("decode_output_numpy requires numpy")
    parsed = _parse_rso1(payload)
    if parsed is None:
        status, _nrows = struct.unpack_from("<II", payload, 4)
        return status, None, None, None
    status, dtype, validity, values_buf, nrows = parsed
    values, nulls = _numpy_column_views(np, dtype, validity, values_buf, nrows)
    if getattr(values, "flags", None) is not None:
        values.setflags(write=False)
    if getattr(nulls, "flags", None) is not None:
        nulls.setflags(write=False)
    return status, dtype, values, nulls


def _parse_rso1(
    payload: bytes,
) -> tuple[int, DataType, bytes, bytes, int] | None:
    """Return ``(status, dtype, validity, values, nrows)`` or ``None`` on overflow."""
    if len(payload) < 12 or payload[:4] != b"RSO1":
        raise ValueError("bad kernel output header")
    status, nrows = struct.unpack_from("<II", payload, 4)
    if status != 0:
        return None
    if len(payload) < 13:
        raise ValueError("truncated kernel output")
    dtype = CODE_TYPE.get(payload[12])
    if dtype is None:
        raise ValueError(f"unknown RSO1 type code {payload[12]}")
    vlen = (nrows + 7) // 8
    start = 13
    width = _WIDTH[dtype]
    need = start + vlen + nrows * width
    if len(payload) < need:
        raise ValueError("truncated kernel output")
    validity = payload[start : start + vlen]
    values_at = start + vlen
    values_buf = payload[values_at : values_at + nrows * width]
    return status, dtype, validity, values_buf, nrows


def _validity(column: Sequence[SqlValue]) -> bytes:
    bits = bytearray((len(column) + 7) // 8)
    for i, value in enumerate(column):
        if value is not None:
            bits[i // 8] |= 1 << (i % 8)
    return bytes(bits)


def _values(dtype: DataType, column: Sequence[SqlValue]) -> bytes:
    if dtype is DataType.BOOL:
        return bytes(1 if value else 0 for value in column)
    if dtype is DataType.INT32:
        packed = array.array("i", (0 if value is None else int(value) for value in column))
        return packed.tobytes()
    if dtype is DataType.INT64:
        packed = array.array("q", (0 if value is None else int(value) for value in column))
        return packed.tobytes()
    raise ValueError(dtype)


def _all_valid_bits(nrows: int) -> bytes:
    if nrows <= 0:
        return b""
    bits = bytearray((nrows + 7) // 8)
    full, rem = divmod(nrows, 8)
    bits[:full] = b"\xff" * full
    if rem:
        bits[full] = (1 << rem) - 1
    return bytes(bits)


def _validity_from_null_mask(np, mask, nrows: int) -> bytes:
    if mask is None or not bool(mask.any()):
        return _all_valid_bits(nrows)
    valid = np.packbits(~mask, bitorder="little")
    need = (nrows + 7) // 8
    return valid.tobytes().ljust(need, b"\x00")[:need]


def _column_label(column_name: Optional[str], dtype: DataType) -> str:
    if column_name:
        return f"{dtype.value} column {column_name!r}"
    return f"{dtype.value} column"


def _is_object_array(arr) -> bool:
    return getattr(arr, "dtype", None) == object or getattr(arr.dtype, "kind", "") == "O"


def _is_numpy_bool_dtype(np, dtype) -> bool:
    if dtype == np.bool_ or getattr(dtype, "kind", "") == "b":
        return True
    try:
        return np.issubdtype(dtype, np.bool_)
    except (TypeError, ValueError):
        return False


def _is_exact_int_value(np, value) -> bool:
    """True for Python ``int`` / ``np.integer``, not ``bool`` / ``np.bool_``."""
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, np.bool_):
        return False
    return isinstance(value, np.integer)


def _is_exact_bool_or_int_value(np, value) -> bool:
    """BOOL payload: Python/NumPy bool, or exact integer (``256`` stays True)."""
    if value is None:
        return False
    if isinstance(value, bool) or isinstance(value, np.bool_):
        return True
    return _is_exact_int_value(np, value)


def _is_float_value(np, value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return True
    dt = getattr(value, "dtype", None)
    return dt is not None and np.issubdtype(dt, np.floating)


def _reject_int_array_dtype(np, arr, dtype: DataType, column_name: Optional[str]) -> None:
    """INT32/INT64 columns accept only NumPy integer dtypes ``i``/``u``.

    Explicitly reject ``bool_``, ``datetime64``, ``timedelta64``, ``complex``,
    floating, and string/bytes/unicode — including the NumPy gotcha that
    ``bool_`` is a subtype of integer.
    """
    if _is_object_array(arr):
        return
    kind = getattr(arr.dtype, "kind", "")
    if _is_numpy_bool_dtype(np, arr.dtype) or kind == "b":
        raise TypeError(
            f"{_column_label(column_name, dtype)} cannot be encoded from bool dtype {arr.dtype}"
        )
    if kind not in "iu":
        if kind == "f" or np.issubdtype(arr.dtype, np.floating):
            raise TypeError(
                f"floating-point arrays cannot be encoded as integers "
                f"({_column_label(column_name, dtype)} got {arr.dtype})"
            )
        raise TypeError(
            f"{_column_label(column_name, dtype)} requires an integer dtype "
            f"(NumPy kind i/u); got {arr.dtype}"
        )


def _reject_bool_array_dtype(np, arr, column_name: Optional[str]) -> None:
    """BOOL columns reject floats and non-bool/non-integer dtypes.

    Integer dtypes stay allowed so ``256`` encodes as True (not ``uint8`` wrap).
    """
    if _is_object_array(arr):
        return
    kind = getattr(arr.dtype, "kind", "")
    if kind in "biu" or _is_numpy_bool_dtype(np, arr.dtype):
        return
    if kind == "f" or np.issubdtype(arr.dtype, np.floating):
        raise TypeError(
            f"floating-point arrays cannot be encoded as booleans "
            f"({_column_label(column_name, DataType.BOOL)} got {arr.dtype})"
        )
    raise TypeError(
        f"{_column_label(column_name, DataType.BOOL)} cannot be encoded from "
        f"dtype {arr.dtype} (floats and non-bool/non-integer dtypes are rejected)"
    )


def _live_object_values(arr, mask):
    values = arr.tolist() if hasattr(arr, "tolist") else list(arr)
    if mask is None:
        return values
    flags = mask.tolist() if hasattr(mask, "tolist") else list(mask)
    return [value for value, is_null in zip(values, flags) if not is_null]


def _check_int_object_values(np, arr, dtype: DataType, mask, column_name: Optional[str]) -> None:
    """Validate unmasked object-array slots as exact ints; skip NULL-masked slots."""
    from decimal import Decimal

    lo, hi = bounds(dtype)
    label = _column_label(column_name, dtype)
    for value in _live_object_values(arr, mask):
        if value is None:
            raise TypeError(f"None in {label} requires a nulls mask")
        if isinstance(value, bool) or isinstance(value, np.bool_):
            raise TypeError(f"bool values cannot be encoded as {label}")
        if _is_float_value(np, value) or isinstance(value, Decimal):
            raise TypeError(f"floating-point values cannot be encoded as {label}")
        if isinstance(value, (str, bytes, bytearray)):
            raise TypeError(f"string/bytes values cannot be encoded as {label}")
        if isinstance(value, complex) or type(value).__name__ == "complex":
            raise TypeError(f"complex values cannot be encoded as {label}")
        if not _is_exact_int_value(np, value):
            raise TypeError(
                f"{label} object arrays accept only exact Python int / np.integer; "
                f"got {type(value).__name__}"
            )
        iv = int(value)
        if iv < lo or iv > hi:
            raise OverflowError(f"{dtype.value} value {iv} is out of range")


def _check_bool_object_values(np, arr, mask, column_name: Optional[str]) -> None:
    """Validate unmasked object BOOL slots; ``None`` without a mask is not False."""
    from decimal import Decimal

    label = _column_label(column_name, DataType.BOOL)
    for value in _live_object_values(arr, mask):
        if value is None:
            raise TypeError(f"None in {label} requires a nulls mask")
        if _is_float_value(np, value) or isinstance(value, Decimal):
            raise TypeError(f"floating-point values cannot be encoded as {label}")
        if isinstance(value, (str, bytes, bytearray)):
            raise TypeError(f"string/bytes values cannot be encoded as {label}")
        if isinstance(value, complex) or type(value).__name__ == "complex":
            raise TypeError(f"complex values cannot be encoded as {label}")
        if not _is_exact_bool_or_int_value(np, value):
            raise TypeError(
                f"{label} object arrays accept only bool or exact integers; "
                f"got {type(value).__name__}"
            )


def _check_int_range_numpy(np, arr, dtype: DataType, mask, column_name: Optional[str] = None) -> None:
    """Raise ``OverflowError`` if a non-null integer is outside the target width."""
    if dtype not in (DataType.INT32, DataType.INT64):
        return
    if _is_object_array(arr):
        _check_int_object_values(np, arr, dtype, mask, column_name)
        return
    _reject_int_array_dtype(np, arr, dtype, column_name)
    lo, hi = bounds(dtype)
    live = arr if mask is None else arr[~mask]
    if getattr(live, "size", 0) == 0:
        return
    mn = int(live.min())
    mx = int(live.max())
    if mn < lo or mx > hi:
        raise OverflowError(
            f"{dtype.value} value outside [{lo}, {hi}] (min={mn}, max={mx})"
        )


def _bool_uint8(np, arr, nrows: int, mask=None, column_name: Optional[str] = None):
    """``True`` iff nonzero, *before* any ``uint8`` cast (so ``256`` stays True)."""
    if _is_object_array(arr):
        _check_bool_object_values(np, arr, mask, column_name)
        out = np.zeros(nrows, dtype=np.uint8)
        values = arr.tolist() if hasattr(arr, "tolist") else list(arr)
        flags = None if mask is None else (mask.tolist() if hasattr(mask, "tolist") else list(mask))
        for i, value in enumerate(values):
            if flags is not None and flags[i]:
                continue
            if value is not None and value != 0:
                out[i] = 1
        return out
    _reject_bool_array_dtype(np, arr, column_name)
    return np.where(arr != 0, np.uint8(1), np.uint8(0))


def _values_from_numpy(
    np,
    dtype: DataType,
    arr,
    mask,
    nrows: int,
    column_name: Optional[str] = None,
) -> bytes:
    if dtype is DataType.BOOL:
        out = np.zeros(nrows, dtype=np.uint8)
        packed = _bool_uint8(np, arr, nrows, mask=mask, column_name=column_name)
        if mask is None:
            out[:] = packed
        else:
            live = ~mask
            out[live] = packed[live]
        return out.tobytes()
    _reject_int_array_dtype(np, arr, dtype, column_name)
    _check_int_range_numpy(np, arr, dtype, mask, column_name)
    np_dtype = np.dtype("<i4") if dtype is DataType.INT32 else np.dtype("<i8")
    vals = np.zeros(nrows, dtype=np_dtype)
    if _is_object_array(arr):
        live_idx = np.arange(nrows) if mask is None else np.flatnonzero(~mask)
        if live_idx.size:
            values = arr.tolist() if hasattr(arr, "tolist") else list(arr)
            packed = [int(values[int(i)]) for i in live_idx]
            vals[live_idx] = np.array(packed, dtype=np_dtype)
        return vals.tobytes()
    src = np.asarray(arr, dtype=np_dtype)
    if mask is None:
        vals[:] = src
    else:
        live = ~mask
        vals[live] = src[live]
    return vals.tobytes()


def _encode_column_numpy(
    np,
    dtype: DataType,
    column: Sequence[SqlValue],
    nrows: int,
    column_name: Optional[str] = None,
) -> tuple[bytes, bytes]:
    if nrows == 0:
        return b"", b""
    raw = np.asarray(column)
    if dtype is DataType.BOOL:
        if _is_object_array(raw):
            nulls = np.fromiter((v is None for v in column), dtype=np.bool_, count=nrows)
            # List encode treats None as NULL; still reject non-bool/non-int live slots.
            filled = _bool_uint8(np, raw, nrows, mask=nulls, column_name=column_name)
            return _validity_from_null_mask(np, nulls, nrows), filled.tobytes()
        arr = _bool_uint8(np, raw, nrows, column_name=column_name)
        return _all_valid_bits(nrows), np.ascontiguousarray(arr).tobytes()
    if _is_object_array(raw):
        nulls = np.fromiter((v is None for v in column), dtype=np.bool_, count=nrows)
        _check_int_range_numpy(np, raw, dtype, nulls, column_name)
        np_dtype = np.dtype("<i4") if dtype is DataType.INT32 else np.dtype("<i8")
        filled = np.zeros(nrows, dtype=np_dtype)
        live = ~nulls
        if live.any():
            filled[live] = np.array(
                [int(v) for v, n in zip(column, nulls) if not n], dtype=np_dtype
            )
        return _validity_from_null_mask(np, nulls, nrows), filled.tobytes()
    _reject_int_array_dtype(np, raw, dtype, column_name)
    _check_int_range_numpy(np, raw, dtype, None, column_name)
    np_dtype = np.dtype("<i4") if dtype is DataType.INT32 else np.dtype("<i8")
    arr = np.asarray(raw, dtype=np_dtype)
    return _all_valid_bits(nrows), np.ascontiguousarray(arr).tobytes()


def _numpy_column_views(np, dtype: DataType, validity: bytes, values_buf: bytes, nrows: int):
    if nrows == 0:
        if dtype is DataType.BOOL:
            values = np.empty(0, dtype=np.bool_)
        elif dtype is DataType.INT32:
            values = np.empty(0, dtype=np.dtype("<i4"))
        else:
            values = np.empty(0, dtype=np.dtype("<i8"))
        return values, np.empty(0, dtype=np.bool_)
    bits = np.unpackbits(np.frombuffer(validity, dtype=np.uint8), bitorder="little")[:nrows]
    nulls = bits == 0
    if dtype is DataType.BOOL:
        raw = np.frombuffer(values_buf, dtype=np.uint8, count=nrows)
        values = raw != 0
    elif dtype is DataType.INT32:
        values = np.frombuffer(values_buf, dtype=np.dtype("<i4"), count=nrows)
    else:
        values = np.frombuffer(values_buf, dtype=np.dtype("<i8"), count=nrows)
    return values, nulls


def _decode_column_numpy(np, dtype: DataType, validity: bytes, values_buf: bytes, nrows: int) -> list[SqlValue]:
    if nrows == 0:
        return []
    values, nulls = _numpy_column_views(np, dtype, validity, values_buf, nrows)
    if dtype is DataType.BOOL:
        py_vals: list[SqlValue] = values.tolist()
    else:
        py_vals = values.tolist()
    if nulls.any():
        for i in np.flatnonzero(nulls):
            py_vals[int(i)] = None
    return py_vals


def _decode_column_py(dtype: DataType, validity: bytes, values_buf: bytes, nrows: int) -> list[SqlValue]:
    if nrows == 0:
        return []
    width = _WIDTH[dtype]
    vlen = (nrows + 7) // 8
    if len(validity) < vlen or len(values_buf) < nrows * width:
        raise ValueError("truncated kernel output")
    if dtype is DataType.BOOL:
        py_vals: list[SqlValue] = [bool(b) for b in values_buf[:nrows]]
    elif dtype is DataType.INT32:
        packed = array.array("i")
        packed.frombytes(values_buf[: nrows * 4])
        py_vals = packed.tolist()
    else:
        packed = array.array("q")
        packed.frombytes(values_buf[: nrows * 8])
        py_vals = packed.tolist()
    if len(py_vals) != nrows:
        raise ValueError("truncated kernel output")
    for i in range(nrows):
        if not ((validity[i // 8] >> (i % 8)) & 1):
            py_vals[i] = None
    return py_vals
