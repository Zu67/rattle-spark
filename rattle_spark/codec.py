"""Columnar batch codec shared by the Spark driver and generated Rattle kernels."""

from __future__ import annotations

import array
import struct
from typing import Sequence

from rattle_spark.types import DataType, Field, SqlValue

TYPE_CODE = {DataType.INT32: 1, DataType.INT64: 2, DataType.BOOL: 3}
CODE_TYPE = {code: dtype for dtype, code in TYPE_CODE.items()}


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
    for field, column in zip(fields, columns):
        out.append(TYPE_CODE[field.dtype])
        out.extend(_validity(column))
        out.extend(_values(field.dtype, column))
    return bytes(out)


def decode_input(payload: bytes) -> tuple[int, list[tuple[DataType, list[SqlValue]]]]:
    """Decode an RSK1 batch. Used by fixture tests, not by the compute kernel."""
    if len(payload) < 12 or payload[:4] != b"RSK1":
        raise ValueError("bad kernel input header")
    nrows, ncols = struct.unpack_from("<II", payload, 4)
    at = 12
    vlen = (nrows + 7) // 8
    columns: list[tuple[DataType, list[SqlValue]]] = []
    for _ in range(ncols):
        if at >= len(payload):
            raise ValueError("truncated RSK1 column")
        dtype = CODE_TYPE[payload[at]]
        at += 1
        validity = payload[at : at + vlen]
        at += vlen
        width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[dtype]
        values_at = at
        at += nrows * width
        values: list[SqlValue] = []
        for i in range(nrows):
            valid = (validity[i // 8] >> (i % 8)) & 1
            offset = values_at + i * width
            if dtype is DataType.BOOL:
                value: SqlValue = bool(payload[offset])
            elif dtype is DataType.INT32:
                value = struct.unpack_from("<i", payload, offset)[0]
            else:
                value = struct.unpack_from("<q", payload, offset)[0]
            values.append(value if valid else None)
        columns.append((dtype, values))
    return nrows, columns


def decode_output(payload: bytes) -> tuple[int, DataType | None, list[SqlValue]]:
    if len(payload) < 12 or payload[:4] != b"RSO1":
        raise ValueError("bad kernel output header")
    status, nrows = struct.unpack_from("<II", payload, 4)
    if status != 0:
        return status, None, []
    if len(payload) < 13:
        raise ValueError("truncated kernel output")
    dtype = CODE_TYPE[payload[12]]
    valid_len = (nrows + 7) // 8
    start = 13
    validity = payload[start : start + valid_len]
    values_at = start + valid_len
    values: list[SqlValue] = []
    width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[dtype]
    for i in range(nrows):
        valid = (validity[i // 8] >> (i % 8)) & 1
        offset = values_at + i * width
        if dtype is DataType.BOOL:
            raw = payload[offset]
            value: SqlValue = bool(raw)
        elif dtype is DataType.INT32:
            value = struct.unpack_from("<i", payload, offset)[0]
        else:
            value = struct.unpack_from("<q", payload, offset)[0]
        values.append(value if valid else None)
    return status, dtype, values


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
