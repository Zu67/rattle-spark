"""Bit-exact ``.rsi1`` / ``.rso1`` codec tests: NumPy path vs pure-Python fallback."""

from __future__ import annotations

import unittest

from rattle_core import codec as codec_mod
from rattle_core.codec import (
    decode_input,
    decode_output,
    decode_output_numpy,
    encode_input,
    encode_output,
    numpy_available,
)
from rattle_core.types import INT32_MAX, INT32_MIN, INT64_MAX, INT64_MIN, DataType, Field

I32 = DataType.INT32
I64 = DataType.INT64
BOOL = DataType.BOOL


def _force_numpy(enabled: bool):
    codec_mod._NP_TRIED = True
    if enabled:
        import numpy as np

        codec_mod._NP = np
    else:
        codec_mod._NP = None


class CodecParityTests(unittest.TestCase):
    def tearDown(self):
        codec_mod._NP = None
        codec_mod._NP_TRIED = False

    def _roundtrip_column(self, field: Field, column):
        payload_np = None
        payload_py = None
        if numpy_available():
            _force_numpy(True)
            payload_np = encode_input((field,), (column,))
            status_np, dtype_np, values_np = decode_output(
                encode_output(0, field.dtype, column)
            )
            nrows, decoded_np = decode_input(payload_np)
            self.assertEqual(nrows, len(column))
            self.assertEqual(decoded_np[0][1], list(column))
            self.assertEqual(status_np, 0)
            self.assertEqual(dtype_np, field.dtype)
            self.assertEqual(values_np, list(column))
        _force_numpy(False)
        payload_py = encode_input((field,), (column,))
        rso1_py = encode_output(0, field.dtype, column)
        status_py, dtype_py, values_py = decode_output(rso1_py)
        nrows, decoded_py = decode_input(payload_py)
        self.assertEqual(decoded_py[0][1], list(column))
        self.assertEqual(status_py, 0)
        self.assertEqual(dtype_py, field.dtype)
        self.assertEqual(values_py, list(column))
        if payload_np is not None:
            self.assertEqual(payload_np, payload_py)
            _force_numpy(True)
            rso1_np = encode_output(0, field.dtype, column)
            self.assertEqual(rso1_np, rso1_py)
            self.assertEqual(decode_output(rso1_np), decode_output(rso1_py))

    def test_int32_non_null_bounds(self):
        field = Field("a", I32, False)
        self._roundtrip_column(field, [0, 1, -1, INT32_MIN, INT32_MAX, 42])

    def test_int32_nullable(self):
        field = Field("a", I32, True)
        self._roundtrip_column(field, [None, 0, None, INT32_MIN, INT32_MAX, 7])

    def test_int64_nullable_bounds(self):
        field = Field("a", I64, True)
        self._roundtrip_column(field, [None, -1, 0, 1, INT64_MIN, INT64_MAX])

    def test_bool_nullable(self):
        field = Field("a", BOOL, True)
        self._roundtrip_column(field, [True, False, None, True, None, False])

    def test_empty_batch(self):
        field = Field("a", I32, True)
        self._roundtrip_column(field, [])

    def test_one_row(self):
        self._roundtrip_column(Field("a", I32, False), [123])
        self._roundtrip_column(Field("a", BOOL, True), [None])

    def test_overflow_status_has_no_body(self):
        payload = encode_output(1, None, [])
        self.assertEqual(payload[:4], b"RSO1")
        status, dtype, values = decode_output(payload)
        self.assertEqual(status, 1)
        self.assertIsNone(dtype)
        self.assertEqual(values, [])
        if numpy_available():
            st, dt, vals, nulls = decode_output_numpy(payload)
            self.assertEqual(st, 1)
            self.assertIsNone(dt)
            self.assertIsNone(vals)
            self.assertIsNone(nulls)

    def test_100k_int64_and_bool_bit_identical(self):
        if not numpy_available():
            self.skipTest("numpy required for this size check's numpy path")
        n = 100_000
        i64 = [None if i % 19 == 0 else ((i * 17) % 90) - 40 for i in range(n)]
        flags = [None if i % 11 == 0 else (i % 2 == 0) for i in range(n)]
        self._roundtrip_column(Field("a", I64, True), i64)
        self._roundtrip_column(Field("b", BOOL, True), flags)

    def test_100k_int32_nullable_bit_identical(self):
        if not numpy_available():
            self.skipTest("numpy required for this size check's numpy path")
        n = 100_000
        column = [None if i % 17 == 0 else ((i * 13) % 80) - 10 for i in range(n)]
        field = Field("a", I32, True)
        _force_numpy(True)
        rsk_np = encode_input((field,), (column,))
        rso_np = encode_output(0, I32, column)
        _force_numpy(False)
        rsk_py = encode_input((field,), (column,))
        rso_py = encode_output(0, I32, column)
        self.assertEqual(rsk_np, rsk_py)
        self.assertEqual(rso_np, rso_py)
        _force_numpy(True)
        self.assertEqual(decode_output(rso_np)[2], column)
        _force_numpy(False)
        self.assertEqual(decode_output(rso_py)[2], column)

    def test_decode_output_numpy_matches_list(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("a", I32, True)
        column = [None, 0, 1, -1, INT32_MIN, INT32_MAX]
        payload = encode_output(0, I32, column)
        status, dtype, values = decode_output(payload)
        st, dt, arr, nulls = decode_output_numpy(payload)
        self.assertEqual((status, dtype, values), (st, dt, column))
        self.assertEqual(st, 0)
        self.assertTrue(np.array_equal(nulls, [True, False, False, False, False, False]))
        self.assertEqual(int(arr[1]), 0)
        self.assertEqual(int(arr[4]), INT32_MIN)
        rebuilt = [None if n else int(v) for v, n in zip(arr.tolist(), nulls.tolist())]
        self.assertEqual(rebuilt, values)

    def test_encode_input_numpy_matches_list(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("a", I32, True)
        column = [None, 3, None, -8]
        listed = encode_input((field,), (column,))
        values = np.array([0, 3, 0, -8], dtype=np.dtype("<i4"))
        nulls = np.array([True, False, True, False])
        from rattle_core.codec import encode_input_numpy

        packed = encode_input_numpy((field,), (values,), (nulls,))
        self.assertEqual(packed, listed)


if __name__ == "__main__":
    unittest.main()
