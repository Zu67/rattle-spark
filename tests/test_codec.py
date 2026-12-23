"""Bit-exact ``.rsi1`` / ``.rso1`` codec tests: NumPy path vs pure-Python fallback."""

from __future__ import annotations

import unittest

from rattle_core import codec as codec_mod
from rattle_core.codec import (
    decode_input,
    decode_output,
    decode_output_numpy,
    encode_input,
    encode_input_numpy,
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

    def test_bool_wide_int_256_is_true(self):
        """``256`` must encode as True, not wrap mod 256 to False."""
        field = Field("a", BOOL, False)
        column = [256, 0, 1, 512]
        if numpy_available():
            _force_numpy(True)
            rsk_np = encode_input((field,), (column,))
            from rattle_core.codec import encode_input_numpy
            import numpy as np

            packed = encode_input_numpy((field,), (np.array(column, dtype=np.int64),))
            self.assertEqual(packed, rsk_np)
            _force_numpy(True)
            _, decoded_np = decode_input(rsk_np)
            self.assertEqual(decoded_np[0][1], [True, False, True, True])
        _force_numpy(False)
        rsk_py = encode_input((field,), (column,))
        _, decoded_py = decode_input(rsk_py)
        self.assertEqual(decoded_py[0][1], [True, False, True, True])
        if numpy_available():
            self.assertEqual(rsk_np, rsk_py)

    def test_bool_object_none_does_not_raise_overflow(self):
        field = Field("a", BOOL, True)
        column = [None, 256, False, True]
        if numpy_available():
            _force_numpy(True)
        payload = encode_input((field,), (column,))
        _, decoded = decode_input(payload)
        self.assertEqual(decoded[0][1], [None, True, False, True])

    def test_truncated_rso1_raises_value_error(self):
        field = Field("a", I32, False)
        full = encode_output(0, I32, [1, 2, 3])
        truncated = full[:-2]
        for enabled in ((True, False) if numpy_available() else (False,)):
            _force_numpy(enabled)
            with self.assertRaises(ValueError):
                decode_output(truncated)
            if enabled:
                with self.assertRaises(ValueError):
                    decode_output_numpy(truncated)

    def test_unknown_rso1_type_code_raises_value_error(self):
        payload = bytearray(encode_output(0, I32, [1]))
        payload[12] = 99
        bad = bytes(payload)
        for enabled in ((True, False) if numpy_available() else (False,)):
            _force_numpy(enabled)
            with self.assertRaises(ValueError) as ctx:
                decode_output(bad)
            self.assertIn("unknown", str(ctx.exception).lower())

    def test_truncated_rsk1_raises_value_error(self):
        field = Field("a", I32, False)
        full = encode_input((field,), ([1, 2, 3],))
        truncated = full[:-3]
        for enabled in ((True, False) if numpy_available() else (False,)):
            _force_numpy(enabled)
            with self.assertRaises(ValueError):
                decode_input(truncated)

    def test_unknown_rsk1_type_code_raises_value_error(self):
        field = Field("a", I32, False)
        payload = bytearray(encode_input((field,), ([1],)))
        payload[12] = 99
        bad = bytes(payload)
        for enabled in ((True, False) if numpy_available() else (False,)):
            _force_numpy(enabled)
            with self.assertRaises(ValueError) as ctx:
                decode_input(bad)
            self.assertIn("unknown", str(ctx.exception).lower())

    def test_decode_output_numpy_views_are_readonly(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        payload = encode_output(0, I32, [1, 2, 3])
        _st, _dt, arr, nulls = decode_output_numpy(payload)
        self.assertFalse(arr.flags.writeable)
        self.assertFalse(nulls.flags.writeable)
        with self.assertRaises((ValueError, RuntimeError)):
            arr[0] = 99
        buf = bytearray(payload)
        view = memoryview(buf)
        _st, _dt, aliased, _nulls = decode_output_numpy(view)
        self.assertFalse(aliased.flags.writeable)
        with self.assertRaises((ValueError, RuntimeError)):
            aliased[0] = 7

    def test_encode_input_numpy_rejects_float_truncation(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("a", I32, False)
        floats = np.array([1.5, 2.0], dtype=np.float64)
        with self.assertRaises(TypeError) as ctx:
            encode_input_numpy((field,), (floats,))
        self.assertIn("floating-point", str(ctx.exception).lower())
        _force_numpy(True)
        with self.assertRaises(TypeError):
            encode_input((field,), ([1.5, 2.0],))

    def test_encode_input_numpy_rejects_int32_and_int64_overflow(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        i32 = Field("a", I32, False)
        too_big = np.array([2**31], dtype=np.int64)
        with self.assertRaises(OverflowError):
            encode_input_numpy((i32,), (too_big,))
        too_small = np.array([-(2**31) - 1], dtype=np.int64)
        with self.assertRaises(OverflowError):
            encode_input_numpy((i32,), (too_small,))
        i64 = Field("b", I64, False)
        huge = np.array([2**63], dtype=object)
        with self.assertRaises(OverflowError):
            encode_input_numpy((i64,), (huge,))
        under = np.array([-(2**63) - 1], dtype=object)
        with self.assertRaises(OverflowError):
            encode_input_numpy((i64,), (under,))
        _force_numpy(True)
        with self.assertRaises(OverflowError):
            encode_input((i32,), ([2**31],))
        nulls = np.array([True, False])
        mixed = np.array([2**31, 3], dtype=np.int64)
        packed = encode_input_numpy((Field("a", I32, True),), (mixed,), (nulls,))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [None, 3])

    def test_encode_input_numpy_rejects_bool_none_without_mask(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("a", BOOL, True)
        obj = np.array([None, True, False], dtype=object)
        with self.assertRaises(TypeError) as ctx:
            encode_input_numpy((field,), (obj,))
        self.assertIn("nulls mask", str(ctx.exception))
        mask = np.array([True, False, False])
        packed = encode_input_numpy((field,), (obj,), (mask,))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [None, True, False])

    def test_encode_input_numpy_mixed_nulls_none_means_all_valid(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        fields = (
            Field("a", I32, True),
            Field("b", I32, False),
            Field("c", BOOL, False),
        )
        a = np.array([0, 1, 2], dtype=np.dtype("<i4"))
        b = np.array([3, 4, 5], dtype=np.dtype("<i4"))
        c = np.array([True, False, True])
        mask = np.array([True, False, False])
        packed = encode_input_numpy(fields, (a, b, c), (mask, None, None))
        listed = encode_input(fields, ([None, 1, 2], [3, 4, 5], [True, False, True]))
        self.assertEqual(packed, listed)
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [None, 1, 2])
        self.assertEqual(decoded[1][1], [3, 4, 5])
        self.assertEqual(decoded[2][1], [True, False, True])

    def test_int_columns_reject_non_integer_dtypes(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        i32 = Field("a", I32, False)
        i64 = Field("b", I64, False)
        rejects = [
            np.array([True, False], dtype=np.bool_),
            np.array([1.5, 2.0], dtype=np.float64),
            np.array([1.0], dtype=np.float32),
            np.array([1 + 0j], dtype=np.complex128),
            np.array(["1", "2"], dtype="U8"),
            np.array([b"1"], dtype="S2"),
            np.array(["2020-01-01"], dtype="datetime64[D]"),
            np.array([1], dtype="timedelta64[s]"),
        ]
        for arr in rejects:
            with self.subTest(dtype=str(arr.dtype)):
                with self.assertRaises(TypeError):
                    encode_input_numpy((i32,), (arr,))
                with self.assertRaises(TypeError):
                    encode_input_numpy((i64,), (np.asarray(arr),))

    def test_int_object_arrays_reject_bool_float_decimal_str_complex(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np
        from decimal import Decimal

        field = Field("score", I32, False)
        for value in (True, False, 1.5, Decimal("2"), "3", 1 + 0j, np.bool_(True)):
            arr = np.array([value], dtype=object)
            with self.subTest(value=repr(value)):
                with self.assertRaises(TypeError):
                    encode_input_numpy((field,), (arr,))
        ok = np.array([1, np.int64(-4), 0], dtype=object)
        packed = encode_input_numpy((field,), (ok,))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [1, -4, 0])

    def test_bool_columns_reject_floats_and_non_bool_non_int_dtypes(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("flag", BOOL, False)
        for arr in (
            np.array([0.5, 1.0], dtype=np.float64),
            np.array([0.0], dtype=np.float32),
            np.array([np.nan], dtype=np.float64),
            np.array(["true"], dtype="U4"),
            np.array([1 + 0j], dtype=np.complex128),
            np.array(["2020-01-01"], dtype="datetime64[D]"),
        ):
            with self.subTest(dtype=str(arr.dtype)):
                with self.assertRaises(TypeError):
                    encode_input_numpy((field,), (arr,))
        # Integer-to-bool coercion is intentional (256 must stay True).
        packed = encode_input_numpy((field,), (np.array([256, 0, 1], dtype=np.int64),))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [True, False, True])

    def test_object_null_mask_skips_validation_on_masked_slots(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np
        from decimal import Decimal

        field = Field("a", I32, True)
        garbage = np.array([Decimal("1.5"), 7, "nope"], dtype=object)
        mask = np.array([True, False, True])
        packed = encode_input_numpy((field,), (garbage,), (mask,))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [None, 7, None])
        bool_field = Field("flag", BOOL, True)
        bool_garbage = np.array([0.5, True, "x"], dtype=object)
        packed_b = encode_input_numpy((bool_field,), (bool_garbage,), (mask,))
        _, decoded_b = decode_input(packed_b)
        self.assertEqual(decoded_b[0][1], [None, True, None])

    def test_unmasked_object_int_none_names_column_and_null_mask(self):
        if not numpy_available():
            self.skipTest("numpy is not installed")
        import numpy as np

        field = Field("qty", I32, True)
        arr = np.array([None, 3], dtype=object)
        with self.assertRaises(TypeError) as ctx:
            encode_input_numpy((field,), (arr,))
        msg = str(ctx.exception)
        self.assertIn("qty", msg)
        self.assertIn("nulls mask", msg.lower())
        self.assertNotIn("int() argument", msg)
        mask = np.array([True, False])
        packed = encode_input_numpy((field,), (arr,), (mask,))
        _, decoded = decode_input(packed)
        self.assertEqual(decoded[0][1], [None, 3])


if __name__ == "__main__":
    unittest.main()

