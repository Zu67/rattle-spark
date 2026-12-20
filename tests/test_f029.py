"""F-029: zero-copy Arrow/NumPy C-ABI decode, preserving F-030 / EXT-02 checks.

These tests compare buffer views and decoded SQL values. They do not claim a
``rattle verdict`` on the unproved ``.so``.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from rattle_spark.abi import (
    ArrowHarness,
    _require_buffer,
    array_from_numpy_buffers,
    bit_is_set,
    pack_validity,
    pack_values,
    unpack_values,
    validity_from_mask,
    validity_len,
)
from rattle_spark.boundary import ARTIFACT_SHARED_LIBRARY, PROOF_BOUNDARY_SO, VERDICT_UNPROVED_SO
from rattle_spark.cache import KernelCache
from rattle_spark.compile import compile_library
from rattle_spark.kernels import bool_and_project, int_add_project, milestone1_case_project
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, INT32_MAX, INT32_MIN, OverflowMode


def _require_rattle():
    if not libraries_ready():
        raise unittest.SkipTest("Rattle toolchain is not ready")


def _unpack_values_python(dtype, nrows, valid, raw):
    """Historical per-element loop. Bit-for-bit oracle for the vectorized path."""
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


class FakeBuffer:
    def __init__(self, size: int, address: int):
        self.size = size
        self.address = address


class UnpackValuesVectorizedTests(unittest.TestCase):
    def test_matches_python_loop_on_edge_lengths_and_nulls(self):
        rng = np.random.default_rng(12345)
        lengths = [0, 1, 7, 8, 9, 15, 16, 17, 64]
        for n in lengths:
            mask = rng.integers(0, 2, size=n, dtype=np.uint8).astype(bool)
            if n == 0:
                values = np.zeros(0, dtype=np.int32)
            else:
                values = rng.integers(INT32_MIN, INT32_MAX, size=n, dtype=np.int32, endpoint=True)
            valid = bytes(validity_from_mask(mask)) if n else b""
            vectorized = unpack_values(DataType.INT32, n, valid, values)
            scalar = _unpack_values_python(DataType.INT32, n, valid, values)
            self.assertEqual(vectorized, scalar, msg=f"n={n}")
            if n:
                packed = pack_values(DataType.INT32, [int(v) if m else None for v, m in zip(values, mask)])
                self.assertEqual(
                    unpack_values(DataType.INT32, n, pack_validity([int(v) if m else None for v, m in zip(values, mask)]), packed),
                    scalar,
                )

    def test_all_null_mixed_null_and_poisoned_null_lanes(self):
        n = 9
        values = np.array(
            [INT32_MAX, INT32_MIN, 0, 1, -1, INT32_MAX, INT32_MIN, 7, 8],
            dtype=np.int32,
        )
        all_null = validity_from_mask([False] * n)
        mixed = [False, True, False, True, True, False, True, False, True]
        mixed_bits = validity_from_mask(mixed)
        all_decoded = unpack_values(DataType.INT32, n, bytes(all_null), values)
        self.assertEqual(all_decoded, [None] * n)
        mixed_decoded = unpack_values(DataType.INT32, n, bytes(mixed_bits), values)
        expected = [int(v) if m else None for v, m in zip(values.tolist(), mixed)]
        self.assertEqual(mixed_decoded, expected)
        self.assertEqual(mixed_decoded, _unpack_values_python(DataType.INT32, n, bytes(mixed_bits), values))
        self.assertEqual(int(values[0]), INT32_MAX)
        self.assertEqual(int(values[1]), INT32_MIN)

    def test_bool_non_zero_is_true(self):
        raw = np.array([0, 1, 2, 255], dtype=np.uint8)
        valid = validity_from_mask([True, True, True, False])
        got = unpack_values(DataType.BOOL, 4, bytes(valid), raw)
        self.assertEqual(got, [False, True, True, None])
        self.assertEqual(got, _unpack_values_python(DataType.BOOL, 4, bytes(valid), raw))


class FromBuffersZeroCopyTests(unittest.TestCase):
    def test_int32_from_buffers_shares_value_memory(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        values = np.array([INT32_MIN, 0, INT32_MAX, 7], dtype=np.int32)
        valid = validity_from_mask([True, False, True, True])
        array = array_from_numpy_buffers(DataType.INT32, 4, valid, values)
        self.assertEqual(array.type, pa.int32())
        self.assertEqual(array.buffers()[1].address, int(values.ctypes.data))
        self.assertEqual(array.to_pylist(), [INT32_MIN, None, INT32_MAX, 7])
        self.assertEqual(int(values[1]), 0)

    def test_empty_and_non_multiple_of_eight(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        empty = array_from_numpy_buffers(DataType.INT32, 0, np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int32))
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.type, pa.int32())
        values = np.arange(7, dtype=np.int32)
        valid = validity_from_mask([True, False, True, True, False, True, True])
        array = array_from_numpy_buffers(DataType.INT32, 7, valid, values)
        self.assertEqual(array.to_pylist(), [0, None, 2, 3, None, 5, 6])


class RequireBufferTests(unittest.TestCase):
    def test_rejects_missing_truncated_and_unaligned(self):
        with self.assertRaises(ValueError) as missing:
            _require_buffer("col values", None, 16, 4)
        self.assertIn("missing", str(missing.exception))
        with self.assertRaises(ValueError) as short:
            _require_buffer("col values", FakeBuffer(3, 16), 16, 4)
        self.assertIn("at least 16", str(short.exception))
        with self.assertRaises(ValueError) as align:
            _require_buffer("col values", FakeBuffer(16, 1), 16, 4)
        self.assertIn("aligned", str(align.exception).lower())
        _require_buffer("col values", FakeBuffer(16, 16), 16, 4)
        _require_buffer("col validity", FakeBuffer(1, 7), 1, 1)


class AbiZeroCopyHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _require_rattle()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache = KernelCache(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _harness(self, project):
        compiled = compile_library(project, cache=self.cache, proved=False)
        self.assertFalse(compiled.proved)
        self.assertEqual(compiled.verdict, VERDICT_UNPROVED_SO)
        self.assertEqual(compiled.proof_boundary, PROOF_BOUNDARY_SO)
        self.assertEqual(compiled.artifact, ARTIFACT_SHARED_LIBRARY)
        harness = ArrowHarness(compiled.shared_object, project)
        self.assertIn("unproved-so", harness.describe())
        self.assertNotIn("rattle verdict -O3", harness.describe())
        return harness

    def test_run_numpy_and_run_arrow_zero_copy_int32(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness = self._harness(project)
        left = np.array([1, 2, 3, INT32_MAX], dtype=np.int32)
        right = np.array([4, 5, 6, 0], dtype=np.int32)
        mask = validity_from_mask([True, True, False, True])
        numpy_got = harness.run_numpy([left, right], [mask, mask])
        self.assertTrue(numpy_got.ok)
        self.assertFalse(numpy_got.proved)
        self.assertEqual(numpy_got.verdict, VERDICT_UNPROVED_SO)
        self.assertIsNotNone(numpy_got.numpy_values)
        self.assertIsNotNone(numpy_got.arrow)
        self.assertEqual(
            int(numpy_got.arrow.buffers()[1].address),
            int(numpy_got.numpy_values.ctypes.data),
        )
        self.assertEqual(numpy_got.values, [5, 7, None, INT32_MAX])
        self.assertEqual(numpy_got.arrow.to_pylist(), numpy_got.values)

        table = pa.table({"a": pa.array(left.tolist(), type=pa.int32()), "b": pa.array(right.tolist(), type=pa.int32())})
        arrow_got = harness.run_arrow(table)
        self.assertTrue(arrow_got.ok)
        self.assertEqual(arrow_got.values, [5, 7, 9, INT32_MAX])
        self.assertEqual(
            int(arrow_got.arrow.buffers()[1].address),
            int(arrow_got.numpy_values.ctypes.data),
        )

    def test_empty_one_row_and_non_multiple_of_eight(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness = self._harness(project)
        empty = harness.run_arrow(pa.table({"a": pa.array([], type=pa.int32()), "b": pa.array([], type=pa.int32())}))
        self.assertEqual(empty.values, [])
        self.assertEqual(len(empty.numpy_values), 0)
        one = harness.run_numpy(
            [np.array([3], dtype=np.int32), np.array([4], dtype=np.int32)],
            [validity_from_mask([True]), validity_from_mask([True])],
        )
        self.assertEqual(one.values, [7])
        seven_a = np.arange(7, dtype=np.int32)
        seven_b = np.ones(7, dtype=np.int32)
        mixed = validity_from_mask([True, False, True, True, False, True, True])
        got = harness.run_numpy([seven_a, seven_b], [mixed, mixed])
        self.assertEqual(got.values, [1, None, 3, 4, None, 6, 7])
        nine = harness.run_numpy(
            [np.arange(9, dtype=np.int32), np.zeros(9, dtype=np.int32)],
            [validity_from_mask([True] * 9), validity_from_mask([True] * 9)],
        )
        self.assertEqual(nine.values, list(range(9)))
        self.assertEqual(len(nine.numpy_valid), validity_len(9))

    def test_all_null_and_poisoned_null_lanes_do_not_overflow(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness = self._harness(project)
        a_vals = np.array([INT32_MAX, 10, INT32_MIN], dtype=np.int32)
        b_vals = np.array([1, 20, -1], dtype=np.int32)
        all_null = validity_from_mask([False, False, False])
        got = harness.run_numpy([a_vals, b_vals], [all_null, all_null])
        self.assertTrue(got.ok)
        self.assertEqual(got.values, [None, None, None])

        mixed_mask = validity_from_mask([False, True, False])
        mixed = harness.run_numpy([a_vals, b_vals], [mixed_mask, mixed_mask])
        self.assertTrue(mixed.ok)
        self.assertEqual(mixed.values, [None, 30, None])
        self.assertEqual(int(a_vals[0]), INT32_MAX)
        self.assertEqual(int(a_vals[2]), INT32_MIN)

        a_arr = pa.Array.from_buffers(
            pa.int32(),
            3,
            [pa.py_buffer(mixed_mask), pa.py_buffer(a_vals)],
        )
        b_arr = pa.Array.from_buffers(
            pa.int32(),
            3,
            [pa.py_buffer(mixed_mask), pa.py_buffer(b_vals)],
        )
        arrow_got = harness.run_arrow(pa.table({"a": a_arr, "b": b_arr}))
        self.assertTrue(arrow_got.ok)
        self.assertEqual(arrow_got.values, [None, 30, None])
        self.assertEqual(a_arr.to_pylist(), [None, 10, None])
        self.assertEqual(int(a_vals[0]), INT32_MAX)
        self.assertEqual(int(b_vals[0]), 1)

    def test_bool_arrow_expands_bits_without_pylist(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        harness = self._harness(bool_and_project())
        a = pa.array([True, False, None, True], type=pa.bool_())
        b = pa.array([True, True, True, None], type=pa.bool_())
        got = harness.run_arrow(pa.table({"a": a, "b": b}))
        self.assertTrue(got.ok)
        self.assertEqual(got.values, [True, False, None, None])
        self.assertFalse(got.proved)

    def test_arrow_still_rejects_type_and_extent(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness = self._harness(project)
        table = pa.table(
            {
                "a": pa.array([1, 2], type=pa.int64()),
                "b": pa.array([3, 4], type=pa.int32()),
            }
        )
        with self.assertRaises(TypeError) as ctx:
            harness.run_arrow(table)
        self.assertIn("type", str(ctx.exception).lower())
        with self.assertRaises(ValueError):
            _require_buffer("a values", FakeBuffer(2, 32), 8, 4)

    def test_case_kernel_zero_copy_matches_reference(self):
        from rattle_spark.abi import reference_values

        project = milestone1_case_project()
        harness = self._harness(project)
        a_valid = np.array([i % 17 != 0 for i in range(64)], dtype=bool)
        b_valid = np.array([i % 19 != 0 for i in range(64)], dtype=bool)
        a_vals = np.where(a_valid, np.arange(64) % 250, 0).astype(np.int32)
        b_vals = np.where(b_valid, np.arange(64) % 80, 0).astype(np.int32)
        got = harness.run_numpy(
            [a_vals, b_vals],
            [validity_from_mask(a_valid), validity_from_mask(b_valid)],
        )
        columns = [
            [None if not bit else int(val) for bit, val in zip(a_valid, a_vals)],
            [None if not bit else int(val) for bit, val in zip(b_valid, b_vals)],
        ]
        self.assertEqual(got.values, reference_values(project, columns))
        self.assertEqual(got.arrow.to_pylist(), got.values)


if __name__ == "__main__":
    unittest.main()
