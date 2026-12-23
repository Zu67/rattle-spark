"""Edge-case differential tests for the in-process C-ABI harness.

These tests compare the unproved ``.so`` against the reference evaluator.
They do not claim a ``rattle verdict`` on the shared library.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from rattle_spark.abi import (
    ArrowHarness,
    pack_validity,
    raise_if_overflow,
    reference_values,
    validity_from_mask,
)
from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    STATUS_OVERFLOW,
    VERDICT_UNPROVED_SO,
)
from rattle_spark.cache import KernelCache
from rattle_spark.compile import compile_library
from rattle_spark.kernels import bool_and_project, bool_or_project, int_add_project, milestone1_case_project
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, INT32_MAX, INT32_MIN, INT64_MAX, INT64_MIN, OverflowMode


def _require_rattle():
    if not libraries_ready():
        raise unittest.SkipTest("Rattle toolchain is not ready")


class AbiHarnessTests(unittest.TestCase):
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
        self.assertFalse(harness.proved)
        self.assertIn("unproved-so", harness.describe())
        self.assertNotIn("rattle verdict -O3", harness.describe())
        return harness, compiled

    def test_compile_library_rejects_proved_flag(self):
        with self.assertRaises(ValueError) as ctx:
            compile_library(int_add_project(DataType.INT32, OverflowMode.ANSI), proved=True)
        self.assertIn("not an end-to-end", str(ctx.exception))

    def test_int32_add_nulls_negatives_and_boundaries(self):
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        columns = [
            [None, -1, 0, 1, INT32_MIN, INT32_MAX, -40, None],
            [7, -2, 0, -1, 0, 0, 15, None],
        ]
        result = harness.run_columns(columns)
        self.assertTrue(result.ok)
        self.assertEqual(result.values, reference_values(project, columns))
        self.assertIsNone(result.values[0])
        self.assertEqual(result.values[1], -3)
        self.assertEqual(result.values[4], INT32_MIN)
        self.assertEqual(result.values[5], INT32_MAX)
        self.assertIsNone(result.values[7])

    def test_int32_ansi_overflow_vs_legacy_wrap(self):
        ansi = int_add_project(DataType.INT32, OverflowMode.ANSI)
        legacy = int_add_project(DataType.INT32, OverflowMode.LEGACY)
        ansi_h, _ = self._harness(ansi)
        legacy_h, _ = self._harness(legacy)
        overflow_cols = [[INT32_MAX], [1]]
        ansi_result = ansi_h.run_columns(overflow_cols)
        self.assertEqual(ansi_result.status, STATUS_OVERFLOW)
        with self.assertRaises(OverflowError):
            raise_if_overflow(ansi_result)
        with self.assertRaises(OverflowError):
            reference_values(ansi, overflow_cols)
        wrapped = legacy_h.run_columns(overflow_cols)
        self.assertTrue(wrapped.ok)
        self.assertEqual(wrapped.values, [INT32_MIN])
        self.assertEqual(wrapped.values, reference_values(legacy, overflow_cols))
        underflow = legacy_h.run_columns([[INT32_MIN], [-1]])
        self.assertEqual(underflow.values, [INT32_MAX])

    def test_int64_min_max_and_overflow(self):
        ansi = int_add_project(DataType.INT64, OverflowMode.ANSI)
        legacy = int_add_project(DataType.INT64, OverflowMode.LEGACY)
        ansi_h, _ = self._harness(ansi)
        legacy_h, _ = self._harness(legacy)
        columns = [
            [None, -1, 0, INT64_MIN, INT64_MAX, INT64_MAX - 1, INT64_MIN + 1],
            [1, 1, 0, 0, 0, 1, -1],
        ]
        got = ansi_h.run_columns(columns)
        self.assertTrue(got.ok)
        self.assertEqual(got.values, reference_values(ansi, columns))
        self.assertEqual(got.values[3], INT64_MIN)
        self.assertEqual(got.values[4], INT64_MAX)
        overflow = ansi_h.run_columns([[INT64_MAX], [1]])
        self.assertEqual(overflow.status, STATUS_OVERFLOW)
        wrapped = legacy_h.run_columns([[INT64_MAX], [1]])
        self.assertEqual(wrapped.values, [INT64_MIN])
        wrapped_lo = legacy_h.run_columns([[INT64_MIN], [-1]])
        self.assertEqual(wrapped_lo.values, [INT64_MAX])

    def test_bool_and_or_three_valued_logic(self):
        and_h, _ = self._harness(bool_and_project())
        or_h, _ = self._harness(bool_or_project())
        a = [None, None, None, False, False, False, True, True, True]
        b = [None, False, True, None, False, True, None, False, True]
        and_got = and_h.run_columns([a, b])
        or_got = or_h.run_columns([a, b])
        self.assertEqual(and_got.values, reference_values(bool_and_project(), [a, b]))
        self.assertEqual(or_got.values, reference_values(bool_or_project(), [a, b]))
        self.assertEqual(and_got.values, [None, False, None, False, False, False, None, False, True])
        self.assertEqual(or_got.values, [None, None, True, None, False, True, True, True, True])

    def test_validity_bitmap_lsb_first(self):
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        a = [None, 1, None, 3]
        b = [10, 20, 30, None]
        got = harness.run_columns([a, b])
        self.assertEqual(got.values, [None, 21, None, None])

    def test_case_kernel_matches_reference(self):
        project = milestone1_case_project()
        harness, compiled = self._harness(project)
        self.assertFalse(compiled.cache_hit)
        again, compiled_hit = self._harness(project)
        self.assertTrue(compiled_hit.cache_hit)
        columns = [
            [None, 101, 50, 10, 200, 0, INT32_MAX, INT32_MIN],
            [1, None, 10, 60, 40, 0, 0, 0],
        ]
        got = harness.run_columns(columns)
        self.assertEqual(got.values, reference_values(project, columns))
        self.assertEqual(again.run_columns(columns).values, got.values)

    def test_library_cache_does_not_set_proved(self):
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        first = compile_library(project, cache=self.cache)
        second = compile_library(project, cache=self.cache)
        self.assertTrue(second.cache_hit)
        meta = (self.cache.root / first.key / "meta.json").read_text()
        self.assertIn('"proved": false', meta)
        self.assertIn(VERDICT_UNPROVED_SO, meta)
        self.assertNotIn('"proved": true', meta)

    def test_run_numpy_rejects_mismatched_dtypes(self):
        import numpy as np

        project = int_add_project(DataType.INT64, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        right = np.array([1, 2], dtype=np.int64)
        for bad in (np.float64, np.int16, np.int32):
            left = np.array([1, 2], dtype=bad)
            with self.assertRaises(TypeError) as ctx:
                harness.run_numpy([left, right])
            self.assertIn("dtype", str(ctx.exception))

    def test_run_numpy_rejects_mismatched_lengths(self):
        import numpy as np

        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        left = np.array([1, 2, 3], dtype=np.int32)
        right = np.array([4, 5], dtype=np.int32)
        with self.assertRaises(ValueError) as ctx:
            harness.run_numpy([left, right])
        self.assertIn("length mismatch", str(ctx.exception))

    def test_empty_batch_nrows_zero(self):
        import numpy as np

        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        got = harness.run_columns([[], []])
        self.assertTrue(got.ok)
        self.assertEqual(got.values, [])
        self.assertEqual(got.status, 0)
        numpy_got = harness.run_numpy(
            [np.array([], dtype=np.int32), np.array([], dtype=np.int32)]
        )
        self.assertTrue(numpy_got.ok)
        self.assertEqual(numpy_got.values, [])

    def test_arrow_sliced_offsets_match_materialized(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        harness, _ = self._harness(project)
        a = [None, 1, None, 3, 4, None, 6, 7, 8, None, 10, 11, 12, None, 14]
        b = [10, None, 30, 40, None, 60, 70, None, 90, 100, 110, None, 130, 140, 150]
        full_a = pa.array(a, type=pa.int32())
        full_b = pa.array(b, type=pa.int32())
        self.assertEqual(full_a.offset, 0)
        for offset in (1, 7, 8, 9):
            sliced_a = full_a.slice(offset)
            sliced_b = full_b.slice(offset)
            self.assertNotEqual(sliced_a.offset, 0, msg=f"offset={offset}")
            self.assertEqual(sliced_a.offset, offset)
            table_sliced = pa.table({"a": sliced_a, "b": sliced_b})
            mat_a = pa.array(sliced_a.to_pylist(), type=pa.int32())
            mat_b = pa.array(sliced_b.to_pylist(), type=pa.int32())
            self.assertEqual(mat_a.offset, 0)
            table_mat = pa.table({"a": mat_a, "b": mat_b})
            expected = reference_values(project, [a[offset:], b[offset:]])
            sliced_got = harness.run_arrow_table(table_sliced)
            mat_got = harness.run_arrow_table(table_mat)
            self.assertEqual(sliced_got.values, expected, msg=f"sliced offset={offset}")
            self.assertEqual(mat_got.values, expected, msg=f"materialized offset={offset}")
            self.assertEqual(sliced_got.values, mat_got.values, msg=f"agreement offset={offset}")

    def test_arrow_rejects_mismatched_column_types(self):
        try:
            import pyarrow as pa
        except ImportError:
            self.skipTest("pyarrow is not installed")
        cases = (
            (DataType.INT64, pa.int32(), "INT32"),
            (DataType.INT64, pa.uint64(), "UINT64"),
            (DataType.INT64, pa.float64(), "FLOAT64"),
            (DataType.INT32, pa.int16(), "INT16"),
            (DataType.INT32, pa.int64(), "INT64"),
        )
        for kernel_dt, bad_type, label in cases:
            with self.subTest(kernel=kernel_dt.value, bad=label):
                project = int_add_project(kernel_dt, OverflowMode.ANSI)
                harness, _ = self._harness(project)
                good = pa.int64() if kernel_dt is DataType.INT64 else pa.int32()
                table = pa.table(
                    {
                        "a": pa.array([1, 2], type=bad_type),
                        "b": pa.array([3, 4], type=good),
                    }
                )
                with self.assertRaises((TypeError, ValueError)) as ctx:
                    harness.run_arrow_table(table)
                self.assertIn("type", str(ctx.exception).lower())


class ValidityFromMaskTests(unittest.TestCase):
    """LSB-first bitmaps must keep every bit, not only the last one per byte."""

    def test_all_true_byte_is_0xff(self):
        packed = validity_from_mask([True] * 8)
        self.assertEqual(int(packed[0]), 0xFF)

    def test_non_multiple_of_eight_and_empty(self):
        import numpy as np

        empty = validity_from_mask([])
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.dtype, np.uint8)
        self.assertEqual(list(validity_from_mask(np.array([], dtype=bool))), [])
        self.assertEqual(int(validity_from_mask([True] * 7)[0]), 0x7F)
        self.assertEqual(list(validity_from_mask([True] * 9)), [0xFF, 0x01])
        mixed = [True, False, True, True, False, False, False, True, False]
        self.assertEqual(list(validity_from_mask(mixed)), [0x8D, 0x00])

    def test_matches_pack_validity_on_random_masks(self):
        import numpy as np

        rng = np.random.default_rng(28)
        lengths = [0, 1, 7, 8, 9, 15, 16, 17, 64, 200, 1000]
        for n in lengths:
            mask = rng.integers(0, 2, size=n, dtype=np.uint8).astype(bool)
            packed = bytes(validity_from_mask(mask))
            reference = bytes(pack_validity([1 if bit else None for bit in mask.tolist()]))
            self.assertEqual(packed, reference, msg=f"n={n}")
        bools = [True, False, False, True, True, False, True, False, True]
        self.assertEqual(
            bytes(validity_from_mask(bools)),
            bytes(pack_validity([0 if bit else None for bit in bools])),
        )


if __name__ == "__main__":
    unittest.main()
