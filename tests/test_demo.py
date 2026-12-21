"""End-to-end tests for the G1-B one-command demo (no compiler files touched)."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from rattle_spark.demo import (
    DEFAULT_SQL,
    QUERY_BY_NAME,
    QUERIES,
    ensure_rattle_env,
    generate_batch,
    generate_c_kernel,
    generate_simd_library,
    query_by_sql,
    strip_ensures,
)

ensure_rattle_env()
from rattle_spark.optimize import optimize
from rattle_spark.simd_lowering import can_lower_project
from rattle_spark.toolchain import libraries_ready
from rattle_spark.variants import SIMD_VARIANT

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover
    SparkSession = None

RATTLE = libraries_ready() and bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or os.environ.get("RATTLE_BIN")
)


class QueryCatalogTests(unittest.TestCase):
    def test_five_representative_queries(self):
        names = [q.name for q in QUERIES]
        self.assertEqual(
            names,
            [
                "int32_ansi_add",
                "ext06_sub_add",
                "g1_case_gt100",
                "g1_five_col_compound",
                "g1_int64_case_or_not",
            ],
        )

    def test_default_sql_is_five_col_compound(self):
        self.assertIn("a * 3", DEFAULT_SQL)
        self.assertEqual(query_by_sql(DEFAULT_SQL).name, "g1_five_col_compound")

    def test_c_kernel_exports_abi(self):
        for query in QUERIES:
            src = generate_c_kernel(query)
            self.assertIn("rattle_run_buffers", src)
            self.assertIn("rattle_abi_version", src)
            self.assertIn("rattle_proof_boundary", src)
            self.assertIn("-O3 -march=native", src)
            for name in query.columns:
                self.assertIn(f"{name}_valid", src)
                self.assertIn(f"{name}_values", src)

    def test_c_kernel_is_fair_o3_baseline(self):
        """F-076: restrict pointers, 8-row chunks, whole-byte validity, deferred overflow."""
        for query in QUERIES:
            src = generate_c_kernel(query)
            self.assertIn("restrict", src, query.name)
            self.assertIn("base + 8", src, query.name)
            self.assertIn("chunk_ovf", src, query.name)
            self.assertIn("out_valid[base >> 3] = valid_byte", src, query.name)
            self.assertIn("__builtin_expect(chunk_ovf, 0)", src, query.name)
            self.assertNotIn("set_bit_ptr", src, query.name)
            # Lane bodies must not early-return (blocks auto-vectorization).
            lane = src.split("for (int lane = 0; lane < 8; lane++)", 1)[1]
            lane = lane.split("if (__builtin_expect(chunk_ovf, 0))", 1)[0]
            self.assertNotIn("return 1", lane, query.name)

    def test_ext06_c_gates_right_overflow_on_left_null(self):
        src = generate_c_kernel(QUERY_BY_NAME["ext06_sub_add"])
        self.assertIn("row_id_null", src)
        self.assertIn("F-046", src)

    def test_simd_library_source_has_eval_tile8(self):
        from tests.kernels import g1_five_col_compound, int32_ansi_add

        for pre in (int32_ansi_add(), g1_five_col_compound()):
            opt = optimize(pre).project
            self.assertTrue(can_lower_project(opt), pre.canonical())
            src = generate_simd_library(opt, spec_project=pre)
            self.assertIn("fn eval_tile8(", src)
            self.assertIn("rattle_simd_lib::", src)
            self.assertIn("rattle_run_buffers", src)
            self.assertIn("unproved-so", src)
            self.assertIn("eval_tile8", src)
            self.assertNotIn("ensures {", src)
            self.assertIn("nchunks", src)
            stripped = strip_ensures("fn f()\n    ensures { specs.agrees }\n{\n}\n")
            self.assertNotIn("ensures", stripped)


def _stub_project(query):
    from rattle_spark.ir import Column, Project
    from rattle_spark.types import DataType, Field, OverflowMode

    out_dt = DataType.INT64 if query.name == "g1_int64_case_or_not" else DataType.INT32
    inputs = tuple(Field(n, d, True) for n, d in zip(query.columns, query.dtypes))
    dummy = Column(out_dt, True, 0, query.columns[0])
    return Project(inputs, (("out", dummy),), OverflowMode.ANSI)


def _compile_c(query, tmp: Path):
    from rattle_spark.abi import ArrowHarness
    from rattle_spark.demo import compile_c_so

    kernel = compile_c_so(query, tmp)
    kernel.harness = ArrowHarness(kernel.shared_object, _stub_project(query))
    return kernel


def _run_c_rows(kernel, query, values, valid):
    import numpy as np

    from rattle_spark.abi import validity_from_mask

    n = len(values[0])
    batch_vals = [np.ascontiguousarray(col) for col in values]
    masks = [validity_from_mask(np.asarray(v, dtype=bool)) for v in valid]
    return kernel.harness.run_numpy(batch_vals, masks)


class FairCKernelTests(unittest.TestCase):
    def test_live_overflow_and_dead_branch_and_f046(self):
        import numpy as np

        from rattle_spark.boundary import STATUS_OK, STATUS_OVERFLOW
        from rattle_spark.demo import QUERY_BY_NAME

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            add_q = QUERY_BY_NAME["int32_ansi_add"]
            add = _compile_c(add_q, tmp_path)
            i32 = np.int32
            max32 = np.iinfo(np.int32).max
            min32 = np.iinfo(np.int32).min

            # Live ANSI overflow.
            res = _run_c_rows(
                add, add_q,
                [np.array([max32], dtype=i32), np.array([1], dtype=i32)],
                [np.array([True]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OVERFLOW)

            # NULL left: payload may look like it would overflow; must not.
            res = _run_c_rows(
                add, add_q,
                [np.array([max32], dtype=i32), np.array([1], dtype=i32)],
                [np.array([False]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OK)
            self.assertEqual(int(res.numpy_valid[0]) & 1, 0)

            case_q = QUERY_BY_NAME["g1_case_gt100"]
            case = _compile_c(case_q, tmp_path)
            # Dead THEN overflow: a=100 (ELSE), b=MAX so a+b would overflow.
            res = _run_c_rows(
                case, case_q,
                [np.array([100], dtype=i32), np.array([max32], dtype=i32)],
                [np.array([True]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OK)
            self.assertEqual(int(res.numpy_valid[0]) & 1, 1)
            self.assertEqual(int(res.numpy_values[0]), int(np.int32(100) - max32))

            # Live THEN overflow: a=101, b=MAX.
            res = _run_c_rows(
                case, case_q,
                [np.array([101], dtype=i32), np.array([max32], dtype=i32)],
                [np.array([True]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OVERFLOW)

            # 8-row chunk + tail (10 rows): mixed live/dead.
            a = np.array([50, 101, 100, 0, 200, 3, 99, 150, 10, 101], dtype=i32)
            b = np.array([1, 2, max32, 4, 5, 6, 7, 8, 9, 10], dtype=i32)
            valid = np.ones(10, dtype=bool)
            res = _run_c_rows(case, case_q, [a, b], [valid, valid])
            self.assertEqual(res.status, STATUS_OK)

            ext_q = QUERY_BY_NAME["ext06_sub_add"]
            ext = _compile_c(ext_q, tmp_path)
            # F-046: NULL row_id suppresses growth+1 overflow.
            res = _run_c_rows(
                ext, ext_q,
                [np.array([0], dtype=i32), np.array([max32], dtype=i32)],
                [np.array([False]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OK)
            # Live nested overflow: MIN - (0+1).
            res = _run_c_rows(
                ext, ext_q,
                [np.array([min32], dtype=i32), np.array([0], dtype=i32)],
                [np.array([True]), np.array([True])],
            )
            self.assertEqual(res.status, STATUS_OVERFLOW)


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class FairCSparkParityTests(unittest.TestCase):
    def test_c_kernels_match_spark_bit_identically(self):
        from rattle_spark.demo import (
            extract_optimized,
            generate_batch,
            make_spark,
            register_spark_table,
            results_match,
        )

        spark = make_spark(app="g1b-fair-c")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                for query in QUERIES:
                    batch = generate_batch(query, 256)
                    register_spark_table(spark, batch, query.table)
                    spark.sql(f"SELECT COUNT(*) FROM {query.table}").collect()
                    extracted, optimized = extract_optimized(spark, query.spark_sql)
                    from rattle_spark.abi import ArrowHarness
                    from rattle_spark.demo import compile_c_so

                    kernel = compile_c_so(query, tmp_path)
                    kernel.harness = ArrowHarness(kernel.shared_object, optimized)
                    res = kernel.harness.run_numpy(batch.values, batch.masks)
                    spark_col = spark.sql(query.spark_sql).toArrow().column(0)
                    ok, msg = results_match(res, spark_col)
                    self.assertTrue(ok, f"{query.name}: {msg}")
                    self.assertEqual(res.status, 0, query.name)
        finally:
            spark.stop()


class DemoBatchTests(unittest.TestCase):
    def test_generate_batch_nulls_and_width(self):
        query = QUERY_BY_NAME["g1_case_gt100"]
        batch = generate_batch(query, 64)
        self.assertEqual(len(batch.names), 2)
        self.assertEqual(len(batch.values[0]), 64)
        self.assertFalse(bool(batch.valid_bool[0].all()))
        self.assertTrue(bool(batch.valid_bool[0].any()))


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
@unittest.skipUnless(RATTLE, "Rattle toolchain is required for the live demo")
class DemoEndToEndTests(unittest.TestCase):
    def test_demo_runs_on_small_table(self):
        from rattle_spark.cache import KernelCache
        from rattle_spark.demo import run_demo

        with tempfile.TemporaryDirectory() as tmp:
            report = run_demo(
                sql=DEFAULT_SQL,
                rows=64,
                prove=False,
                cache=KernelCache(Path(tmp)),
            )
        self.assertEqual(report["rows"], 64)
        self.assertIn("bit-identical", report["parity"])
        self.assertGreater(report["cached_exec"]["median_s"], 0.0)
        self.assertEqual(report["so_verdict"], "unproved-so")

    def test_demo_cli_help(self):
        from rattle_spark.demo import main

        with self.assertRaises(SystemExit) as caught:
            main(["--help"])
        self.assertEqual(caught.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
