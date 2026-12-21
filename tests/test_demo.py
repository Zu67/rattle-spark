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
