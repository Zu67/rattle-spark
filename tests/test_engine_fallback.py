"""Optimizer exceptions must fall back to Spark instead of crashing."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import IntegerType, StructField, StructType
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None
    IntegerType = StructField = StructType = None  # type: ignore[misc, assignment]

from rattle_spark.engine import execute_sql, explain_sql
from rattle_spark.extract import Extracted

from tests.kernels import int32_ansi_add


class OptimizerFallbackTests(unittest.TestCase):
    def test_optimizer_exception_routes_to_spark_fallback(self):
        spark = MagicMock()
        spark.conf.get.return_value = "true"
        frame = MagicMock()
        frame.collect.return_value = []
        frame.columns = ["result"]
        spark.sql.return_value = frame
        extracted = Extracted(
            project=int32_ansi_add(),
            source="SELECT a + b AS result FROM t",
            plan="Project",
        )
        with (
            patch("rattle_spark.engine.libraries_ready", return_value=True),
            patch("rattle_spark.engine.extract_sql", return_value=extracted),
            patch(
                "rattle_spark.engine.optimize",
                side_effect=RecursionError("case-true-tail"),
            ),
        ):
            result = execute_sql(spark, "SELECT a + b AS result FROM t")
        self.assertEqual(result.backend, "spark")
        self.assertIsNotNone(result.fallback_reason)
        self.assertIn("case-true-tail", result.fallback_reason)

    def test_explain_sql_optimizer_exception_falls_back(self):
        spark = MagicMock()
        spark.conf.get.return_value = "true"
        extracted = Extracted(
            project=int32_ansi_add(),
            source="SELECT a + b AS result FROM t",
            plan="Project",
        )
        with (
            patch("rattle_spark.engine.extract_sql", return_value=extracted),
            patch(
                "rattle_spark.engine.optimize",
                side_effect=RecursionError("case-true-tail"),
            ),
        ):
            result = explain_sql(spark, "SELECT a + b AS result FROM t")
        self.assertFalse(result["supported"])
        self.assertEqual(result["backend"], "spark")
        self.assertIn("case-true-tail", result["fallback_reason"])

    def test_load_inputs_exception_routes_to_spark_fallback(self):
        spark = MagicMock()
        spark.conf.get.return_value = "true"
        frame = MagicMock()
        frame.collect.return_value = [(3,)]
        frame.columns = ["result"]
        spark.sql.return_value = frame
        project = int32_ansi_add()
        extracted = Extracted(
            project=project,
            source="SELECT a + b AS result FROM t",
            plan="Project",
            source_table="t",
        )
        spark.table.side_effect = RuntimeError("ParseException: bogus FROM")
        with (
            patch("rattle_spark.engine.libraries_ready", return_value=True),
            patch("rattle_spark.engine.extract_sql", return_value=extracted),
            patch(
                "rattle_spark.engine.optimize",
                return_value=type("Opt", (), {"project": project, "applied": []})(),
            ),
            patch("rattle_spark.engine.compile_project", return_value=MagicMock()),
        ):
            result = execute_sql(spark, "SELECT a + b AS result FROM t")
        self.assertEqual(result.backend, "spark")
        self.assertIsNotNone(result.fallback_reason)
        self.assertIn("input loading failed", result.fallback_reason)
        self.assertIn("ParseException", result.fallback_reason)
        self.assertEqual(result.rows, [(3,)])


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class DuplicateColumnFallbackTests(unittest.TestCase):
    """F-067 / EXT-07: fallback must keep duplicate-named columns by position."""

    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-f067-fallback")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        schema = StructType(
            [StructField("a", IntegerType(), True), StructField("b", IntegerType(), True)]
        )
        cls.spark.createDataFrame([(1, 2), (3, 4)], schema).createOrReplaceTempView("t")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def _spark_rows(self, sql: str):
        return [tuple(row) for row in self.spark.sql(sql).collect()]

    def _assert_fallback_matches_spark(self, sql: str, expected: list[tuple], *, force: bool) -> None:
        live = self._spark_rows(sql)
        self.assertEqual(live, expected)
        if force:
            result = execute_sql(self.spark, sql, force_fallback=True)
            self.assertEqual(result.fallback_reason, "forced fallback")
        else:
            with patch("rattle_spark.engine.libraries_ready", return_value=True):
                result = execute_sql(self.spark, sql)
            self.assertIsNotNone(result.fallback_reason)
            self.assertNotEqual(result.fallback_reason, "forced fallback")
        self.assertEqual(result.backend, "spark", result.fallback_reason)
        self.assertEqual(result.rows, live)
        self.assertEqual(result.rows, expected)

    def test_literal_duplicate_x_forced_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT 1 AS x, 10 AS x", [(1, 10)], force=True
        )

    def test_literal_duplicate_x_automatic_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT 1 AS x, 10 AS x", [(1, 10)], force=False
        )

    def test_null_and_literal_duplicate_x_forced_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT CAST(NULL AS INT) AS x, 10 AS x", [(None, 10)], force=True
        )

    def test_null_and_literal_duplicate_x_automatic_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT CAST(NULL AS INT) AS x, 10 AS x", [(None, 10)], force=False
        )

    def test_aliased_table_duplicate_c_forced_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT a AS c, b AS c FROM t", [(1, 2), (3, 4)], force=True
        )

    def test_aliased_table_duplicate_c_automatic_fallback(self):
        self._assert_fallback_matches_spark(
            "SELECT a AS c, b AS c FROM t", [(1, 2), (3, 4)], force=False
        )


if __name__ == "__main__":
    unittest.main()
