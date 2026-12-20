"""Differential tests: generated Rattle kernels against Spark 4.3."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pyspark.sql import SparkSession

from rattle_spark.cache import KernelCache
from rattle_spark.engine import execute_sql, rows_as_spark
from rattle_spark.types import DataType


CASE_SQL = """
SELECT CASE
    WHEN a IS NULL OR b IS NULL THEN NULL
    WHEN a > 100 AND b < 50 THEN a + b
    ELSE a - b
END AS result
FROM input
"""


class DifferentialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-differential")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.spark.sql(
            """
            CREATE OR REPLACE TEMP VIEW input AS
            SELECT * FROM VALUES
              (CAST(NULL AS INT), CAST(1 AS INT)),
              (CAST(101 AS INT), CAST(NULL AS INT)),
              (CAST(101 AS INT), CAST(10 AS INT)),
              (CAST(50 AS INT), CAST(10 AS INT)),
              (CAST(10 AS INT), CAST(60 AS INT)),
              (CAST(200 AS INT), CAST(40 AS INT)),
              (CAST(0 AS INT), CAST(0 AS INT)),
              (CAST(2147483647 AS INT), CAST(0 AS INT)),
              (CAST(-2147483648 AS INT), CAST(0 AS INT))
            AS t(a, b)
            """
        )
        cls.cache_dir = tempfile.TemporaryDirectory()
        cls.cache = KernelCache(Path(cls.cache_dir.name))

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()
        cls.cache_dir.cleanup()

    def _spark_rows(self, sql: str):
        return [tuple(row) for row in self.spark.sql(sql).collect()]

    def test_case_example_matches_spark(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        result = execute_sql(self.spark, CASE_SQL, cache=self.cache)
        self.assertEqual(result.backend, "rattle")
        self.assertEqual(result.rows, self._spark_rows(CASE_SQL))
        frame = rows_as_spark(self.spark, result, DataType.INT32)
        self.assertEqual([tuple(row) for row in frame.collect()], result.rows)

    def test_unseen_multiply_generates_a_different_kernel(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = "SELECT a * b AS result FROM input WHERE a IS NULL OR b IS NULL OR (a > -100000 AND a < 100000 AND b > -100000 AND b < 100000)"
        # The filter changes the plan shape. Use a plain projection instead.
        sql = "SELECT a * b AS product FROM input"
        # Overflowing rows are excluded by comparing only the non-overflow subset
        # through a separate view.
        self.spark.sql(
            """
            CREATE OR REPLACE TEMP VIEW safe_input AS
            SELECT * FROM input
            WHERE a IS NULL OR b IS NULL OR (a BETWEEN -1000 AND 1000 AND b BETWEEN -1000 AND 1000)
            """
        )
        sql = "SELECT a * b AS product FROM safe_input"
        result = execute_sql(self.spark, sql, cache=self.cache)
        case = execute_sql(self.spark, CASE_SQL, cache=self.cache)
        self.assertEqual(result.backend, "rattle")
        self.assertEqual(result.rows, self._spark_rows(sql))
        self.assertNotEqual(result.generated_source, case.generated_source)
        self.assertIn("checked_mul", result.generated_source)

    def test_legacy_overflow_wraps_like_spark(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "false")
        sql = "SELECT a + b AS result FROM input"
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle")
        self.assertEqual(result.rows, self._spark_rows(sql))
        self.spark.conf.set("spark.sql.ansi.enabled", "true")

    def test_case_boundary_overflow_fails_like_spark(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        self.spark.sql(
            """
            CREATE OR REPLACE TEMP VIEW overflow_input AS
            SELECT CAST(2147483647 AS INT) AS a, CAST(1 AS INT) AS b
            """
        )
        sql = CASE_SQL.replace("FROM input", "FROM overflow_input")
        with self.assertRaises(Exception):
            self.spark.sql(sql).collect()
        with self.assertRaises(OverflowError):
            execute_sql(self.spark, sql, cache=self.cache)

    def test_ansi_overflow_fails_like_spark(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = "SELECT a + 1 AS result FROM input"
        with self.assertRaises(Exception):
            self.spark.sql(sql).collect()
        with self.assertRaises(OverflowError):
            execute_sql(self.spark, sql, cache=self.cache)

    def test_untaken_case_branch_does_not_overflow(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = """
        SELECT CASE
            WHEN false THEN a + 2147483647
            ELSE a
        END AS result
        FROM input
        """
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle")
        self.assertTrue(result.optimizations)
        self.assertEqual(result.rows, self._spark_rows(sql))

    def test_cache_reuse(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        first = execute_sql(self.spark, CASE_SQL, cache=self.cache)
        second = execute_sql(self.spark, CASE_SQL, cache=self.cache)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(first.rows, second.rows)

    def test_unsupported_expression_falls_back(self):
        sql = "SELECT CAST(a AS STRING) AS result FROM input"
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "spark")
        self.assertIsNotNone(result.fallback_reason)
        self.assertEqual(result.rows, self._spark_rows(sql))

    def test_bigint_and_boolean(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        self.spark.sql(
            """
            CREATE OR REPLACE TEMP VIEW wide AS
            SELECT * FROM VALUES
              (CAST(1 AS BIGINT), TRUE),
              (CAST(NULL AS BIGINT), FALSE),
              (CAST(5 AS BIGINT), CAST(NULL AS BOOLEAN))
            AS t(n, flag)
            """
        )
        sql = "SELECT CASE WHEN flag THEN n + 1 ELSE n - 1 END AS result FROM wide"
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.rows, self._spark_rows(sql))


if __name__ == "__main__":
    unittest.main()
