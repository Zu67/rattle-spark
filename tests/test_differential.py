"""Differential tests: generated Rattle kernels against Spark 4.3."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import (
        BooleanType,
        IntegerType,
        LongType,
        StructField,
        StructType,
    )
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None
    BooleanType = IntegerType = LongType = StructField = StructType = None  # type: ignore[misc, assignment]

from rattle_spark.cache import KernelCache
from rattle_spark.engine import execute_sql, rows_as_spark
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType


def _view(spark, name, rows, fields):
    """LogicalRDD temp view: VALUES would ConvertToLocalRelation the projection."""
    schema = StructType([StructField(col, dtype, True) for col, dtype in fields])
    spark.createDataFrame(rows, schema).createOrReplaceTempView(name)


CASE_SQL = """
SELECT CASE
    WHEN a IS NULL OR b IS NULL THEN NULL
    WHEN a > 100 AND b < 50 THEN a + b
    ELSE a - b
END AS result
FROM input
"""


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
@unittest.skipUnless(libraries_ready(), "Rattle toolchain is required")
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
        _view(
            cls.spark,
            "input",
            [
                (None, 1),
                (101, None),
                (101, 10),
                (50, 10),
                (10, 60),
                (200, 40),
                (0, 0),
                (2147483647, 0),
                (-2147483648, 0),
            ],
            [("a", IntegerType()), ("b", IntegerType())],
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
        # A WHERE clause (or a VIEW whose body is Filter) is not a leaf scan, so
        # keep this a plain projection over the LogicalRDD temp view.
        sql = "SELECT a * b AS product FROM input"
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
        _view(
            self.spark,
            "overflow_input",
            [(2147483647, 1)],
            [("a", IntegerType()), ("b", IntegerType())],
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
        """Catalyst optimizedPlan folds `CASE WHEN false` to `a` before extraction."""
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = """
        SELECT CASE
            WHEN false THEN a + 2147483647
            ELSE a
        END AS result
        FROM input
        """
        live = self._spark_rows(sql)
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.optimizations, [])
        self.assertNotIn("2147483647", result.canonical_ir)
        self.assertEqual(result.rows, live)

    def test_runtime_untaken_overflow_branch_does_not_overflow(self):
        """Non-constant CASE: THEN would overflow if taken; a >= 0 skips it."""
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        _view(
            self.spark,
            "nonneg",
            [(None, 1), (0, 0), (50, 10), (2147483647, 0)],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        sql = """
        SELECT CASE
            WHEN a < 0 THEN a + 2147483647
            ELSE a
        END AS result
        FROM nonneg
        """
        live = self._spark_rows(sql)
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.rows, live)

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

    def test_coalesce_matches_spark_including_nulls(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        _view(
            self.spark,
            "coal_input",
            [
                (None, 1),
                (101, None),
                (101, 10),
                (None, None),
                (0, 0),
                (2147483647, 0),
            ],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        for sql in (
            "SELECT COALESCE(a, b) AS result FROM coal_input",
            "SELECT COALESCE(a, b, 0) AS result FROM coal_input",
        ):
            result = execute_sql(self.spark, sql, cache=self.cache)
            self.assertEqual(result.backend, "rattle", result.fallback_reason)
            self.assertEqual(result.rows, self._spark_rows(sql))

    def test_if_and_nullif_match_spark_including_nulls(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        _view(
            self.spark,
            "if_input",
            [
                (None, 1),
                (101, None),
                (101, 10),
                (None, None),
                (0, 0),
                (-3, 4),
                (5, 5),
                (2147483647, 0),
            ],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        for sql in (
            "SELECT IF(a > 0, a, b) AS result FROM if_input",
            "SELECT NULLIF(a, b) AS result FROM if_input",
        ):
            result = execute_sql(self.spark, sql, cache=self.cache)
            self.assertEqual(result.backend, "rattle", result.fallback_reason)
            self.assertEqual(result.rows, self._spark_rows(sql))

    def test_boolean_and_or_three_valued_logic(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        _view(
            self.spark,
            "bool_input",
            [
                (None, None),
                (None, False),
                (None, True),
                (False, None),
                (False, False),
                (False, True),
                (True, None),
                (True, False),
                (True, True),
            ],
            [("a", BooleanType()), ("b", BooleanType())],
        )
        for sql in (
            "SELECT a AND b AS result FROM bool_input",
            "SELECT a OR b AS result FROM bool_input",
        ):
            result = execute_sql(self.spark, sql, cache=self.cache)
            self.assertEqual(result.backend, "rattle", result.fallback_reason)
            self.assertEqual(result.rows, self._spark_rows(sql))

    def test_bigint_ansi_and_legacy_add(self):
        _view(
            self.spark,
            "long_input",
            [
                (None, 1),
                (1, None),
                (0, 0),
                (9223372036854775807, 0),
                (-9223372036854775808, 0),
                (9223372036854775806, 1),
                (-9223372036854775807, -1),
            ],
            [("a", LongType()), ("b", LongType())],
        )
        sql = "SELECT a + b AS result FROM long_input"
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        ansi = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(ansi.backend, "rattle", ansi.fallback_reason)
        self.assertEqual(ansi.rows, self._spark_rows(sql))
        self.spark.conf.set("spark.sql.ansi.enabled", "false")
        legacy = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(legacy.backend, "rattle", legacy.fallback_reason)
        self.assertEqual(legacy.rows, self._spark_rows(sql))
        _view(
            self.spark,
            "long_overflow",
            [(9223372036854775807, 1)],
            [("a", LongType()), ("b", LongType())],
        )
        overflow_sql = "SELECT a + b AS result FROM long_overflow"
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        with self.assertRaises(Exception):
            self.spark.sql(overflow_sql).collect()
        with self.assertRaises(OverflowError):
            execute_sql(self.spark, overflow_sql, cache=self.cache)
        self.spark.conf.set("spark.sql.ansi.enabled", "false")
        wrapped = execute_sql(self.spark, overflow_sql, cache=self.cache)
        self.assertEqual(wrapped.rows, self._spark_rows(overflow_sql))
        self.assertEqual(wrapped.rows, [(-9223372036854775808,)])
        self.spark.conf.set("spark.sql.ansi.enabled", "true")

    def test_bigint_and_boolean(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        _view(
            self.spark,
            "wide",
            [(1, True), (None, False), (5, None)],
            [("n", LongType()), ("flag", BooleanType())],
        )
        sql = "SELECT CASE WHEN flag THEN n + 1 ELSE n - 1 END AS result FROM wide"
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.rows, self._spark_rows(sql))

    def test_f054_reassociated_add_null_matches_spark(self):
        """ANSI `(b + 1) + a` with (NULL, INT_MAX) is NULL, not ARITHMETIC_OVERFLOW."""
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = "SELECT (b + 1) + a AS result FROM f054_null"
        _view(
            self.spark,
            "f054_null",
            [(None, 2147483647)],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        live = self._spark_rows(sql)
        self.assertEqual(live, [(None,)])
        result = execute_sql(self.spark, sql, cache=self.cache)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.rows, live)

    def test_f054_reassociated_add_zero_overflows_like_spark(self):
        self.spark.conf.set("spark.sql.ansi.enabled", "true")
        sql = "SELECT (b + 1) + a AS result FROM f054_zero"
        _view(
            self.spark,
            "f054_zero",
            [(0, 2147483647)],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        with self.assertRaises(Exception) as ctx:
            self.spark.sql(sql).collect()
        self.assertIn("ARITHMETIC_OVERFLOW", str(ctx.exception))
        with self.assertRaises(OverflowError):
            execute_sql(self.spark, sql, cache=self.cache)

    def test_f054_legacy_logicalrdd_and_parquet_match_spark(self):
        sql_view = "SELECT (b + 1) + a AS result FROM f054_legacy"
        _view(
            self.spark,
            "f054_legacy",
            [(None, 2147483647), (1, 10)],
            [("a", IntegerType()), ("b", IntegerType())],
        )
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "f054_legacy.parquet")
        self.spark.createDataFrame(
            [(None, 2147483647), (1, 10)],
            StructType(
                [StructField("a", IntegerType(), True), StructField("b", IntegerType(), True)]
            ),
        ).write.mode("overwrite").parquet(path)
        self.spark.read.parquet(path).createOrReplaceTempView("f054_legacy_pq")
        sql_pq = "SELECT (b + 1) + a AS result FROM f054_legacy_pq"
        for enabled, sql in (
            ("true", sql_view),
            ("false", sql_view),
            ("true", sql_pq),
            ("false", sql_pq),
        ):
            with self.subTest(ansi=enabled, sql=sql):
                self.spark.conf.set("spark.sql.ansi.enabled", enabled)
                live = self._spark_rows(sql)
                result = execute_sql(self.spark, sql, cache=self.cache)
                self.assertEqual(result.backend, "rattle", result.fallback_reason)
                self.assertEqual(result.rows, live)
        self.spark.conf.set("spark.sql.ansi.enabled", "true")


if __name__ == "__main__":
    unittest.main()

