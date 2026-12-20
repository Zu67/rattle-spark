import unittest
from unittest.mock import patch

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None

from rattle_spark.engine import execute_sql, explain_sql
from rattle_spark.extract import Unsupported, extract_sql
from rattle_spark.optimize import optimize
from rattle_spark.types import OverflowMode


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class SparkExtractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-extract")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        cls.spark.sql(
            "CREATE OR REPLACE TEMP VIEW input AS "
            "SELECT * FROM VALUES "
            "(CAST(1 AS INT), CAST(2 AS INT)), "
            "(CAST(NULL AS INT), CAST(3 AS INT)), "
            "(CAST(200 AS INT), CAST(10 AS INT)) AS t(a, b)"
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_extract_case_example(self):
        sql = """
        SELECT CASE
            WHEN a IS NULL OR b IS NULL THEN NULL
            WHEN a > 100 AND b < 50 THEN a + b
            ELSE a - b
        END AS result
        FROM input
        """
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        self.assertEqual(extracted.project.outputs[0][0], "result")
        self.assertEqual([f.name for f in extracted.project.inputs], ["a", "b"])

    def test_optimizer_fires_on_analyzed_dead_branch(self):
        sql = "SELECT CASE WHEN false THEN a + 1 ELSE a - b END AS result FROM input"
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        optimized = optimize(extracted.project)
        self.assertTrue(optimized.applied, optimized.project.canonical())

    def test_unsupported_string_falls_back(self):
        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW names AS SELECT * FROM VALUES ('Ada') AS t(name)"
        )
        with self.assertRaises(Unsupported):
            extract_sql(self.spark, "SELECT lower(name) AS result FROM names", OverflowMode.ANSI)

    def test_where_clause_is_unsupported(self):
        sql = "SELECT a + b AS result FROM input WHERE a > 0"
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, sql, OverflowMode.ANSI)
        self.assertIn("unsupported Project child Filter", ctx.exception.reason)
        explained = explain_sql(self.spark, sql)
        self.assertFalse(explained["supported"])
        self.assertEqual(explained["backend"], "spark")
        self.assertIn("unsupported Project child Filter", explained["fallback_reason"])
        with patch("rattle_spark.engine.libraries_ready", return_value=True):
            result = execute_sql(self.spark, sql)
        self.assertEqual(result.backend, "spark")
        self.assertIn("unsupported Project child Filter", result.fallback_reason)
        expected = [tuple(row) for row in self.spark.sql(sql).collect()]
        self.assertEqual(result.rows, expected)

    def test_limit_join_sort_nested_project_and_view_filter_are_unsupported(self):
        cases = {
            "SELECT result FROM (SELECT a + b AS result FROM input LIMIT 10) s": (
                "GlobalLimit",
                "LocalLimit",
            ),
            "SELECT t1.a + t2.b AS result FROM input t1 JOIN input t2 ON t1.a = t2.a": ("Join",),
            "SELECT result FROM (SELECT a + b AS result FROM input ORDER BY a) s": ("Sort",),
            "SELECT x FROM (SELECT a + b AS x FROM input) s": ("Project",),
        }
        for sql, names in cases.items():
            with self.subTest(sql=sql):
                with self.assertRaises(Unsupported) as ctx:
                    extract_sql(self.spark, sql, OverflowMode.ANSI)
                self.assertTrue(
                    any(f"unsupported Project child {name}" in ctx.exception.reason for name in names),
                    ctx.exception.reason,
                )

        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW filtered AS SELECT * FROM input WHERE a > 0"
        )
        view_sql = "SELECT a + b AS result FROM filtered"
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, view_sql, OverflowMode.ANSI)
        self.assertTrue(
            any(
                f"unsupported Project child {name}" in ctx.exception.reason
                for name in ("Filter", "Project")
            ),
            ctx.exception.reason,
        )

    def test_plain_projection_over_temp_view_still_extracts(self):
        extracted = extract_sql(self.spark, "SELECT a + b AS result FROM input", OverflowMode.ANSI)
        self.assertEqual(extracted.project.outputs[0][0], "result")
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])

    def test_create_dataframe_temp_view_extracts(self):
        from pyspark.sql.types import IntegerType, StructField, StructType

        schema = StructType(
            [StructField("a", IntegerType(), True), StructField("b", IntegerType(), True)]
        )
        self.spark.createDataFrame([(1, 2), (None, 3)], schema).createOrReplaceTempView("df_input")
        extracted = extract_sql(
            self.spark, "SELECT a + b AS result FROM df_input", OverflowMode.ANSI
        )
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])

    def test_range_is_unsupported(self):
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, "SELECT id + 1 AS result FROM range(3)", OverflowMode.ANSI)
        self.assertIn("unsupported Project child Range", ctx.exception.reason)


if __name__ == "__main__":
    unittest.main()
