import unittest

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None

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


if __name__ == "__main__":
    unittest.main()
