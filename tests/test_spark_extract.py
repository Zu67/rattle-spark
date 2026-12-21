import os
import tempfile
import unittest
from unittest.mock import patch

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import IntegerType, StructField, StructType
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None
    IntegerType = StructField = StructType = None  # type: ignore[misc, assignment]

from rattle_spark.engine import execute_sql, explain_sql
from rattle_spark.evaluate import eval_expr, eval_project
from rattle_spark.extract import Unsupported, extract_sql
from rattle_spark.ir import Arith, CaseWhen, Cast, Column, Literal
from rattle_spark.types import OverflowError_, OverflowMode


INT_SCHEMA = None if StructType is None else StructType(
    [StructField("a", IntegerType(), True), StructField("b", IntegerType(), True)]
)


def _int_view(spark, name, rows):
    spark.createDataFrame(rows, INT_SCHEMA).createOrReplaceTempView(name)


def _reason_mentions(reason: str, *names: str) -> bool:
    return any(name in reason for name in names)


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class SparkExtractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-extract")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .config("spark.sql.ansi.enabled", "true")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        # LogicalRDD / parquet survive optimization as Project-over-leaf.
        # VALUES LocalRelation is ConvertToLocalRelation'd into a result scan.
        _int_view(cls.spark, "input", [(1, 2), (None, 3), (200, 10)])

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

    def test_catalyst_folds_dead_case_before_extraction(self):
        sql = "SELECT CASE WHEN false THEN a + 1 ELSE a - b END AS result FROM input"
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        expr = extracted.project.outputs[0][1]
        self.assertNotIsInstance(expr, CaseWhen)
        self.assertIsInstance(expr, Arith)
        self.assertEqual(expr.op, "sub")

    def test_catalyst_folds_false_overflow_case_to_column(self):
        sql = "SELECT CASE WHEN false THEN a + 2147483647 ELSE a END AS result FROM input"
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        expr = extracted.project.outputs[0][1]
        self.assertIsInstance(expr, Column)
        self.assertEqual(expr.name, "a")
        self.assertNotIn("2147483647", extracted.project.canonical())

    def test_runtime_untaken_overflow_branch_eval_matches_spark(self):
        rows = [(None, 1), (0, 0), (50, 10), (2147483647, 0)]
        _int_view(self.spark, "nonneg", rows)
        sql = "SELECT CASE WHEN a < 0 THEN a + 2147483647 ELSE a END AS result FROM nonneg"
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        self.assertIsInstance(extracted.project.outputs[0][1], CaseWhen)
        self.assertEqual(eval_project(extracted.project, rows), [[row[0]] for row in rows])
        self.assertEqual(
            eval_project(extracted.project, rows),
            [[row[0]] for row in self.spark.sql(sql).collect()],
        )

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

    def test_limit_join_sort_and_view_filter_are_unsupported(self):
        cases = {
            "SELECT result FROM (SELECT a + b AS result FROM input LIMIT 10) s": (
                "GlobalLimit",
                "LocalLimit",
            ),
            "SELECT t1.a + t2.b AS result FROM input t1 JOIN input t2 ON t1.a = t2.a": ("Join",),
            "SELECT result FROM (SELECT a + b AS result FROM input ORDER BY a) s": ("Sort",),
        }
        for sql, names in cases.items():
            with self.subTest(sql=sql):
                with self.assertRaises(Unsupported) as ctx:
                    extract_sql(self.spark, sql, OverflowMode.ANSI)
                self.assertTrue(
                    _reason_mentions(ctx.exception.reason, *names),
                    ctx.exception.reason,
                )

        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW filtered AS SELECT * FROM input WHERE a > 0"
        )
        view_sql = "SELECT a + b AS result FROM filtered"
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, view_sql, OverflowMode.ANSI)
        self.assertTrue(
            _reason_mentions(ctx.exception.reason, "Filter", "Project"),
            ctx.exception.reason,
        )

    def test_collapsed_nested_project_still_extracts(self):
        """CollapseProject turns `SELECT x FROM (SELECT a + b …)` into a leaf projection."""
        extracted = extract_sql(
            self.spark, "SELECT x FROM (SELECT a + b AS x FROM input) s", OverflowMode.ANSI
        )
        self.assertEqual(extracted.project.outputs[0][0], "x")
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])
        expr = extracted.project.outputs[0][1]
        self.assertIsInstance(expr, Arith)
        self.assertEqual(expr.op, "add")

    def test_plain_projection_over_temp_view_still_extracts(self):
        extracted = extract_sql(self.spark, "SELECT a + b AS result FROM input", OverflowMode.ANSI)
        self.assertEqual(extracted.project.outputs[0][0], "result")
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])

    def test_create_dataframe_temp_view_extracts(self):
        _int_view(self.spark, "df_input", [(1, 2), (None, 3)])
        extracted = extract_sql(
            self.spark, "SELECT a + b AS result FROM df_input", OverflowMode.ANSI
        )
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])

    def test_range_is_unsupported(self):
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, "SELECT id + 1 AS result FROM range(3)", OverflowMode.ANSI)
        self.assertIn("unsupported Project child Range", ctx.exception.reason)

    def test_values_convert_to_local_relation_fails_closed(self):
        """ConvertToLocalRelation replaces Project(VALUES) with a result LocalRelation."""
        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW vals AS SELECT * FROM VALUES "
            "(CAST(1 AS INT), CAST(2 AS INT)) AS t(a, b)"
        )
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(self.spark, "SELECT a + b AS result FROM vals", OverflowMode.ANSI)
        self.assertIn("LocalRelation", ctx.exception.reason)
        with patch("rattle_spark.engine.libraries_ready", return_value=True):
            result = execute_sql(self.spark, "SELECT a + b AS result FROM vals")
        self.assertEqual(result.backend, "spark")
        self.assertIn("LocalRelation", result.fallback_reason)

    def test_constant_fold_select_one_plus_one(self):
        extracted = extract_sql(self.spark, "SELECT 1 + 1 AS result FROM input", OverflowMode.ANSI)
        expr = extracted.project.outputs[0][1]
        self.assertIsInstance(expr, Literal)
        self.assertEqual(expr.value, 2)
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])

    def test_cast_int_to_bigint_still_extracts(self):
        extracted = extract_sql(
            self.spark, "SELECT CAST(a AS BIGINT) AS result FROM input", OverflowMode.ANSI
        )
        expr = extracted.project.outputs[0][1]
        self.assertIsInstance(expr, Cast)

    def test_parquet_logical_relation_extracts(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "t.parquet")
        self.spark.createDataFrame([(1, 2), (None, 3)], INT_SCHEMA).write.mode("overwrite").parquet(
            path
        )
        self.spark.read.parquet(path).createOrReplaceTempView("pq_input")
        extracted = extract_sql(
            self.spark, "SELECT a + b AS result FROM pq_input", OverflowMode.ANSI
        )
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])
        self.assertIn("Relation", extracted.plan)
        self.assertIn("parquet", extracted.plan)

    def test_cached_in_memory_relation_extracts(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "c.parquet")
        self.spark.createDataFrame([(1, 2)], INT_SCHEMA).write.mode("overwrite").parquet(path)
        self.spark.read.parquet(path).createOrReplaceTempView("cached_input")
        self.spark.sql("CACHE TABLE cached_input")
        extracted = extract_sql(
            self.spark, "SELECT a + b AS result FROM cached_input", OverflowMode.ANSI
        )
        self.assertEqual([field.name for field in extracted.project.inputs], ["a", "b"])
        self.assertIn("InMemoryRelation", extracted.plan)
        self.spark.sql("UNCACHE TABLE cached_input")

    def test_f054_reassociated_add_null_is_null_zero_overflows(self):
        """`(b + 1) + a` is executed as `(b + a) + 1` (F-054)."""
        sql = "SELECT (b + 1) + a AS result FROM f054"
        _int_view(self.spark, "f054", [(None, 2147483647)])
        extracted = extract_sql(self.spark, sql, OverflowMode.ANSI)
        expr = extracted.project.outputs[0][1]
        self.assertIsInstance(expr, Arith)
        self.assertEqual(expr.op, "add")
        self.assertIsInstance(expr.right, Literal)
        self.assertEqual(expr.right.value, 1)
        self.assertIsInstance(expr.left, Arith)
        inner_names = {expr.left.left.name, expr.left.right.name}
        self.assertEqual(inner_names, {"a", "b"})

        fields = extracted.project.inputs
        index = {field.name: i for i, field in enumerate(fields)}
        row_null = [None, None]
        row_null[index["a"]] = None
        row_null[index["b"]] = 2147483647
        self.assertIsNone(eval_expr(expr, row_null))
        self.assertEqual(self.spark.sql(sql).collect()[0][0], None)

        _int_view(self.spark, "f054", [(0, 2147483647)])
        extracted_zero = extract_sql(self.spark, sql, OverflowMode.ANSI)
        expr_zero = extracted_zero.project.outputs[0][1]
        row_zero = [None, None]
        row_zero[index["a"]] = 0
        row_zero[index["b"]] = 2147483647
        with self.assertRaises(OverflowError_):
            eval_expr(expr_zero, row_zero)
        with self.assertRaises(Exception) as ctx:
            self.spark.sql(sql).collect()
        self.assertIn("ARITHMETIC_OVERFLOW", str(ctx.exception))

    def test_f054_mul_and_sub_are_not_reassociated(self):
        _int_view(self.spark, "f054_ops", [(1, 2)])
        mul = extract_sql(
            self.spark, "SELECT (b + 1) * a AS result FROM f054_ops", OverflowMode.ANSI
        )
        expr = mul.project.outputs[0][1]
        self.assertEqual(expr.op, "mul")
        self.assertIsInstance(expr.left, Arith)
        self.assertEqual(expr.left.op, "add")
        sub = extract_sql(
            self.spark, "SELECT (b + 1) - a AS result FROM f054_ops", OverflowMode.ANSI
        )
        self.assertEqual(sub.project.outputs[0][1].op, "sub")


if __name__ == "__main__":
    unittest.main()
