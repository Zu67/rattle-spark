"""Optimizer exceptions must fall back to Spark instead of crashing."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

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
        frame.collect.return_value = [{"result": 3}]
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


if __name__ == "__main__":
    unittest.main()
