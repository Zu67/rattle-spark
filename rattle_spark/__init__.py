"""Rattle-Spark: compile supported Spark expressions to Rattle kernels."""

from rattle_spark.engine import execute_sql, explain_sql

__all__ = ["execute_sql", "explain_sql"]
__version__ = "0.1.0"
