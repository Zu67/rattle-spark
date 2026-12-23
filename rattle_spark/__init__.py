"""Rattle-Spark: compile supported Spark expressions to Rattle kernels."""

__all__ = ["execute_sql", "explain_sql"]
__version__ = "0.1.2"


def __getattr__(name):
    if name in {"execute_sql", "explain_sql"}:
        from rattle_spark.engine import execute_sql, explain_sql

        return {"execute_sql": execute_sql, "explain_sql": explain_sql}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
