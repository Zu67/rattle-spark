"""Cold and warm Milestone 1 benchmark.

Every engine sees the same materialized input columns. The fused C baseline
and the Rattle worker read the same RSK1 file and write the same RSO1 file,
so the kernel comparison includes the same encode and file I/O. Spark collect
and PyArrow are reported separately because they stay inside their own
runtimes.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
from pyspark.sql import SparkSession

from rattle_spark.cache import KernelCache
from rattle_spark.codec import decode_output, encode_arrow_table
from rattle_spark.compile import compile_project
from rattle_spark.fixtures import FixtureCache
from rattle_spark.engine import execute_sql, overflow_mode
from rattle_spark.extract import extract_sql
from rattle_spark.optimize import optimize

SQL = """
SELECT CASE
    WHEN a IS NULL OR b IS NULL THEN NULL
    WHEN a > 100 AND b < 50 THEN a + b
    ELSE a - b
END AS result
FROM bench
"""

ROWS = 200_000
REPEATS = 5
HERE = Path(__file__).resolve().parent


def main() -> None:
    spark = (
        SparkSession.builder.master("local[2]")
        .appName("rattle-spark-bench")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.ansi.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.range(ROWS).selectExpr(
        "CASE WHEN id % 17 = 0 THEN CAST(NULL AS INT) ELSE CAST(id % 250 AS INT) END AS a",
        "CASE WHEN id % 19 = 0 THEN CAST(NULL AS INT) ELSE CAST(id % 80 AS INT) END AS b",
    ).createOrReplaceTempView("bench")
    # Cache the generated columns. Parquet/Snappy is avoided because this VM's
    # native Snappy library failed to load.
    spark.table("bench").cache()
    spark.sql("SELECT COUNT(*) FROM bench").collect()

    extracted = extract_sql(spark, SQL, overflow_mode(spark))
    optimized = optimize(extracted.project)
    table = spark.sql("SELECT a, b FROM bench").toArrow()
    fields = list(optimized.project.inputs)
    fixtures = FixtureCache()
    payload = fixtures.get_or_build(
        name="milestone1-case-arrow",
        fields=fields,
        extra={"nrows": ROWS, "source": "spark.toArrow"},
        builder=lambda: encode_arrow_table(fields, table),
    ).payload

    native = HERE / "out" / "native_case"
    native.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gcc", "-O3", "-march=native", "-o", str(native), str(HERE / "native_case.c")],
        check=True,
    )

    cache_dir = tempfile.TemporaryDirectory()
    cache = KernelCache(Path(cache_dir.name))

    cold_started = time.perf_counter()
    cold = execute_sql(spark, SQL, cache=cache, proved=False)
    cold_seconds = time.perf_counter() - cold_started
    if cold.backend != "rattle":
        raise SystemExit(f"cold path fell back: {cold.fallback_reason}")

    warm_times = []
    warm_kernel = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        warm = execute_sql(spark, SQL, cache=cache, proved=False)
        warm_times.append(time.perf_counter() - started)
        warm_kernel.append(warm.execute_seconds)
        if not warm.cache_hit or warm.rows != cold.rows:
            raise SystemExit("warm execution missed the cache or changed the result")

    spark_times = []
    spark_rows = None
    for _ in range(REPEATS):
        started = time.perf_counter()
        spark_rows = spark.sql(SQL).collect()
        spark_times.append(time.perf_counter() - started)

    if [row[0] for row in spark_rows] != [row[0] for row in cold.rows]:
        raise SystemExit("benchmark result diverged from Spark")

    native_times = []
    native_values = None
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.bin"
        dst = Path(tmp) / "out.bin"
        src.write_bytes(payload)
        for _ in range(REPEATS):
            started = time.perf_counter()
            subprocess.run([str(native), str(src), str(dst)], check=True)
            native_times.append(time.perf_counter() - started)
            status, _dtype, native_values = decode_output(dst.read_bytes())
            if status != 0:
                raise SystemExit("native baseline reported overflow")
    if native_values != [row[0] for row in cold.rows]:
        raise SystemExit("native baseline diverged from the Rattle kernel")

    arrow_times = []
    arrow_values = None
    for _ in range(REPEATS):
        started = time.perf_counter()
        arrow_values = _pyarrow_case(table)
        arrow_times.append(time.perf_counter() - started)
    if arrow_values != [row[0] for row in cold.rows]:
        raise SystemExit("PyArrow baseline diverged from Spark")

    proved = _proved_case(spark, cache, cold.rows)
    file_times = _file_kernel_times(payload, native, proved.get("binary"))

    report = {
        "rows": ROWS,
        "repeats": REPEATS,
        "ansi_enabled": True,
        "cold_end_to_end_seconds": cold_seconds,
        "cold_compile_seconds": cold.compile_seconds,
        "cold_kernel_seconds": cold.execute_seconds,
        "cold_cache_hit": cold.cache_hit,
        "cold_verdict": cold.verdict,
        "warm_end_to_end_seconds": warm_times,
        "warm_end_to_end_median": statistics.median(warm_times),
        "warm_kernel_seconds": warm_kernel,
        "warm_kernel_median": statistics.median(warm_kernel),
        "spark_collect_seconds": spark_times,
        "spark_collect_median": statistics.median(spark_times),
        "native_file_seconds": native_times,
        "native_file_median": statistics.median(native_times),
        "pyarrow_seconds": arrow_times,
        "pyarrow_median": statistics.median(arrow_times),
        "proved": proved,
        "optimizations": cold.optimizations,
        "result_rows": len(cold.rows),
        "native_compile_flags": "-O3 -march=native",
        "file_kernel": file_times,
    }
    out = HERE / "out"
    out.mkdir(parents=True, exist_ok=True)
    (out / "milestone1.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    spark.stop()
    cache_dir.cleanup()


def _pyarrow_case(table: pa.Table) -> list:
    a = table.column("a")
    b = table.column("b")
    missing = pc.or_(pc.is_null(a), pc.is_null(b))
    taken = pc.and_(pc.greater(a, 100), pc.less(b, 50))
    chosen = pc.if_else(taken, pc.add(a, b), pc.subtract(a, b))
    result = pc.if_else(missing, pa.scalar(None, type=pa.int32()), chosen)
    return result.to_pylist()


def _proved_case(spark, cache: KernelCache, expected_rows) -> dict:
    started = time.perf_counter()
    proved = execute_sql(spark, SQL, cache=cache, proved=True)
    elapsed = time.perf_counter() - started
    if proved.backend != "rattle" or not proved.proved or proved.rows != expected_rows:
        raise SystemExit(
            f"proved execution failed: backend={proved.backend} proved={proved.proved} verdict={proved.verdict}"
        )
    warm_started = time.perf_counter()
    again = execute_sql(spark, SQL, cache=cache, proved=True)
    warm = time.perf_counter() - warm_started
    if not again.cache_hit or not again.proved:
        raise SystemExit("proved cache miss")
    extracted = extract_sql(spark, SQL, overflow_mode(spark))
    compiled = compile_project(
        optimize(extracted.project).project,
        cache=cache,
        proved=True,
        spec_project=extracted.project,
    )
    return {
        "cold_end_to_end_seconds": elapsed,
        "cold_compile_seconds": proved.compile_seconds,
        "cold_kernel_seconds": proved.execute_seconds,
        "verdict": proved.verdict,
        "warm_end_to_end_seconds": warm,
        "warm_cache_hit": again.cache_hit,
        "binary": str(compiled.binary),
    }


def _file_kernel_times(payload: bytes, native: Path, proved_binary: str | None) -> dict:
    """Time kernels on one already encoded batch, separate from Spark."""
    times = {}
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.bin"
        dst = Path(tmp) / "out.bin"
        src.write_bytes(payload)
        for name, binary in (("fused_c", native), ("proved_rattle", Path(proved_binary) if proved_binary else None)):
            if binary is None:
                continue
            samples = []
            for _ in range(REPEATS):
                started = time.perf_counter()
                subprocess.run([str(binary), str(src), str(dst)], check=True)
                samples.append(time.perf_counter() - started)
            times[name] = {"seconds": samples, "median": statistics.median(samples)}
    return times


if __name__ == "__main__":
    main()
