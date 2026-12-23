"""Tests for F-081 (public-API proved Variant E gate) and F-083 (lossless parity)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

try:
    import pyarrow as pa
except ImportError:  # pragma: no cover
    pa = None

from rattle_spark.abi import validity_from_mask
from rattle_spark.cache import KernelCache
from rattle_spark.compile import proof_execroot
from rattle_spark.demo import (
    arrow_columns_match,
    ensure_rattle_env,
    execution_matches_spark_column,
    numpy_from_arrow,
    results_match,
    run_demo,
)
from rattle_spark.engine import Execution, execute_sql
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType
from rattle_spark.variants import KernelVariant

ensure_rattle_env()

try:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import IntegerType, StructField, StructType
except ImportError:  # pragma: no cover
    SparkSession = None
    IntegerType = StructField = StructType = None  # type: ignore[misc, assignment]


def _fake_harness_result(values: np.ndarray, valid_mask: list[bool], dtype: DataType | None = None):
    return SimpleNamespace(
        numpy_values=np.ascontiguousarray(values),
        numpy_valid=validity_from_mask(np.asarray(valid_mask, dtype=bool)),
        dtype=dtype,
    )


def _disassemble(binary_path: str) -> str:
    objdump = shutil.which("objdump")
    if objdump is None:
        raise RuntimeError("objdump is required for SIMD disassembly verification")
    proc = subprocess.run(
        [objdump, "-d", binary_path],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout


_SIMD_INSN_RE = re.compile(
    r"\b(vpaddd|vpsubd|vpmulld|vpcmpgtd|vpcmpeqd|vpaddq|vpsubq|vmovdqu|vmovdqu32|vmovdqu64|vpblendvb|vpand|vpor)\b"
)


def _verify_proved_simd_gate(execution: Execution, nrows: int) -> dict:
    """Assert that an Execution ran a proved static-PIE Variant E binary with real SIMD."""
    if execution.backend != "rattle":
        raise AssertionError(f"expected backend='rattle', got {execution.backend!r}")
    if execution.variant != "E":
        raise AssertionError(f"expected variant='E', got {execution.variant!r}")
    if not execution.proved:
        raise AssertionError(f"expected proved=True, got verdict={execution.verdict!r}")
    if execution.verdict in ("", "unproved", "unproved-so"):
        raise AssertionError(f"expected passing verdict, got {execution.verdict!r}")
    if not execution.binary_path or not Path(execution.binary_path).is_file():
        raise AssertionError(f"missing binary at {execution.binary_path!r}")
    actual_sha = hashlib.sha256(Path(execution.binary_path).read_bytes()).hexdigest()
    if execution.binary_sha256 != actual_sha:
        raise AssertionError("binary_sha256 does not match binary on disk")
    marker = Path(execution.binary_path).parent / "kernel.verdict"
    if not marker.is_file():
        raise AssertionError(f"missing kernel.verdict marker next to {execution.binary_path}")

    src = execution.generated_source
    if "rattle_simd_lib::" not in src or "fn eval_tile8(" not in src:
        raise AssertionError("generated source does not use rattle_simd_lib:: / eval_tile8")
    if "// simd-lowering: fallback" in src:
        raise AssertionError("generated source fell back from SIMD")

    disasm = _disassemble(execution.binary_path)
    simd_hits = _SIMD_INSN_RE.findall(disasm)
    if not simd_hits:
        raise AssertionError("no AVX2/AVX-512 SIMD vector instructions found in proved binary")

    simd_tiles = nrows // 8
    scalar_tail_rows = nrows - simd_tiles * 8
    if nrows == 8 and (simd_tiles != 1 or scalar_tail_rows != 0):
        raise AssertionError(
            f"expected 1 SIMD tile and 0 scalar rows for 8 rows, got tiles={simd_tiles} scalar={scalar_tail_rows}"
        )
    return {
        "simd_tiles": simd_tiles,
        "scalar_tail_rows": scalar_tail_rows,
        "simd_insn_count": len(simd_hits),
    }


class _PyarrowRequired(unittest.TestCase):
    def setUp(self):
        if pa is None:
            self.skipTest("pyarrow is not installed")


class F083LosslessParityTests(_PyarrowRequired):
    """F-083: assert logical type before conversion and compare integers losslessly."""

    def test_results_match_rejects_int64_overflow_truncation_to_int32(self):
        spark_i32 = pa.array([1], type=pa.int32())
        cand_i64 = _fake_harness_result(np.array([4294967297], dtype=np.int64), [True], DataType.INT64)
        ok, msg = results_match(cand_i64, spark_i32)
        self.assertFalse(ok, f"must reject INT64 4294967297 vs INT32 1: {msg}")
        self.assertIn("logical type mismatch", msg)

    def test_results_match_rejects_int32_vs_int64_4294967297(self):
        spark_i64 = pa.array([4294967297], type=pa.int64())
        cand_i32 = _fake_harness_result(np.array([1], dtype=np.int32), [True], DataType.INT32)
        ok, msg = results_match(cand_i32, spark_i64)
        self.assertFalse(ok, f"must reject INT32 1 vs INT64 4294967297: {msg}")
        self.assertIn("logical type mismatch", msg)

    def test_results_match_rejects_same_value_wrong_type(self):
        spark_i32 = pa.array([1], type=pa.int32())
        cand_i64 = _fake_harness_result(np.array([1], dtype=np.int64), [True], DataType.INT64)
        ok, msg = results_match(cand_i64, spark_i32)
        self.assertFalse(ok, f"must reject same-value INT64 1 vs INT32 1: {msg}")

        cand_f64_exact = _fake_harness_result(np.array([1.0], dtype=np.float64), [True])
        ok_f1, msg_f1 = results_match(cand_f64_exact, spark_i32)
        self.assertFalse(ok_f1, f"must reject FLOAT64 1.0 vs INT32 1: {msg_f1}")

        cand_f64_frac = _fake_harness_result(np.array([1.5], dtype=np.float64), [True])
        ok_f2, msg_f2 = results_match(cand_f64_frac, spark_i32)
        self.assertFalse(ok_f2, f"must reject FLOAT64 1.5 vs INT32 1: {msg_f2}")

        cand_bool = _fake_harness_result(np.array([True], dtype=np.bool_), [True], DataType.BOOL)
        ok_b, msg_b = results_match(cand_bool, spark_i32)
        self.assertFalse(ok_b, f"must reject BOOL True vs INT32 1: {msg_b}")

    def test_results_match_enforces_expected_dtype(self):
        spark_i32 = pa.array([7], type=pa.int32())
        cand_i32 = _fake_harness_result(np.array([7], dtype=np.int32), [True], DataType.INT32)
        ok, msg = results_match(cand_i32, spark_i32, expected_dtype=DataType.INT64)
        self.assertFalse(ok, f"must reject INT32 when expected_dtype=INT64: {msg}")

    def test_arrow_columns_match_rejects_width_and_type_mutations(self):
        i64_big = pa.array([4294967297], type=pa.int64())
        i32_one = pa.array([1], type=pa.int32())
        i64_one = pa.array([1], type=pa.int64())
        f64_one = pa.array([1.0], type=pa.float64())
        b_true = pa.array([True], type=pa.bool_())

        for cand, spark_col, label in (
            (i32_one, i64_big, "INT32 1 vs INT64 4294967297"),
            (i64_big, i32_one, "INT64 4294967297 vs INT32 1"),
            (i64_one, i32_one, "INT64 1 vs INT32 1"),
            (i32_one, i64_one, "INT32 1 vs INT64 1"),
            (f64_one, i32_one, "FLOAT64 1.0 vs INT32 1"),
            (i32_one, f64_one, "INT32 1 vs FLOAT64 1.0"),
            (b_true, i32_one, "BOOL True vs INT32 1"),
        ):
            ok, msg = arrow_columns_match(cand, spark_col)
            self.assertFalse(ok, f"arrow_columns_match must reject {label}: {msg}")

    def test_numpy_from_arrow_rejects_float_instead_of_casting_to_int32(self):
        with self.assertRaises(TypeError):
            numpy_from_arrow(pa.array([1.5], type=pa.float64()))

    def test_positive_lossless_parity_with_nulls_and_large_int64(self):
        spark_i64 = pa.array([4294967297, None, -4294967297], type=pa.int64())
        # Masked-out NULL lane has arbitrary payload 999999; must still pass.
        cand_i64 = _fake_harness_result(
            np.array([4294967297, 999999, -4294967297], dtype=np.int64),
            [True, False, True],
            DataType.INT64,
        )
        ok, msg = results_match(cand_i64, spark_i64, expected_dtype=DataType.INT64)
        self.assertTrue(ok, msg)

        ok_arrow, msg_arrow = arrow_columns_match(
            pa.array([4294967297, None, -4294967297], type=pa.int64()),
            spark_i64,
            expected_dtype=DataType.INT64,
        )
        self.assertTrue(ok_arrow, msg_arrow)

        exec_ok = Execution(
            backend="rattle",
            rows=[(4294967297,), (None,), (-4294967297,)],
            columns=["out"],
        )
        ok_exec, msg_exec = execution_matches_spark_column(
            exec_ok, spark_i64, expected_dtype=DataType.INT64
        )
        self.assertTrue(ok_exec, msg_exec)

        # BOOL True must not match INT32 1 in execution_matches_spark_column
        exec_wrong = Execution(backend="rattle", rows=[(True,)], columns=["out"])
        ok_bool_int, _ = execution_matches_spark_column(
            exec_wrong, pa.array([1], type=pa.int32()), expected_dtype=DataType.INT32
        )
        self.assertFalse(ok_bool_int)


@unittest.skipUnless(
    SparkSession is not None and libraries_ready() and proof_execroot() is not None,
    "requires PySpark, Rattle toolchain, and proof execroot",
)
class F081PublicApiProvedSimdGateTests(_PyarrowRequired):
    """F-081: cold + warm public-API proved static-PIE Variant E gate."""

    spark: SparkSession

    @classmethod
    def setUpClass(cls) -> None:
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-f081-gate")
            .config("spark.sql.ansi.enabled", "true")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.spark.stop()

    def _register_rows(self, table: str, rows: list[tuple[int | None, int | None, int | None]]) -> None:
        schema = StructType(
            [
                StructField("a", IntegerType(), True),
                StructField("b", IntegerType(), True),
                StructField("c", IntegerType(), True),
            ]
        )
        self.spark.createDataFrame(rows, schema=schema).createOrReplaceTempView(table)

    def test_cold_warm_proved_variant_e_gate_7_8_9_and_negative_controls(self):
        # Held-out supported projection for Variant E
        sql = "SELECT CASE WHEN a > 100 THEN a + b ELSE b - c END AS out FROM gate_tbl"
        base_rows = [
            (101, 20, 5),
            (100, 20, 5),
            (50, -10, 7),
            (None, 20, 5),
            (150, None, 5),
            (10, 30, None),
            (0, 0, 0),
            (200, -50, 12),
            (-999, 42, -13),
        ]

        with tempfile.TemporaryDirectory(prefix="rattle-f081-gate-") as tmp:
            cache = KernelCache(Path(tmp) / "cache")

            # 1. Cold run on 8 rows via public execute_sql(..., proved=True, variant="E")
            self._register_rows("gate_tbl", base_rows[:8])
            cold = execute_sql(self.spark, sql, cache=cache, proved=True, variant="E")
            self.assertFalse(cold.cache_hit)
            cold_info = _verify_proved_simd_gate(cold, nrows=8)
            self.assertEqual(cold_info["simd_tiles"], 1)
            self.assertEqual(cold_info["scalar_tail_rows"], 0)
            self.assertGreater(cold_info["simd_insn_count"], 0)
            self.assertGreater(cold.execute_seconds, 0.0)
            self.assertGreaterEqual(cold.conversion_seconds, 0.0)
            self.assertGreaterEqual(cold.total_seconds, cold.execute_seconds)

            # 2. Warm run on 8 rows reuses exact same proved binary SHA-256
            warm = execute_sql(self.spark, sql, cache=cache, proved=True, variant=KernelVariant.E_SIMD)
            self.assertTrue(warm.cache_hit)
            self.assertEqual(warm.binary_sha256, cold.binary_sha256)
            _verify_proved_simd_gate(warm, nrows=8)

            # 3. 7 / 8 / 9 row lossless Spark parity on the same proved binary
            for nrows in (7, 8, 9):
                self._register_rows("gate_tbl", base_rows[:nrows])
                got = execute_sql(self.spark, sql, cache=cache, proved=True, variant="E")
                self.assertEqual(got.binary_sha256, cold.binary_sha256)
                self.assertEqual(got.variant, "E")
                self.assertTrue(got.proved)
                spark_col = self.spark.sql(sql).toArrow().column(0)
                ok, msg = execution_matches_spark_column(
                    got, spark_col, expected_dtype=DataType.INT32
                )
                self.assertTrue(ok, f"nrows={nrows}: {msg}")

            # 4. Safe default variant=None stays Variant A
            self._register_rows("gate_tbl", base_rows[:8])
            default_exec = execute_sql(self.spark, sql, cache=cache, proved=True)
            self.assertEqual(default_exec.variant, "A")
            self.assertTrue(default_exec.proved)
            self.assertNotEqual(default_exec.binary_sha256, cold.binary_sha256)

            # 5. Forced-A negative control is rejected by the SIMD gate
            forced_a = execute_sql(self.spark, sql, cache=cache, proved=True, variant="A")
            self.assertEqual(forced_a.variant, "A")
            with self.assertRaises(AssertionError):
                _verify_proved_simd_gate(forced_a, nrows=8)

            # 6. Explicit variant="E" refuses silent fallback on:
            #    (a) a query Variant A supports but Variant E cannot lower (CAST INT32->BIGINT),
            #    (b) a query extraction does not support (DOUBLE), and
            #    (c) force_fallback=True.
            with self.assertRaises(RuntimeError) as ctx_no_simd:
                execute_sql(
                    self.spark,
                    "SELECT CAST(a AS BIGINT) AS out FROM gate_tbl",
                    cache=cache,
                    proved=True,
                    variant="E",
                )
            self.assertIn("refusing silent fallback", str(ctx_no_simd.exception))

            with self.assertRaises(RuntimeError) as ctx_unsup:
                execute_sql(
                    self.spark,
                    "SELECT CAST(a AS DOUBLE) AS out FROM gate_tbl",
                    cache=cache,
                    proved=True,
                    variant="E",
                )
            self.assertIn("refusing silent fallback", str(ctx_unsup.exception))

            with self.assertRaises(RuntimeError) as ctx_force:
                execute_sql(
                    self.spark,
                    sql,
                    cache=cache,
                    proved=True,
                    force_fallback=True,
                    variant="E",
                )
            self.assertIn("refusing silent fallback", str(ctx_force.exception))

    def test_demo_executes_and_times_proved_static_pie(self):
        with tempfile.TemporaryDirectory(prefix="rattle-f081-demo-") as tmp:
            cache = KernelCache(Path(tmp) / "cache")
            report = run_demo(rows=8, prove=True, cache=cache)
            self.assertIsNotNone(report["proved_pie"])
            pie = report["proved_pie"]
            self.assertTrue(pie["proved"])
            self.assertEqual(pie["variant"], "E")
            self.assertEqual(len(pie["binary_sha256"]), 64)
            self.assertGreater(pie["total_seconds"], 0.0)
            self.assertGreaterEqual(pie["total_seconds"], pie["execute_seconds"])
            self.assertIn("lossless", pie["parity"])


if __name__ == "__main__":
    unittest.main()
