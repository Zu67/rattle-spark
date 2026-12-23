"""Spark execution entry point: extract, optimize, compile, run, or fall back."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from rattle_spark.cache import KernelCache
from rattle_spark.codec import decode_output, encode_arrow_table
from rattle_spark.codegen import coerce_variant
from rattle_spark.compile import CompileResult, compile_project
from rattle_spark.extract import Extracted, Unsupported, extract_sql
from rattle_spark.optimize import optimize
from rattle_spark.simd_lowering import can_lower_project, effective_variant, uses_simd
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, Field, OverflowMode, SqlValue
from rattle_spark.variants import KernelVariant


@dataclass
class Execution:
    backend: str
    rows: list[tuple]
    columns: list[str]
    fallback_reason: Optional[str] = None
    optimizations: list[str] = field(default_factory=list)
    cache_hit: bool = False
    proved: bool = False
    verdict: str = ""
    generated_source: str = ""
    compile_seconds: float = 0.0
    execute_seconds: float = 0.0
    plan: str = ""
    canonical_ir: str = ""
    variant: str = ""
    binary_path: str = ""
    binary_sha256: str = ""
    conversion_seconds: float = 0.0
    total_seconds: float = 0.0


def overflow_mode(spark: Any) -> OverflowMode:
    enabled = str(spark.conf.get("spark.sql.ansi.enabled")).lower() == "true"
    return OverflowMode.ANSI if enabled else OverflowMode.LEGACY


def explain_sql(spark: Any, sql: str) -> dict:
    mode = overflow_mode(spark)
    try:
        extracted = extract_sql(spark, sql, mode)
        optimized = optimize(extracted.project)
    except Unsupported as exc:
        return {
            "supported": False,
            "fallback_reason": exc.reason,
            "backend": "spark",
        }
    except Exception as exc:
        from rattle_spark.check import ExtractionMismatch

        if isinstance(exc, ExtractionMismatch):
            raise
        return {
            "supported": False,
            "fallback_reason": f"extraction failed: {exc}",
            "backend": "spark",
        }
    from rattle_spark.codegen import generate_program
    from rattle_spark.specs import generate_specs

    return {
        "supported": True,
        "plan": extracted.plan,
        "original_ir": extracted.project.canonical(),
        "optimized_ir": optimized.project.canonical(),
        "optimizations": optimized.applied,
        "generated_source": generate_program(optimized.project),
        "generated_specs": generate_specs(extracted.project),
        "spec_from": "pre-optimization",
        "overflow": mode.value,
        "extract_check_samples": None if extracted.check is None else extracted.check.samples,
        "extract_check_seconds": None if extracted.check is None else extracted.check.elapsed,
    }


def _file_sha256(path: Any) -> str:
    if isinstance(path, (str, Path)):
        candidate = Path(path)
        if candidate.is_file():
            return hashlib.sha256(candidate.read_bytes()).hexdigest()
    return ""


def execute_sql(
    spark: Any,
    sql: str,
    cache: KernelCache | None = None,
    proved: bool = False,
    force_fallback: bool = False,
    variant: KernelVariant | str | None = None,
) -> Execution:
    requested_variant = coerce_variant(variant)
    strict_simd = requested_variant.simd

    if force_fallback or not libraries_ready():
        reason = "forced fallback" if force_fallback else "Rattle toolchain is not ready"
        if strict_simd:
            raise RuntimeError(
                f"variant='E' explicitly requested; refusing silent fallback ({reason})"
            )
        return _spark_fallback(spark, sql, reason)

    mode = overflow_mode(spark)
    try:
        extracted = extract_sql(spark, sql, mode)
        if len(extracted.project.outputs) != 1:
            reason = "Milestone 1 executes one output column"
            if strict_simd:
                raise RuntimeError(
                    f"variant='E' explicitly requested; refusing silent fallback ({reason})"
                )
            return _spark_fallback(spark, sql, reason)
        # Specs come from the pre-optimization IR. The kernel body is optimized.
        # Optimizer exceptions (including a runaway rewrite) must not crash
        # the Spark job: fall back the same way extraction failures do.
        optimized = optimize(extracted.project)
    except Unsupported as exc:
        if strict_simd:
            raise RuntimeError(
                f"variant='E' explicitly requested; refusing silent fallback: {exc.reason}"
            ) from exc
        return _spark_fallback(spark, sql, exc.reason)
    except Exception as exc:
        from rattle_spark.check import ExtractionMismatch

        if isinstance(exc, ExtractionMismatch):
            raise
        if strict_simd:
            raise RuntimeError(
                f"variant='E' explicitly requested; refusing silent fallback: extraction failed: {exc}"
            ) from exc
        return _spark_fallback(spark, sql, f"extraction failed: {exc}")

    if strict_simd and (
        not can_lower_project(optimized.project)
        or not uses_simd(optimized.project, requested_variant)
    ):
        raise RuntimeError(
            "variant='E' (SIMD) was explicitly requested, but this query cannot be lowered "
            "to SIMD tiles (refusing silent fallback to scalar Variant A): "
            f"{optimized.project.canonical()}"
        )

    cache = cache or KernelCache()
    compiled = compile_project(
        optimized.project,
        cache=cache,
        proved=proved,
        spec_project=extracted.project,
        variant=requested_variant,
    )
    actual_variant = effective_variant(optimized.project, requested_variant)
    generated_source = compiled.source.read_text()

    if strict_simd:
        if (
            not actual_variant.simd
            or "rattle_simd_lib::" not in generated_source
            or "// simd-lowering: fallback" in generated_source
        ):
            raise RuntimeError(
                "variant='E' explicitly requested, but compiled kernel did not emit SIMD lowering "
                f"(effective variant={actual_variant.value})"
            )
        if proved and not compiled.proved:
            raise RuntimeError(
                f"proved variant='E' compilation failed (verdict={compiled.verdict!r}): "
                f"{compiled.log[-2000:]}"
            )

    total_started = time.perf_counter()
    conv_started = time.perf_counter()
    try:
        payload, input_fields = _load_inputs(spark, extracted)
    except Exception as exc:
        from rattle_spark.check import ExtractionMismatch

        if isinstance(exc, ExtractionMismatch):
            raise
        if strict_simd:
            raise RuntimeError(
                f"variant='E' explicitly requested; refusing silent fallback: input loading failed: {exc}"
            ) from exc
        return _spark_fallback(spark, sql, f"input loading failed: {exc}")
    conversion_elapsed = time.perf_counter() - conv_started

    started = time.perf_counter()
    values = _run_kernel(compiled, payload)
    elapsed = time.perf_counter() - started
    total_elapsed = time.perf_counter() - total_started

    out_name = optimized.project.outputs[0][0]
    rows = [(value,) for value in values]
    return Execution(
        backend="rattle",
        rows=rows,
        columns=[out_name],
        optimizations=optimized.applied,
        cache_hit=compiled.cache_hit,
        proved=compiled.proved,
        verdict=compiled.verdict,
        generated_source=generated_source,
        compile_seconds=compiled.compile_seconds,
        execute_seconds=elapsed,
        plan=extracted.plan,
        canonical_ir=optimized.project.canonical(),
        variant=actual_variant.value,
        binary_path=str(compiled.binary),
        binary_sha256=_file_sha256(compiled.binary),
        conversion_seconds=conversion_elapsed,
        total_seconds=total_elapsed,
    )


def _spark_fallback(spark: Any, sql: str, reason: str) -> Execution:
    df = spark.sql(sql)
    collected = df.collect()
    columns = df.columns
    # Position, not name: duplicate aliases (SELECT 1 AS x, 10 AS x) make
    # row[name] return the first match for every same-named column (F-067).
    rows = [tuple(row) for row in collected]
    return Execution(
        backend="spark",
        rows=rows,
        columns=columns,
        fallback_reason=reason,
        variant="spark",
    )


def _load_inputs(spark: Any, extracted: Extracted) -> tuple[bytes, list[Field]]:
    # Materialize the input columns as an Arrow table, then encode that columnar
    # batch for the Rattle kernel. The source table is the catalog name whose
    # optimized leaf matched the extracted plan's ExprIds (F-058). Selecting
    # by those names keeps Catalyst from dropping columns the projection reads.
    names = [field.name for field in extracted.project.inputs]
    if not extracted.source_table:
        raise Unsupported("query has no bound source table")
    frame = spark.table(extracted.source_table).select(*names)
    table = frame.toArrow()
    fields = list(extracted.project.inputs)
    return encode_arrow_table(fields, table), fields


def _run_kernel(compiled: CompileResult, payload: bytes) -> list[SqlValue]:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.bin"
        dst = Path(tmp) / "out.bin"
        src.write_bytes(payload)
        proc = subprocess.run(
            [str(compiled.binary), str(src), str(dst)],
            capture_output=True,
            text=True,
        )
        if not dst.is_file():
            raise RuntimeError(
                f"kernel produced no output (exit {proc.returncode}): {proc.stderr}"
            )
        status, _dtype, values = decode_output(dst.read_bytes())
        if status == 1 or proc.returncode == 10:
            raise OverflowError("Rattle kernel reported ANSI arithmetic overflow")
        if status != 0 or proc.returncode != 0:
            raise RuntimeError(
                f"kernel failed status={status} exit={proc.returncode} stderr={proc.stderr}"
            )
        return values


def rows_as_spark(spark: Any, execution: Execution, dtype: DataType):
    """Return kernel rows as a Spark DataFrame with the projected column name."""
    from pyspark.sql.types import (
        BooleanType,
        IntegerType,
        LongType,
        StructField,
        StructType,
    )

    spark_type = {
        DataType.BOOL: BooleanType(),
        DataType.INT32: IntegerType(),
        DataType.INT64: LongType(),
    }[dtype]
    schema = StructType([StructField(execution.columns[0], spark_type, True)])
    return spark.createDataFrame(execution.rows, schema=schema)
