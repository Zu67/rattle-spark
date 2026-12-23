"""One-command demo: ordinary Spark SQL to verified native SIMD.

Walks a live PySpark table through Catalyst extraction, IR lowering onto
``rattle_simd_lib`` 8-row tiles (Variant E), ``rattle theorem`` +
``rattle verdict -O3`` on the static-PIE, then executes the unproved ``.so``
ABI wrapper via ctypes. The ``.so`` is labeled ``unproved-so``; the proved
artifact is the static-PIE accepted by ``rattle verdict -O3``.

Also imported by ``benchmarks/g1b_breakdown_bench.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from rattle_spark.abi import ArrowHarness, validity_from_mask, validity_len
from rattle_spark.boundary import (
    ABI_SYMBOL_ABI_VERSION,
    ABI_SYMBOL_PROOF_BOUNDARY,
    ABI_SYMBOL_RUN,
    ABI_VERSION,
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    PROOF_MODE_UNPROVED_SO,
    STATUS_OK,
    VERDICT_UNPROVED_SO,
)
from rattle_spark.cache import KernelCache, fingerprint, published_path
from rattle_spark.codegen import (
    _c_ptr,
    _emit_kernel,
    _load_ptr,
    _store_ptr,
    coerce_variant,
)
from rattle_spark.compile import (
    LIBRARY_CRATES,
    LibraryCompileResult,
    compile_library,
    compile_project,
    json_dumps,
    library_rtb,
    library_rtc,
    library_rti,
    proof_execroot,
    rattle_bin,
    rattle_root,
)
from rattle_spark.extract import extract_sql
from rattle_spark.ir import Project
from rattle_spark.optimize import optimize
from rattle_spark.simd_lib import SIMD_PROCESSOR, ensure_verified
from rattle_spark.simd_lowering import can_lower_project, uses_simd
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, Field, OverflowMode
from rattle_spark.variants import DEFAULT_VARIANT, KernelVariant, SIMD_VARIANT

HERE = Path(__file__).resolve().parent.parent
FROZEN_COMPILER_SHA = "be79c9e533ca0bd8a7e554677a1157c10d88a82d"
DEFAULT_ROWS = 100_000
DEFAULT_SQL = (
    "SELECT CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END AS out "
    "FROM demo_tbl"
)
WARMUPS = 1
TIMED_ITERS = 5

_ENSURES = re.compile(r"\n    ensures \{[^{}]*\}\n")


@dataclass(frozen=True)
class Query:
    name: str
    sql: str
    columns: tuple[str, ...]
    dtypes: tuple[DataType, ...]
    table: str = "t"
    description: str = ""

    @property
    def spark_sql(self) -> str:
        return self.sql.replace(" FROM t", f" FROM {self.table}")


QUERIES: tuple[Query, ...] = (
    Query(
        "int32_ansi_add",
        "SELECT a + b AS out FROM t",
        ("a", "b"),
        (DataType.INT32, DataType.INT32),
        description="2-col INT32 ANSI add",
    ),
    Query(
        "ext06_sub_add",
        "SELECT row_id - (growth + 1) AS out FROM t",
        ("row_id", "growth"),
        (DataType.INT32, DataType.INT32),
        description="2-col INT32 nested sub/add (EXT-06 names)",
    ),
    Query(
        "g1_case_gt100",
        "SELECT CASE WHEN a > 100 THEN a + b ELSE a - b END AS out FROM t",
        ("a", "b"),
        (DataType.INT32, DataType.INT32),
        description="2-col INT32 CASE",
    ),
    Query(
        "g1_five_col_compound",
        "SELECT CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END AS out FROM t",
        ("a", "b", "c", "d", "e"),
        (DataType.INT32,) * 5,
        description="5-col INT32 compound CASE",
    ),
    Query(
        "g1_int64_case_or_not",
        "SELECT CASE WHEN NOT (a = b OR c < d) THEN a + c ELSE b - d END AS out FROM t",
        ("a", "b", "c", "d"),
        (DataType.INT64,) * 4,
        description="4-col INT64 CASE / OR / NOT",
    ),
)

QUERY_BY_NAME = {q.name: q for q in QUERIES}


def ensure_rattle_env() -> Path | None:
    """Default ``RATTLE_ROOT`` / ``RATTLE_BIN`` when this VM already has the pin."""
    if not os.environ.get("RATTLE_ROOT"):
        candidate = Path("/tmp/rattle/rattle")
        if (candidate / "build" / "rattle").is_file():
            os.environ["RATTLE_ROOT"] = str(candidate)
            os.environ.setdefault("RATTLE_BIN", str(candidate / "build" / "rattle"))
    return prefer_bazel_execroot()


def prefer_bazel_execroot() -> Path | None:
    """Point ``RATTLE_PROOF_EXECROOT`` at the Bazel execroot whose hashes cover call_table.

    Frozen ``proof_execroot()`` accepts a Rattle source tree with ``bazel-bin``,
    but ``logic.hashes`` from ``//bazel:checked_logic`` lists
    ``execroot/_main/external/+call_table+call_table/src``. Setting the env to
    that execroot keeps ``rattle theorem`` / ``rattle verdict -O3`` working
    without touching frozen ``compile.py``.
    """

    def covers(root: Path) -> bool:
        return (root / "external/+call_table+call_table/src").is_dir() or (
            root / "external/rattle++call_table+call_table/src"
        ).is_dir()

    current = os.environ.get("RATTLE_PROOF_EXECROOT")
    if current and covers(Path(current)):
        return Path(current)

    candidates: list[Path] = []
    rattle = os.environ.get("RATTLE_ROOT")
    if rattle:
        bin_link = Path(rattle) / "bazel-bin"
        if bin_link.exists():
            try:
                resolved = bin_link.resolve()
                candidates.append(resolved.parent.parent.parent)
            except OSError:
                pass
    cache = Path.home() / ".cache" / "bazel"
    if cache.is_dir():
        for child in sorted(cache.iterdir()):
            if child.is_dir():
                candidates.append(child / "execroot" / "_main")
    for cand in candidates:
        theorem = cand / "bazel-out" / "k8-fastbuild" / "bin" / "library" / "std" / "std.theorem"
        if covers(cand) and theorem.is_file():
            os.environ["RATTLE_PROOF_EXECROOT"] = str(cand)
            return cand
    return Path(current) if current else None


@dataclass
class ColumnBatch:
    names: list[str]
    dtypes: list[DataType]
    values: list[np.ndarray]
    masks: list[np.ndarray]  # LSB-first uint8 validity bitmaps
    valid_bool: list[np.ndarray]


@dataclass
class NativeKernel:
    name: str
    harness: ArrowHarness
    shared_object: Path
    compile_seconds: float
    variant: str
    proved_pie: bool
    verdict: str
    proof_boundary: str
    source_note: str = ""


@dataclass
class Timed:
    samples: list[float] = field(default_factory=list)

    @property
    def median(self) -> float:
        return statistics.median(self.samples) if self.samples else 0.0

    @property
    def p95(self) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
        return ordered[idx]

    def as_dict(self) -> dict:
        return {
            "samples_s": self.samples,
            "median_s": self.median,
            "p95_s": self.p95,
            "median_ms": self.median * 1000.0,
            "p95_ms": self.p95 * 1000.0,
        }


def _select_body(sql: str) -> str:
    compact = " ".join(sql.split())
    upper = compact.upper()
    start = upper.find("SELECT ")
    end = upper.rfind(" FROM ")
    if start < 0 or end < 0 or end <= start:
        return compact
    return compact[start + 7 : end].strip()


def query_by_sql(sql: str) -> Query | None:
    body = _select_body(sql)
    for query in QUERIES:
        if _select_body(query.sql) == body:
            return query
    return None


def make_spark(app: str = "rattle-spark-demo", memory: str = "3g"):
    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder.master("local[2]")
        .appName(app)
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.sql.ansi.enabled", "true")
        .config("spark.driver.memory", memory)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def _null_every(ids: np.ndarray, period: int, offset: int = 0) -> np.ndarray:
    return ((ids + offset) % period) != 0


def generate_batch(query: Query, nrows: int, seed: int = 12345) -> ColumnBatch:
    """Deterministic nullable columns that stay inside Spark ANSI (no overflow)."""
    ids = np.arange(nrows, dtype=np.int64)
    rng = np.random.default_rng(seed)
    values: list[np.ndarray] = []
    valid_bool: list[np.ndarray] = []
    for index, (name, dtype) in enumerate(zip(query.columns, query.dtypes)):
        valid = _null_every(ids, 17 + (index % 5), offset=index)
        if dtype is DataType.INT64:
            # Small signed values so a+c / b-d cannot overflow INT64.
            raw = ((ids * (index + 3) + seed) % 10_000).astype(np.int64) - 4_000
            if nrows > 8:
                raw[0] = np.int64(-1)
                raw[1] = np.int64(0)
                raw[2] = np.int64(1)
            arr = np.where(valid, raw, np.int64(0))
        else:
            # Stay in 0..240 so a+b, a*3, growth+1 cannot overflow INT32.
            raw = ((ids * (index + 2) + 11) % 241).astype(np.int32)
            if query.name == "g1_case_gt100" or query.name == "g1_five_col_compound":
                # Mix CASE branches: some a > 100, some not.
                raw = ((ids * 13 + index * 7) % 250).astype(np.int32)
            if nrows > 16:
                raw[0] = np.int32(0)
                raw[1] = np.int32(101)
                raw[2] = np.int32(100)
                raw[3] = np.int32(-1)
            arr = np.where(valid, raw, np.int32(0)).astype(np.int32)
        values.append(np.ascontiguousarray(arr))
        valid_bool.append(np.ascontiguousarray(valid))
        _ = rng  # seed is part of the contract even if unused per-column
    masks = [validity_from_mask(mask) for mask in valid_bool]
    return ColumnBatch(
        names=list(query.columns),
        dtypes=list(query.dtypes),
        values=values,
        masks=masks,
        valid_bool=valid_bool,
    )


def batch_to_arrow(batch: ColumnBatch):
    import pyarrow as pa

    arrays = []
    for dtype, vals, mask in zip(batch.dtypes, batch.values, batch.valid_bool):
        pa_type = pa.int64() if dtype is DataType.INT64 else pa.int32()
        arrays.append(pa.array(vals, type=pa_type, mask=~np.asarray(mask, dtype=bool)))
    return pa.table(dict(zip(batch.names, arrays)))


_TABLE_DIR: tempfile.TemporaryDirectory | None = None


def _table_dir() -> Path:
    global _TABLE_DIR
    if _TABLE_DIR is None:
        _TABLE_DIR = tempfile.TemporaryDirectory(prefix="rattle-spark-tables-")
    return Path(_TABLE_DIR.name)


def register_spark_table(spark, batch: ColumnBatch, name: str):
    """Parquet temp view so Catalyst keeps ``Project`` over a leaf scan.

    Arrow/pandas ``createDataFrame`` becomes a ``LocalRelation`` that Spark
    4.0.1's ``ConvertToLocalRelation`` can fold into a result scan, which
    extraction rejects. Parquet is a ``FileSource`` leaf (F-058).
    """
    import pyarrow.parquet as pq

    table = batch_to_arrow(batch)
    path = _table_dir() / f"{name}.parquet"
    pq.write_table(table, path, compression="none")
    df = spark.read.parquet(str(path))
    df.createOrReplaceTempView(name)
    return df


def extract_optimized(spark, sql: str) -> tuple[Any, Project]:
    from rattle_spark.engine import overflow_mode

    extracted = extract_sql(spark, sql, overflow_mode(spark))
    optimized = optimize(extracted.project)
    return extracted, optimized.project


def strip_ensures(source: str) -> str:
    """Drop AnTT ``ensures`` so an unproved ``.so`` does not need ``specs``."""
    return _ENSURES.sub("\n", source)


def generate_simd_library(project: Project, spec_project: Project | None = None) -> str:
    """Variant E kernel + tile-aware C ABI. Not a ``rattle verdict`` artifact."""
    if len(project.outputs) != 1:
        raise ValueError("Milestone 1 kernels currently emit one output column")
    out_name, expr = project.outputs[0]
    kernel = _emit_kernel(
        project,
        expr,
        spec_project=spec_project,
        variant=SIMD_VARIANT,
        contracts=False,
    )
    kernel = strip_ensures(kernel)
    abi = _simd_c_abi(project, expr.dtype)
    return (
        "// Generated by rattle-spark demo/bench. Do not edit.\n"
        f"// artifact: {ARTIFACT_SHARED_LIBRARY}\n"
        f"// proof-boundary: {PROOF_BOUNDARY_SO}\n"
        f"// verdict: {VERDICT_UNPROVED_SO}\n"
        "// not-a-verdict: rattle verdict --image refuses exported C functions\n"
        "// simd-lowering: eval_tile8 + scalar tail via ctypes ABI\n"
        f"// output: {out_name}\n"
        f"// fingerprint-source: {project.canonical()}\n"
        "#![dialect(Rust)]\n"
        '#![targets("x86_64-linux")]\n'
        "use std::alloc::Heap;\n"
        "#[global_allocator]\n"
        "static HEAP: Heap = Heap;\n"
        "\n"
        f"{kernel}\n"
        f"{abi}\n"
    )


def _simd_c_abi(project: Project, out_dtype: DataType) -> str:
    """ctypes ABI that calls ``eval_tile8`` for 8-row chunks, ``eval_row`` for the tail."""
    fields = ["    pub nrows: u32,"]
    null_checks = [
        "        if (*batch).nrows as usize > 0 && ((*batch).out_valid.is_null() || (*batch).out_values.is_null()) { return 4; }"
    ]
    scalar_loads = []
    scalar_args = []
    tile_loads: list[str] = []
    tile_args: list[str] = []
    if out_dtype is not DataType.BOOL:
        tile_args.append("&mut out_vals")
    for field in project.inputs:
        fields.append(f"    pub {field.name}_valid: *const u8,")
        fields.append(f"    pub {field.name}_values: {_c_ptr(field.dtype, False)},")
        null_checks.append(
            f"        if (*batch).{field.name}_valid.is_null() || (*batch).{field.name}_values.is_null() {{ return 4; }}"
        )
        scalar_loads.append(
            f"            let {field.name}_null = !bit_ptr((*batch).{field.name}_valid, row);"
        )
        scalar_loads.append(
            f"            let {field.name}_val = {_load_ptr(field.dtype, field.name)};"
        )
        scalar_args.append(f"{field.name}_null")
        scalar_args.append(f"{field.name}_val")
        if field.dtype is DataType.BOOL:
            tile_loads.append(
                f"            let {field.name}_valid = *(*batch).{field.name}_valid.add(chunk);"
            )
            bits_parts = []
            for lane in range(8):
                tile_loads.append(
                    f"            let {field.name}_b{lane} = (*(*batch).{field.name}_values.add(base + {lane})) != 0;"
                )
                bits_parts.append(
                    f"(if {field.name}_b{lane} {{ {1 << lane}u8 }} else {{ 0u8 }})"
                )
            tile_loads.append(
                f"            let {field.name}_bits = " + " | ".join(bits_parts) + ";"
            )
            tile_args.append(f"{field.name}_bits")
            tile_args.append(f"{field.name}_valid")
        else:
            ty = "i32" if field.dtype is DataType.INT32 else "i64"
            tile_loads.append(
                f"            let mut {field.name}: [{ty}; 8] = [0; 8];"
            )
            tile_loads.append(
                f"            let {field.name}_valid = *(*batch).{field.name}_valid.add(chunk);"
            )
            for lane in range(8):
                tile_loads.append(
                    f"            {field.name}[{lane}] = *(*batch).{field.name}_values.add(base + {lane});"
                )
            tile_args.append(f"&{field.name}")
            tile_args.append(f"{field.name}_valid")
    fields.append("    pub out_valid: *mut u8,")
    fields.append(f"    pub out_values: {_c_ptr(out_dtype, True)},")
    store = _store_ptr(out_dtype)
    call = ", ".join(scalar_args)
    tile_call = ", ".join(tile_args)
    if out_dtype is DataType.BOOL:
        scratch = ""
        tile_invoke = f"            let (out_valid, out_bits, out_ovf) = eval_tile8({tile_call});"
        tile_store = "\n".join(
            f"            *(*batch).out_values.add(base + {lane}) = if (out_bits & {1 << lane}u8) != 0u8 {{ 1u8 }} else {{ 0u8 }};"
            for lane in range(8)
        )
    else:
        ty = "i32" if out_dtype is DataType.INT32 else "i64"
        scratch = f"            let mut out_vals: [{ty}; 8] = [0; 8];\n"
        tile_invoke = f"            let (out_valid, out_ovf) = eval_tile8({tile_call});"
        tile_store = "\n".join(
            f"            *(*batch).out_values.add(base + {lane}) = out_vals[{lane}];"
            for lane in range(8)
        )
    return f"""
#[repr(C)]
pub struct RattleBatch {{
{chr(10).join(fields)}
}}

fn bit_ptr(bits: *const u8, index: usize) -> bool {{
    unsafe {{
        let byte = *bits.add(index / 8);
        (byte & (1u8 << (index % 8))) != 0
    }}
}}

fn set_bit_ptr(bits: *mut u8, index: usize) {{
    unsafe {{
        let slot = bits.add(index / 8);
        *slot |= 1u8 << (index % 8);
    }}
}}

#[unsafe(no_mangle)]
pub extern "C" fn {ABI_SYMBOL_ABI_VERSION}() -> i32 {{
    {ABI_VERSION}i32
}}

#[unsafe(no_mangle)]
pub extern "C" fn {ABI_SYMBOL_PROOF_BOUNDARY}() -> i32 {{
    // Always 0: this .so is rattle link --unproved --image, not a verdict.
    {PROOF_MODE_UNPROVED_SO}i32
}}

#[unsafe(no_mangle)]
pub extern "C" fn {ABI_SYMBOL_RUN}(batch: *const RattleBatch) -> i32 {{
    unsafe {{
        if batch.is_null() {{
            return 4;
        }}
{chr(10).join(null_checks)}
        let nrows = (*batch).nrows as usize;
        let vlen = (nrows + 7) / 8;
        let mut i = 0usize;
        while i < vlen {{
            *(*batch).out_valid.add(i) = 0u8;
            i += 1;
        }}
        let nchunks = nrows / 8;
        let mut chunk = 0usize;
        while chunk < nchunks {{
            let base = chunk * 8;
{chr(10).join(tile_loads)}
{scratch}{tile_invoke}
            if out_ovf != 0u8 {{
                return 1;
            }}
            *(*batch).out_valid.add(chunk) = out_valid;
{tile_store}
            chunk += 1;
        }}
        let mut row = nchunks * 8;
        while row < nrows {{
{chr(10).join(scalar_loads)}
            match eval_row({call}) {{
                Ok((is_null, out_val)) => {{
                    if !is_null {{
                        set_bit_ptr((*batch).out_valid, row);
                    }}
                    {store}
                }}
                Err(_) => {{
                    return 1;
                }}
            }}
            row += 1;
        }}
        0
    }}
}}
"""


def _simd_library_key(project: Project) -> str:
    return fingerprint(
        {
            "ir": "simd-so-tile-abi-v1",
            "canonical": project.canonical(),
            "artifact": ARTIFACT_SHARED_LIBRARY,
            "variant": SIMD_VARIANT.value,
            "link": PROOF_BOUNDARY_SO,
            "processor": SIMD_PROCESSOR,
        }
    )


def prepare_simd_code(cache: KernelCache) -> dict:
    """``rattle_simd_lib`` interface + bodies for ``.so`` linking.

    Prefers the fully verified crate (``ensure_verified``) when a proof
    execroot exists. Otherwise emits only ``rti``/``rtc``/``rtb`` from the
    frozen vendor sources using the already-built std library interfaces —
    enough to link an ``unproved-so``, not a verdict.
    """
    if proof_execroot() is not None:
        return ensure_verified(cache)
    from rattle_spark.simd_lib import SIMD_CRATE, lib_rt, pinned_commit
    from rattle_spark.toolchain import PINNED_COMMIT

    key = fingerprint(
        {
            "crate": SIMD_CRATE,
            "pin": pinned_commit(),
            "rattle": PINNED_COMMIT,
            "processor": SIMD_PROCESSOR,
            "mode": "code-only",
            "lib_rt": lib_rt().read_text(),
        }
    )
    out = cache.entry("simd-lib-code-" + key[:16]).directory / SIMD_CRATE
    out.mkdir(parents=True, exist_ok=True)
    iface = out / f"{SIMD_CRATE}.rti"
    cgiface = out / f"{SIMD_CRATE}.rtc"
    bodies = out / f"{SIMD_CRATE}.rtb"
    export = out / f"{SIMD_CRATE}.rtg"
    if iface.is_file() and cgiface.is_file() and bodies.is_file():
        return {
            "name": SIMD_CRATE,
            "rti": str(iface),
            "rtc": str(cgiface),
            "rtb": str(bodies),
            "pin": pinned_commit(),
            "processor": SIMD_PROCESSOR,
            "code_only": True,
        }
    compiler = str(rattle_bin())
    root = rattle_root()
    threads = str(int(os.environ.get("RATTLE_THREADS", "4")))
    below: list[str] = []
    for crate in LIBRARY_CRATES:
        below += [
            "--interface",
            str(library_rti(crate)),
            "--codegen-interface",
            str(library_rtc(crate)),
        ]
    src = str(lib_rt())

    def run(cmd: list[str], output: Path) -> None:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError(
                f"{SIMD_CRATE} {' '.join(cmd[1:3])} failed ({proc.returncode}):\n"
                f"{(proc.stdout + proc.stderr)[-4000:]}"
            )

    run(
        [
            compiler,
            "interface",
            "--crate-name",
            SIMD_CRATE,
            "--output",
            str(iface),
            "--codegen-output",
            str(cgiface),
            "--threads",
            threads,
            *below,
            src,
        ],
        iface,
    )
    run(
        [
            compiler,
            "bodies",
            "--crate-name",
            SIMD_CRATE,
            "--output",
            str(bodies),
            "--export-output",
            str(export),
            "--threads",
            threads,
            *below,
            src,
        ],
        bodies,
    )
    return {
        "name": SIMD_CRATE,
        "rti": str(iface),
        "rtc": str(cgiface),
        "rtb": str(bodies),
        "pin": pinned_commit(),
        "processor": SIMD_PROCESSOR,
        "code_only": True,
    }


def link_unproved_so(
    source_text: str,
    project: Project,
    cache: KernelCache,
    *,
    simd: bool,
) -> LibraryCompileResult:
    """``rattle object -O3 --whole-program`` + ``rattle link --unproved --image``."""
    key = _simd_library_key(project) if simd else fingerprint(
        {"canonical": project.canonical(), "artifact": ARTIFACT_SHARED_LIBRARY, "kind": "scalar-so"}
    )
    entry = cache.entry(key)
    entry.library_source.write_text(source_text)
    from rattle_spark.compile import _write_abi_json

    _write_abi_json(entry, project)
    if entry.valid_library() and entry.library_source.read_text() == source_text:
        meta = entry.meta.read_text()
        if VERDICT_UNPROVED_SO in meta:
            return LibraryCompileResult(
                key=key,
                shared_object=entry.shared_object,
                source=entry.library_source,
                abi_path=entry.abi,
                cache_hit=True,
                compile_seconds=0.0,
                log="",
            )

    work = entry.directory / "so-build"
    work.mkdir(exist_ok=True)
    source = entry.library_source
    rti = work / "libkernel.rti"
    rtc = work / "libkernel.rtc"
    rtb = work / "libkernel.rtb"
    rtg = work / "libkernel.rtg"
    program = work / "program.rts"
    imports = work / "imports.o"
    image = work / "image.so"
    output = entry.shared_object
    compiler = str(rattle_bin())
    root = rattle_root()
    below: list[str] = []
    bodies: list[str] = [str(rtb)]
    simd_info = None
    if simd:
        simd_info = prepare_simd_code(cache)
        below += ["--interface", simd_info["rti"], "--codegen-interface", simd_info["rtc"]]
        bodies.append(simd_info["rtb"])
    for crate in LIBRARY_CRATES:
        below += [
            "--interface",
            str(library_rti(crate)),
            "--codegen-interface",
            str(library_rtc(crate)),
        ]
        bodies.append(str(library_rtb(crate)))
    common = ["--library-crates", ",".join(LIBRARY_CRATES)]
    logs: list[str] = []
    started = time.perf_counter()

    def run(cmd: list[str]) -> None:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        log = proc.stdout + proc.stderr
        logs.append(log)
        if proc.returncode != 0:
            raise RuntimeError(
                f"unproved .so step failed ({proc.returncode}): {cmd[1]}\n{log[-4000:]}"
            )

    iface = [
        compiler,
        "interface",
        "--crate-name",
        "libkernel",
        *below,
        *common,
        "--output",
        str(rti),
        "--codegen-output",
        str(rtc),
        str(source),
    ]
    run(iface)
    run(
        [
            compiler,
            "bodies",
            "--crate-name",
            "libkernel",
            "--output",
            str(rtb),
            "--export-output",
            str(rtg),
            *below,
            *common,
            str(source),
        ]
    )
    object_cmd = [
        compiler,
        "object",
        "-O3",
        "--whole-program",
        "--crate-name",
        "libkernel",
        *below,
        *common,
        "--output",
        str(program),
        *bodies,
    ]
    run(object_cmd)
    run(
        [
            compiler,
            "imports",
            "--crate-name",
            "libkernel",
            "--output",
            str(imports),
            str(program),
        ]
    )
    gcc = subprocess.run(
        ["gcc", "-shared", "-fPIC", "-Wl,-z,nodelete", "-o", str(image), str(imports), "-lc"],
        capture_output=True,
        text=True,
    )
    logs.append(gcc.stdout + gcc.stderr)
    if gcc.returncode != 0:
        raise RuntimeError(f"gcc -shared failed ({gcc.returncode}):\n{gcc.stdout}{gcc.stderr}")
    run(
        [
            compiler,
            "link",
            "--unproved",
            "--crate-name",
            "libkernel",
            "--output",
            str(output),
            "--image",
            str(image),
            str(program),
        ]
    )
    if not output.is_file():
        raise RuntimeError("unproved .so link produced no shared object")
    elapsed = time.perf_counter() - started
    entry.meta.write_text(
        json_dumps(
            {
                "key": key,
                "proved": False,
                "verdict": VERDICT_UNPROVED_SO,
                "artifact": ARTIFACT_SHARED_LIBRARY,
                "proof_boundary": PROOF_BOUNDARY_SO,
                "variant": SIMD_VARIANT.value if simd else DEFAULT_VARIANT.value,
                "cache_hit": False,
            }
        )
    )
    return LibraryCompileResult(
        key=key,
        shared_object=output,
        source=source,
        abi_path=entry.abi,
        cache_hit=False,
        compile_seconds=elapsed,
        log="\n".join(logs),
    )


def compile_variant_so(
    project: Project,
    cache: KernelCache,
    variant: KernelVariant,
    spec_project: Project | None = None,
) -> NativeKernel:
    variant = coerce_variant(variant)
    if variant.simd:
        source = generate_simd_library(project, spec_project=spec_project)
        compiled = link_unproved_so(source, project, cache, simd=True)
        note = (
            "proved machine code is the static-PIE from `rattle verdict -O3`; "
            "this .so is an unproved-so dlopen/ABI wrapper around eval_tile8"
        )
    else:
        compiled = compile_library(project, cache=cache, proved=False)
        note = "scalar eval_row loop via generate_library; .so is unproved-so"
    harness = ArrowHarness(compiled.shared_object, project)
    return NativeKernel(
        name=f"rattle-{variant.value}",
        harness=harness,
        shared_object=compiled.shared_object,
        compile_seconds=compiled.compile_seconds,
        variant=variant.value,
        proved_pie=False,
        verdict=VERDICT_UNPROVED_SO,
        proof_boundary=PROOF_BOUNDARY_SO,
        source_note=note,
    )


def parse_verdict_marker(compiled) -> dict:
    marker = compiled.binary.parent / "kernel.verdict"
    info = {
        "proved": bool(compiled.proved),
        "verdict": compiled.verdict,
        "compile_seconds": compiled.compile_seconds,
        "verify_seconds": compiled.verify_seconds,
        "cache_hit": compiled.cache_hit,
        "theorem_seconds": None,
        "verdict_seconds": None,
        "marker": published_path(marker) if marker.is_file() else None,
        "marker_text": marker.read_text() if marker.is_file() else "",
    }
    if marker.is_file():
        for line in marker.read_text().splitlines():
            if line.startswith("theorem_seconds="):
                info["theorem_seconds"] = float(line.split("=", 1)[1])
            elif line.startswith("verdict_seconds="):
                info["verdict_seconds"] = float(line.split("=", 1)[1])
    return info


def prove_variant(
    project: Project,
    cache: KernelCache,
    variant: KernelVariant,
    spec_project: Project | None = None,
):
    compiled = compile_project(
        project,
        cache=cache,
        proved=True,
        spec_project=spec_project,
        variant=variant,
    )
    if not compiled.proved:
        raise RuntimeError(
            f"rattle verdict -O3 failed for variant {variant.value}: {compiled.verdict}\n"
            f"{compiled.log[-2000:]}"
        )
    return compiled, parse_verdict_marker(compiled)


def time_kernel(harness: ArrowHarness, batch: ColumnBatch, repeats: int = TIMED_ITERS, warmups: int = WARMUPS) -> tuple[Timed, Any]:
    last = None
    for _ in range(warmups):
        last = harness.run_numpy(batch.values, batch.masks)
        if last.status != STATUS_OK:
            raise RuntimeError(f"kernel status={last.status} (overflow or malformed)")
    timed = Timed()
    for _ in range(repeats):
        last = harness.run_numpy(batch.values, batch.masks)
        timed.samples.append(last.seconds)
        if last.status != STATUS_OK:
            raise RuntimeError(f"kernel status={last.status} on timed run")
    return timed, last


def spark_values(spark, sql: str) -> list:
    table = spark.sql(sql).toArrow()
    return table.column(0).to_pylist()


def time_call(fn: Callable[[], Any], repeats: int = TIMED_ITERS, warmups: int = WARMUPS) -> tuple[Timed, Any]:
    last = None
    for _ in range(warmups):
        last = fn()
    timed = Timed()
    for _ in range(repeats):
        started = time.perf_counter()
        last = fn()
        timed.samples.append(time.perf_counter() - started)
    return timed, last


def arrow_logical_type(column) -> DataType | None:
    """Map an Arrow array/chunked-array type to a supported Rattle logical type."""
    import pyarrow as pa

    dtype = getattr(column, "type", None)
    if dtype is None:
        return None
    if pa.types.is_int32(dtype):
        return DataType.INT32
    if pa.types.is_int64(dtype):
        return DataType.INT64
    if pa.types.is_boolean(dtype):
        return DataType.BOOL
    return None


def numpy_logical_type(
    dtype: Any,
    *,
    expected_dtype: DataType | None = None,
    declared_dtype: DataType | None = None,
) -> DataType | None:
    """Map a NumPy dtype strictly to a Rattle logical type (no lossy casts)."""
    np_dt = np.dtype(dtype)
    if np_dt == np.dtype(np.int32):
        return DataType.INT32
    if np_dt == np.dtype(np.int64):
        return DataType.INT64
    if np_dt == np.dtype(np.bool_):
        return DataType.BOOL
    if np_dt == np.dtype(np.uint8) and (
        declared_dtype is DataType.BOOL or expected_dtype is DataType.BOOL
    ):
        return DataType.BOOL
    return None


def numpy_from_arrow(
    column,
    expected_dtype: DataType | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (values, LSB-first validity bytes) matching the C-ABI layout without lossy casts."""
    import pyarrow as pa

    array = column.combine_chunks() if hasattr(column, "combine_chunks") else column
    if int(getattr(array, "offset", 0)) != 0:
        array = pa.concat_arrays([array])
    logical = arrow_logical_type(array)
    if logical is None:
        raise TypeError(f"unsupported Arrow logical type for lossless parity: {array.type}")
    if expected_dtype is not None and logical is not expected_dtype:
        raise TypeError(
            f"Arrow logical type {logical.value} ({array.type}) != expected {expected_dtype.value}"
        )
    valid = ~array.is_null().to_numpy(zero_copy_only=False)
    if logical is DataType.INT64:
        values = array.fill_null(0).to_numpy(zero_copy_only=False)
        if values.dtype != np.dtype(np.int64):
            raise TypeError(f"expected int64 NumPy buffer, got {values.dtype}")
    elif logical is DataType.INT32:
        values = array.fill_null(0).to_numpy(zero_copy_only=False)
        if values.dtype != np.dtype(np.int32):
            raise TypeError(f"expected int32 NumPy buffer, got {values.dtype}")
    else:
        values = array.fill_null(False).to_numpy(zero_copy_only=False)
        if values.dtype != np.dtype(np.bool_):
            raise TypeError(f"expected bool NumPy buffer, got {values.dtype}")
    return np.ascontiguousarray(values), validity_from_mask(valid)


def results_match(
    harness_result,
    spark_col,
    expected_dtype: DataType | None = None,
) -> tuple[bool, str]:
    """Lossless, type-safe parity check between a native harness result and Spark Arrow column (F-083)."""
    spark_logical = arrow_logical_type(spark_col)
    if spark_logical is None:
        return False, f"unsupported Spark logical type: {getattr(spark_col, 'type', type(spark_col))}"

    declared_raw = getattr(harness_result, "dtype", None)
    declared_dtype = declared_raw if isinstance(declared_raw, DataType) else None
    got_vals = np.asarray(harness_result.numpy_values)
    got_valid = np.asarray(harness_result.numpy_valid)
    got_logical = numpy_logical_type(
        got_vals.dtype,
        expected_dtype=expected_dtype,
        declared_dtype=declared_dtype,
    )
    if got_logical is None:
        return False, f"unsupported candidate NumPy dtype: {got_vals.dtype}"
    if declared_dtype is not None and declared_dtype is not got_logical:
        return (
            False,
            f"candidate declared logical type {declared_dtype.value} != buffer dtype {got_vals.dtype}",
        )
    if expected_dtype is not None:
        if spark_logical is not expected_dtype:
            return (
                False,
                f"Spark logical type {spark_logical.value} ({spark_col.type}) != expected {expected_dtype.value}",
            )
        if got_logical is not expected_dtype:
            return (
                False,
                f"candidate logical type {got_logical.value} ({got_vals.dtype}) != expected {expected_dtype.value}",
            )
    if got_logical is not spark_logical:
        return (
            False,
            f"logical type mismatch: candidate {got_logical.value} ({got_vals.dtype}) "
            f"vs Spark {spark_logical.value} ({spark_col.type})",
        )

    spark_vals, spark_valid = numpy_from_arrow(spark_col, expected_dtype=spark_logical)
    if len(got_vals) != len(spark_vals):
        return False, f"row count mismatch: candidate {len(got_vals)} vs Spark {len(spark_vals)}"
    vlen = validity_len(len(spark_vals))
    if len(got_valid) < vlen or not np.array_equal(got_valid[:vlen], spark_valid[:vlen]):
        return False, "validity bitmap mismatch vs Spark"

    # Compare only valid lanes; NULL payload is unspecified. Zero lossy casts.
    spark_mask = np.unpackbits(spark_valid, bitorder="little")[: len(spark_vals)].astype(bool)
    if spark_logical is DataType.BOOL:
        got_valid_lanes = got_vals[spark_mask]
        if got_vals.dtype == np.dtype(np.uint8):
            if not np.all((got_valid_lanes == 0) | (got_valid_lanes == 1)):
                return False, "non-boolean uint8 payload on valid BOOL rows"
            got_cmp = got_valid_lanes.astype(bool)
        else:
            got_cmp = got_valid_lanes
        if not np.array_equal(got_cmp, spark_vals[spark_mask]):
            return False, "value mismatch vs Spark on valid BOOL rows"
    else:
        if got_vals.dtype != spark_vals.dtype:
            return (
                False,
                f"buffer dtype mismatch: candidate {got_vals.dtype} vs Spark {spark_vals.dtype}",
            )
        if not np.array_equal(got_vals[spark_mask], spark_vals[spark_mask]):
            return False, "value mismatch vs Spark on valid rows"
    return True, f"bit-identical (lossless {spark_logical.value}) to Spark on valid rows + validity bits"


def arrow_columns_match(
    candidate_col,
    spark_col,
    expected_dtype: DataType | None = None,
) -> tuple[bool, str]:
    """Lossless, type-safe parity check between two Arrow columns (F-083)."""
    spark_logical = arrow_logical_type(spark_col)
    if spark_logical is None:
        return False, f"unsupported Spark logical type: {getattr(spark_col, 'type', type(spark_col))}"
    got_logical = arrow_logical_type(candidate_col)
    if got_logical is None:
        return False, f"unsupported candidate logical type: {getattr(candidate_col, 'type', type(candidate_col))}"
    if expected_dtype is not None:
        if spark_logical is not expected_dtype:
            return (
                False,
                f"Spark logical type {spark_logical.value} ({spark_col.type}) != expected {expected_dtype.value}",
            )
        if got_logical is not expected_dtype:
            return (
                False,
                f"candidate logical type {got_logical.value} ({candidate_col.type}) != expected {expected_dtype.value}",
            )
    if got_logical is not spark_logical:
        return (
            False,
            f"logical type mismatch: candidate {got_logical.value} ({candidate_col.type}) "
            f"vs Spark {spark_logical.value} ({spark_col.type})",
        )

    spark_vals, spark_valid = numpy_from_arrow(spark_col, expected_dtype=spark_logical)
    got_vals, got_valid = numpy_from_arrow(candidate_col, expected_dtype=got_logical)
    if len(got_vals) != len(spark_vals):
        return False, f"row count mismatch: candidate {len(got_vals)} vs Spark {len(spark_vals)}"
    vlen = validity_len(len(spark_vals))
    if not np.array_equal(got_valid[:vlen], spark_valid[:vlen]):
        return False, "validity bitmap mismatch vs Spark"
    spark_mask = np.unpackbits(spark_valid, bitorder="little")[: len(spark_vals)].astype(bool)
    if got_vals.dtype != spark_vals.dtype:
        return (
            False,
            f"buffer dtype mismatch: candidate {got_vals.dtype} vs Spark {spark_vals.dtype}",
        )
    if not np.array_equal(got_vals[spark_mask], spark_vals[spark_mask]):
        return False, "value mismatch vs Spark on valid rows"
    return True, f"lossless {spark_logical.value} parity with Spark on valid rows + validity bits"


def execution_matches_spark_column(
    execution,
    spark_col,
    expected_dtype: DataType | None = None,
) -> tuple[bool, str]:
    """Lossless parity check between public-API Execution rows and a Spark Arrow column."""
    spark_logical = arrow_logical_type(spark_col)
    if spark_logical is None:
        return False, f"unsupported Spark logical type: {getattr(spark_col, 'type', type(spark_col))}"
    if expected_dtype is not None and spark_logical is not expected_dtype:
        return (
            False,
            f"Spark logical type {spark_logical.value} ({spark_col.type}) != expected {expected_dtype.value}",
        )
    spark_list = spark_col.to_pylist()
    if len(execution.rows) != len(spark_list):
        return False, f"row count mismatch: execution {len(execution.rows)} vs Spark {len(spark_list)}"
    for idx, (row, expected) in enumerate(zip(execution.rows, spark_list)):
        if len(row) != 1:
            return False, f"row {idx} width {len(row)} != 1"
        got = row[0]
        if expected is None:
            if got is not None:
                return False, f"row {idx}: expected NULL, got {got!r}"
            continue
        if got is None:
            return False, f"row {idx}: expected {expected!r}, got NULL"
        if spark_logical is DataType.BOOL:
            if type(got) is not bool or type(expected) is not bool or got != expected:
                return False, f"row {idx}: BOOL mismatch got={got!r} ({type(got).__name__}) vs Spark={expected!r}"
        else:
            if type(got) is not int or type(expected) is not int or got != expected:
                return False, f"row {idx}: {spark_logical.value} mismatch got={got!r} ({type(got).__name__}) vs Spark={expected!r}"
    return True, f"lossless {spark_logical.value} parity with Spark ({len(spark_list)} rows)"


def c_type(dtype: DataType) -> str:
    return {DataType.INT32: "int32_t", DataType.INT64: "int64_t", DataType.BOOL: "uint8_t"}[dtype]


def _indent_c(text: str, spaces: int) -> str:
    pad = " " * spaces
    lines = text.strip("\n").split("\n")
    return "\n".join(pad + line if line.strip() else line for line in lines)


def generate_c_kernel(query: Query) -> str:
    """Fair idiomatic C (F-076): restrict pointers, 8-row chunks, deferred overflow.

    Spark ANSI nullable semantics, same ctypes ABI as ``rattle_run_buffers``.
    Not a Rattle verdict. Compiled with ``clang/gcc -O3 -march=native``.
    """
    out_ty = "int64_t" if query.name == "g1_int64_case_or_not" else "int32_t"
    fields = ["    uint32_t nrows;"]
    hoist: list[str] = []
    null_checks: list[str] = []
    vb_loads: list[str] = []
    lane_loads: list[str] = []
    tail_loads: list[str] = []
    for name, dtype in zip(query.columns, query.dtypes):
        ty = c_type(dtype)
        fields.append(f"    const uint8_t *{name}_valid;")
        fields.append(f"    const {ty} *{name}_values;")
        hoist.append(f"    const uint8_t * restrict {name}_valid = batch->{name}_valid;")
        hoist.append(f"    const {ty} * restrict {name}_vals = batch->{name}_values;")
        null_checks.append(f"    if (!batch->{name}_valid || !batch->{name}_values) return 4;")
        vb_loads.append(f"        const uint8_t {name}_vb = {name}_valid[base >> 3];")
        lane_loads.append(f"            const {ty} {name} = {name}_vals[base + (size_t)lane];")
        lane_loads.append(
            f"            const int {name}_null = (({name}_vb >> lane) & 1) == 0;"
        )
        tail_loads.append(f"        const {ty} {name} = {name}_vals[base];")
        tail_loads.append(
            f"        const int {name}_null = (({name}_valid[base >> 3] >> (base & 7u)) & 1) == 0;"
        )
    fields.append("    uint8_t *out_valid;")
    fields.append(f"    {out_ty} *out_values;")
    body = _C_BODIES[query.name]
    lane_body = _indent_c(body, 12)
    tail_body = _indent_c(body, 8)
    return f"""/* Fair Spark ANSI C baseline (F-076). clang/gcc -O3 -march=native.
 * Same ctypes ABI as rattle_run_buffers. Not a Rattle verdict.
 * restrict-hoisted pointers, 8-row chunks, whole-byte validity stores,
 * deferred overflow via chunk_ovf, branchless CASE/NULL masks.
 */
#include <stdint.h>
#include <stddef.h>

typedef struct {{
{chr(10).join(fields)}
}} RattleBatch;

int32_t rattle_abi_version(void) {{ return {ABI_VERSION}; }}
int32_t rattle_proof_boundary(void) {{ return {PROOF_MODE_UNPROVED_SO}; }}

int32_t rattle_run_buffers(const RattleBatch *batch) {{
    if (!batch) return 4;
    if (batch->nrows > 0 && (!batch->out_valid || !batch->out_values)) return 4;
{chr(10).join(null_checks)}
    const size_t n = (size_t)batch->nrows;
{chr(10).join(hoist)}
    {out_ty} * restrict out_vals = batch->out_values;
    uint8_t * restrict out_valid = batch->out_valid;
    const size_t vlen = (n + 7u) / 8u;
    for (size_t i = 0; i < vlen; i++) out_valid[i] = 0;
    size_t base = 0;
    for (; base + 8 <= n; base += 8) {{
        uint8_t valid_byte = 0;
        uint8_t chunk_ovf = 0;
{chr(10).join(vb_loads)}
        for (int lane = 0; lane < 8; lane++) {{
{chr(10).join(lane_loads)}
            {out_ty} result = 0;
            int result_null = 1;
            uint8_t ovf = 0;
{lane_body}
            chunk_ovf |= ovf;
            out_vals[base + (size_t)lane] = result_null ? ({out_ty})0 : result;
            valid_byte |= (uint8_t)((uint8_t)(!result_null) << lane);
        }}
        if (__builtin_expect(chunk_ovf, 0)) return 1;
        out_valid[base >> 3] = valid_byte;
    }}
    for (; base < n; base++) {{
{chr(10).join(tail_loads)}
        {out_ty} result = 0;
        int result_null = 1;
        uint8_t ovf = 0;
{tail_body}
        if (__builtin_expect(ovf, 0)) return 1;
        out_vals[base] = result_null ? ({out_ty})0 : result;
        if (!result_null) out_valid[base >> 3] |= (uint8_t)(1u << (base & 7u));
    }}
    return 0;
}}
"""


# Lane bodies: set result, result_null, ovf. No `return` (overflow is deferred).
_C_BODIES = {
    "int32_ansi_add": """
int32_t sum = 0;
const uint8_t both = (uint8_t)(!(a_null | b_null));
ovf = (uint8_t)((uint8_t)__builtin_add_overflow(a, b, &sum) & both);
result_null = !both;
result = both ? sum : (int32_t)0;
""",
    "ext06_sub_add": """
/* F-046: NULL left (row_id) suppresses right-child overflow. */
int32_t gp1 = 0;
const uint8_t live_right = (uint8_t)!row_id_null;
const uint8_t add_ovf = (uint8_t)__builtin_add_overflow(growth, (int32_t)1, &gp1);
const uint8_t sub_ovf = (uint8_t)__builtin_sub_overflow(row_id, gp1, &result);
ovf = (uint8_t)((add_ovf | sub_ovf) & live_right & (uint8_t)!growth_null);
result_null = row_id_null | growth_null;
result = result_null ? (int32_t)0 : result;
""",
    "g1_case_gt100": """
/* Spark CASE: NULL WHEN takes ELSE. Dead-branch overflow is masked. */
int32_t sum = 0, diff = 0;
const uint8_t both = (uint8_t)(!(a_null | b_null));
const uint8_t take_then = (uint8_t)(!a_null && a > 100);
const uint8_t add_ovf = (uint8_t)__builtin_add_overflow(a, b, &sum);
const uint8_t sub_ovf = (uint8_t)__builtin_sub_overflow(a, b, &diff);
ovf = (uint8_t)(((take_then & add_ovf) | (((uint8_t)!take_then) & sub_ovf)) & both);
result_null = !both;
result = take_then ? sum : diff;
result = result_null ? (int32_t)0 : result;
""",
    "g1_five_col_compound": """
/* WHEN (a+b)<c AND d=e THEN a*3 ELSE b-a. a+b is always live when a,b valid. */
int32_t sum = 0, prod = 0, diff = 0;
const uint8_t ab = (uint8_t)(!(a_null | b_null));
const uint8_t add_ovf = (uint8_t)__builtin_add_overflow(a, b, &sum);
ovf = (uint8_t)(add_ovf & ab);
const uint8_t lt_null = (uint8_t)(!ab | (uint8_t)c_null);
const uint8_t lt_true = (uint8_t)(!lt_null && sum < c);
const uint8_t eq_null = (uint8_t)(d_null | e_null);
const uint8_t eq_true = (uint8_t)(!eq_null && d == e);
const uint8_t take_then = (uint8_t)(lt_true & eq_true);
const uint8_t mul_ovf = (uint8_t)__builtin_mul_overflow(a, (int32_t)3, &prod);
const uint8_t sub_ovf = (uint8_t)__builtin_sub_overflow(b, a, &diff);
ovf |= (uint8_t)(take_then & mul_ovf);
ovf |= (uint8_t)(((uint8_t)!take_then) & sub_ovf & ab);
result_null = take_then ? a_null : (a_null | b_null);
result = take_then ? prod : diff;
result = result_null ? (int32_t)0 : result;
""",
    "g1_int64_case_or_not": """
/* NOT (a=b OR c<d): 3-valued OR/NOT, CASE NULL WHEN -> ELSE, dead-branch mask. */
int64_t sum = 0, diff = 0;
const uint8_t eq_null = (uint8_t)(a_null | b_null);
const uint8_t eq_true = (uint8_t)(!eq_null && a == b);
const uint8_t lt_null = (uint8_t)(c_null | d_null);
const uint8_t lt_true = (uint8_t)(!lt_null && c < d);
const uint8_t or_true = (uint8_t)(eq_true | lt_true);
const uint8_t or_false = (uint8_t)((!eq_null && !eq_true) && (!lt_null && !lt_true));
const uint8_t take_then = or_false;
const uint8_t add_ovf = (uint8_t)__builtin_add_overflow(a, c, &sum);
const uint8_t sub_ovf = (uint8_t)__builtin_sub_overflow(b, d, &diff);
ovf = (uint8_t)(take_then & add_ovf & (uint8_t)(!(a_null | c_null)));
ovf |= (uint8_t)(((uint8_t)!take_then) & sub_ovf & (uint8_t)(!(b_null | d_null)));
result_null = take_then ? (a_null | c_null) : (b_null | d_null);
result = take_then ? sum : diff;
result = result_null ? (int64_t)0 : result;
""",
}


def compile_c_so(query: Query, work: Path) -> NativeKernel:
    src = work / f"{query.name}_ansi.c"
    so = work / f"{query.name}_ansi.so"
    src.write_text(generate_c_kernel(query))
    cc = shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("clang or gcc is required for the -O3 -march=native C baseline")
    started = time.perf_counter()
    proc = subprocess.run(
        [cc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(src)],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"C compile failed:\n{proc.stdout}{proc.stderr}")
    # Minimal Project-shaped object for ArrowHarness: reuse extract IR later.
    return NativeKernel(
        name="c-o3-native",
        harness=None,  # filled by caller with project
        shared_object=so,
        compile_seconds=elapsed,
        variant="C",
        proved_pie=False,
        verdict="unverified-c",
        proof_boundary=f"{Path(cc).name} -O3 -march=native",
        source_note=src.read_text()[:80],
    )


def pyarrow_compute(query: Query, batch: ColumnBatch | None = None, table=None):
    """Vectorized PyArrow compute. INT overflow wraps; Spark ANSI would fail."""
    import pyarrow as pa
    import pyarrow.compute as pc

    if table is not None:
        cols = {name: table.column(name).combine_chunks() for name in query.columns}
    elif batch is not None:
        cols = {}
        for name, vals, mask, dtype in zip(
            batch.names, batch.values, batch.valid_bool, batch.dtypes
        ):
            pa_type = pa.int64() if dtype is DataType.INT64 else pa.int32()
            cols[name] = pa.array(vals, type=pa_type, mask=~np.asarray(mask, dtype=bool))
    else:
        raise ValueError("pyarrow_compute needs a batch or an Arrow table")

    def add(x, y):
        return pc.add(x, y)

    def sub(x, y):
        return pc.subtract(x, y)

    def mul(x, k):
        return pc.multiply(x, pa.scalar(k, type=x.type))

    if query.name == "int32_ansi_add":
        return add(cols["a"], cols["b"])
    if query.name == "ext06_sub_add":
        return sub(cols["row_id"], add(cols["growth"], pa.scalar(1, type=pa.int32())))
    if query.name == "g1_case_gt100":
        cond = pc.fill_null(pc.greater(cols["a"], pa.scalar(100, type=pa.int32())), False)
        return pc.if_else(cond, add(cols["a"], cols["b"]), sub(cols["a"], cols["b"]))
    if query.name == "g1_five_col_compound":
        cond = pc.and_kleene(
            pc.less(add(cols["a"], cols["b"]), cols["c"]),
            pc.equal(cols["d"], cols["e"]),
        )
        # Spark CASE: a NULL WHEN is not taken (ELSE). Arrow if_else yields NULL.
        cond = pc.fill_null(cond, False)
        return pc.if_else(cond, mul(cols["a"], 3), sub(cols["b"], cols["a"]))
    if query.name == "g1_int64_case_or_not":
        inner = pc.or_kleene(pc.equal(cols["a"], cols["b"]), pc.less(cols["c"], cols["d"]))
        cond = pc.fill_null(pc.invert(inner), False)
        return pc.if_else(cond, add(cols["a"], cols["c"]), sub(cols["b"], cols["d"]))
    raise KeyError(query.name)


def duckdb_execute(query: Query, arrow_table, sql: str | None = None, con=None):
    import duckdb

    own = con is None
    if own:
        con = duckdb.connect()
    try:
        con.register("t", arrow_table)
        # DuckDB 1.x: execute().arrow(); DuckDB 2.x: sql().to_arrow_table()
        text = sql or query.sql
        rel = con.sql(text) if hasattr(con, "sql") else None
        if rel is not None and hasattr(rel, "to_arrow_table"):
            return rel.to_arrow_table().column(0)
        result = con.execute(text)
        if hasattr(result, "arrow"):
            return result.arrow().column(0)
        if hasattr(result, "fetch_arrow_table"):
            return result.fetch_arrow_table().column(0)
        if hasattr(con, "to_arrow_table"):
            return con.to_arrow_table().column(0)
        raise RuntimeError("DuckDB Arrow export is unavailable in this version")
    finally:
        if own:
            con.close()


def collect_hardware() -> dict:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
    }
    try:
        lscpu = subprocess.check_output(["lscpu"], text=True)
        info["lscpu"] = lscpu
        for line in lscpu.splitlines():
            if line.lower().startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
            if line.lower().startswith("flags"):
                flags = line.split(":", 1)[1].split()
                info["simd_flags"] = [
                    f
                    for f in flags
                    if f.startswith("avx") or f in {"sse4_2", "neon", "asimd", "sve"}
                ]
    except Exception as exc:
        info["lscpu_error"] = str(exc)
    try:
        mem = subprocess.check_output(["free", "-h"], text=True)
        info["memory"] = mem
        for line in mem.splitlines():
            if line.startswith("Mem:"):
                parts = line.split()
                # Mem: total used free shared buff/cache available
                if len(parts) >= 7:
                    info["ram_summary"] = f"{parts[1]} total, {parts[6]} available"
                break
    except Exception:
        info["memory"] = ""
    try:
        import pyspark

        info["pyspark"] = pyspark.__version__
    except Exception:
        info["pyspark"] = None
    try:
        import pyarrow

        info["pyarrow"] = pyarrow.__version__
    except Exception:
        info["pyarrow"] = None
    try:
        import duckdb

        info["duckdb"] = duckdb.__version__
    except Exception:
        info["duckdb"] = None
    info["numpy"] = np.__version__
    cc = shutil.which("clang") or shutil.which("gcc")
    info["c_compiler"] = None
    if cc:
        try:
            info["c_compiler"] = subprocess.check_output([cc, "--version"], text=True).splitlines()[0]
        except Exception:
            info["c_compiler"] = cc
    try:
        info["rattle_bin"] = published_path(rattle_bin())
        info["rattle_root"] = published_path(rattle_root())
    except Exception as exc:
        info["rattle_bin"] = str(exc)
    info["libraries_ready"] = libraries_ready()
    info["proof_execroot"] = published_path(proof_execroot()) if proof_execroot() else None
    info["git_head"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    info["rattle_simd_lib_pin"] = "481730969a399ec31a7795ecdb02866b8e410abc"
    info["rattle_commit_pin"] = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
    return info


def mrows_per_sec(seconds: float, nrows: int) -> float:
    if seconds <= 0:
        return float("inf")
    return (nrows / seconds) / 1_000_000.0


def format_seconds(seconds: float) -> str:
    if seconds < 0.001:
        return f"{seconds * 1e6:.1f} µs"
    if seconds < 1:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds:.3f} s"


def print_breakdown(
    *,
    compile_s: float,
    verify_s: float,
    move_s: float,
    exec_s: float,
    nrows: int,
    extra: dict | None = None,
) -> None:
    print()
    print("=== 4-way time breakdown (not lumped) ===")
    print(f"  1. Compilation (IR lowering + Rattle/LLVM -O3 codegen & link): {format_seconds(compile_s)}")
    print(f"  2. Formal verification (rattle theorem + rattle verdict -O3): {format_seconds(verify_s)}")
    print(f"  3. Data movement (Spark/Arrow -> NumPy/ctypes buffers):       {format_seconds(move_s)}")
    print(
        f"  4. Cached native execution (pure run_batch on preloaded buf):  "
        f"{format_seconds(exec_s)}  ({mrows_per_sec(exec_s, nrows):.2f} M rows/s)"
    )
    if extra:
        for key, value in extra.items():
            print(f"     {key}: {value}")
    print()
    print("Proof boundary:")
    print("  static-PIE  : proved-batch-contract via `rattle verdict -O3`")
    print("  .so / ctypes: unproved-so  (`rattle link --unproved --image`; not a verdict)")
    print()


def _demo_table(spark, nrows: int, sql: str = DEFAULT_SQL):
    """Non-trivial demo rows: NULLs, boundaries, mixed CASE branches."""
    query = query_by_sql(sql) or QUERY_BY_NAME["g1_five_col_compound"]
    batch = generate_batch(query, nrows)
    if query.name == "g1_five_col_compound":
        overlays = [
            (101, 2, 200, 1, 1),
            (50, 7, 10, 3, 4),
            (None, 1, 0, 1, 1),
            (10, None, 0, 1, 1),
            (0, 0, 0, None, 0),
            (100, 1, 50, 9, 9),
            (-1, 2, 10, 5, 5),
            (80, 80, 200, 1, 1),
        ]
        for i, row in enumerate(overlays):
            if i >= nrows:
                break
            for col, value in enumerate(row):
                if value is None:
                    batch.valid_bool[col][i] = False
                    batch.values[col][i] = 0
                else:
                    batch.valid_bool[col][i] = True
                    batch.values[col][i] = np.int32(value)
    batch.masks = [validity_from_mask(mask) for mask in batch.valid_bool]
    register_spark_table(spark, batch, "demo_tbl")
    register_spark_table(spark, batch, query.table)
    return batch, query


def run_demo(
    sql: str = DEFAULT_SQL,
    rows: int = DEFAULT_ROWS,
    prove: bool = True,
    cache: KernelCache | None = None,
) -> dict:
    ensure_rattle_env()
    if not libraries_ready():
        raise SystemExit(
            "Rattle toolchain is not ready. Set RATTLE_ROOT (and RATTLE_BIN) "
            "to the pinned compiler at 3237c1496bb7566637d2bacf51c67d8c984d4e56."
        )
    cache = cache or KernelCache()
    spark = make_spark()
    try:
        return _run_demo_body(spark, sql, rows, prove, cache)
    finally:
        spark.stop()


def _run_demo_body(spark, sql: str, rows: int, prove: bool, cache: KernelCache) -> dict:
    print("Rattle-Spark G1-B demo")
    print(f"  SQL : {sql.strip()}")
    print(f"  rows: {rows}")
    print(f"  ANSI: spark.sql.ansi.enabled=true")
    print()

    started_move = time.perf_counter()
    batch, query = _demo_table(spark, rows, sql)
    spark.sql("SELECT COUNT(*) FROM demo_tbl").collect()
    move_build = time.perf_counter() - started_move

    print("1. Live PySpark table `demo_tbl` (NULLs, 0/100/101/-1, mixed CASE branches).")
    print("2. Ordinary Spark SQL:")
    spark_started = time.perf_counter()
    spark_arrow = spark.sql(sql).toArrow()
    spark_sql_s = time.perf_counter() - spark_started
    spark_col = spark_arrow.column(0)
    print(f"   Spark result rows={len(spark_col)}  (toArrow {format_seconds(spark_sql_s)})")

    print("3. Extract Catalyst optimizedPlan() -> IR -> Variant E SIMD tiles.")
    ir_started = time.perf_counter()
    extracted, optimized = extract_optimized(spark, sql)
    ir_s = time.perf_counter() - ir_started
    print(f"   inputs: {[f.name for f in optimized.inputs]}")
    print(f"   IR    : {optimized.canonical()[:120]}")
    print(f"   SIMD  : can_lower={can_lower_project(optimized)} uses_simd={uses_simd(optimized, SIMD_VARIANT)}")
    print(f"   extract+optimize {format_seconds(ir_s)}")

    print("4. Compile unproved-so (eval_tile8 ctypes ABI) and optional rattle verdict -O3.")
    so_started = time.perf_counter()
    native = compile_variant_so(optimized, cache, SIMD_VARIANT, spec_project=extracted.project)
    so_s = native.compile_seconds or (time.perf_counter() - so_started)
    print(f"   .so compile {format_seconds(so_s)}")
    print(f"   {native.source_note}")
    print(f"   verdict label: {native.verdict}  boundary: {native.proof_boundary}")

    verify_s = 0.0
    prove_info: dict = {}
    if prove:
        if proof_execroot() is None:
            print("   SKIP prove: no proof execroot (library theorems / checked_logic missing)")
        else:
            print("   running `rattle theorem` + `rattle verdict -O3` on the static-PIE...")
            compiled, prove_info = prove_variant(
                optimized, cache, SIMD_VARIANT, spec_project=extracted.project
            )
            theorem_s = prove_info.get("theorem_seconds") or 0.0
            verdict_s = prove_info.get("verdict_seconds") or 0.0
            verify_s = (theorem_s + verdict_s) if (theorem_s or verdict_s) else prove_info["verify_seconds"]
            print(f"   theorem {format_seconds(theorem_s)}  verdict -O3 {format_seconds(verdict_s)}")
            print(f"   proved={compiled.proved} verdict={compiled.verdict} cache_hit={compiled.cache_hit}")
            print("   NOTE: the ctypes .so is still unproved-so; the PIE is the proved artifact.")

    expected_dtype = optimized.outputs[0][1].dtype
    proved_pie_report: dict | None = None
    if prove and proof_execroot() is not None:
        from rattle_spark.engine import execute_sql

        print("5a. Execute proved static-PIE Variant E via public API execute_sql(..., proved=True, variant='E').")
        pie_exec = execute_sql(
            spark,
            sql,
            cache=cache,
            proved=True,
            variant=SIMD_VARIANT,
        )
        pie_ok, pie_msg = execution_matches_spark_column(
            pie_exec, spark_col, expected_dtype=expected_dtype
        )
        if not pie_ok:
            raise SystemExit(f"proved static-PIE parity failure: {pie_msg}")
        print(
            f"   proved PIE: variant={pie_exec.variant} proved={pie_exec.proved} "
            f"verdict={pie_exec.verdict} cache_hit={pie_exec.cache_hit} "
            f"sha256={pie_exec.binary_sha256[:16]}..."
        )
        print(
            f"   proved PIE wall={format_seconds(pie_exec.total_seconds)} "
            f"(conversion={format_seconds(pie_exec.conversion_seconds)} + "
            f"kernel={format_seconds(pie_exec.execute_seconds)})"
        )
        print(f"   proved PIE parity: 100% vs PySpark 4 ({pie_msg})")
        proved_pie_report = {
            "variant": pie_exec.variant,
            "proved": pie_exec.proved,
            "verdict": pie_exec.verdict,
            "cache_hit": pie_exec.cache_hit,
            "binary_sha256": pie_exec.binary_sha256,
            "conversion_seconds": pie_exec.conversion_seconds,
            "execute_seconds": pie_exec.execute_seconds,
            "total_seconds": pie_exec.total_seconds,
            "parity": pie_msg,
        }

    print("5b. Execute unproved-so SIMD ctypes wrapper and compare every row to live PySpark.")
    move_started = time.perf_counter()
    # Buffers are already NumPy; this times the wrap into ctypes pointers + output view.
    timed, result = time_kernel(native.harness, batch)
    move_s = move_build  # table materialization; ctypes wrap is inside harness but kernel time is result.seconds
    ok, msg = results_match(result, spark_col, expected_dtype=expected_dtype)
    if not ok:
        raise SystemExit(f"parity failure: {msg}")
    print(f"   parity: 100% vs PySpark 4 ({msg})")
    print(f"   cached unproved-so kernel median {format_seconds(timed.median)}  p95 {format_seconds(timed.p95)}")

    extra_breakdown = {
        "Spark SQL toArrow": format_seconds(spark_sql_s),
        "speedup vs Spark toArrow": (
            f"{spark_sql_s / timed.median:.1f}x" if timed.median else "n/a"
        ),
    }
    if proved_pie_report is not None:
        extra_breakdown["proved static-PIE total (incl. conversion)"] = format_seconds(
            proved_pie_report["total_seconds"]
        )
        extra_breakdown["proved static-PIE kernel"] = format_seconds(
            proved_pie_report["execute_seconds"]
        )

    print_breakdown(
        compile_s=so_s + ir_s,
        verify_s=verify_s,
        move_s=move_s,
        exec_s=timed.median,
        nrows=rows,
        extra=extra_breakdown,
    )
    report = {
        "sql": sql,
        "rows": rows,
        "compile_seconds": so_s + ir_s,
        "ir_seconds": ir_s,
        "so_compile_seconds": so_s,
        "verify_seconds": verify_s,
        "prove": prove_info,
        "proved_pie": proved_pie_report,
        "data_movement_seconds": move_s,
        "cached_exec": timed.as_dict(),
        "mrows_per_sec": mrows_per_sec(timed.median, rows),
        "spark_toarrow_seconds": spark_sql_s,
        "parity": msg,
        "so_verdict": native.verdict,
        "canonical_ir": optimized.canonical(),
        "hardware": {k: collect_hardware().get(k) for k in ("cpu_model", "pyspark", "git_head")},
    }
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m rattle_spark.demo",
        description=__doc__,
    )
    parser.add_argument("--sql", default=DEFAULT_SQL, help="Spark SQL to compile (must project one column)")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--no-prove", action="store_true", help="skip rattle theorem / verdict")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args(argv)
    ensure_rattle_env()
    cache = KernelCache(args.cache) if args.cache else KernelCache()
    run_demo(sql=args.sql, rows=args.rows, prove=not args.no_prove, cache=cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
