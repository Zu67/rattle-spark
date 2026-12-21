"""Phase 3 verified-executable benchmark helpers.

Default mode requires a live ``rattle verdict -O3`` static-PIE and refuses
``.so`` artifacts. ``--skip-rattle-on-vm`` / ``--verify-mode`` exercises the
harness contract and LLVM/C baselines without emitting verified claims.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from rattle_spark.codec import encode_input
from rattle_spark.codegen import generate_program
from rattle_spark.compile import compile_project, proof_execroot
from rattle_spark.demo import (
    QUERY_BY_NAME,
    Query,
    generate_c_kernel,
)
from rattle_spark.ir import And, Arith, CaseWhen, Column, Compare, Literal, Project
from rattle_spark.llvm_proxy import (
    SIMD_STUB_ALWAYS,
    SIMD_STUB_NEVER,
    compile_c_object,
    compile_rustc_proxy,
    disassemble_c,
    disassemble_proxy,
)
from rattle_spark.optimize import optimize
from rattle_spark.types import DataType, Field, OverflowMode
from rattle_spark.variants import DEFAULT_VARIANT, SIMD_VARIANT, KernelVariant
from rattle_spark.verified_exec import (
    UnprovedArtifactError,
    VerifiedPie,
    VerifiedWorker,
    require_verified_pie,
    run_oneshot,
    verdict_marker_path,
)

HERE = Path(__file__).resolve().parent.parent

MUL_ADD = Query(
    "int32_ansi_mul_add",
    "SELECT a * b + c AS out FROM t",
    ("a", "b", "c"),
    (DataType.INT32, DataType.INT32, DataType.INT32),
    description="3-col INT32 ANSI mul-then-add",
)

PHASE3_QUERIES: tuple[Query, ...] = (
    QUERY_BY_NAME["int32_ansi_add"],
    MUL_ADD,
    QUERY_BY_NAME["g1_case_gt100"],
    QUERY_BY_NAME["g1_five_col_compound"],
)


def _col(name: str, index: int, dtype: DataType = DataType.INT32) -> Column:
    return Column(dtype=dtype, nullable=True, name=name, index=index)


def _lit(value: int, dtype: DataType = DataType.INT32) -> Literal:
    return Literal(dtype=dtype, nullable=False, value=value)


def _arith(op: str, left, right, dtype: DataType = DataType.INT32) -> Arith:
    return Arith(dtype=dtype, nullable=True, op=op, left=left, right=right, overflow=OverflowMode.ANSI)


def _fields(*names: str, dtype: DataType = DataType.INT32) -> tuple[Field, ...]:
    return tuple(Field(name, dtype, True) for name in names)


def mul_add_project() -> Project:
    a, b, c = _col("a", 0), _col("b", 1), _col("c", 2)
    expr = _arith("add", _arith("mul", a, b), c)
    return Project(_fields("a", "b", "c"), (("out", expr),), OverflowMode.ANSI)


def add_project() -> Project:
    a, b = _col("a", 0), _col("b", 1)
    return Project(_fields("a", "b"), (("out", _arith("add", a, b)),), OverflowMode.ANSI)


def case_gt100_project() -> Project:
    """Matches demo SQL: CASE WHEN a > 100 THEN a + b ELSE a - b."""
    a, b = _col("a", 0), _col("b", 1)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Compare(DataType.BOOL, True, "gt", a, _lit(100)),
                _arith("add", a, b),
            ),
        ),
        otherwise=_arith("sub", a, b),
    )
    return Project(_fields("a", "b"), (("out", expr),), OverflowMode.ANSI)


def five_col_project() -> Project:
    """Matches demo SQL: CASE WHEN (a+b)<c AND d=e THEN a*3 ELSE b-a."""
    a, b, c, d, e = (_col(n, i) for i, n in enumerate("abcde"))
    pred = And(
        DataType.BOOL,
        True,
        Compare(DataType.BOOL, True, "lt", _arith("add", a, b), c),
        Compare(DataType.BOOL, True, "eq", d, e),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred, _arith("mul", a, _lit(3))),),
        otherwise=_arith("sub", b, a),
    )
    return Project(_fields("a", "b", "c", "d", "e"), (("out", expr),), OverflowMode.ANSI)


def query_project(query: Query) -> Project:
    builders = {
        "int32_ansi_add": add_project,
        "int32_ansi_mul_add": mul_add_project,
        "g1_case_gt100": case_gt100_project,
        "g1_five_col_compound": five_col_project,
    }
    if query.name not in builders:
        raise KeyError(query.name)
    return builders[query.name]()


_C_MUL_ADD = """
int32_t prod = 0, sum = 0;
const uint8_t ab = (uint8_t)(!(a_null | b_null));
const uint8_t mul_ovf = (uint8_t)__builtin_mul_overflow(a, b, &prod);
ovf = (uint8_t)(mul_ovf & ab);
const uint8_t live_add = (uint8_t)(ab & (uint8_t)!c_null);
const uint8_t add_ovf = (uint8_t)__builtin_add_overflow(prod, c, &sum);
ovf |= (uint8_t)(add_ovf & live_add);
result_null = a_null | b_null | c_null;
result = result_null ? (int32_t)0 : sum;
"""


def c_kernel_source(query: Query) -> str:
    if query.name == "int32_ansi_mul_add":
        from rattle_spark import demo as demo_mod

        saved = dict(demo_mod._C_BODIES)
        demo_mod._C_BODIES["int32_ansi_mul_add"] = _C_MUL_ADD
        try:
            return generate_c_kernel(query)
        finally:
            demo_mod._C_BODIES.clear()
            demo_mod._C_BODIES.update(saved)
    return generate_c_kernel(query)


def c_fileio_source(query: Query) -> str:
    """Same ANSI C kernel as the in-process baseline, plus RSK1/RSO1 file I/O."""
    kernel = c_kernel_source(query)
    ncols = len(query.columns)
    col_setup = []
    for i, (name, dtype) in enumerate(zip(query.columns, query.dtypes)):
        width = {DataType.INT32: 4, DataType.INT64: 8, DataType.BOOL: 1}[dtype]
        tag = {DataType.INT32: 1, DataType.INT64: 2, DataType.BOOL: 3}[dtype]
        ty = {DataType.INT32: "int32_t", DataType.INT64: "int64_t", DataType.BOOL: "uint8_t"}[dtype]
        col_setup.append(
            f"""    if (at + 1 + vlen + (size_t)nrows * {width} > size || bytes[at] != {tag}) return 4;
    at += 1;
    batch.{name}_valid = bytes + at;
    at += vlen;
    batch.{name}_values = (const {ty} *)(bytes + at);
    at += (size_t)nrows * {width};"""
        )
    out_ty = "int64_t" if query.dtypes[0] is DataType.INT64 and query.name == "g1_int64_case_or_not" else (
        "int64_t" if query.name == "g1_int64_case_or_not" else "int32_t"
    )
    out_tag = 2 if out_ty == "int64_t" else 1
    out_width = 8 if out_ty == "int64_t" else 4
    return f"""{kernel}

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint8_t *read_all(const char *path, size_t *out_len) {{
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 0) {{ close(fd); return NULL; }}
    size_t n = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(n);
    if (!buf) {{ close(fd); return NULL; }}
    ssize_t got = read(fd, buf, n);
    close(fd);
    if (got != (ssize_t)n) {{ free(buf); return NULL; }}
    *out_len = n;
    return buf;
}}

static int write_all(const char *path, const uint8_t *buf, size_t n) {{
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    ssize_t put = write(fd, buf, n);
    close(fd);
    return put == (ssize_t)n ? 0 : -1;
}}

int main(int argc, char **argv) {{
    if (argc != 3) return 2;
    size_t size = 0;
    uint8_t *bytes = read_all(argv[1], &size);
    if (!bytes) return 3;
    if (size < 12 || memcmp(bytes, "RSK1", 4) != 0) {{ free(bytes); return 4; }}
    uint32_t nrows = 0, ncols = 0;
    memcpy(&nrows, bytes + 4, 4);
    memcpy(&ncols, bytes + 8, 4);
    if (ncols != {ncols}u) {{ free(bytes); return 4; }}
    size_t vlen = ((size_t)nrows + 7u) / 8u;
    size_t at = 12;
    RattleBatch batch;
    memset(&batch, 0, sizeof(batch));
    batch.nrows = nrows;
{chr(10).join(col_setup)}
    size_t out_len = 13 + vlen + (size_t)nrows * {out_width};
    uint8_t *out = (uint8_t *)calloc(1, out_len);
    if (!out) {{ free(bytes); return 3; }}
    memcpy(out, "RSO1", 4);
    memcpy(out + 8, &nrows, 4);
    out[12] = {out_tag};
    batch.out_valid = out + 13;
    batch.out_values = ({out_ty} *)(out + 13 + vlen);
    int32_t rc = rattle_run_buffers(&batch);
    if (rc == 1) {{
        uint32_t status = 1, zero = 0;
        memcpy(out + 4, &status, 4);
        memcpy(out + 8, &zero, 4);
        write_all(argv[2], out, 12);
        free(bytes);
        free(out);
        return 10;
    }}
    if (rc != 0) {{
        free(bytes);
        free(out);
        return rc;
    }}
    if (write_all(argv[2], out, out_len) != 0) {{
        free(bytes);
        free(out);
        return 3;
    }}
    free(bytes);
    free(out);
    return 0;
}}
"""


def compile_c_fileio(query: Query, work: Path) -> tuple[Path, float, str]:
    cc = shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("clang or gcc is required for the C file-I/O baseline")
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{query.name}_fileio.c"
    binary = work / f"{query.name}_fileio"
    src.write_text(c_fileio_source(query))
    started = time.perf_counter()
    proc = subprocess.run(
        [cc, "-O3", "-march=native", "-o", str(binary), str(src)],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"C file-I/O compile failed:\n{log}")
    return binary, elapsed, log


def compile_c_so(query: Query, work: Path) -> tuple[Path, float]:
    cc = shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("clang or gcc is required")
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{query.name}_ansi.c"
    so = work / f"{query.name}_ansi.so"
    src.write_text(c_kernel_source(query))
    started = time.perf_counter()
    proc = subprocess.run(
        [cc, "-O3", "-march=native", "-shared", "-fPIC", "-o", str(so), str(src)],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    if proc.returncode != 0:
        raise RuntimeError(f"C .so compile failed:\n{proc.stdout}{proc.stderr}")
    return so, elapsed


def synthetic_columns(query: Query, nrows: int, *, seed: int = 12345) -> list[list]:
    """In-range INT columns so ANSI overflow does not fire (G1B convention)."""
    cols: list[list] = []
    for index, dtype in enumerate(query.dtypes):
        col = []
        for row in range(nrows):
            if nrows >= 8 and row % 17 == 0:
                col.append(None)
                continue
            if dtype is DataType.INT64:
                col.append(((row + seed + index * 19) % 10000) - 5000)
            else:
                col.append(((row + seed + index * 13) % 2000) - 1000)
        cols.append(col)
    return cols


def rsk1_for(query: Query, nrows: int) -> bytes:
    project = query_project(query)
    cols = synthetic_columns(query, nrows)
    return encode_input(project.inputs, cols)


def median(samples: list[float]) -> float:
    return statistics.median(samples) if samples else 0.0


def timed_repeats(fn: Callable[[], Any], *, repeats: int, warmups: int) -> list[float]:
    for _ in range(warmups):
        fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return samples


def rattle_available() -> bool:
    if proof_execroot() is not None:
        return True
    root = os.environ.get("RATTLE_ROOT")
    if root and (Path(root) / "build" / "rattle").is_file():
        return True
    return bool(os.environ.get("RATTLE_HOME") or os.environ.get("RATTLE_BIN"))


@dataclass
class BenchMode:
    skip_rattle: bool
    verify_mode: bool

    @property
    def allow_unverified_proxy(self) -> bool:
        return self.skip_rattle or self.verify_mode

    @property
    def require_verified_pie(self) -> bool:
        return not self.allow_unverified_proxy


def interpret_args(skip_rattle: bool, verify_mode: bool) -> BenchMode:
    return BenchMode(skip_rattle=skip_rattle, verify_mode=verify_mode)


def prove_or_refuse(
    project: Project,
    spec: Project,
    variant: KernelVariant,
    cache_dir: Path,
    mode: BenchMode,
) -> dict[str, Any]:
    """Compile+prove the static-PIE, or record that verified claims are pending."""
    if mode.allow_unverified_proxy:
        source = generate_program(project, spec_project=spec, variant=variant)
        return {
            "status": "skipped-no-rattle",
            "label": "pending-box-rattle",
            "proved": False,
            "source": source,
            "compile_seconds": None,
            "verify_seconds": None,
            "binary": None,
            "sha256": None,
            "verdict": None,
            "note": (
                "This VM has --skip-rattle-on-vm/--verify-mode set. "
                "No verified-executable timings are claimed."
            ),
        }
    if not rattle_available():
        raise UnprovedArtifactError(
            "default Phase 3 bench mode requires a live `rattle verdict -O3` "
            "static-PIE. Set RATTLE_ROOT / RATTLE_PROOF_EXECROOT, or pass "
            "--skip-rattle-on-vm / --verify-mode to unit-test the harness "
            "without emitting verified claims."
        )
    from rattle_spark.cache import KernelCache

    cache = KernelCache(cache_dir)
    compiled = compile_project(
        project, cache=cache, proved=True, spec_project=spec, variant=variant
    )
    if not compiled.proved:
        raise UnprovedArtifactError(
            f"rattle verdict failed (verdict={compiled.verdict!r}): {compiled.log[-2000:]}"
        )
    pie = require_verified_pie(compiled.binary)
    return {
        "status": "verified",
        "label": "rattle-verdict-O3-static-pie",
        "proved": True,
        "source": compiled.source.read_text(),
        "compile_seconds": compiled.compile_seconds,
        "verify_seconds": compiled.verify_seconds,
        "binary": str(pie.binary),
        "sha256": pie.sha256,
        "verdict": pie.verdict_text,
        "file_type": pie.file_type,
        "pie": pie,
        "compiled": compiled,
    }


def time_c_fileio(binary: Path, payload: bytes, work: Path, *, repeats: int, warmups: int) -> list[float]:
    src = work / "c_in.rsk1"
    dst = work / "c_out.rso1"
    src.write_bytes(payload)

    def once() -> None:
        proc = subprocess.run([str(binary), str(src), str(dst)], capture_output=True)
        if proc.returncode not in (0, 10):
            raise RuntimeError(f"C fileio failed: {proc.returncode} {proc.stderr!r}")

    return timed_repeats(once, repeats=repeats, warmups=warmups)


def time_proxy_oneshot(binary: Path, payload: bytes, work: Path, *, repeats: int, warmups: int) -> list[float]:
    src = work / "proxy_in.rsk1"
    dst = work / "proxy_out.rso1"
    src.write_bytes(payload)

    def once() -> None:
        proc = subprocess.run([str(binary), str(src), str(dst)], capture_output=True)
        if proc.returncode not in (0, 10):
            raise RuntimeError(
                f"llvm-o3-proxy failed: {proc.returncode} stderr={proc.stderr!r}"
            )

    return timed_repeats(once, repeats=repeats, warmups=warmups)


def analyze_query(
    query: Query,
    work: Path,
    *,
    mode: BenchMode,
    nrows: int = 100_000,
    repeats: int = 5,
    warmups: int = 1,
    prove: bool = True,
    llvm_proxy: bool = True,
) -> dict[str, Any]:
    spec = query_project(query)
    project = optimize(spec).project
    payload = rsk1_for(query, nrows)
    result: dict[str, Any] = {
        "query": query.name,
        "sql": query.sql.strip(),
        "nrows": nrows,
        "ir": project.canonical(),
        "mode": "verify-harness" if mode.allow_unverified_proxy else "verified-pie-required",
    }

    c_src = c_kernel_source(query)
    c_obj, c_log, c_obj_s = compile_c_object(c_src, work / "cobj", name=query.name)
    c_dump, c_counts = disassemble_c(c_obj)
    c_fileio, c_fileio_s, _c_fileio_log = compile_c_fileio(query, work / "cfile")
    c_so, c_so_s = compile_c_so(query, work / "cso")
    c_times = time_c_fileio(c_fileio, payload, work / "cfile", repeats=repeats, warmups=warmups)

    result["c_o3_native"] = {
        "label": "clang-O3-march=native",
        "not_a_verdict": True,
        "compile_object_seconds": c_obj_s,
        "compile_fileio_seconds": c_fileio_s,
        "compile_so_seconds": c_so_s,
        "fileio_median_s": median(c_times),
        "fileio_samples_s": c_times,
        "instruction_count": c_counts.instruction_count,
        "call_count": len(c_counts.calls),
        "simd_mnemonics": sorted(set(c_counts.simd_mnemonics)),
        "objdump_excerpt": c_dump[:4000],
        "shared_object": str(c_so),
        "fileio_binary": str(c_fileio),
    }

    disasm: dict[str, Any] = {}
    if not llvm_proxy:
        result["llvm_o3_proxy"] = {"skipped": True}
    for variant, tag in ((DEFAULT_VARIANT, "A"), (SIMD_VARIANT, "E")) if llvm_proxy else ():
        source = generate_program(project, spec_project=spec, variant=variant)
        for simd_inline in (SIMD_STUB_NEVER, SIMD_STUB_ALWAYS):
            key = f"llvm_proxy_{tag}_prim_{simd_inline}"
            try:
                compiled = compile_rustc_proxy(
                    source,
                    work / key,
                    name=f"{query.name}_{tag}_{simd_inline}",
                    simd_inline=simd_inline,
                )
                dump, counts = disassemble_proxy(compiled)
                proxy_times = None
                proxy_err = None
                try:
                    proxy_times = time_proxy_oneshot(
                        compiled.binary,
                        payload,
                        work / key,
                        repeats=repeats,
                        warmups=warmups,
                    )
                except Exception as exc:  # proxy may fail at runtime; still keep disasm
                    proxy_err = str(exc)
                disasm[key] = {
                    "label": compiled.labeled,
                    "not_a_verdict": compiled.not_a_verdict,
                    "variant": tag,
                    "simd_primitive_inline": simd_inline,
                    "compile_seconds": compiled.compile_seconds,
                    "has_run_batch": counts.has_run_batch,
                    "has_eval_tile8": counts.has_eval_tile8,
                    "instruction_count": counts.instruction_count,
                    "call_count": len(counts.calls),
                    "primitive_calls": counts.primitive_calls[:20],
                    "helpers_called": sorted(set(counts.helpers_called)),
                    "simd_mnemonics": sorted(set(counts.simd_mnemonics)),
                    "oneshot_median_s": median(proxy_times) if proxy_times else None,
                    "oneshot_samples_s": proxy_times,
                    "runtime_error": proxy_err,
                    "objdump_excerpt": dump[:5000],
                    "binary": str(compiled.binary),
                }
            except Exception as exc:
                disasm[key] = {"error": str(exc), "label": "llvm-o3-proxy", "not_a_verdict": True}
    if llvm_proxy:
        result["llvm_o3_proxy"] = disasm

    verified: dict[str, Any] = {}
    if prove:
        for variant, tag in ((DEFAULT_VARIANT, "A"), (SIMD_VARIANT, "E")):
            info = prove_or_refuse(project, spec, variant, work / "cache", mode)
            entry: dict[str, Any] = {
                "variant": tag,
                "status": info["status"],
                "label": info["label"],
                "proved": info["proved"],
                "compile_seconds": info.get("compile_seconds"),
                "verify_seconds": info.get("verify_seconds"),
                "sha256": info.get("sha256"),
                "binary": info.get("binary"),
                "note": info.get("note"),
            }
            pie: VerifiedPie | None = info.get("pie")
            if pie is not None:
                oneshot = []
                worker_wall = []
                with VerifiedWorker.start(pie, work / f"worker_{tag}") as worker:
                    for _ in range(warmups):
                        worker.run_batch(payload)
                        run_oneshot(pie, payload, work=work / f"oneshot_{tag}")
                    for _ in range(repeats):
                        _encoded, times = worker.run_batch(payload)
                        worker_wall.append(times.wall_s)
                        _code, _out, elapsed = run_oneshot(pie, payload, work=work / f"oneshot_{tag}")
                        oneshot.append(elapsed)
                entry["cached_execution"] = {
                    "oneshot_fork_exec_median_s": median(oneshot),
                    "oneshot_samples_s": oneshot,
                    "persistent_worker_median_s": median(worker_wall),
                    "persistent_worker_samples_s": worker_wall,
                    "ipc_spawn_note": (
                        "oneshot includes fork/exec + two file I/Os + run_batch; "
                        "worker includes two FIFO I/Os + run_batch (no per-batch exec). "
                        "run_batch is the proved kernel in both cases."
                    ),
                }
                entry["end_to_end_oneshot_median_s"] = median(oneshot)
                entry["verdict_excerpt"] = (info.get("verdict") or "")[:500]
            verified[tag] = entry
    result["verified_pie"] = verified
    optional = {}
    optional.update(_optional_engines(query, payload, nrows, repeats, warmups))
    result["optional_engines"] = optional
    return result


def _optional_engines(query: Query, payload: bytes, nrows: int, repeats: int, warmups: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cols = synthetic_columns(query, nrows)
    try:
        import pyarrow as pa
        import pyarrow.compute as pc

        from rattle_spark.demo import pyarrow_compute

        arrays = {}
        for name, col, dtype in zip(query.columns, cols, query.dtypes):
            mask = [v is None for v in col]
            values = [0 if v is None else v for v in col]
            pa_type = pa.int64() if dtype is DataType.INT64 else pa.int32()
            arrays[name] = pa.array(values, type=pa_type, mask=mask)
        table = pa.table(arrays)

        def once():
            pyarrow_compute(query, table=table)

        samples = timed_repeats(once, repeats=repeats, warmups=warmups)
        out["pyarrow"] = {
            "median_s": median(samples),
            "samples_s": samples,
            "note": "PyArrow integer overflow wraps; Spark ANSI fails. Not a verdict.",
        }
    except Exception as exc:
        out["pyarrow"] = {"skipped": str(exc)}
    try:
        import duckdb

        import pyarrow as pa

        arrays = {}
        for name, col, dtype in zip(query.columns, cols, query.dtypes):
            mask = [v is None for v in col]
            values = [0 if v is None else v for v in col]
            pa_type = pa.int64() if dtype is DataType.INT64 else pa.int32()
            arrays[name] = pa.array(values, type=pa_type, mask=mask)
        table = pa.table(arrays)
        con = duckdb.connect()
        con.register("t", table)

        def once():
            con.sql(query.sql).to_arrow_table()

        samples = timed_repeats(once, repeats=repeats, warmups=warmups)
        con.close()
        out["duckdb"] = {
            "median_s": median(samples),
            "samples_s": samples,
            "note": "DuckDB integer overflow is not Spark ANSI. Not a verdict.",
        }
    except Exception as exc:
        out["duckdb"] = {"skipped": str(exc)}
    try:
        from rattle_spark.demo import make_spark, register_spark_table, generate_batch

        spark = make_spark()
        batch = generate_batch(query, min(nrows, 20_000) if nrows > 20_000 else nrows)
        register_spark_table(spark, batch, query.table)
        spark.table(query.table).cache()
        spark.sql(f"SELECT COUNT(*) FROM {query.table}").collect()

        def once():
            spark.sql(query.spark_sql).toArrow()

        samples = timed_repeats(once, repeats=max(2, repeats // 2), warmups=1)
        spark.stop()
        out["pyspark"] = {
            "median_s": median(samples),
            "samples_s": samples,
            "nrows_timed": batch.values[0].shape[0] if hasattr(batch.values[0], "shape") else min(nrows, 20_000),
            "note": "Spark toArrow() includes JVM exec + IPC, not a C-ABI kernel.",
        }
    except Exception as exc:
        out["pyspark"] = {"skipped": str(exc)}
    return out


def format_table(reports: list[dict[str, Any]]) -> str:
    lines = [
        "Phase 3 verified-executable breakdown",
        "Times are never lumped. Verified claims require a live rattle verdict.",
        "",
        f"{'query':<24} {'rows':>10} {'C fileio ms':>12} {'proxy E ms':>12} {'PIE worker':>12} {'PIE oneshot':>12} {'verify s':>10}",
        "-" * 96,
    ]
    for report in reports:
        c_ms = (report.get("c_o3_native") or {}).get("fileio_median_s")
        proxy = report.get("llvm_o3_proxy") or {}
        proxy_e = proxy.get("llvm_proxy_E_prim_never") or {}
        verified = (report.get("verified_pie") or {}).get("E") or {}
        cached = verified.get("cached_execution") or {}
        def fmt(v, scale=1000.0):
            if v is None:
                return "pending"
            return f"{v * scale:.3f}"
        lines.append(
            f"{report['query']:<24} {report['nrows']:>10,} "
            f"{fmt(c_ms):>12} "
            f"{fmt(proxy_e.get('oneshot_median_s')):>12} "
            f"{fmt(cached.get('persistent_worker_median_s')):>12} "
            f"{fmt(cached.get('oneshot_fork_exec_median_s')):>12} "
            f"{fmt(verified.get('verify_seconds'), 1):>10}"
        )
    lines.append("")
    lines.append(
        "proxy E = rustc -O3 of generated Variant E (NOT a verdict). "
        "PIE columns are empty/pending unless rattle verdict ran on this machine."
    )
    return "\n".join(lines)


def write_report(reports: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    serializable = json.loads(json.dumps(reports, default=str))
    json_path = out_dir / "phase3_verified_bench.json"
    json_path.write_text(json.dumps(serializable, indent=2))
    table = format_table(reports)
    md_path = out_dir / "phase3_verified_bench.md"
    md_path.write_text(table + "\n")
    return json_path, md_path
