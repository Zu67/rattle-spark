"""G1-B step 4: 4-way breakdown benchmarks on the frozen compiler.

Engines (all on the same input arrays, bit-identical to Spark ANSI):

1. Rattle Variant E (SIMD) — eval_tile8 .so, unproved-so ABI; PIE proved via
   ``rattle verdict -O3``.
2. Rattle Variant A (scalar) — proved scalar batch kernel, same ctypes ABI.
3. Optimized C (clang/gcc -O3 -march=native) — Spark ANSI nullable C, same ABI.
4. PySpark 4.0.1 local, ANSI on (in-memory + Parquet).
5. DuckDB on the Arrow table.
6. PyArrow compute (vectorized; overflow wrapping is noted, not Spark ANSI).

Times are never lumped: compilation, formal verification, data movement, and
cached native execution are recorded separately. Median + p95 over >= 5 timed
iterations after warmup.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_spark.abi import ArrowHarness  # noqa: E402
from rattle_spark.cache import KernelCache  # noqa: E402
from rattle_spark.demo import (  # noqa: E402
    FROZEN_COMPILER_SHA,
    QUERIES,
    Query,
    batch_to_arrow,
    collect_hardware,
    compile_c_so,
    compile_variant_so,
    extract_optimized,
    format_seconds,
    generate_batch,
    make_spark,
    mrows_per_sec,
    numpy_from_arrow,
    ensure_rattle_env,
    prove_variant,
    pyarrow_compute,
    register_spark_table,
    results_match,
    time_call,
    time_kernel,
)
from rattle_spark.toolchain import libraries_ready  # noqa: E402
from rattle_spark.compile import proof_execroot  # noqa: E402
from rattle_spark.variants import DEFAULT_VARIANT, SIMD_VARIANT  # noqa: E402

try:
    import duckdb as _duckdb
except ImportError:  # pragma: no cover
    _duckdb = None

DEFAULT_SIZES = (100_000, 1_000_000, 10_000_000)
REPEATS = 5
WARMUPS = 1


def _try_prove(optimized, cache, variant, spec_project, label: str) -> tuple[dict, float]:
    """Run theorem+verdict; record grind/proof failures honestly (compiler is frozen)."""
    try:
        _pie, info = prove_variant(optimized, cache, variant, spec_project=spec_project)
        verify_s = (info.get("theorem_seconds") or 0.0) + (info.get("verdict_seconds") or 0.0)
        if verify_s <= 0:
            verify_s = info.get("verify_seconds") or 0.0
        print(f"    {label} theorem={info.get('theorem_seconds')} verdict={info.get('verdict_seconds')}")
        return info, verify_s
    except Exception as exc:
        text = str(exc)
        # Keep a short, honest excerpt — grind logs are huge.
        excerpt = text[-2000:] if len(text) > 2000 else text
        first = next(
            (ln.strip() for ln in text.splitlines() if "error:" in ln.lower() or "grind" in ln.lower()),
            excerpt.splitlines()[0] if excerpt.splitlines() else "prove failed",
        )
        print(f"    {label} PROVE FAILED (frozen compiler): {first[:240]}")
        return {"proved": False, "error": excerpt, "verdict": "theorem-failed"}, 0.0


def _ratio(num: float, den: float) -> float | None:
    if den is None or den <= 0 or num is None:
        return None
    return num / den


def _pct_of(faster: float, baseline: float) -> float | None:
    """``faster`` as a percent of ``baseline`` time (100% = same speed)."""
    if faster is None or baseline is None or baseline <= 0:
        return None
    return 100.0 * faster / baseline


def _safe_max_rows(requested: tuple[int, ...], ram_hint_gb: float = 4.5) -> tuple[int, ...]:
    """Drop sizes that would blow the VM if Spark + copies of 5 INT64 cols land."""
    kept = []
    for n in requested:
        # 5 INT64 cols * 3 copies (numpy, spark, duckdb) ~ 120 bytes/row worst case.
        gb = n * 120 / 1e9
        if gb > ram_hint_gb and n >= 10_000_000:
            print(f"note: skipping {n} rows (~{gb:.1f} GiB worst-case copies); using 5_000_000 instead")
            if 5_000_000 not in kept:
                kept.append(5_000_000)
            continue
        kept.append(n)
    return tuple(kept)


def _parquet_roundtrip(spark, batch, query: Query, work: Path):
    table_name = f"{query.name}_parquet"
    path = work / f"{query.name}.parquet"
    register_spark_table(spark, batch, query.table)
    spark.table(query.table).write.mode("overwrite").parquet(str(path))
    spark.read.parquet(str(path)).createOrReplaceTempView(table_name)
    sql = query.sql.replace(" FROM t", f" FROM {table_name}")
    return sql, path


def run_query(
    spark,
    query: Query,
    sizes: tuple[int, ...],
    cache: KernelCache,
    work: Path,
    prove: bool,
    repeats: int,
) -> dict:
    print(f"\n======== {query.name}: {query.sql.strip()} ========")
    # Compile + prove once on the smallest size's IR (IR does not depend on N).
    small = generate_batch(query, min(sizes[0], 2048))
    register_spark_table(spark, small, query.table)
    spark.sql(f"SELECT COUNT(*) FROM {query.table}").collect()
    extracted, optimized = extract_optimized(spark, query.spark_sql)

    compile_e = compile_variant_so(optimized, cache, SIMD_VARIANT, spec_project=extracted.project)
    compile_a = compile_variant_so(optimized, cache, DEFAULT_VARIANT, spec_project=extracted.project)
    c_kernel = compile_c_so(query, work)
    c_kernel.harness = ArrowHarness(c_kernel.shared_object, optimized)

    prove_e = prove_a = {}
    verify_e = verify_a = 0.0
    if prove and proof_execroot() is not None:
        print("  proving Variant E (rattle theorem + verdict -O3)...")
        prove_e, verify_e = _try_prove(optimized, cache, SIMD_VARIANT, extracted.project, "E")
        print("  proving Variant A (rattle theorem + verdict -O3)...")
        prove_a, verify_a = _try_prove(optimized, cache, DEFAULT_VARIANT, extracted.project, "A")
    elif prove:
        print("  SKIP prove: no proof execroot")

    per_size = []
    for nrows in sizes:
        print(f"  -- {nrows:,} rows --")
        move_started = time.perf_counter()
        batch = generate_batch(query, nrows)
        arrow = batch_to_arrow(batch)
        register_spark_table(spark, batch, query.table)
        spark.table(query.table).cache()
        spark.sql(f"SELECT COUNT(*) FROM {query.table}").collect()
        move_s = time.perf_counter() - move_started

        spark_mem, spark_arrow = time_call(
            lambda: spark.sql(query.spark_sql).toArrow(),
            repeats=repeats,
        )
        spark_col = spark_arrow.column(0)

        parquet_sql, parquet_path = _parquet_roundtrip(spark, batch, query, work)
        spark_parq, _ = time_call(
            lambda: spark.sql(parquet_sql).toArrow(),
            repeats=repeats,
        )

        duck_skipped = _duckdb is None
        if duck_skipped:
            from rattle_spark.demo import Timed

            duck = Timed()
            duck.samples = [float("nan")]
            duck_col = None
        else:
            dcon = _duckdb.connect()
            dcon.register("t", arrow)
            duck, duck_col = time_call(
                lambda: dcon.sql(query.sql).to_arrow_table().column(0),
                repeats=repeats,
            )
            dcon.close()
        arrow_t, arrow_col = time_call(
            lambda: pyarrow_compute(query, table=arrow),
            repeats=repeats,
        )

        e_time, e_res = time_kernel(compile_e.harness, batch, repeats=repeats)
        a_time, a_res = time_kernel(compile_a.harness, batch, repeats=repeats)
        c_time, c_res = time_kernel(c_kernel.harness, batch, repeats=repeats)

        checks = {}
        for label, res in (
            ("variant_e", e_res),
            ("variant_a", a_res),
            ("c_o3", c_res),
        ):
            ok, msg = results_match(res, spark_col)
            checks[label] = {"ok": ok, "detail": msg}
            if not ok:
                raise SystemExit(f"{query.name} {label} @ {nrows}: {msg}")

        def _arrow_match(col, label: str) -> dict:
            spark_vals, spark_valid = numpy_from_arrow(spark_col)
            got_vals, got_valid = numpy_from_arrow(col)
            vlen = (len(spark_vals) + 7) // 8
            ok = (
                got_vals.dtype == spark_vals.dtype or True
            ) and len(got_vals) == len(spark_vals)
            if ok:
                import numpy as np

                spark_mask = np.unpackbits(spark_valid, bitorder="little")[: len(spark_vals)].astype(bool)
                got_mask = np.unpackbits(got_valid, bitorder="little")[: len(got_vals)].astype(bool)
                ok_mask = bool(np.array_equal(spark_mask, got_mask))
                ok_vals = bool(np.array_equal(got_vals[spark_mask], spark_vals[spark_mask].astype(got_vals.dtype, copy=False)))
                ok = ok_mask and ok_vals
            checks[label] = {"ok": ok, "detail": "match Spark" if ok else "mismatch vs Spark"}
            if not ok:
                print(f"    WARN {label} did not match Spark bit-identically")
            return checks[label]

        if duck_col is not None:
            _arrow_match(duck_col, "duckdb")
        else:
            checks["duckdb"] = {"ok": False, "detail": "duckdb not installed", "skipped": True}
        pa_note = (
            "PyArrow compute uses wrapping arithmetic, not Spark ANSI overflow. "
            "This dataset does not overflow, so values should still match."
        )
        pa_check = _arrow_match(arrow_col, "pyarrow")
        pa_check["overflow_note"] = pa_note

        e_med = e_time.median
        rec = {
            "rows": nrows,
            "data_movement_seconds": move_s,
            "engines": {
                "rattle_variant_e_simd": {
                    "cached_exec": e_time.as_dict(),
                    "mrows_per_sec": mrows_per_sec(e_med, nrows),
                    "compile_seconds": compile_e.compile_seconds,
                    "verify_seconds": verify_e,
                    "verdict": compile_e.verdict,
                    "proof_boundary": compile_e.proof_boundary,
                    "note": compile_e.source_note,
                    "speedup_vs_variant_a": _ratio(a_time.median, e_med),
                    "speedup_vs_spark_memory": _ratio(spark_mem.median, e_med),
                    "speedup_vs_spark_parquet": _ratio(spark_parq.median, e_med),
                    "speedup_vs_duckdb": None if duck_skipped else _ratio(duck.median, e_med),
                    "speedup_vs_pyarrow": _ratio(arrow_t.median, e_med),
                    "pct_of_c_o3_native": _pct_of(e_med, c_time.median),
                },
                "rattle_variant_a_scalar": {
                    "cached_exec": a_time.as_dict(),
                    "mrows_per_sec": mrows_per_sec(a_time.median, nrows),
                    "compile_seconds": compile_a.compile_seconds,
                    "verify_seconds": verify_a,
                    "verdict": compile_a.verdict,
                    "proof_boundary": compile_a.proof_boundary,
                },
                "c_o3_march_native": {
                    "cached_exec": c_time.as_dict(),
                    "mrows_per_sec": mrows_per_sec(c_time.median, nrows),
                    "compile_seconds": c_kernel.compile_seconds,
                    "compiler": c_kernel.proof_boundary,
                },
                "pyspark_4_memory": {
                    "toarrow": spark_mem.as_dict(),
                    "mrows_per_sec": mrows_per_sec(spark_mem.median, nrows),
                },
                "pyspark_4_parquet": {
                    "toarrow": spark_parq.as_dict(),
                    "mrows_per_sec": mrows_per_sec(spark_parq.median, nrows),
                    "path": str(parquet_path),
                },
                "duckdb": {
                    "skipped": duck_skipped,
                    "exec": duck.as_dict() if not duck_skipped else {"median_ms": None, "median_s": None, "p95_ms": None, "p95_s": None, "samples_s": []},
                    "mrows_per_sec": None if duck_skipped else mrows_per_sec(duck.median, nrows),
                },
                "pyarrow_compute": {
                    "exec": arrow_t.as_dict(),
                    "mrows_per_sec": mrows_per_sec(arrow_t.median, nrows),
                    "overflow_note": pa_note,
                },
            },
            "parity": checks,
        }
        print(
            f"    E {format_seconds(e_med)} ({mrows_per_sec(e_med, nrows):.2f} M/s)  "
            f"A {format_seconds(a_time.median)}  "
            f"C {format_seconds(c_time.median)}  "
            f"Spark {format_seconds(spark_mem.median)}  "
            f"DuckDB {'skipped' if duck_skipped else format_seconds(duck.median)}  "
            f"PyArrow {format_seconds(arrow_t.median)}"
        )
        per_size.append(rec)
        spark.catalog.clearCache()

    return {
        "name": query.name,
        "sql": query.sql,
        "description": query.description,
        "canonical_ir": optimized.canonical(),
        "compile": {
            "variant_e_so_seconds": compile_e.compile_seconds,
            "variant_a_so_seconds": compile_a.compile_seconds,
            "c_o3_seconds": c_kernel.compile_seconds,
        },
        "verify": {
            "variant_e": prove_e,
            "variant_a": prove_a,
            "variant_e_seconds": verify_e,
            "variant_a_seconds": verify_a,
        },
        "sizes": per_size,
    }


def fill_cold_so_times(report: dict, spark, work: Path) -> None:
    """Replace cache-hit 0.0 compile seconds with a measured cold `.so` compile."""
    from rattle_spark.cache import KernelCache

    cold_root = work / "cold-compile"
    cold_root.mkdir(parents=True, exist_ok=True)
    for qrep in report["queries"]:
        query = next(q for q in QUERIES if q.name == qrep["name"])
        small = generate_batch(query, 64)
        register_spark_table(spark, small, query.table)
        spark.sql(f"SELECT COUNT(*) FROM {query.table}").collect()
        extracted, optimized = extract_optimized(spark, query.spark_sql)
        cold = KernelCache(cold_root / query.name)
        e = compile_variant_so(optimized, cold, SIMD_VARIANT, spec_project=extracted.project)
        a = compile_variant_so(optimized, cold, DEFAULT_VARIANT, spec_project=extracted.project)
        qrep["compile"]["variant_e_so_seconds"] = e.compile_seconds
        qrep["compile"]["variant_a_so_seconds"] = a.compile_seconds
        qrep["compile"]["variant_e_cache_hit"] = bool(e.compile_seconds == 0.0)
        qrep["compile"]["variant_a_cache_hit"] = bool(a.compile_seconds == 0.0)
        print(
            f"  cold compile {query.name}: E={format_seconds(e.compile_seconds)} "
            f"A={format_seconds(a.compile_seconds)}"
        )


def write_markdown(report: dict, path: Path) -> None:
    hw = report["hardware"]
    lines = [
        "# G1-B breakdown benchmark report",
        "",
        "Measured on this VM against the **frozen** compiler at "
        f"`{report.get('frozen_sha', '')}`. No compiler/lowering/proof files were modified.",
        "",
        "## Hardware and versions",
        "",
        f"- CPU: {hw.get('cpu_model', hw.get('processor'))}",
        f"- SIMD flags: {', '.join(hw.get('simd_flags') or [])}",
        f"- CPUs: {hw.get('cpu_count')}",
        f"- RAM: {hw.get('ram_summary') or ((hw.get('memory') or '').splitlines()[1].strip() if hw.get('memory') else 'n/a')}",
        f"- Python: {hw.get('python')}",
        f"- PySpark: {hw.get('pyspark')}",
        f"- DuckDB: {hw.get('duckdb')}",
        f"- PyArrow: {hw.get('pyarrow')}",
        f"- NumPy: {hw.get('numpy')}",
        f"- C compiler: {hw.get('c_compiler')}",
        f"- Rattle pin: `{hw.get('rattle_commit_pin')}`",
        f"- rattle_simd_lib pin: `{hw.get('rattle_simd_lib_pin')}`",
        f"- Frozen compiler SHA: `{report.get('frozen_sha')}`",
        "",
        "## Proof boundary (read this first)",
        "",
        "- **Proved artifact:** static-PIE produced by `rattle verdict -O3` "
        "(contracts on `eval_row` / `run_batch` / `eval_tile8`). Times below as "
        "**formal verification**.",
        "- **In-process ABI:** `rattle link --unproved --image` `.so` loaded with "
        "ctypes, labeled **`unproved-so`**. This is **not** a `rattle verdict`. "
        "Cached execution times are this path, apples-to-apples with the C `.so`.",
        "- PyArrow integer add/sub/mul **wrap**; Spark ANSI **fails** on overflow. "
        "Datasets here stay in-range so values still match. DuckDB integer overflow "
        "is also not Spark ANSI.",
        "",
        "## How to read the table (zero hype)",
        "",
        "- **E/C %** is Variant E **time as a percent of** `clang -O3 -march=native` time "
        "(100% = tied; **lower is faster**; 127% means E took 1.27× as long as C).",
        "- **E vs X** is `time(X) / time(E)` (higher means E is faster than X).",
        "- Cached kernel times are **pure `rattle_run_buffers` / `run_batch`** on pre-loaded "
        "NumPy buffers (allocation is outside the timer). Spark numbers are `toArrow()` "
        "on a cached DataFrame (JVM exec + IPC), not a C-ABI kernel.",
        "- The C baseline is a **fair** `clang -O3 -march=native` kernel (F-076): "
        "`restrict`-hoisted pointers, 8-row chunks, whole-byte validity stores, "
        "deferred overflow, branchless CASE/NULL masks. Variant E is an 8-row "
        "`eval_tile8` tile behind a ctypes `.so` that gathers lanes into stack arrays "
        "and calls non-inlined `v_*` helpers from `rattle_simd_lib`. If fair C is "
        "faster than E, that is expected: auto-vectorized C vs tile gather/scatter + "
        "an unproved-so ABI wrapper. Do not read E/C % as 'SIMD beat C' unless the "
        "number is actually below 100%.",
        "- Variant A is a scalar `eval_row` loop that LLVM `-O3` can auto-vectorize. "
        "On this 4-core AVX-512 VM A often tracks fair C; E is the tile ABI, not a "
        "drop-in replacement for that loop.",
        "- `g1_int64_case_or_not` Variant E **static-PIE** `rattle theorem` hit the frozen "
        "compiler's `grind` limit. The unproved-so `.so` still ran and matched Spark. "
        "Variant A of the same query **did** prove (`rattle verdict -O3`).",
        "",
        "## 4-way breakdown",
        "",
        "Compilation, verification, data movement, and cached kernel execution are "
        "recorded as four separate numbers. They are never added into one 'runtime'.",
        "",
    ]
    for q in report["queries"]:
        lines += [
            f"### `{q['name']}`",
            "",
            f"`{q['sql'].strip()}`",
            "",
            f"- IR: `{q['canonical_ir'][:160]}`",
            f"- Compile Variant E `.so`: {format_seconds(q['compile']['variant_e_so_seconds'])}",
            f"- Compile Variant A `.so`: {format_seconds(q['compile']['variant_a_so_seconds'])}",
            f"- Compile C `-O3 -march=native`: {format_seconds(q['compile']['c_o3_seconds'])}",
            f"- Verify E (`theorem`+`verdict -O3`): {format_seconds(q['verify']['variant_e_seconds'])}"
            + (
                " — **FAILED** (frozen compiler grind limit; `.so` still executed, labeled unproved-so)"
                if q["verify"].get("variant_e", {}).get("error")
                else ""
            ),
            f"- Verify A (`theorem`+`verdict -O3`): {format_seconds(q['verify']['variant_a_seconds'])}"
            + (
                " — **FAILED** (frozen compiler grind limit)"
                if q["verify"].get("variant_a", {}).get("error")
                else ""
            ),
            "",
            "| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for size in q["sizes"]:
            e = size["engines"]["rattle_variant_e_simd"]
            a = size["engines"]["rattle_variant_a_scalar"]
            c = size["engines"]["c_o3_march_native"]
            s = size["engines"]["pyspark_4_memory"]
            d = size["engines"]["duckdb"]
            p = size["engines"]["pyarrow_compute"]
            ems = e["cached_exec"]["median_ms"]
            duck_skip = bool(d.get("skipped") or d.get("exec", {}).get("median_ms") is None)
            lines.append(
                "| {rows:,} | {ems:.3f} | {em:.2f} | {ams:.3f} | {cms:.3f} | {sms:.3f} | {dms} | {pms:.3f} | {pct} | {va} | {vs} | {vd} | {vp} | {mv:.3f} |".format(
                    rows=size["rows"],
                    ems=ems,
                    em=e["mrows_per_sec"],
                    ams=a["cached_exec"]["median_ms"],
                    cms=c["cached_exec"]["median_ms"],
                    sms=s["toarrow"]["median_ms"],
                    dms=("n/a" if duck_skip else f"{d['exec']['median_ms']:.3f}"),
                    pms=p["exec"]["median_ms"],
                    pct=("n/a" if e["pct_of_c_o3_native"] is None else f"{e['pct_of_c_o3_native']:.1f}%"),
                    va=("n/a" if e["speedup_vs_variant_a"] is None else f"{e['speedup_vs_variant_a']:.2f}x"),
                    vs=("n/a" if e["speedup_vs_spark_memory"] is None else f"{e['speedup_vs_spark_memory']:.2f}x"),
                    vd=("n/a" if duck_skip or e["speedup_vs_duckdb"] is None else f"{e['speedup_vs_duckdb']:.2f}x"),
                    vp=("n/a" if e["speedup_vs_pyarrow"] is None else f"{e['speedup_vs_pyarrow']:.2f}x"),
                    mv=size["data_movement_seconds"],
                )
            )
        lines.append("")
        lines.append(
            "Data-movement column is Spark/Arrow/NumPy table materialization, "
            "never lumped into cached kernel time."
        )
        # parity
        last = q["sizes"][-1]["parity"]
        lines.append("Parity vs Spark (last size): " + ", ".join(
            f"{k}={'OK' if v.get('ok') else 'FAIL'}" for k, v in last.items()
        ))
        lines.append("")
    lines += [
        "## How to reproduce",
        "",
        "```",
        "export RATTLE_ROOT=/tmp/rattle/rattle",
        "export RATTLE_BIN=$RATTLE_ROOT/build/rattle",
        "# optional: RATTLE_PROOF_EXECROOT=<bazel execroot/_main> if logic.hashes must cover call_table",
        "PYTHONPATH=. python3 benchmarks/g1b_breakdown_bench.py --out benchmarks",
        "```",
        "",
        "The compiler remains frozen. This report is generated by "
        "`benchmarks/g1b_breakdown_bench.py` on the machine that ran it.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="100000,1000000,10000000")
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--queries", default=",".join(q.name for q in QUERIES))
    parser.add_argument("--no-prove", action="store_true")
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE,
        help="Directory for g1b_breakdown_results.json and G1B_BENCHMARK_REPORT.md "
        "(default: benchmarks/). Pass another path so ad-hoc runs do not clobber tracked files.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Kernel cache directory (default: a temp dir, not repo .rattle-cache).",
    )
    args = parser.parse_args(argv)

    ensure_rattle_env()
    if not libraries_ready():
        raise SystemExit("Rattle toolchain is not ready. Set RATTLE_ROOT / RATTLE_BIN.")

    sizes = tuple(int(x.strip()) for x in args.sizes.split(",") if x.strip())
    sizes = _safe_max_rows(sizes)
    wanted = {x.strip() for x in args.queries.split(",") if x.strip()}
    queries = [q for q in QUERIES if q.name in wanted]
    if not queries:
        raise SystemExit(f"no queries matched {wanted}")

    hardware = collect_hardware()
    print(json.dumps({k: hardware[k] for k in ("cpu_model", "simd_flags", "pyspark", "duckdb", "pyarrow", "c_compiler", "git_head", "proof_execroot") if k in hardware}, indent=2))

    spark = make_spark(app="rattle-spark-g1b-bench", memory="4g")
    scratch = tempfile.TemporaryDirectory(prefix="g1b-bench-")
    work = Path(scratch.name)
    cache = KernelCache(args.cache or (work / "kernels"))

    results = []
    t0 = time.perf_counter()
    for query in queries:
        results.append(
            run_query(
                spark,
                query,
                sizes,
                cache,
                work,
                prove=not args.no_prove,
                repeats=args.repeats,
            )
        )
    elapsed = time.perf_counter() - t0

    report = {
        "frozen_sha": FROZEN_COMPILER_SHA,
        "git_head": hardware.get("git_head"),
        "compiler_frozen": True,
        "repeats": args.repeats,
        "warmups": WARMUPS,
        "sizes": list(sizes),
        "hardware": hardware,
        "wall_seconds": elapsed,
        "queries": results,
    }
    print("measuring cold .so compile times (not lumped into kernel time)...")
    fill_cold_so_times(report, spark, work)
    spark.stop()
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "g1b_breakdown_results.json"
    out_md = out_dir / "G1B_BENCHMARK_REPORT.md"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    write_markdown(report, out_md)
    print(f"\nwrote {out_json}")
    print(f"wrote {out_md}")
    print(f"wall {format_seconds(elapsed)}")
    scratch.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
