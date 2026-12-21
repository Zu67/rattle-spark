# G1-B breakdown benchmark report

Measured on this VM against the **frozen** compiler at `be79c9e533ca0bd8a7e554677a1157c10d88a82d`. No compiler/lowering/proof files were modified.

## Hardware and versions

- CPU: Intel(R) Xeon(R) Processor
- SIMD flags: sse4_2, avx, avx2, avx512f, avx512dq, avx512ifma, avx512cd, avx512bw, avx512vl, avx_vnni, avx512_bf16, avx512vbmi, avx512_vbmi2, avx512_vnni, avx512_bitalg, avx512_vpopcntdq, avx512_fp16
- CPUs: 4
- RAM: 15Gi total, 14Gi available
- Python: 3.12.3
- PySpark: 4.0.1
- DuckDB: 2.0.1
- PyArrow: 26.0.1
- NumPy: 2.5.5
- C compiler: Ubuntu clang version 18.1.3 (1ubuntu1)
- Rattle pin: `3237c1496bb7566637d2bacf51c67d8c984d4e56`
- rattle_simd_lib pin: `481730969a399ec31a7795ecdb02866b8e410abc`
- Frozen compiler SHA: `be79c9e533ca0bd8a7e554677a1157c10d88a82d`

## Proof boundary (read this first)

- **Proved artifact:** static-PIE produced by `rattle verdict -O3` (contracts on `eval_row` / `run_batch` / `eval_tile8`). Times below as **formal verification**.
- **In-process ABI:** `rattle link --unproved --image` `.so` loaded with ctypes, labeled **`unproved-so`**. This is **not** a `rattle verdict`. Cached execution times are this path, apples-to-apples with the C `.so`.
- PyArrow integer add/sub/mul **wrap**; Spark ANSI **fails** on overflow. Datasets here stay in-range so values still match. DuckDB integer overflow is also not Spark ANSI.

## How to read the table (zero hype)

- **E/C %** is Variant E **time as a percent of** `clang -O3 -march=native` time (100% = tied; **lower is faster**; 127% means E took 1.27× as long as C).
- **E vs X** is `time(X) / time(E)` (higher means E is faster than X).
- Cached kernel times are **pure `rattle_run_buffers` / `run_batch`** on pre-loaded NumPy buffers (allocation is outside the timer). Spark numbers are `toArrow()` on a cached DataFrame (JVM exec + IPC), not a C-ABI kernel.
- The C baseline is a **fair** `clang -O3 -march=native` kernel (F-076): `restrict`-hoisted pointers, 8-row chunks, whole-byte validity stores, deferred overflow, branchless CASE/NULL masks. Variant E is an 8-row `eval_tile8` tile behind a ctypes `.so` that gathers lanes into stack arrays and calls non-inlined `v_*` helpers from `rattle_simd_lib`. If fair C is faster than E, that is expected: auto-vectorized C vs tile gather/scatter + an unproved-so ABI wrapper. Do not read E/C % as 'SIMD beat C' unless the number is actually below 100%.
- Variant A is a scalar `eval_row` loop that LLVM `-O3` can auto-vectorize. On this 4-core AVX-512 VM A often tracks fair C; E is the tile ABI, not a drop-in replacement for that loop.
- `g1_int64_case_or_not` Variant E **static-PIE** `rattle theorem` hit the frozen compiler's `grind` limit. The unproved-so `.so` still ran and matched Spark. Variant A of the same query **did** prove (`rattle verdict -O3`).

## 4-way breakdown

Compilation, verification, data movement, and cached kernel execution are recorded as four separate numbers. They are never added into one 'runtime'.

### `int32_ansi_add`

`SELECT a + b AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1]|out[out=arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1)]`
- Compile Variant E `.so`: 368.412 ms
- Compile Variant A `.so`: 319.743 ms
- Compile C `-O3 -march=native`: 80.783 ms
- Verify E (`theorem`+`verdict -O3`): 9.097 s
- Verify A (`theorem`+`verdict -O3`): 5.057 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.198 | 505.15 | 0.136 | 0.102 | 57.460 | 1.748 | 0.093 | 195.0% | 0.69x | 290.26x | 8.83x | 0.47x | 0.595 |
| 1,000,000 | 2.236 | 447.27 | 1.390 | 1.113 | 117.103 | 2.207 | 1.076 | 200.8% | 0.62x | 52.38x | 0.99x | 0.48x | 0.494 |
| 10,000,000 | 24.692 | 404.99 | 17.744 | 15.045 | 462.755 | 13.478 | 14.491 | 164.1% | 0.72x | 18.74x | 0.55x | 0.59x | 2.059 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `ext06_sub_add`

`SELECT row_id - (growth + 1) AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[row_id:int32:1,growth:int32:1]|out[out=arith:sub:ansi(col:0:row_id:int32:1,arith:add:ansi(col:1:growth:int32:1,lit:int32:1:0))]`
- Compile Variant E `.so`: 330.927 ms
- Compile Variant A `.so`: 326.061 ms
- Compile C `-O3 -march=native`: 111.421 ms
- Verify E (`theorem`+`verdict -O3`): 7.794 s
- Verify A (`theorem`+`verdict -O3`): 5.274 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.261 | 382.99 | 0.151 | 0.120 | 26.808 | 1.827 | 0.158 | 218.3% | 0.58x | 102.67x | 7.00x | 0.60x | 0.144 |
| 1,000,000 | 2.746 | 364.16 | 1.539 | 1.225 | 80.514 | 2.643 | 1.486 | 224.3% | 0.56x | 29.32x | 0.96x | 0.54x | 0.297 |
| 10,000,000 | 31.107 | 321.47 | 19.191 | 16.533 | 408.068 | 17.105 | 18.894 | 188.1% | 0.62x | 13.12x | 0.55x | 0.61x | 1.699 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_case_gt100`

`SELECT CASE WHEN a > 100 THEN a + b ELSE a - b END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1]|out[out=case:int32:when(cmp:gt(col:0:a:int32:1,lit:int32:100:0)=>arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1))`
- Compile Variant E `.so`: 326.566 ms
- Compile Variant A `.so`: 326.505 ms
- Compile C `-O3 -march=native`: 103.816 ms
- Verify E (`theorem`+`verdict -O3`): 8.312 s
- Verify A (`theorem`+`verdict -O3`): 5.010 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.404 | 247.24 | 0.193 | 0.196 | 25.356 | 2.124 | 0.444 | 206.0% | 0.48x | 62.69x | 5.25x | 1.10x | 0.141 |
| 1,000,000 | 4.056 | 246.56 | 1.875 | 2.007 | 90.050 | 3.775 | 4.129 | 202.0% | 0.46x | 22.20x | 0.93x | 1.02x | 0.310 |
| 10,000,000 | 45.328 | 220.62 | 23.644 | 24.406 | 408.811 | 25.476 | 49.710 | 185.7% | 0.52x | 9.02x | 0.56x | 1.10x | 1.822 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_five_col_compound`

`SELECT CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1,c:int32:1,d:int32:1,e:int32:1]|out[out=case:int32:when(and(cmp:lt(arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1),`
- Compile Variant E `.so`: 339.176 ms
- Compile Variant A `.so`: 371.237 ms
- Compile C `-O3 -march=native`: 88.614 ms
- Verify E (`theorem`+`verdict -O3`): 11.880 s
- Verify A (`theorem`+`verdict -O3`): 5.521 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.611 | 163.64 | 0.541 | 0.384 | 30.794 | 2.599 | 0.629 | 159.0% | 0.89x | 50.39x | 4.25x | 1.03x | 0.219 |
| 1,000,000 | 6.175 | 161.95 | 5.616 | 3.864 | 110.159 | 4.288 | 4.843 | 159.8% | 0.91x | 17.84x | 0.69x | 0.78x | 0.647 |
| 10,000,000 | 66.888 | 149.50 | 60.715 | 43.701 | 474.233 | 30.392 | 68.358 | 153.1% | 0.91x | 7.09x | 0.45x | 1.02x | 3.983 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_int64_case_or_not`

`SELECT CASE WHEN NOT (a = b OR c < d) THEN a + c ELSE b - d END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int64:1,b:int64:1,c:int64:1,d:int64:1]|out[out=case:int64:when(and(not(cmp:eq(col:0:a:int64:1,col:1:b:int64:1)),cmp:ge(col:2:c:int64`
- Compile Variant E `.so`: 353.675 ms
- Compile Variant A `.so`: 344.480 ms
- Compile C `-O3 -march=native`: 125.078 ms
- Verify E (`theorem`+`verdict -O3`): 0.0 µs — **FAILED** (frozen compiler grind limit; `.so` still executed, labeled unproved-so)
- Verify A (`theorem`+`verdict -O3`): 5.439 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.543 | 184.18 | 0.604 | 0.450 | 40.850 | 3.190 | 1.040 | 120.7% | 1.11x | 75.24x | 5.87x | 1.91x | 0.256 |
| 1,000,000 | 5.488 | 182.20 | 5.992 | 4.514 | 114.023 | 4.711 | 9.685 | 121.6% | 1.09x | 20.78x | 0.86x | 1.76x | 0.636 |
| 10,000,000 | 70.004 | 142.85 | 75.210 | 60.199 | 498.458 | 36.915 | 163.437 | 116.3% | 1.07x | 7.12x | 0.53x | 2.33x | 4.173 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

## How to reproduce

```
export RATTLE_ROOT=/tmp/rattle/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
# optional: RATTLE_PROOF_EXECROOT=<bazel execroot/_main> if logic.hashes must cover call_table
PYTHONPATH=. python3 benchmarks/g1b_breakdown_bench.py --out benchmarks
```

The compiler remains frozen. This report is generated by `benchmarks/g1b_breakdown_bench.py` on the machine that ran it.

