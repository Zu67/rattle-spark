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
- Variant E here is the **8-row `eval_tile8` tile** called from a ctypes `.so` wrapper that gathers 8 lanes into stack arrays per chunk. Variant A is a scalar `eval_row` loop that LLVM `-O3` can auto-vectorize. On this 4-core AVX-512 VM, A often **beats** E on simple INT32 queries; E is closer to (or slightly ahead of) A/C on the INT64 CASE. That is a measurement, not a slogan.
- `g1_int64_case_or_not` Variant E **static-PIE** `rattle theorem` hit the frozen compiler's `grind` limit. The unproved-so `.so` still ran and matched Spark. Variant A of the same query **did** prove (`rattle verdict -O3`).

## 4-way breakdown

Compilation, verification, data movement, and cached kernel execution are recorded as four separate numbers. They are never added into one 'runtime'.

### `int32_ansi_add`

`SELECT a + b AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1]|out[out=arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1)]`
- Compile Variant E `.so`: 340.567 ms
- Compile Variant A `.so`: 320.437 ms
- Compile C `-O3 -march=native`: 73.176 ms
- Verify E (`theorem`+`verdict -O3`): 9.097 s
- Verify A (`theorem`+`verdict -O3`): 5.057 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.200 | 501.13 | 0.135 | 0.157 | 64.215 | 1.634 | 0.099 | 126.8% | 0.68x | 321.80x | 8.19x | 0.50x | 0.582 |
| 1,000,000 | 2.037 | 490.94 | 1.395 | 1.624 | 91.920 | 2.099 | 1.141 | 125.4% | 0.68x | 45.13x | 1.03x | 0.56x | 0.416 |
| 10,000,000 | 24.848 | 402.45 | 16.917 | 19.531 | 444.324 | 12.268 | 13.251 | 127.2% | 0.68x | 17.88x | 0.49x | 0.53x | 1.914 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `ext06_sub_add`

`SELECT row_id - (growth + 1) AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[row_id:int32:1,growth:int32:1]|out[out=arith:sub:ansi(col:0:row_id:int32:1,arith:add:ansi(col:1:growth:int32:1,lit:int32:1:0))]`
- Compile Variant E `.so`: 346.451 ms
- Compile Variant A `.so`: 408.068 ms
- Compile C `-O3 -march=native`: 84.369 ms
- Verify E (`theorem`+`verdict -O3`): 7.794 s
- Verify A (`theorem`+`verdict -O3`): 5.274 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.264 | 379.15 | 0.150 | 0.168 | 26.405 | 1.866 | 0.171 | 156.5% | 0.57x | 100.11x | 7.07x | 0.65x | 0.149 |
| 1,000,000 | 2.671 | 374.33 | 1.598 | 1.811 | 82.825 | 2.608 | 1.499 | 147.5% | 0.60x | 31.00x | 0.98x | 0.56x | 0.310 |
| 10,000,000 | 31.079 | 321.76 | 19.069 | 20.720 | 436.737 | 17.637 | 18.616 | 150.0% | 0.61x | 14.05x | 0.57x | 0.60x | 1.677 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_case_gt100`

`SELECT CASE WHEN a > 100 THEN a + b ELSE a - b END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1]|out[out=case:int32:when(cmp:gt(col:0:a:int32:1,lit:int32:100:0)=>arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1))`
- Compile Variant E `.so`: 329.610 ms
- Compile Variant A `.so`: 333.272 ms
- Compile C `-O3 -march=native`: 77.983 ms
- Verify E (`theorem`+`verdict -O3`): 8.312 s
- Verify A (`theorem`+`verdict -O3`): 5.010 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.401 | 249.40 | 0.197 | 0.234 | 23.915 | 2.061 | 0.415 | 171.6% | 0.49x | 59.64x | 5.14x | 1.03x | 0.129 |
| 1,000,000 | 4.075 | 245.40 | 1.898 | 2.323 | 78.986 | 3.620 | 4.244 | 175.4% | 0.47x | 19.38x | 0.89x | 1.04x | 0.306 |
| 10,000,000 | 44.866 | 222.88 | 22.268 | 26.247 | 398.056 | 24.653 | 46.294 | 170.9% | 0.50x | 8.87x | 0.55x | 1.03x | 1.816 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_five_col_compound`

`SELECT CASE WHEN (a + b) < c AND d = e THEN a * 3 ELSE b - a END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int32:1,b:int32:1,c:int32:1,d:int32:1,e:int32:1]|out[out=case:int32:when(and(cmp:lt(arith:add:ansi(col:0:a:int32:1,col:1:b:int32:1),`
- Compile Variant E `.so`: 336.268 ms
- Compile Variant A `.so`: 326.278 ms
- Compile C `-O3 -march=native`: 78.157 ms
- Verify E (`theorem`+`verdict -O3`): 11.880 s
- Verify A (`theorem`+`verdict -O3`): 5.521 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.621 | 160.92 | 0.548 | 0.555 | 24.973 | 2.568 | 0.563 | 112.1% | 0.88x | 40.19x | 4.13x | 0.91x | 0.201 |
| 1,000,000 | 6.842 | 146.15 | 5.582 | 5.840 | 84.734 | 5.996 | 4.819 | 117.2% | 0.82x | 12.38x | 0.88x | 0.70x | 0.584 |
| 10,000,000 | 70.399 | 142.05 | 61.624 | 63.099 | 426.438 | 30.424 | 74.770 | 111.6% | 0.88x | 6.06x | 0.43x | 1.06x | 3.781 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

### `g1_int64_case_or_not`

`SELECT CASE WHEN NOT (a = b OR c < d) THEN a + c ELSE b - d END AS out FROM t`

- IR: `rattle-spark-ir/1|ansi|in[a:int64:1,b:int64:1,c:int64:1,d:int64:1]|out[out=case:int64:when(and(not(cmp:eq(col:0:a:int64:1,col:1:b:int64:1)),cmp:ge(col:2:c:int64`
- Compile Variant E `.so`: 353.466 ms
- Compile Variant A `.so`: 344.784 ms
- Compile C `-O3 -march=native`: 108.038 ms
- Verify E (`theorem`+`verdict -O3`): 0.0 µs — **FAILED** (frozen compiler grind limit; `.so` still executed, labeled unproved-so)
- Verify A (`theorem`+`verdict -O3`): 5.439 s

| rows | E ms | E M/s | A ms | C ms | Spark mem ms | DuckDB ms | PyArrow ms | E/C % | E vs A | E vs Spark | E vs DuckDB | E vs PyArrow | move s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100,000 | 0.537 | 186.38 | 0.599 | 0.689 | 35.593 | 3.021 | 1.059 | 77.9% | 1.12x | 66.34x | 5.63x | 1.97x | 0.295 |
| 1,000,000 | 5.464 | 183.02 | 6.147 | 6.952 | 98.605 | 4.465 | 9.828 | 78.6% | 1.13x | 18.05x | 0.82x | 1.80x | 0.649 |
| 10,000,000 | 67.416 | 148.33 | 73.465 | 81.114 | 521.221 | 33.959 | 156.122 | 83.1% | 1.09x | 7.73x | 0.50x | 2.32x | 4.130 |

Data-movement column is Spark/Arrow/NumPy table materialization, never lumped into cached kernel time.
Parity vs Spark (last size): variant_e=OK, variant_a=OK, c_o3=OK, duckdb=OK, pyarrow=OK

## How to reproduce

```
export RATTLE_ROOT=/tmp/rattle/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
# optional: RATTLE_PROOF_EXECROOT=<bazel execroot/_main> if logic.hashes must cover call_table
PYTHONPATH=. python3 benchmarks/g1b_breakdown_bench.py
```

The compiler remains frozen. This report is generated by `benchmarks/g1b_breakdown_bench.py` on the machine that ran it.

