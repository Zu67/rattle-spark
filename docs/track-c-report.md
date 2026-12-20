# Track C report

All numbers below come from this VM. The in-process `.so` path is
`rattle bodies` + `rattle object -O3 --whole-program` +
`rattle link --unproved --image`. It is not an end-to-end `rattle verdict`.
The proved path is a static-PIE produced by `rattle verdict -O3`.

## What works

A `FixtureCache` writes an `RSK1` batch once per dataset (name, schema, row
count, codec version, and a content hash of the column values) and reuses
the bytes on later CLI and test runs. The 200,000-row CASE input is therefore
not re-serialized in Python every time.

`generate_library` emits a C-ABI shared library that exports
`rattle_run_buffers`. The same `eval_row` body as the static-PIE is compiled
without contracts, and the library has no `main`. `compile_library` writes
the crate's bodies, then `rattle object -O3 --whole-program` against the
std `.rtb` artifacts, then `rattle link --unproved --image`.
`compile_library(..., proved=True)` is rejected. Python ctypes
(`ArrowHarness`) passes LSB-first validity bitmaps and typed value pointers,
including NumPy/Arrow buffer addresses, so compute runs on memory buffers
without encoding `RSK1` or decoding `RSO1`. Output is a zero-copy
`pyarrow.Array.from_buffers` / NumPy view (F-029); the Python `values` list
is lazy. Non-zero PyArrow `column.offset`
is materialized to offset 0. Empty batches (`nrows == 0`) return without a
native call. `run_numpy` rejects unequal input lengths and mismatched
dtypes. `run_arrow_table` rejects mismatched `column.type` and short or
misaligned buffers. `validity_from_mask` packs LSB-first bitmaps with
`np.packbits(bitorder="little")`.

Edge-case differential tests on that harness matched the reference evaluator
for INT32/INT64 negatives and `MIN`/`MAX`, NULL validity bits, three-valued
AND/OR, ANSI overflow (`Err`/status 1), and legacy wrapping. Sliced Arrow
columns at offsets 1, 7, 8, and 9 with mixed nulls match a materialized
zero-offset copy.

The generated static-PIE still carries `eval_row` and `run_batch` contracts.
`rattle-run --proved --release` (`rattle verdict -O3`) accepted the INT32 ANSI
add kernel as a static-PIE ELF in 6.35 s and added `[1, None, 2] + [3, 4, 5]`
to `[4, None, 7]`.

## What was measured

Unit tests: fixture cache, ABI codegen, proof-boundary labels, evaluator,
optimizer, and the in-process harness edge cases. Spark differential tests
were not re-run here.

200,000-row CASE kernel, 5 compute repeats after one warmup, same VM.
The NumPy validity bitmap is packed with `np.packbits(..., bitorder="little")`
so every valid bit is kept (the previous fancy-index pack kept only the last
bit per byte and silently marked ~87.5% of rows NULL). The real CASE mask is
~11% NULL (`i % 17 == 0` / `i % 19 == 0`):

| Path | Median | Artifact | Proved? |
|---|---|---|---|
| Python `encode_input` (first build) | 0.0762 s | `RSK1` bytes | n/a |
| Fixture cache reuse | 0.00024 s | cached `RSK1` | n/a |
| In-process ctypes compute (`-O3 --whole-program`) | 0.000798 s (0.798 ms) | `.so` | no (`unproved-so`) |
| Unproved static-PIE file kernel | 0.00591 s | static-PIE | no (`rattle build --unproved`) |
| INT32 ANSI add `rattle verdict -O3` | 6.35 s compile | static-PIE | yes |

The in-process number is the `rattle_run_buffers` call on already-materialized
NumPy buffers. It does not include Python list construction, `RSK1` encode, or
`RSO1` decode. Fixture reuse is a disk read of the cached batch. Whole-program
O3 with the real ~11% NULL mask is 0.798 ms. An earlier 0.314 ms figure used
the broken bitmap and is not a valid CASE timing.

F-029 (this VM, seed `12345`, interleaved `run_arrow` / `run_numpy`, CASE
mask). End-to-end includes the zero-copy Arrow/NumPy wrap and does **not**
materialize a Python `values` list. The `.so` remains `unproved-so`.

| Path | 200k before | 200k after | 1M after |
|---|---|---|---|
| Python `unpack_values` loop | 32.4 ms | 40.0 ms (oracle only) | 205.5 ms (oracle only) |
| `run_numpy` end-to-end | 41.7 ms | **0.877 ms** | **4.11 ms** |
| `run_arrow` end-to-end | 34.3 ms | **1.05 ms** | **5.05 ms** |
| Native `rattle_run_buffers` | 0.838 ms | 0.769 ms | 3.87 ms |

The ~32–42 ms Python unpack tax is off the timed path. Remaining e2e cost is
the kernel plus `from_buffers` / pointer setup. See
`docs/c-abi-proof-bridge.md` and `experiments/f029/timings.json`.

The `.so` compile of the CASE library took 0.342 s. That library was not
passed to `rattle verdict`.

## What was formally established

Assurance is not uniform.

- INT32 ANSI add static-PIE: end-to-end `rattle verdict -O3` on this VM. The
  output is a static-PIE ELF. This is the same proved path Milestone 1 used.
  Track C did not change `run_batch` contracts.
- In-process `.so`: differentially tested against the reference evaluator.
  Linked with `--unproved`. `rattle_proof_boundary()` returns 0. Cache metadata
  stores `"proved": false` and `verdict=unproved-so`. This is not a Rattle
  verdict.
- Fixtures and the Python harness: outside the Rattle proof.

## What failed

- `rattle verdict` is still not claimed on `--unproved` `.so` binaries. The
  Phase Zero refusal stands: `rattle verdict --image` rejects exported C
  functions because foreign callers are not held to `requires`.
- The 200k timing still uses NumPy buffers (the same pointer ABI Arrow would
  pass for INT32 value and validity buffers). Sliced Arrow offsets were
  checked in unit tests, not in the 200k loop.
- The original “821 ms” figure is not what this VM measured for 200k
  `encode_input` (0.077 s with `array.array`). The tax that Track C removes
  from compute timings is still the Python `RSK1`/`RSO1` round trip; it is no
  longer on the in-process critical path.

## What remains unproven

- That ctypes/`ArrowHarness` preserves the bytes `eval_row` would compute for
  every supported expression. The tested kernels matched the reference
  evaluator. That is a test, not a verdict.
- That Spark extraction or optimizer rewrites match Spark SQL. Unchanged from
  Milestone 1.
- That `main`'s file I/O matches `run_batch` on the proved static-PIE.
- Any claim that `rattle verdict` accepted a shared library.

## What the next highest-value experiment is

F-029 skipped the Python `unpack_values` decode on the unproved `.so` by
returning zero-copy Arrow/NumPy views. The remaining host-side gap is the
Arrow C Data Interface struct itself and sliced-offset materialization.
On the proved static-PIE, keep removing per-row work inside `run_batch`.
Do not feed the `.so` to `rattle verdict` unless Rattle starts accepting
exported C functions. The later persistent verified worker / C-ABI proof
bridge is outlined in `docs/c-abi-proof-bridge.md`.
