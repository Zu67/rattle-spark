# Zero-copy C-ABI decode and the verification boundary

The in-process Arrow/NumPy harness is still `rattle link --unproved --image`.
A successful `rattle_run_buffers` call is not a `rattle verdict`. This note
records the F-029 decode change and the path that would close the proof
boundary later, without mixing those labels.

## What F-029 changed

On 200k CASE rows the native kernel is ~0.8 ms. The previous Python
`unpack_values` loop turned the output buffers into a list of Python objects
and added ~32–37 ms. That decode was outside the kernel and outside any
Rattle contract.

`ArrowHarness.run_numpy` and `run_arrow` / `run_arrow_table` now return
zero-copy views:

- INT32/INT64: `pyarrow.Array.from_buffers(...)` and a NumPy view of the
  same value buffer (`np.frombuffer` / `ndarray` slice).
- BOOL: one `np.packbits(..., bitorder="little")` because the C-ABI stores
  one byte per bool and Arrow stores one bit.
- Validity stays LSB-first. `values` (a Python list) is lazy and is not on
  the timed hot path.

F-030 / EXT-02 checks are unchanged: strict `column.type`, buffer extent and
alignment, strict `run_numpy` dtypes, `validity_from_mask(..., bitorder="little")`,
and `FixtureCache` builder-only content digests.

## Why the `.so` stays `--unproved`

`rattle verdict --image` refuses exported `extern "C"` functions: a foreign
caller is not held to `requires`. Crate-level `contracts` / `theorem` /
`typing` on a library are not an end-to-end verdict for `kernel.so`.
`compile_library(..., proved=True)` remains rejected. Cache metadata keeps
`proved=false` and `verdict=unproved-so`.

## Persistent verified worker (later)

The proved artifact is still a static-PIE from `rattle verdict -O3`, with
contracts on `eval_row` and `run_batch`. `main` owns the process. To keep
that verdict while serving Arrow buffers:

1. Keep a long-lived static-PIE worker. Do not export C functions.
2. Exchange columnar batches over a framed protocol the worker's `main`
   reads and writes (file, `pread`/`pwrite`, or a later verified memory
   map). Arrow C Data Interface pointers stay in the host until copied or
   mapped into that protocol.
3. The worker validates length, type, alignment, and bitmap extent before
   `run_batch`. Those checks become `requires` on the proved entry, not
   Python ctypes preconditions.
4. Output is written into caller-owned buffers the same way: the worker
   fills validity + values; the host wraps them with `from_buffers`.

Rattle currently has no `mmap`, so a verified worker cannot yet attach
foreign Arrow buffers in place. File-backed or explicit copy-in/copy-out is
the honest bridge until that changes.

## C-ABI proof bridge (later)

A future Rattle that accepts `rattle verdict --image` under a boundary
wrapper could prove the `.so` if:

- the export's `requires` states non-null pointers, `nrows`, item size,
  validity byte length `(nrows + 7) / 8`, and alignment;
- the host is generated or checked to satisfy those requires;
- the verdict is recorded on that image, not inferred from ctypes tests.

Until Rattle actually accepts that image, keep the label `unproved-so`.
Do not treat zero-copy Python views, differential tests, or a fast median
as a verdict.

## What to measure next

- Unproved `.so`: kernel time plus zero-copy wrap, not Python `tolist()`.
- Proved static-PIE: keep removing per-row work inside `run_batch`.
- Do not feed the `.so` to `rattle verdict`.
