# Phase 3 prep — bottleneck analysis and low-IPC verified boundary

**Parent:** PR #15 head `a21cc84059056584790f240566d1cd77c9283b05`  
**This VM date:** 2026-12-21  
**Rattle on this VM:** not installed when this section was written. The `skipped-no-rattle` labels below are historical placeholders for that skip path; live `rattle verdict -O3` results are in "Live Linux host results" below.  
**What was measured here:** generated source, `rustc -C opt-level=3 -C target-cpu=native -C lto=fat` LLVM proxy of that source, and `clang -O3 -march=native` C with the same null/overflow contract.

Never read an unproved `.so` time as verified-executable performance. G1-B’s cached kernel table is the ctypes `.so` path (`unproved-so`). This note cites those numbers only as prior in-process ABI context.

## Hardware (this VM)

- CPU: Intel Xeon, 4 cores, AVX2 + AVX-512 (same class as G1-B)
- `clang`: Ubuntu clang 18.1.3
- `rustc`: 1.83.0
- Python: 3.12.3
- Rattle pin (not present here): `3237c1496bb7566637d2bacf51c67d8c984d4e56`

## TCB — what is proved vs what is a thin I/O driver

| Layer | In `rattle verdict -O3`? | Notes |
|---|---|---|
| `eval_row` | yes | `ensures specs.agrees` on frozen pre-opt IR |
| `eval_tile8` | yes (Variant E) | `ensures specs.eval_tile8_post`; LLVM may inline it into `run_batch` (F-066) |
| `run_batch` | yes | `ensures specs.batch_agrees`; **`#[inline(never)]` kept for F-069** |
| codec helpers (`load_i32`, `store_i32`, `read_byte`, …) | yes, as callees of `run_batch` | now `#[inline(always)]` so LLVM can fold them; contracts unchanged |
| `main` one-shot `std::fs::read` / `write` | no (unconfined I/O) | same as Milestone 1 |
| `main --worker <req.fifo> <resp.fifo>` | no (unconfined I/O) | **new**: loop `fs::read` → **`run_batch`** → `fs::write`; `QUIT` ends the loop |
| Python `VerifiedWorker` / encode RSK1 / decode RSO1 | no | host TCB |
| `rattle link --unproved --image` `.so` | **no** | harness **refuses** it |

`verdict` verifies the exact static-PIE that executes: the cache stores `kernel.verdict` next to the binary; `require_verified_pie` hashes the file, checks `file(1)` is not a shared object, and requires that marker. The worker does not export C functions, so `rattle verdict --image` is not involved.

Rattle has `pread64` / `pwrite64` / `memfd_create` / `eventfd` and **no `mmap`** (Phase Zero). The FIFO worker is the mmap-free persistent boundary that stays inside already-typechecked `std::fs::{read,write}`.

```
host (Python, unproved)
  encode Arrow → RSK1
  open req.fifo write  →  static-PIE main --worker   (unconfined)
                            std::fs::read(req)
                            run_batch(&bytes)        ← proved
                            std::fs::write(resp)
  open resp.fifo read
  decode RSO1
```

One-shot `fork/exec` of the same PIE remains available (`<pie> in.rsk1 out.rso1`) for comparison.

## Generated hot loop (Variant E, `a + b`) — source-level

`eval_tile8` itself is small (checked add + select-to-zero). The `run_batch` chunk loop is not:

1. `vec![0u8; 13 + vlen + nrows * 4]` — allocate **and zero** the whole RSO1 buffer.
2. Per 8-row tile, **gather** each column into a stack `[i32; 8]` via eight `load_i32` (each `window4` + `try_from` + `from_le_bytes`), after a `prove!` per lane.
3. `eval_tile8(&mut out_vals, &in_0, mask, &in_1, mask)` then eight `let outN = out_vals[N]` snapshots (proof crate knowns, F-051).
4. Eight `store_i32` of those named locals.
5. Scalar `eval_row` tail for `nrows % 8`.

That gather/scatter is the kernel-side counterpart of G1-B’s “tile ABI vs auto-vectorized C”. C `rattle_run_buffers` (F-076) hoists `restrict` pointers and does `a[i] + b[i]` in place. It never packs RSK1 and never builds `[T; 8]` tiles.

We did **not** delete the per-lane `prove!` or `out0..out7` snapshots: `batch_proofs.py` binds those crate names. Removing them would be a proof-shape change, not a “safe inline”.

## LLVM -O3 proxy objdump (this VM, **not a verdict**)

`rattle_spark.llvm_proxy` strips AnTT `ensures` / `prove!` / Rattle slice ops and compiles with `rustc -O3 -C target-cpu=native -C lto=fat`. SIMD primitives are stubbed two ways:

- `#[inline(never)]` — models Rattle `asm fn` (a named callable, typical for `v_add_i32_checked`)
- `#[inline(always)]` — upper bound if whole-program LTO inlines them

### Hypothesis: `v_*` are inlined into `run_batch` at `-O3`

**Disproved** under the `asm fn` / `inline(never)` model. `objdump -dC` of `int32_ansi_add` Variant E (`prim_never`):

```
<k::run_batch>:
    ...
    call   <u8 as alloc::vec::spec_from_elem::SpecFromElem>::from_elem   ; vec![0u8; n]
    ...
    vmovups 0xd(%rax,%r15,1), %ymm0     ; 32-byte gather of column 0
    vmovups %ymm0, 0xc8(%rsp)           ; copy onto stack tile
    vmovups (%rax,%r12,1), %ymm0        ; gather column 1
    vmovups %ymm0, 0xe8(%rsp)
    vxorps  %xmm0, %xmm0, %xmm0
    vmovups %ymm0, 0x80(%rsp)           ; zero out_vals
    call   <k::rattle_simd_lib::v_add_i32_checked>
    call   <k::rattle_simd_lib::v_select_i32>
```

`eval_tile8` **has no ELF symbol** once `#[inline(always)]` is on it (body sits in `run_batch`). F-069 still sees `run_batch`.

With `#[inline(always)]` on the stubs, those two `callq`s disappear. Real `rattle_simd_lib` is `asm fn` (`vpaddd` + overflow mask); objdump of the **verdict PIE** on a self-hosted Linux runner must confirm `call` vs inlined `vpaddd`. G1-B’s live test already allowed either SIMD mnemonics **or** `callq v_*`.

### Hypothesis: `load_i32` / `store_i32` remain as calls (slice bounds tax)

**Disproved on rustc -O3 after `#[inline(always)]`.** `helpers_called` for `run_batch` does not list `load_i32`, `store_i32`, `read_byte`, or `window4`. LLVM turned the eight consecutive `load_i32` into `vmovups` of 32 bytes. The remaining cost is the **stack tile copy**, not a call per cell.

Without the attribute, Rattle’s per-function contract compilation *might* still emit calls; that is a question for a self-hosted Linux runner. The attribute is proof-preserving (same `ensures`, same `prove!` sites).

### Hypothesis: `vec![0u8; n]` is free

**Disproved.** `run_batch` calls `SpecFromElem::from_elem` (zero-initialized `Vec<u8>`). C file I/O uses `calloc` once; C in-process zeros only the validity bitmap then writes values in place. Changing `vec![0u8; n]` to uninitialized memory would break `stamp_header` / `row_bytes` specs that assume zeros. Left alone.

### C `-O3 -march=native` `rattle_run_buffers` (`a + b`)

Fully inlined in the `.o`. Direct `mov` from column pointers, `add`, `seto`, `cmove`, store to `out_values`. One `call` is the validity `memset`. No stack tiles, no RSK1 parser in this function (the file-I/O wrapper parses once then calls this ABI).

Clang did **not** emit `vpaddd` for this 8-lane nullable + overflow kernel; it unrolled scalar `add`+`seto`. Fair C is “idiomatic nullable ANSI”, not “AVX-512 add”. G1-B’s E/C% compared tile gather + `v_*` `.so` against this style of C, also in-process.

## File-I/O wall times on this VM (100 000 rows, median of 3, seed 12345)

These include `open`/`read`/`write` of RSK1/RSO1. They are **not** verified-PIE times. Proxy = rustc of generated source.

| query | C file-I/O ms | rustc proxy A ms | rustc proxy E (`v_*` not inlined) ms | rustc proxy E (`v_*` inlined) ms | verified PIE |
|---:|---:|---:|---:|---:|---|
| `a + b` | 1.868 | 2.123 | 2.244 | 2.246 | skipped-no-rattle |
| `a * b + c` | 1.942 | 2.525 | 2.779 | 2.166 | skipped-no-rattle |
| CASE `a>100` | 1.713 | 1.930 | 2.347 | 2.293 | skipped-no-rattle |
| 5-col CASE | 2.437 | 2.986 | 3.296 | 3.105 | skipped-no-rattle |

At 100 k rows, **I/O + allocation dominate**. The ~0.1–0.4 ms proxy-vs-C gap is smaller than G1-B’s in-process gap because both sides pay `read`/`write` of ~1.2–2.4 MB. That is the Phase 3 execution-boundary problem: a verdict PIE that `fork/exec`s per batch cannot beat in-process C on small batches no matter how good `eval_tile8` is.

G1-B in-process **unproved `.so`** (prior report, frozen compiler `be79c9e5`, **not re-measured as verified here**):

| query | rows | E `.so` ms | fair C `.so` ms | E/C |
|---|---:|---:|---:|---:|
| `a + b` | 100 000 | 0.198 | 0.102 | 195% |
| 5-col CASE | 100 000 | 0.611 | 0.384 | 159% |

Those `.so` numbers are the kernel gap **after** removing process spawn. Closing Phase 3 means (1) persistent verified worker so spawn ≈ 0, (2) fewer copies on the wire, (3) fewer tile gathers inside `run_batch`.

`a * b + c` Variant E (`prim_never`) issues **three** primitive calls per tile (`v_mul_i32_checked`, `v_add_i32_checked`, `v_select_i32`). Five-col CASE issues **13** (`v_add`, two `v_cmp`, `v_kleene_and`, `v_mul`, `v_sub`, several `v_select` / `v_select_overflow`). Each is a `callq` under the asm-fn model.

## Proof-preserving optimizations prototyped (this branch)

1. **`#[inline(always)]` on codec helpers** (`read_byte`, `window4`/`8`, `load_*`, `store_*`, `bit_is_set`, `set_bit`, `put_byte`, `write_header`). Contracts unchanged. `run_batch` stays `#[inline(never)]` (F-069).
2. **`#[inline(always)]` on `eval_row` and 5-op helpers.** Same contracts.
3. **`#[inline(always)]` on `eval_tile8`.** Postcondition unchanged. Symbol may vanish; `run_batch` remains.
4. **Persistent `--worker` in unconfined `main`.** No change to `run_batch` / specs / batch proofs.
5. **`VerifiedWorker` + `require_verified_pie`.** Refuse `.so`, refuse missing `kernel.verdict`.

Not done (would need proof-shape work, deferred):

- Direct `&[i32; 8]` from the RSK1 value region (drop stack tiles + `out0..out7`).
- Uninitialized output `Vec` (conflicts with zero specs).
- `mmap` of Arrow buffers (absent in Rattle).
- Inlining `rattle_simd_lib` `asm fn` (owned by the frozen SIMD crate).

## Negative results we will not paper over

- Variant E’s 8-lane `asm fn` path is **not** a drop-in win over auto-vectorized / unrolled C. G1-B already measured E slower in-process; this VM’s proxy still `callq`s `v_*` and copies tiles.
- File I/O of RSK1/RSO1 at 100 k rows is ~2 ms, ~10× the in-process C kernel. A verified PIE that pays that on every batch loses before `vpaddd` runs.
- This VM **cannot** claim a verified-executable speedup. `rustc` of stripped Rattle is an LLVM proxy. A self-hosted Linux runner must run `rattle verdict -O3` and time that binary.

## Harness

```
PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py
# default: live verdict PIE required; refuses .so

PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py --skip-rattle-on-vm --out /tmp/p3
# harness contract + C + llvm proxy only; JSON labels skipped-no-rattle
```

`--verify-mode` is an alias of `--skip-rattle-on-vm`. Default mode raises `UnprovedArtifactError` if Rattle is missing or the artifact is a `.so`.

## Self-hosted Linux runner commands

```
export RATTLE_ROOT=/tmp/rattle/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
# optional: RATTLE_PROOF_EXECROOT=<execroot/_main> if logic.hashes must cover call_table

cd rattle-spark   # this branch
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 -m rattle_spark.check
PYTHONPATH=. python3 -m rattle_spark.gate

# Live verdict + 4-way breakdown of the actual static-PIE:
PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py --out /tmp/phase3-linux --rows 100000 --repeats 5

# Confirm the PIE that ran is the verdict binary:
python3 - <<'PY'
from pathlib import Path
from rattle_spark.verified_exec import require_verified_pie
# path printed in the JSON as verified_pie.E.binary
pie = require_verified_pie(Path(".../kernel"))
print(pie.sha256, pie.file_type, pie.verdict_path)
PY

objdump -dC --no-show-raw-insn "$PIE" | less   # inspect run_batch: callq v_* vs vpaddd
```

Compare JSON fields:

- `verified_pie.E.compile_seconds` / `verify_seconds` — cold Rust + AnTT + `verdict -O3`
- `cached_execution.oneshot_fork_exec_median_s` — spawn + two files + `run_batch`
- `cached_execution.persistent_worker_median_s` — FIFO + `run_batch` (no per-batch exec)
- `c_o3_native.fileio_median_s` — same RSK1/RSO1 contract, unverified C

Do not copy `.so` medians into the verified columns.


## Live Linux host results: rattle verdict -O3 verified static-PIE (shared 8-core Linux host)

Environment: pinned Rattle 3237c1496, Python 3.12, live PySpark 4.0.1 (ANSI), medians of 5 repeats after 1 warmup. Every timed PIE is a rattle verdict -O3 static-PIE checked by require_verified_pie (a .so is refused). Only the persistent FIFO --worker and the one-shot file mode are timed.

**Output validation (F-090).** Outside the timed region, every C, proxy, one-shot and worker output (including warmups) is fully decoded and compared with live PySpark 4.0.1 ANSI, which is cross-checked against the Python ANSI evaluator. The comparison covers status, row count, type, validity and non-null values, plus 7/8/9-row tail batches. Each query/size in the symmetric rerun below recorded "live PySpark (ANSI) cross-checked with Python ANSI evaluator", with 66 checked outputs per query/size (C, 4 LLVM proxies, PIE A/E one-shot and worker, tails 7/8/9 ok). Worker replies must be a complete RSO1 for the request (exact length, header, full decode). Exit 10 is accepted only when the reference also overflows. Negative controls are in tests/test_phase3_bench.py: header-only RSO1, stale same-size output, flipped validity bit, and unexpected nonzero exit including exit 10.

### F-109 / EXT-13: one shared one-shot timer

Before this fix, `time_c_fileio` / `time_proxy_oneshot` timed stale-output `unlink` + subprocess + output `read_bytes` + `checker.record`, while the verified PIE one-shot (`run_oneshot`) timed only the subprocess. That charged about 1.6 ms at 1M rows (reviewer lab) to C only.

Now C, the LLVM proxy and the verified PIE one-shot all call `verified_exec.run_fileio_oneshot` (via `phase3.time_fileio_oneshot`, `time_c_fileio`, `time_proxy_oneshot`, `time_pie_oneshot`):

- before t0: write the RSK1 input, unlink any stale output (F-090 stale-output protection kept);
- timed [t0, t1]: fork/exec `<binary> <in.rsk1> <out.rso1>`, wait, read the output file back;
- after t1: record the output; decode and diff against the live PySpark reference after all repeats.

Injected-delay check (20k-row `a + b`, medians of 9; the PIE slot used a shell stand-in with the same `<bin> in out` CLI): a 30 ms delay injected into the output `read_bytes` moved C by +30.42 ms, proxy by +30.74 ms and PIE by +30.80 ms; a 10 ms delay moved them by +10.38 / +10.18 / +10.51 ms. A delay injected into the stale-output `unlink` does not enter any sample. `tests/test_phase3_bench.py::F109SharedOneshotTimerTests` asserts this symmetry and that header-only, truncated, missing (stale left behind) and exit-3 outputs still fail through the shared timer for both the C and PIE paths.

The FIFO `--worker` boundary is different: its wall time covers two FIFO open/write-or-read/close round trips including reading the reply, with no per-batch fork/exec. **FIFO vs file-I/O comparisons are descriptive only** (different transport and process model); a persistent-worker speed claim would need a persistent C baseline over the same FIFO transport. They are not kernel speedups.

### Timings (ms) with the symmetric one-shot timer, and separate build phases (seconds)

Outputs on the Linux host: `/tmp/f109b-100000`, `/tmp/f109b-1000000` (committed as `benchmarks/phase3_f109_symmetric/phase3_100000.json` and `phase3_1000000.json`; the earlier symmetric run is `earlier_run_phase3_*.json`); branch `fix/f109-f110-timing-symmetry`. Host load average was about 2.7-4.0 (1-minute) during these runs.

| rows | query | variant | cold theorem (s) | formal verdict (s) | C -O3 -march=native file-I/O (one-shot) | PIE one-shot (shared timer) | PIE FIFO --worker (descriptive) | worker decode after t1 (not in wall) |
|---|---|---|---|---|---|---|---|---|
| 100k | a + b | A | 2.763 | 3.019 | 2.063 | 1.656 | 0.901 | 22.136 |
| 100k | a + b | E | 4.632 | 3.033 | 2.063 | 1.795 | 1.085 | 21.306 |
| 100k | a * b + c | A | 2.841 | 2.809 | 2.124 | 2.469 | 1.358 | 21.574 |
| 100k | a * b + c | E | 6.412 | 3.064 | 2.124 | 2.205 | 1.540 | 21.770 |
| 100k | CASE a>100 | A | 2.781 | 3.099 | 1.770 | 1.620 | 1.040 | 22.406 |
| 100k | CASE a>100 | E | 4.682 | 2.952 | 1.770 | 1.862 | 1.448 | 32.766 |
| 100k | five-col CASE | A | 3.091 | 3.107 | 2.966 | 2.194 | 2.253 | 19.910 |
| 100k | five-col CASE | E | 9.876 | 3.077 | 2.966 | 2.544 | 2.568 | 18.990 |
| 1M | a + b | A | 3.590 | 3.280 | 15.275 | 11.000 | 10.057 | 236.950 |
| 1M | a + b | E | 6.331 | 3.416 | 15.275 | 12.121 | 10.545 | 246.100 |
| 1M | a * b + c | A | 3.015 | 4.471 | 15.567 | 15.265 | 16.724 | 255.103 |
| 1M | a * b + c | E | 6.049 | 3.522 | 15.567 | 19.028 | 17.653 | 241.060 |
| 1M | CASE a>100 | A | 2.930 | 3.222 | 12.774 | 12.272 | 11.005 | 253.906 |
| 1M | CASE a>100 | E | 5.012 | 3.941 | 12.774 | 16.868 | 15.289 | 490.269 |
| 1M | five-col CASE | A | 3.306 | 3.157 | 23.453 | 24.454 | 27.886 | 195.176 |
| 1M | five-col CASE | E | 10.285 | 4.005 | 23.453 | 29.489 | 31.512 | 213.468 |

Boundary notes:
- One-shot (C, proxy and PIE) = the shared timer above: fork/exec + file read + kernel + file write + host readback of the output file.
- FIFO worker = two FIFO open/read/close round trips + run_batch, including reading the reply. This is a different boundary from one-shot file-I/O; compare descriptively only.
- F-110: worker `ipc_s` is now `t1 - t0` (= `wall_s`). The structural RSO1 decode/validation runs after t1 and is reported separately (last column). It is a host-side Python validation cost, not part of the worker latency.
- Like-for-like one-shot comparison at 1M in this run: PIE A is faster than C file-I/O on a + b (11.000 vs 15.275), a * b + c (15.265 vs 15.567) and CASE a>100 (12.272 vs 12.774), and slower on five-col (24.454 vs 23.453). PIE E is faster than C only on a + b (12.121 vs 15.275) and slower on the other three. At 100k the picture is mixed (A faster than C on 3/4, E on 1/4).
- Run-to-run variance is large. An earlier symmetric-timer run of the same code on the same Linux host (load about 2.3-4.1) gave, at 1M: a + b C 13.776, A one-shot 14.543, E one-shot 15.260; a * b + c C 19.019, A 19.824, E 19.371; CASE a>100 C 12.597, A 13.476, E 17.371; five-col C 23.090, A 24.048, E 28.320. So one-shot gaps of a few ms at 1M, including the a + b PIE-vs-C gap, are not stable across runs and should not be quoted as a speedup.
- Verified SIMD Variant E trails verified scalar Variant A on most cells (in the symmetric rerun, E slower than A on 7/8 one-shot and 8/8 FIFO cells across both sizes).
- No demo.py Spark toArrow vs unproved .so ratio appears in any table here or in benchmarks/phase3_verified_bench.py (F-090(d)).

### Previous live table (before the F-109 fix; asymmetric timers, superseded)

These numbers were measured when C file-I/O was charged for stale-output unlink and readback and the PIE one-shot was not (F-109). They are kept for history only. Host load average was 6-7.

| rows | query | variant | cached one-shot PIE (subprocess only) | cached FIFO --worker PIE | C file-I/O (incl. unlink + readback) |
|---|---|---|---|---|---|
| 100k | a + b | A | 1.715 | 0.982 | 1.888 |
| 100k | a + b | E | 1.873 | 1.220 | 1.888 |
| 100k | a * b + c | A | 2.101 | 1.732 | 2.359 |
| 100k | a * b + c | E | 2.793 | 2.083 | 2.359 |
| 100k | CASE a>100 | A | 1.850 | 1.118 | 2.001 |
| 100k | CASE a>100 | E | 1.942 | 1.450 | 2.001 |
| 100k | five-col CASE | A | 2.159 | 2.109 | 3.225 |
| 100k | five-col CASE | E | 2.482 | 2.911 | 3.225 |
| 1M | a + b | A | 12.740 | 9.323 | 15.260 |
| 1M | a + b | E | 12.977 | 11.311 | 15.260 |
| 1M | a * b + c | A | 18.937 | 17.516 | 13.714 |
| 1M | a * b + c | E | 24.290 | 19.961 | 13.714 |
| 1M | CASE a>100 | A | 19.363 | 11.037 | 13.800 |
| 1M | CASE a>100 | E | 17.067 | 13.540 | 13.800 |
| 1M | five-col CASE | A | 26.513 | 29.173 | 28.143 |
| 1M | five-col CASE | E | 29.982 | 34.440 | 28.143 |

### Real verdict-PIE objdump -dC --no-show-raw-insn of kernel::run_batch

| query | variant | run_batch present | instructions (excl. trailing int3 padding) | calls | rattle_simd_lib calls | stack operands ((%rsp)/(%rbp)) |
|---|---|---|---|---|---|---|
| a + b | A | yes | 445 | 9 | 0 | 87 |
| a + b | E | yes | 551 | 10 | 2 (v_add_i32_checked, v_select_i32) | 164 |
| a * b + c | A | yes | 343 | 9 | 0 | 80 |
| a * b + c | E | yes | 550 | 11 | 3 | 228 |
| CASE a>100 | A | yes | 314 | 9 | 0 | 60 |
| CASE a>100 | E | yes | 554 | 14 | 6 | 243 |
| five-col CASE | A | yes | 485 | 9 | 0 | 135 |
| five-col CASE | E | yes | 852 | 16 | 8 | 395 |

The int3 bytes after run_batch are alignment padding, not traps. Variant A's calls are allocator/zero-fill/resize calls only.

## Structural and negative findings

### 1. asm fn is not inlined by Rattle 3237c1496

compiler/proving/prover/src/link/stubs.rt says: "Puts a stub in the place of each asm fn's reference. The stub calls the machine code, which has an id of its own and no MIR."

In the real verdict PIE, run_batch contains no packed arithmetic. Each primitive is "call rattle_simd_lib::v_*", and the stub does "jmp rattle_simd_lib::v_*::asm-code". For example, v_add_i32_checked::asm-code is vmovups, vmovups, vpaddd, vmovups, overflow check, vzeroupper, ret. Each call is preceded by vzeroupper.

Around each call, the 8-lane tiles are zero-initialized on the stack and filled and written back with scalar movs (stack tile gather/scatter). For a + b E this gives 164 stack operands, against 87 for scalar A.

Result (pre-F-109 table): verified SIMD Variant E trails verified scalar Variant A in FIFO --worker mode on 8/8 query/size comparisons, and in one-shot mode on 7/8 (1M CASE a>100 is the exception: E 17.067 ms vs A 19.363 ms).

Two proof-preserving attempts to cut tile zero-init failed rattle verdict -O3:
- Declaring input tiles without "= [0; 8]" failed with "this variable may not have been assigned".
- Building tiles as array literals failed with "record ... has no field load_i32-in_0", because the proof labels changed.

Inlining the primitives would need a Rattle compiler change.

### 2. Zero-copy mmap is rejected by the theorem prover

Declaring an unused "unsafe extern" C mmap prototype passed rattle verdict -O3. Calling it from main failed the theorem step: "a proved function uses kernel::mmap, which is foreign and unsafe". Rattle's standard library has no mmap. A plain extern "C" block is also rejected ("must be unsafe"). So a zero-copy /dev/shm boundary is not available under verdict.

### 3. Length-prefixed stdin/stdout --stream worker: proved, correct, slower, removed

A --stream mode (8-byte little-endian length prefix on stdin/stdout, reusable input buffer, no per-batch open/close) passed rattle verdict -O3. Its outputs matched the one-shot output byte-for-byte and passed the F-090 checks. It was slower than the persistent FIFO --worker on every query, variant and size measured (prototype build, medians in ms):

| rows | query | A FIFO | A stream | E FIFO | E stream |
|---|---|---|---|---|---|
| 100k | a + b | 0.876 | 1.305 | 1.037 | 1.298 |
| 100k | a * b + c | 1.260 | 1.583 | 1.884 | 2.074 |
| 100k | CASE a>100 | 0.846 | 1.204 | 1.297 | 1.513 |
| 100k | five-col CASE | 2.124 | 2.472 | 2.285 | 2.956 |
| 1M | a + b | 9.626 | 13.678 | 11.246 | 13.947 |
| 1M | a * b + c | 17.324 | 17.898 | 18.682 | 19.744 |
| 1M | CASE a>100 | 11.086 | 13.007 | 13.727 | 19.578 |
| 1M | five-col CASE | 25.323 | 33.092 | 28.658 | 28.875 |

It was removed from codegen, the host harness and the benchmark. It is kept here only as a documented negative result. The persistent FIFO --worker remains the verified execution boundary.
