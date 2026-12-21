# Phase 3 prep — bottleneck analysis and low-IPC verified boundary

**Parent:** PR #15 head `a21cc84059056584790f240566d1cd77c9283b05`  
**This VM date:** 2026-12-21  
**Rattle on this VM:** not installed. Verified-PIE timings are **pending box-Rattle**.  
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

With `#[inline(always)]` on the stubs, those two `callq`s disappear. Real `rattle_simd_lib` is `asm fn` (`vpaddd` + overflow mask); box objdump of the **verdict PIE** must confirm `call` vs inlined `vpaddd`. G1-B’s live test already allowed either SIMD mnemonics **or** `callq v_*`.

### Hypothesis: `load_i32` / `store_i32` remain as calls (slice bounds tax)

**Disproved on rustc -O3 after `#[inline(always)]`.** `helpers_called` for `run_batch` does not list `load_i32`, `store_i32`, `read_byte`, or `window4`. LLVM turned the eight consecutive `load_i32` into `vmovups` of 32 bytes. The remaining cost is the **stack tile copy**, not a call per cell.

Without the attribute, Rattle’s per-function contract compilation *might* still emit calls; that is a box question. The attribute is proof-preserving (same `ensures`, same `prove!` sites).

### Hypothesis: `vec![0u8; n]` is free

**Disproved.** `run_batch` calls `SpecFromElem::from_elem` (zero-initialized `Vec<u8>`). C file I/O uses `calloc` once; C in-process zeros only the validity bitmap then writes values in place. Changing `vec![0u8; n]` to uninitialized memory would break `stamp_header` / `row_bytes` specs that assume zeros. Left alone.

### C `-O3 -march=native` `rattle_run_buffers` (`a + b`)

Fully inlined in the `.o`. Direct `mov` from column pointers, `add`, `seto`, `cmove`, store to `out_values`. One `call` is the validity `memset`. No stack tiles, no RSK1 parser in this function (the file-I/O wrapper parses once then calls this ABI).

Clang did **not** emit `vpaddd` for this 8-lane nullable + overflow kernel; it unrolled scalar `add`+`seto`. Fair C is “idiomatic nullable ANSI”, not “AVX-512 add”. G1-B’s E/C% compared tile gather + `v_*` `.so` against this style of C, also in-process.

## File-I/O wall times on this VM (100 000 rows, median of 3, seed 12345)

These include `open`/`read`/`write` of RSK1/RSO1. They are **not** verified-PIE times. Proxy = rustc of generated source.

| query | C file-I/O ms | rustc proxy A ms | rustc proxy E (`v_*` not inlined) ms | rustc proxy E (`v_*` inlined) ms | verified PIE |
|---:|---:|---:|---:|---:|---|
| `a + b` | 1.868 | 2.123 | 2.244 | 2.246 | pending-box-rattle |
| `a * b + c` | 1.942 | 2.525 | 2.779 | 2.166 | pending-box-rattle |
| CASE `a>100` | 1.713 | 1.930 | 2.347 | 2.293 | pending-box-rattle |
| 5-col CASE | 2.437 | 2.986 | 3.296 | 3.105 | pending-box-rattle |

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
- This VM **cannot** claim a verified-executable speedup. `rustc` of stripped Rattle is an LLVM proxy. Box must run `rattle verdict -O3` and time that binary.

## Harness

```
PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py
# default: live verdict PIE required; refuses .so

PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py --skip-rattle-on-vm --out /tmp/p3
# harness contract + C + llvm proxy only; JSON labels pending-box-rattle
```

`--verify-mode` is an alias of `--skip-rattle-on-vm`. Default mode raises `UnprovedArtifactError` if Rattle is missing or the artifact is a `.so`.

## Box commands (once the shared box is free of Phase 2)

```
export RATTLE_ROOT=/tmp/rattle/rattle
export RATTLE_BIN=$RATTLE_ROOT/build/rattle
# optional: RATTLE_PROOF_EXECROOT=<execroot/_main> if logic.hashes must cover call_table

cd rattle-spark   # this branch
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 -m rattle_spark.check
PYTHONPATH=. python3 -m rattle_spark.gate

# Live verdict + 4-way breakdown of the actual static-PIE:
PYTHONPATH=. python3 benchmarks/phase3_verified_bench.py --out /tmp/phase3-box --rows 100000 --repeats 5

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
