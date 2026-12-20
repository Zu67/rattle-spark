# Phase Zero feasibility

Measurements below were taken on this VM against Anthropic Rattle commit
`3237c1496bb7566637d2bacf51c67d8c984d4e56`. Reproduce the executable probes
with `experiments/phase_zero/run_experiments.py` and
`experiments/phase_zero/inspect_source.py`.

## Toolchain

Rattle has no official release binary. This VM did not finish a source
bootstrap. The bootstrap README asks for four to six hours, 12 cores, and
32 GiB of memory. This VM has 4 cores and about 16 GiB of memory. A local
bootstrap was stopped during the AnTT build.

The compiler used here is the unofficial prebuilt from
`Decryptu/rattle-prebuilt`, build `build-3237c1496`. It is not endorsed by
Anthropic. The tarball `rattle-bootstrapped.tar.zst` has SHA-256
`90d6f508b55c08c34d7ed2f948891975eb593b5cfc6d047a7a9200d4191fb03c`.
The compiler at `/tmp/rattle/rattle/build/rattle` is 111869920
bytes, SHA-256
`f33002fbf311d44a0c1d4df229dbcbed5bdb06e401a992fb12f615fdc35747e0`.
That hash matches the compiler hash recorded for this pin. This VM did not
rebuild the compiler from source and compare the bytes.

The machine is x86-64 Linux, Intel Xeon, with AVX2 and AVX-512. Rattle's
README says the verified backend supports x86-64 Linux and requires AVX2.
The backend model covers AVX2. AVX-512 appears in the model only for
`asm fn` code. Milestone 1 kernels do not use SIMD.

## Answers to the Phase Zero questions

### 1. Can Rattle consume externally allocated columnar buffers?

Yes, through a file or through raw pointers in an unproved library.

`std::fs::read` copied a byte buffer and wrote it back. An unproved
`extern "C"` library accepted pointers to caller-owned `i32` arrays and
wrote the sums back. `std::os::linux::mmap` is absent: compiling a program
that names it fails. `memfd_create`, `pread64`, `pwrite64`, and `eventfd`
compiled and ran.

Milestone 1 therefore passes columnar batches as files. The driver copies
Arrow buffers into that file. The kernel does not map Spark or Arrow memory.

### 2. Can Rattle return data without unnecessary serialization?

Not on the verified path used here. The proved worker writes a result file.
The `.so` path can write directly into a caller buffer, but that path is
linked with `--unproved`.

### 3. Can generated Rattle implementations be invoked from JVM, Rust, C++, or Python?

Yes for an unproved C ABI library. Python `ctypes` called `add_i32` and
`add_columns`. Java 21 Panama, with `--enable-preview`, called `add_i32(40, 2)`
and printed `42`. A standalone executable is invoked as a process. Rust and
C++ were not separately measured; they would use the same C ABI.

### 4. Can Rattle interact with the Arrow C Data Interface?

Not as a verified consumer of Arrow structs. The Milestone 1 driver uses
PyArrow on the Python side, then encodes buffers into `RSK1`. No Rattle
program in this milestone imports the Arrow C Data Interface.

### 5. What guarantees are lost at foreign-function or external-memory boundaries?

The measured proof boundary is:

- A library exporting `#[unsafe(no_mangle)] pub extern "C" fn add_i32` with
  `ensures { result ≡ specs.sum a b }` produced `contracts`, `theorem`, and
  `typing`.
- `rattle verdict` without `--image` failed with:
  `Rattle.exportlib.contracts` doesn't export `main-claim`.
- `rattle verdict --image` failed with:
  a proved program with foreign code can't have `exportlib::add_i32`, since
  foreign code may call it, and nothing holds that to its `requires`.
- `rattle link --unproved --image` produced a shared object that exports
  `add_i32`.

Crate-level proofs of a library are therefore not an end-to-end verdict for
the `.so`. Rattle's guide says a program that foreign code calls needs
`proved = False`, and that `--unproved` builds carry no guarantees.

External buffers passed as raw pointers are outside the proved executable
path. The file codec is also outside the `eval_row` contract.

### 6. Can Rattle programs and proof obligations be generated programmatically?

Yes. The Milestone 1 generator walks the IR and writes both `eval_row` and
`specs.agrees`. Changing `a + b` to `a * b` changes the generated source.
The generated nullable ANSI add kernel and the generated CASE kernel both
received a Bazel verdict with `o3 = True` after the logic was already
checked, in 4.449 s and 4.629 s. Replacing either generated body with
`Ok((false, 0))` made `rattle theorem` reject `eval_row`.

### 7. Can verified implementations be parameterized and reused?

A compiled kernel is reused from the persistent cache when the canonical IR,
overflow mode, proof mode, and compiler hash match. The kernel itself is
specialized to one expression. It is not a parameterized verified library.

### 8. Is dynamic compilation economically practical?

Unproved `rattle build` of the small Phase Zero programs took about 0.03 s.
A proved build in a fresh Bazel workspace first checks the logic and library
theorems. The first proved CASE compile through the project pipeline took
432.6 s. After that workspace was warm, the generated add and CASE verdicts
took 4.449 s and 4.629 s. The cold cost is dominated by the logic check, not
by the kernel.

### 9. What hardware is required for the supported optimizations?

Rattle requires x86-64 Linux with AVX2. This VM has AVX2 and AVX-512.
Milestone 1 generated scalar kernels. No AVX-512 kernel was verified.

### 10. What is the lowest-overhead viable execution architecture?

The lowest-overhead callable path measured here is the unproved `.so`.
The lowest-overhead path that can carry a `rattle verdict` is a standalone
static-PIE executable. Milestone 1 uses that executable. It pays for file
I/O because `mmap` is unavailable and because a verdict-checked program
owns `main`.

## Assurance labels used later

- Differentially tested: Spark SQL versus the reference evaluator and the
  executed kernel.
- Memory safety established: a `rattle verdict` for a program whose only
  contract may be the default memory-safety claim.
- Specific formal properties established: a proved biconditional contract
  on `eval_row`.
- End-to-end `rattle verdict`: the static-PIE executable, not the `.so`.
- Not established: Spark extraction, optimizer equivalence, Arrow conversion,
  and the Python driver.

A later experiment on this branch proved `run_batch` for the generated ANSI
add kernel and the Milestone 1 CASE kernel. That result is recorded in
`docs/milestone-1-report.md`. The Phase Zero answers above are the earlier
measurements.
