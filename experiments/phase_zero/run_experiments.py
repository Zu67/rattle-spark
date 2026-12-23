"""Reproduce the Phase Zero measurements recorded in docs/phase-zero-feasibility.md."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(os.environ.get("RATTLE_ROOT", "/tmp/rattle/rattle"))
RATTLE = ROOT / "build" / "rattle"
LIB = ROOT / "bazel-bin" / "library"
WORK = Path("/tmp/rattle-spark-phase-zero")
CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build(name: str, source: Path, output: Path) -> dict:
    cmd = [
        str(RATTLE),
        "build",
        "--unproved",
        "--crate-name",
        name,
        "--output",
        str(output),
        "--library-crates",
        ",".join(CRATES),
    ]
    for crate in CRATES:
        cmd.append(f"{crate}={LIB / crate / (crate + '.rti')}")
    cmd.append(f"{name}={source},core,std")
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    return {
        "returncode": proc.returncode,
        "seconds": elapsed,
        "log": (proc.stdout + proc.stderr)[-2000:],
    }


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "compiler": str(RATTLE),
        "compiler_sha256": sha256(RATTLE),
        "compiler_bytes": RATTLE.stat().st_size,
    }

    copy_src = WORK / "copy.rt"
    copy_src.write_text(
        "#![dialect(Rust)]\n"
        "#![targets(\"x86_64-linux\")]\n"
        "fn main() -> u8 {\n"
        "    let mut args = std::env::args();\n"
        "    let _ = args.next();\n"
        "    let input = args.next().unwrap();\n"
        "    let output = args.next().unwrap();\n"
        "    let bytes = std::fs::read(&input).unwrap();\n"
        "    std::fs::write(&output, &bytes).unwrap();\n"
        "    0\n"
        "}\n"
    )
    copy_bin = WORK / "copy"
    results["file_copy_build"] = build("copy", copy_src, copy_bin)
    payload = WORK / "copy.in"
    payload.write_bytes(b"column-bytes")
    copied = WORK / "copy.out"
    run = subprocess.run([str(copy_bin), str(payload), str(copied)], capture_output=True)
    results["file_copy_run"] = {
        "returncode": run.returncode,
        "matched": copied.is_file() and copied.read_bytes() == payload.read_bytes(),
    }

    syscall_src = WORK / "syscalls.rt"
    syscall_src.write_text(
        "#![dialect(Rust)]\n"
        "#![targets(\"x86_64-linux\")]\n"
        "fn main() -> u8 {\n"
        "    let fd = std::os::linux::memfd_create(b\"phase0\\0\", 0);\n"
        "    if fd < 0 { return 1; }\n"
        "    let payload = [9u8, 8, 7, 6];\n"
        "    if std::os::linux::pwrite64(fd as u32, &payload, 0) != 4 { return 2; }\n"
        "    let mut buf = [0u8; 4];\n"
        "    if std::os::linux::pread64(fd as u32, &mut buf, 0) != 4 || buf != payload { return 3; }\n"
        "    if std::os::linux::eventfd(0) < 0 { return 4; }\n"
        "    0\n"
        "}\n"
    )
    syscall_bin = WORK / "syscalls"
    results["syscall_build"] = build("syscalls", syscall_src, syscall_bin)
    results["syscall_run"] = subprocess.run([str(syscall_bin)]).returncode

    mmap_src = WORK / "mmap.rt"
    mmap_src.write_text(
        "#![dialect(Rust)]\n"
        "#![targets(\"x86_64-linux\")]\n"
        "fn main() -> u8 { let _ = std::os::linux::mmap; 0 }\n"
    )
    results["mmap_build"] = build("mmap", mmap_src, WORK / "mmap")

    simd_src = WORK / "simd.rt"
    simd_src.write_text(
        "#![dialect(Rust)]\n"
        "#![targets(\"x86_64-linux\")]\n"
        "fn main() -> u8 {\n"
        "    let a = core::simd::Simd::<i32, 8>::from_array([1,2,3,4,5,6,7,8]);\n"
        "    let b = core::simd::Simd::<i32, 8>::splat(1);\n"
        "    let c = a + b;\n"
        "    if c[0] == 2 && c[7] == 9 { 0 } else { 1 }\n"
        "}\n"
    )
    simd_bin = WORK / "simd"
    results["simd_build"] = build("simd", simd_src, simd_bin)
    results["simd_run"] = subprocess.run([str(simd_bin)]).returncode

    results["shared_library"] = _shared_library()
    out = Path(__file__).resolve().parent / "results.json"
    # Drop long compiler logs from the committed summary; keep status and time.
    summary = json.loads(json.dumps(results))
    for key, value in list(summary.items()):
        if isinstance(value, dict) and "log" in value:
            value["log"] = value["log"].splitlines()[-4:]
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def _shared_library() -> dict:
    work = WORK / "so"
    work.mkdir(parents=True, exist_ok=True)
    source = work / "libadd.rt"
    source.write_text(
        "#![targets(\"x86_64-linux\")]\n"
        "use std::alloc::Heap;\n"
        "#[global_allocator]\n"
        "static HEAP: Heap = Heap;\n"
        "#[repr(C)]\n"
        "pub struct Columns { pub left: *const i32, pub right: *const i32, pub out: *mut i32, pub len: usize }\n"
        "#[unsafe(no_mangle)]\n"
        "pub extern \"C\" fn add_i32(a: i32, b: i32) -> i32 { a.wrapping_add(b) }\n"
        "#[unsafe(no_mangle)]\n"
        "pub extern \"C\" fn add_columns(cols: *const Columns) -> i32 {\n"
        "    unsafe {\n"
        "        let cols = &*cols;\n"
        "        let mut i = 0usize;\n"
        "        while i < cols.len {\n"
        "            *cols.out.add(i) = (*cols.left.add(i)).wrapping_add(*cols.right.add(i));\n"
        "            i += 1;\n"
        "        }\n"
        "    }\n"
        "    0\n"
        "}\n"
    )
    below: list[str] = []
    objects: list[str] = []
    for crate in CRATES:
        below += [
            "--interface",
            str(LIB / crate / f"{crate}.rti"),
            "--codegen-interface",
            str(LIB / crate / f"{crate}.rtc"),
        ]
        objects.append(str(LIB / crate / f"{crate}.rto"))
    common = ["--library-crates", ",".join(CRATES)]
    subprocess.run(
        [str(RATTLE), "interface", "--crate-name", "libadd", *below, *common,
         "--output", str(work / "libadd.rti"), "--codegen-output", str(work / "libadd.rtc"), str(source)],
        check=True, cwd=ROOT, capture_output=True,
    )
    subprocess.run(
        [str(RATTLE), "object", "--baseline", "--crate-name", "libadd", *below, *common,
         "--output", str(work / "libadd.rto"), str(source)],
        check=True, cwd=ROOT, capture_output=True,
    )
    subprocess.run(
        [str(RATTLE), "imports", "--crate-name", "libadd", "--output", str(work / "imports.o"),
         *objects, str(work / "libadd.rto")],
        check=True, cwd=ROOT, capture_output=True,
    )
    subprocess.run(
        ["gcc", "-shared", "-fPIC", "-Wl,-z,nodelete", "-o", str(work / "image.so"),
         str(work / "imports.o"), "-lc"],
        check=True,
    )
    started = time.perf_counter()
    subprocess.run(
        [str(RATTLE), "link", "--unproved", "--crate-name", "libadd", "--output", str(work / "libadd.so"),
         "--image", str(work / "image.so"), *objects, str(work / "libadd.rto")],
        check=True, cwd=ROOT, capture_output=True,
    )
    link_seconds = time.perf_counter() - started
    lib = ctypes.CDLL(str(work / "libadd.so"))
    lib.add_i32.argtypes = [ctypes.c_int32, ctypes.c_int32]
    lib.add_i32.restype = ctypes.c_int32
    wrapped = lib.add_i32(2147483647, 1)

    class Columns(ctypes.Structure):
        _fields_ = [
            ("left", ctypes.POINTER(ctypes.c_int32)),
            ("right", ctypes.POINTER(ctypes.c_int32)),
            ("out", ctypes.POINTER(ctypes.c_int32)),
            ("len", ctypes.c_size_t),
        ]

    lib.add_columns.argtypes = [ctypes.POINTER(Columns)]
    lib.add_columns.restype = ctypes.c_int32
    left = (ctypes.c_int32 * 3)(1, 2, 3)
    right = (ctypes.c_int32 * 3)(4, 5, 6)
    out = (ctypes.c_int32 * 3)()
    cols = Columns(left, right, out, 3)
    status = lib.add_columns(ctypes.byref(cols))
    file_kind = subprocess.run(["file", str(work / "libadd.so")], capture_output=True, text=True).stdout.strip()
    return {
        "link_seconds": link_seconds,
        "file": file_kind,
        "add_i32_wrap": wrapped,
        "add_columns_status": status,
        "add_columns_out": list(out),
        "sha256": sha256(work / "libadd.so"),
    }


if __name__ == "__main__":
    main()
