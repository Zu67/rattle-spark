#!/usr/bin/env python3
"""End-to-end verification, disassembly audit, runtime test, and negative mutation
suite for rattle_simd_lib (Milestone G1).

Usage:
    python3 rattle_simd_lib/verify_simd_lib.py
    python3 rattle_simd_lib/verify_simd_lib.py --mutations
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "phase2"))
import rattle_driver as d  # noqa: E402

PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"

FORBIDDEN_TOKENS = ("axiom", "admit", "sorry", "postulate", "unsafe", "trusted")

EXPECTED_SIMD_MNEMONICS = (
    "vpaddd", "vpaddq",
    "vpsubd", "vpsubq",
    "vpmulld", "vpmullq",
    "vpcmpltd", "vpcmpltq",
    "vpcmpeqd", "vpcmpeqq",
    "vpblendmd", "vpblendmq",
    "vpmovd2m", "vpmovq2m",
    "vpmovsxdq", "vpmovqd",
)


def audit_zero_escape_hatches() -> None:
    files = sorted(list(HERE.rglob("*.rt")) + list(HERE.rglob("*.antt")))
    word_re = re.compile(r"\b(" + "|".join(FORBIDDEN_TOKENS) + r")\b")
    for p in files:
        for lineno, line in enumerate(p.read_text().splitlines(), 1):
            stripped = line.split("--", 1)[0].split("//", 1)[0]
            m = word_re.search(stripped)
            if m:
                raise AssertionError(f"Forbidden token {m.group(1)!r} at {p}:{lineno}: {line}")
    print(f"Trust audit PASSED: 0 forbidden tokens across {len(files)} .rt/.antt files")


def audit_disassembly(binary_path: str) -> dict:
    out = subprocess.check_output(["objdump", "-d", binary_path], text=True)
    # Count mnemonics in instruction lines (tab-separated objdump format)
    counts = {m: 0 for m in EXPECTED_SIMD_MNEMONICS}
    vpcmpltuq_count = 0
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins = parts[2].strip()
        if not ins:
            continue
        mnem = ins.split()[0]
        if mnem in counts:
            counts[mnem] += 1
        elif mnem == "vpcmpltuq":
            vpcmpltuq_count += 1

    panic_abort_count = out.count("core::panicking::abort")
    print("Disassembly SIMD instruction counts:", json.dumps(counts))
    print(f"Disassembly safety checks: vpcmpltuq={vpcmpltuq_count}, core::panicking::abort={panic_abort_count}")

    missing = [m for m, c in counts.items() if c == 0]
    assert not missing, f"Expected SIMD instructions missing from -O3 binary: {missing}"
    assert vpcmpltuq_count == 0, f"Unexpected unsigned vpcmpltuq in binary: {vpcmpltuq_count}"
    assert panic_abort_count == 0, f"Unexpected core::panicking::abort in binary: {panic_abort_count}"
    return counts


def run_mutations() -> None:
    lib_rt = (HERE / "src/lib.rt").read_text()
    spec_path = str(HERE / "specs/Lib.antt")
    proof_path = str(HERE / "proofs/Lib.antt")

    cases = [
        (
            "mut1_flipped_cmp_lt_i64",
            lib_rt.replace("vpcmpltq k1 zmm0 zmm1,", "vpcmpltq k1 zmm1 zmm0,", 1),
        ),
        (
            "mut2_poisoned_null_leak_add32",
            lib_rt.replace(
                "vpmovd2m k1 zmm3,\n            kmovq rax k1,\n            and rax rcx,",
                "vpmovd2m k1 zmm3,\n            kmovq rax k1,",
                1,
            ),
        ),
        (
            "mut3_broken_kleene_and_3vl",
            lib_rt.replace(
                "let valid = (a_valid & b_valid) | (a_valid & !a_bits) | (b_valid & !b_bits);",
                "let valid = a_valid & b_valid;",
                1,
            ),
        ),
        (
            "mut4_flipped_select_i64",
            lib_rt.replace(
                "vpblendmq zmm0 k1 zmm0 zmm1,",
                "vpblendmq zmm0 k1 zmm1 zmm0,",
                1,
            ),
        ),
    ]

    for name, mutated in cases:
        assert mutated != lib_rt, f"Mutation {name} did not change src/lib.rt!"

    with tempfile.TemporaryDirectory(prefix="rattle_simd_mut_") as td:
        for name, mutated in cases:
            mdir = Path(td) / name
            mdir.mkdir()
            m_rt = mdir / "lib.rt"
            m_rt.write_text(mutated)
            t0 = time.time()
            try:
                d.verify_library(
                    crate_name="rattle_simd_lib",
                    root_rt=str(m_rt),
                    out_dir=str(mdir / "out"),
                    specs=[("Lib.antt", spec_path)],
                    proofs=[("Lib.antt", proof_path)],
                    processor=PROCESSOR,
                    threads=8,
                )
                raise AssertionError(f"Mutation {name} UNEXPECTEDLY PASSED verification!")
            except RuntimeError as e:
                dt = time.time() - t0
                first_err = next(
                    (l.strip() for l in str(e).splitlines() if "error:" in l),
                    "rejected",
                )
                print(f"MUTATION {name}: REJECTED ({dt:.2f}s) -- {first_err[:120]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="/tmp/rattle-simd-lib-verify")
    ap.add_argument("--mutations", action="store_true")
    args = ap.parse_args()

    audit_zero_escape_hatches()

    work = Path(args.work_dir)
    lib_info = d.verify_library(
        crate_name="rattle_simd_lib",
        root_rt=str(HERE / "src/lib.rt"),
        out_dir=str(work / "rattle_simd_lib"),
        specs=[("Lib.antt", str(HERE / "specs/Lib.antt"))],
        proofs=[("Lib.antt", str(HERE / "proofs/Lib.antt"))],
        processor=PROCESSOR,
        threads=8,
    )
    print("rattle_simd_lib verify_library OK:", json.dumps(lib_info["timings"]))

    har = HERE / "harness"
    bin_info = d.verify_and_build_binary(
        crate_name="harness",
        root_rt=str(har / "src/main.rt"),
        out_dir=str(work / "harness"),
        deps=[lib_info],
        specs=[("Lib.antt", str(har / "specs/Lib.antt"))],
        proofs=[("Lib.antt", str(har / "proofs/Lib.antt"))],
        processor=PROCESSOR,
        o3=True,
        threads=8,
    )
    print("harness verdict -O3 OK:", json.dumps(bin_info["timings"]))

    audit_disassembly(bin_info["binary"])

    rc = subprocess.run([bin_info["binary"]], check=False).returncode
    assert rc == 0, f"harness exited with non-zero code {rc}"
    print("harness runtime test PASSED (all 25 primitives + Spark 3VL CASE WHEN composition, exit code 0)")

    if args.mutations:
        run_mutations()


if __name__ == "__main__":
    main()
