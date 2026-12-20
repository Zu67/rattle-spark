#!/usr/bin/env python3
"""Record source-level Phase Zero facts from a Rattle checkout."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("RATTLE_CHECKOUT", "/tmp/rattle"))


def read(rel: str) -> str:
    return (ROOT / rel).read_text(errors="replace")


def main() -> None:
    commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    facts = {
        "commit": commit,
        "readme_target": "x86-64 Linux" in read("rattle/README.md"),
        "ffi_library_requires_unproved": "proved = False" in read("rattle/docs/GUIDE.md"),
        "no_mmap": "doesn't have `mmap`" in read("rattle/docs/GUIDE.md")
        or "not `mmap`" in read("rattle/docs/REFERENCE.md"),
        "simd_type": "pub struct Simd" in read("rattle/library/core/src/simd.rt"),
        "backend_covers_avx2": "up to AVX2" in read("rattle/compiler/backend/refinement/model/README.md"),
        "avx512_asm_fn": "AVX-512 of an `asm fn`" in read("rattle/compiler/backend/refinement/model/README.md"),
        "bootstrap_hours": "four to six hours" in read("rattle/README.md"),
    }
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
