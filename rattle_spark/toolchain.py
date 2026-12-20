"""Locate the pinned Rattle toolchain and its compiled library interfaces."""

from __future__ import annotations

import os
from pathlib import Path

PINNED_COMMIT = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
LIBRARY_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")


def rattle_root() -> Path:
    env = os.environ.get("RATTLE_ROOT")
    if env:
        return Path(env)
    for candidate in (Path("/tmp/rattle/rattle"), Path("/opt/rattle/rattle")):
        if (candidate / "bootstrap.sh").is_file():
            return candidate
    raise FileNotFoundError(
        "Rattle source tree not found. Set RATTLE_ROOT to the rattle/ folder "
        f"of anthropics/rattle at {PINNED_COMMIT}."
    )


def rattle_bin() -> Path:
    env = os.environ.get("RATTLE_BIN")
    if env:
        return Path(env)
    built = rattle_root() / "build" / "rattle"
    if built.is_file():
        return built
    raise FileNotFoundError(f"Rattle compiler is not built at {built}")


def library_rti(crate: str) -> Path:
    root = rattle_root()
    candidates = [
        root / "bazel-bin" / "library" / crate / f"{crate}.rti",
        root / "build" / "lib" / f"{crate}.rti",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"library interface for {crate} is not built")


def libraries_ready() -> bool:
    try:
        rattle_bin()
        for crate in LIBRARY_CRATES:
            library_rti(crate)
        return True
    except FileNotFoundError:
        return False
