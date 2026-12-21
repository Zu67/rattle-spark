"""Locate the pinned Rattle toolchain and its compiled library interfaces."""

from __future__ import annotations

import os
from pathlib import Path

PINNED_COMMIT = "3237c1496bb7566637d2bacf51c67d8c984d4e56"
LIBRARY_CRATES = ("core", "os", "access", "heap", "global", "alloc", "std")
RATTLEUP_HOME = Path.home() / ".rattle"
RATTLEUP_ROOT = RATTLEUP_HOME / "toolchain" / "root"


def rattle_home() -> Path | None:
    env = os.environ.get("RATTLE_HOME")
    if env:
        path = Path(env)
        if (path / "bin" / "rattle").is_file():
            return path
    if (RATTLEUP_HOME / "bin" / "rattle").is_file():
        return RATTLEUP_HOME
    return None


def rattle_root() -> Path:
    env = os.environ.get("RATTLE_ROOT")
    if env:
        return Path(env)
    if RATTLEUP_ROOT.is_dir() and (
        (RATTLEUP_ROOT / "bazel-out/k8-fastbuild/bin/library/std/std.theorem").is_file()
        or (RATTLEUP_ROOT / "logic").is_dir()
    ):
        return RATTLEUP_ROOT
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
    home = rattle_home()
    if home is not None:
        return home / "bin" / "rattle"
    built = rattle_root() / "build" / "rattle"
    if built.is_file():
        return built
    raise FileNotFoundError(f"Rattle compiler is not built at {built}")


def library_artifact(crate: str, suffix: str) -> Path:
    root = rattle_root()
    home = Path.home() / ".rattle"
    candidates = [
        root / "bazel-bin" / "library" / crate / f"{crate}.{suffix}",
        root / "build" / "lib" / f"{crate}.{suffix}",
        home / "lib" / crate / f"{crate}.{suffix}",
        home / "library" / crate / f"{crate}.{suffix}",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"library {suffix} for {crate} is not built")


def library_rti(crate: str) -> Path:
    return library_artifact(crate, "rti")


def library_rtc(crate: str) -> Path:
    return library_artifact(crate, "rtc")


def library_rto(crate: str) -> Path:
    return library_artifact(crate, "rto")


def library_rtb(crate: str) -> Path:
    return library_artifact(crate, "rtb")


def libraries_ready() -> bool:
    try:
        rattle_bin()
        for crate in LIBRARY_CRATES:
            library_rti(crate)
            library_rtb(crate)
        return True
    except FileNotFoundError:
        return False
