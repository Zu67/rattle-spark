"""Frozen `rattle_simd_lib` crate: pin, vendor path, and one-time verification.

The crate is copied from https://github.com/Zu67/rattle-columnar at the SHA in
`vendor/rattle_simd_lib/PINNED_COMMIT`. Callers must not edit its `.rt` /
`.antt` proofs. Kernel proofs import `Rattle.rattle_simd_lib.specs` and
must not import `RattleAssembly`.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from rattle_core.cache import KernelCache, fingerprint
from rattle_core.toolchain import LIBRARY_CRATES, PINNED_COMMIT, rattle_bin

HERE = Path(__file__).resolve().parent.parent
VENDOR = HERE / "vendor" / "rattle_simd_lib"
PIN_FILE = VENDOR / "PINNED_COMMIT"
SIMD_LIB_COMMIT = "481730969a399ec31a7795ecdb02866b8e410abc"
SIMD_PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"
SIMD_CRATE = "rattle_simd_lib"

_lock = threading.Lock()
_cached: dict | None = None


def pinned_commit() -> str:
    if PIN_FILE.is_file():
        return PIN_FILE.read_text().strip()
    return SIMD_LIB_COMMIT


def vendor_root() -> Path:
    if not (VENDOR / "src" / "lib.rt").is_file():
        raise FileNotFoundError(f"vendored {SIMD_CRATE} missing at {VENDOR}")
    return VENDOR


def lib_rt() -> Path:
    return vendor_root() / "src" / "lib.rt"


def lib_specs() -> Path:
    return vendor_root() / "specs" / "Lib.antt"


def lib_proofs() -> Path:
    return vendor_root() / "proofs" / "Lib.antt"


def ensure_verified(cache: KernelCache | None = None) -> dict:
    """Verify the frozen crate once and reuse its `rti`/`contracts`/`theorem`/`rtb`."""
    global _cached
    with _lock:
        if _cached is not None and Path(_cached["theorem"]).is_file():
            return _cached
        _cached = _verify(cache)
        return _cached


def _verify(cache: KernelCache | None) -> dict:
    from rattle_core.compile import (
        _logic_args,
        _proof_lib,
        _run_rattle,
        proof_execroot,
    )

    root = proof_execroot()
    if root is None:
        raise RuntimeError(
            "verifying rattle_simd_lib needs a proof execroot "
            "(set RATTLE_PROOF_EXECROOT or install rattleup under ~/.rattle)"
        )
    lib = _proof_lib(root)
    if lib is None:
        raise RuntimeError("proof execroot is missing library theorems")
    cache = cache or KernelCache()
    key = fingerprint(
        {
            "crate": SIMD_CRATE,
            "pin": pinned_commit(),
            "rattle": PINNED_COMMIT,
            "processor": SIMD_PROCESSOR,
            "lib_rt": lib_rt().read_text(),
            "lib_specs": lib_specs().read_text(),
            "lib_proofs": lib_proofs().read_text(),
        }
    )
    out = cache.entry("simd-lib-" + key[:16]).directory / SIMD_CRATE
    out.mkdir(parents=True, exist_ok=True)
    iface = out / f"{SIMD_CRATE}.rti"
    cgiface = out / f"{SIMD_CRATE}.rtc"
    bodies = out / f"{SIMD_CRATE}.rtb"
    export = out / f"{SIMD_CRATE}.rtg"
    contracts = out / f"{SIMD_CRATE}.contracts"
    theorem = out / f"{SIMD_CRATE}.theorem"
    typing = out / f"{SIMD_CRATE}.typing"
    if theorem.is_file() and iface.is_file() and bodies.is_file() and contracts.is_file():
        return _info(iface, cgiface, bodies, contracts, theorem, typing)

    compiler = str(rattle_bin())
    std_ifaces = [str(lib / "library" / crate / f"{crate}.rti") for crate in LIBRARY_CRATES]
    std_cg = [str(lib / "library" / crate / f"{crate}.rtc") for crate in LIBRARY_CRATES]
    src = str(lib_rt())
    threads = str(int(os.environ.get("RATTLE_THREADS", "4")))

    def step(cmd: list[str], output: Path) -> None:
        code, log, _ = _run_rattle(cmd, root)
        if code != 0 or not output.is_file():
            raise RuntimeError(f"{SIMD_CRATE} {' '.join(cmd[1:3])} failed ({code}):\n{log[-4000:]}")

    iface_cmd = [
        compiler,
        "interface",
        "--crate-name",
        SIMD_CRATE,
        "--output",
        str(iface),
        "--codegen-output",
        str(cgiface),
        "--threads",
        threads,
    ]
    for path in std_ifaces:
        iface_cmd += ["--interface", path]
    for path in std_cg:
        iface_cmd += ["--codegen-interface", path]
    iface_cmd.append(src)
    step(iface_cmd, iface)

    bodies_cmd = [
        compiler,
        "bodies",
        "--crate-name",
        SIMD_CRATE,
        "--output",
        str(bodies),
        "--export-output",
        str(export),
        "--threads",
        threads,
    ]
    for path in std_ifaces:
        bodies_cmd += ["--interface", path]
    for path in std_cg:
        bodies_cmd += ["--codegen-interface", path]
    bodies_cmd.append(src)
    step(bodies_cmd, bodies)

    contracts_cmd = [
        compiler,
        "contracts",
        "--crate-name",
        SIMD_CRATE,
        "--library-crates",
        ",".join(LIBRARY_CRATES),
        "--output",
        str(contracts),
        "--threads",
        threads,
        "--untracked",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
    ]
    for path in std_ifaces:
        contracts_cmd += ["--interface", path]
    for path in std_cg:
        contracts_cmd += ["--codegen-interface", path]
    for crate in LIBRARY_CRATES:
        contracts_cmd += ["--contracts", str(lib / "library" / crate / f"{crate}.contracts")]
    contracts_cmd += ["--antt", f"Lib.antt={lib_specs()}", src]
    step(contracts_cmd, contracts)

    theorem_cmd = [
        compiler,
        "theorem",
        "--crate-name",
        SIMD_CRATE,
        "--output",
        str(theorem),
        "--threads",
        threads,
        "--untracked",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
        "--processor",
        SIMD_PROCESSOR,
    ]
    for path in std_ifaces:
        theorem_cmd += ["--interface", path]
    for path in std_cg:
        theorem_cmd += ["--codegen-interface", path]
    for crate in LIBRARY_CRATES:
        theorem_cmd += ["--contracts", str(lib / "library" / crate / f"{crate}.contracts")]
    theorem_cmd += [
        "--contracts",
        str(contracts),
        "--antt",
        f"Lib.antt={lib_proofs()}",
        src,
    ]
    step(theorem_cmd, theorem)

    typing_cmd = [
        compiler,
        "typing",
        "--crate-name",
        SIMD_CRATE,
        "--output",
        str(typing),
        "--threads",
        threads,
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
    ]
    for crate in LIBRARY_CRATES:
        typing_cmd += ["--contracts", str(lib / "library" / crate / f"{crate}.contracts")]
    typing_cmd.append(str(theorem))
    step(typing_cmd, typing)

    return _info(iface, cgiface, bodies, contracts, theorem, typing)


def _info(iface, cgiface, bodies, contracts, theorem, typing) -> dict:
    return {
        "name": SIMD_CRATE,
        "rti": str(iface),
        "rtc": str(cgiface),
        "rtb": str(bodies),
        "contracts": str(contracts),
        "theorem": str(theorem),
        "typing": str(typing),
        "pin": pinned_commit(),
        "processor": SIMD_PROCESSOR,
    }
