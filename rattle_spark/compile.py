"""Compile generated Rattle kernels, optionally with a proof verdict."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from rattle_spark.cache import CacheEntry, KernelCache, fingerprint
from rattle_spark.codegen import generate_program
from rattle_spark.ir import IR_VERSION, Project
from rattle_spark.toolchain import LIBRARY_CRATES, library_rti, rattle_bin, rattle_root


@dataclass
class CompileResult:
    key: str
    binary: Path
    source: Path
    cache_hit: bool
    proved: bool
    compile_seconds: float
    verify_seconds: float
    verdict: str
    log: str


def kernel_key(project: Project, proved: bool) -> str:
    return fingerprint(
        {
            "ir": IR_VERSION,
            "canonical": project.canonical(),
            "proved": proved,
            "rattle": _rattle_id(),
            "compiler": "rattle-spark-0.1.0",
        }
    )


def compile_project(
    project: Project,
    cache: KernelCache | None = None,
    proved: bool = False,
) -> CompileResult:
    cache = cache or KernelCache()
    key = kernel_key(project, proved=proved)
    hit = cache.lookup(key)
    source_text = generate_program(project)
    from rattle_spark.specs import PROOFS, generate_specs

    specs_text = generate_specs(project)
    if hit is not None and hit.source.read_text() == source_text:
        meta = hit.meta.read_text()
        verdict_ok = (not proved) or (hit.directory / "kernel.verdict").is_file()
        if verdict_ok and (('"proved": true' in meta) == proved):
            return CompileResult(
                key=key,
                binary=hit.binary,
                source=hit.source,
                cache_hit=True,
                proved=proved,
                compile_seconds=0.0,
                verify_seconds=0.0,
                verdict="cache-hit",
                log="",
            )

    entry = cache.entry(key)
    entry.source.write_text(source_text)
    (entry.directory / "specs").mkdir(exist_ok=True)
    (entry.directory / "proofs").mkdir(exist_ok=True)
    (entry.directory / "specs" / "Lib.antt").write_text(specs_text)
    (entry.directory / "proofs" / "Lib.antt").write_text(PROOFS)
    started = time.perf_counter()
    if proved:
        result = _compile_proved(entry, source_text)
    else:
        result = _compile_unproved(entry)
    elapsed = time.perf_counter() - started
    result.compile_seconds = elapsed if not proved else result.compile_seconds
    if proved and result.verify_seconds == 0.0:
        result.verify_seconds = elapsed
    entry.meta.write_text(
        _meta_json(result, project)
    )
    return result


def _compile_unproved(entry: CacheEntry) -> CompileResult:
    binary = entry.binary
    cmd = _build_command(entry.source, binary, unproved=True)
    proc = subprocess.run(cmd, cwd=rattle_root(), capture_output=True, text=True)
    log = proc.stdout + proc.stderr
    if proc.returncode != 0 or not binary.is_file():
        raise RuntimeError(f"unproved Rattle build failed ({proc.returncode}):\n{log}")
    binary.chmod(0o755)
    return CompileResult(
        key=entry.key,
        binary=binary,
        source=entry.source,
        cache_hit=False,
        proved=False,
        compile_seconds=0.0,
        verify_seconds=0.0,
        verdict="unproved",
        log=log,
    )


def _compile_proved(entry: CacheEntry, source_text: str) -> CompileResult:
    """Build a static-PIE executable and require a Rattle verdict.

    A failed proof is an error. The caller asked for verification, so this
    path does not substitute an `--unproved` binary.
    """
    bazel = _bazel_proved(entry)
    if bazel is None:
        raise RuntimeError("proved build requires Bazel and the Rattle library theorems")
    return bazel


def _bazel_proved(entry: CacheEntry) -> CompileResult | None:
    if shutil.which("bazel") is None:
        return None
    # One workspace keeps the checked logic warm. A fresh module rechecks the
    # logic, which previously took several minutes on this VM.
    workspace = Path(os.environ.get("RATTLE_SPARK_PROOF_WS", entry.directory.parent / "proof-workspace"))
    package = "k" + entry.key[:16]
    module = workspace / package
    _write_bazel_workspace(workspace)
    _write_bazel_package(module, entry)
    env = os.environ.copy()
    env.setdefault("USE_BAZEL_VERSION", "9.3.1")
    started = time.perf_counter()
    # The default Linux sandbox on this VM failed to see the bootstrapped
    # compiler and hash_library.sh. Local spawn completed the same proof.
    proc = subprocess.run(
        ["bazel", "build", f"//{package}:kernel", "--spawn_strategy=local"],
        cwd=workspace,
        capture_output=True,
        text=True,
        env=env,
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    built = workspace / "bazel-bin" / package / "kernel"
    verdict = workspace / "bazel-bin" / package / "kernel.verdict"
    if proc.returncode != 0 or not built.is_file() or not verdict.is_file():
        raise RuntimeError(f"proved Rattle build failed ({proc.returncode}):\n{log}")
    shutil.copy2(built, entry.binary)
    entry.binary.chmod(0o755)
    shutil.copy2(verdict, entry.directory / "kernel.verdict")
    # The verdict covers the static-PIE program, including the functional
    # contract on eval_row. Spark extraction, the file codec, and the Python
    # driver stay outside that proof.
    return CompileResult(
        key=entry.key,
        binary=entry.binary,
        source=entry.source,
        cache_hit=False,
        proved=True,
        compile_seconds=elapsed,
        verify_seconds=elapsed,
        verdict="proved-functional-contract",
        log=log,
    )


def _write_bazel_workspace(workspace: Path) -> None:
    workspace.mkdir(parents=True, exist_ok=True)
    root = rattle_root()
    (workspace / "MODULE.bazel").write_text(
        'bazel_dep(name = "rattle")\n'
        "local_path_override(\n"
        '    module_name = "rattle",\n'
        f'    path = "{root}",\n'
        ")\n"
    )
    (workspace / ".bazelversion").write_text("9.3.1\n")
    if not (workspace / "BUILD.bazel").is_file():
        (workspace / "BUILD.bazel").write_text("# Proof workspace for generated Rattle kernels.\n")


def _write_bazel_package(module: Path, entry: CacheEntry) -> None:
    module.mkdir(parents=True, exist_ok=True)
    (module / "src").mkdir(exist_ok=True)
    (module / "src" / "main.rt").write_text(entry.source.read_text())
    specs = entry.directory / "specs" / "Lib.antt"
    proofs = entry.directory / "proofs" / "Lib.antt"
    (module / "specs").mkdir(exist_ok=True)
    (module / "proofs").mkdir(exist_ok=True)
    (module / "specs" / "Lib.antt").write_text(specs.read_text())
    (module / "proofs" / "Lib.antt").write_text(proofs.read_text())
    (module / "BUILD.bazel").write_text(
        'load("@rattle//bazel:rules.bzl", "rattle_binary")\n'
        "rattle_binary(\n"
        '    name = "kernel",\n'
        "    o3 = True,\n"
        '    deps = ["@rattle//library/std"],\n'
        ")\n"
    )


def _build_command(source: Path, binary: Path, unproved: bool) -> list[str]:
    cmd = [
        str(rattle_bin()),
        "build",
        "--crate-name",
        "kernel",
        "--output",
        str(binary),
        "--library-crates",
        ",".join(LIBRARY_CRATES),
    ]
    if unproved:
        cmd.append("--unproved")
    for crate in LIBRARY_CRATES:
        cmd.append(f"{crate}={library_rti(crate)}")
    deps = ",".join(["core", "std"])
    cmd.append(f"kernel={source},{deps}")
    return cmd


def _rattle_id() -> str:
    try:
        path = rattle_bin()
    except FileNotFoundError:
        return "missing"
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meta_json(result: CompileResult, project: Project) -> str:
    import json

    return json.dumps(
        {
            "key": result.key,
            "proved": result.proved,
            "verdict": result.verdict,
            "canonical": project.canonical(),
            "cache_hit": result.cache_hit,
        },
        indent=2,
    )
