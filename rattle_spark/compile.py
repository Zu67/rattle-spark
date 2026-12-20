"""Compile generated Rattle kernels, optionally with a proof verdict."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from rattle_spark.cache import CacheEntry, KernelCache, fingerprint
from rattle_spark.codegen import coerce_variant, generate_program
from rattle_spark.ir import IR_VERSION, Project
from rattle_spark.toolchain import LIBRARY_CRATES, library_rti, rattle_bin, rattle_root
from rattle_spark.variants import KernelVariant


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


def kernel_key(
    project: Project,
    proved: bool,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    spec_project = spec_project or project
    variant = coerce_variant(variant)
    return fingerprint(
        {
            "ir": IR_VERSION,
            "canonical": project.canonical(),
            "spec_canonical": spec_project.canonical(),
            "proved": proved,
            "rattle": _rattle_id(),
            "compiler": "rattle-spark-0.1.6",
            "variant": variant.value,
        }
    )


def contract_bundle(
    project: Project,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> tuple[str, str, str, str]:
    """Kernel body from the implementation IR; root AnTT spec from pre-opt IR.

    Helper contracts are bound to the body tree by structural identity in the
    pre-opt spec tree (F-025). `agrees` / `batch_agrees` stay on the original
    pre-optimization expression so an optimizer rewrite cannot hide in both
    spec and impl. `variant` changes only the generated body.
    """
    from rattle_spark.specs import generate_invariants, generate_proofs, generate_specs

    spec_project = spec_project or project
    variant = coerce_variant(variant)
    source_text = generate_program(project, spec_project=spec_project, variant=variant)
    specs_text = generate_specs(spec_project, impl_project=project)
    proofs_text = generate_proofs(project, spec_project=spec_project)
    invariants_text = generate_invariants(project)
    return source_text, specs_text, proofs_text, invariants_text


def run_theorem(
    project: Project,
    source_text: str | None = None,
    work: Path | None = None,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> tuple[bool, str, float]:
    """Run `rattle theorem` (or `rattle-run --proved` if no execroot).

    Used for fast kernel checks and negative mutation tests. A mutated body
    that still type-checks should make theorem return non-zero.
    """
    spec_project = spec_project or project
    variant = coerce_variant(variant)
    bundle_source, specs_text, proofs_text, invariants_text = contract_bundle(
        project, spec_project=spec_project, variant=variant
    )
    if source_text is None:
        source_text = bundle_source
    root_dir = work or Path("/tmp/rattle-spark-theorem")
    root_dir.mkdir(parents=True, exist_ok=True)
    key = kernel_key(project, proved=True, spec_project=spec_project, variant=variant)[:16]
    entry = CacheEntry(key=key, directory=root_dir / key)
    entry.directory.mkdir(parents=True, exist_ok=True)
    (entry.directory / "specs").mkdir(exist_ok=True)
    (entry.directory / "proofs").mkdir(exist_ok=True)
    entry.source.write_text(source_text)
    (entry.directory / "specs" / "Lib.antt").write_text(specs_text)
    (entry.directory / "proofs" / "Lib.antt").write_text(proofs_text)
    (entry.directory / "proofs" / "Invariants.antt").write_text(invariants_text)
    if proof_execroot() is not None:
        return _run_theorem_entry(entry)
    return _run_theorem_rattle_run(entry)


def compile_project(
    project: Project,
    cache: KernelCache | None = None,
    proved: bool = False,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> CompileResult:
    cache = cache or KernelCache()
    spec_project = spec_project or project
    variant = coerce_variant(variant)
    key = kernel_key(project, proved=proved, spec_project=spec_project, variant=variant)
    hit = cache.lookup(key)
    source_text, specs_text, proofs_text, invariants_text = contract_bundle(
        project, spec_project, variant=variant
    )
    specs_path = (hit.directory / "specs" / "Lib.antt") if hit is not None else None
    if (
        hit is not None
        and hit.source.read_text() == source_text
        and specs_path is not None
        and specs_path.is_file()
        and specs_path.read_text() == specs_text
    ):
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
    (entry.directory / "proofs" / "Lib.antt").write_text(proofs_text)
    (entry.directory / "proofs" / "Invariants.antt").write_text(invariants_text)
    started = time.perf_counter()
    if proved:
        result = _compile_proved(entry, source_text)
    else:
        result = _compile_unproved(entry)
    elapsed = time.perf_counter() - started
    result.compile_seconds = elapsed if not proved else result.compile_seconds
    if proved and result.verify_seconds == 0.0:
        result.verify_seconds = elapsed
    entry.meta.write_text(_meta_json(result, project, spec_project, variant=variant))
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
    direct = _direct_proved(entry)
    if direct is not None:
        return direct
    via_run = _rattle_run_proved(entry)
    if via_run is not None:
        return via_run
    bazel = _bazel_proved(entry)
    if bazel is None:
        raise RuntimeError("proved build requires Bazel and the Rattle library theorems")
    return bazel


def _rattle_run_proved(entry: CacheEntry) -> CompileResult | None:
    """`rattle-run --proved --release` is `rattle verdict -O3` with library proofs."""
    home = _rattle_run_home()
    if home is None:
        return None
    crate = entry.directory
    (crate / "src").mkdir(exist_ok=True)
    (crate / "src" / "main.rt").write_text(entry.source.read_text())
    binary = entry.binary
    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(home / "bin" / "rattle-run"),
            "--proved",
            "--release",
            "--build-only",
            "--name",
            "kernel",
            "-o",
            str(binary),
            str(crate),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "RATTLE_HOME": str(home)},
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    if proc.returncode != 0 or not binary.is_file():
        raise RuntimeError(f"rattle-run --proved --release failed ({proc.returncode}):\n{log}")
    binary.chmod(0o755)
    marker = entry.directory / "kernel.verdict"
    if marker.exists():
        marker.chmod(0o644)
    marker.write_text(
        "rattle verdict -O3\n"
        f"rattle-run=--proved --release\n"
        f"verdict_seconds={elapsed:.3f}\n"
    )
    return CompileResult(
        key=entry.key,
        binary=binary,
        source=entry.source,
        cache_hit=False,
        proved=True,
        compile_seconds=elapsed,
        verify_seconds=elapsed,
        verdict="proved-batch-contract",
        log=log,
    )


_LOGIC = (
    ("std", "antt/lib/src"),
    ("native", "antt/lib/native/src"),
    ("collections", "antt/port/collections/src"),
    ("seplogic", "antt/port/seplogic/src"),
    ("RattleIntegers", "logic/semantics/integers/src"),
    ("RattleTrees", "logic/semantics/trees/src"),
    ("RattleIeee", "logic/semantics/ieee/src"),
    ("RattleLanguage", "logic/semantics/language/src"),
    ("RattleTypeCheck", "logic/guarantees/typecheck/src"),
    ("RattleMemory", "logic/semantics/memory/src"),
    ("RattleDenotation", "logic/semantics/denotation/src"),
    ("RattleMachine", "logic/semantics/machine/src"),
    ("RattleGuarantees", "logic/guarantees/src"),
    ("RattleLinuxInputs", "logic/linux/inputs/src"),
    ("RattleAssembly", "logic/assembly/src"),
    ("RattleRoutines", "logic/routines/src"),
    ("RattleCallTable", None),
    ("RattleLinux", "logic/linux/calls/src"),
    ("RattleAssertions", "logic/assertions/src"),
    ("RattleTriples", "logic/triples/src"),
    ("RattleOwnership", "logic/ownership/src"),
    ("RattleSpecs", "logic/specs/src"),
    ("RattleLinuxSignatures", "logic/linux/signatures/src"),
    ("RattleDescriptions", "logic/descriptions/src"),
    ("RattleGenerated", "logic/generated/src"),
    ("RattleSep", "logic/sep/src"),
    ("RattleTypes", "logic/types/src"),
    ("RattleContracts", "logic/contracts/src"),
    ("RattleStatements", "logic/statements/src"),
    ("RattleCoroutines", "logic/coroutines/src"),
    ("RattleTyping", "logic/typing/src"),
    ("RattleFutures", "logic/futures/src"),
    ("RattleGlue", "logic/glue/src"),
    ("reals", "antt/lib/reals/src"),
    ("RattleFloats", "logic/floats/src"),
    ("RattleForeign", "logic/foreign/src"),
    ("RattleSwapping", "logic/swapping/src"),
    ("text", "antt/lib/native-text/src"),
    ("RattleChecker", "logic/checker/src"),
    ("RattleLinuxDescriptors", "logic/linux/descriptors/src"),
    ("RattleReordering", "logic/reordering/src"),
)


def _proof_ready(root: Path) -> bool:
    lib = root / "bazel-out/k8-fastbuild/bin/external/rattle+"
    return (
        (lib / "library/std/std.theorem").is_file()
        and (lib / "library/std/std.rtb").is_file()
        and (lib / "bazel/checked_logic").is_dir()
        and (lib / "bazel/checked_linux_logic").is_dir()
        and (lib / "bazel/logic.hashes").is_file()
        and (lib / "bazel/linux_logic.hashes").is_file()
    )


def proof_execroot() -> Path | None:
    """Bazel execroot that already holds library theorems and checked logic."""
    env = os.environ.get("RATTLE_PROOF_EXECROOT")
    if env and _proof_ready(Path(env)):
        return Path(env)
    cache = Path.home() / ".cache/bazel/_bazel_ubuntu"
    if not cache.is_dir():
        return None
    for child in sorted(cache.iterdir()):
        root = child / "execroot/_main"
        if _proof_ready(root):
            return root
    return None


def _logic_args(root: Path, linux_host: bool) -> list[str]:
    args: list[str] = []
    rattle = root / "external/rattle+"
    for name, rel in _LOGIC:
        if rel is None:
            path = root / "external/rattle++call_table+call_table/src"
        else:
            path = rattle / rel
        args.extend(["--logic", f"{name}={path}"])
    if linux_host:
        args.extend(["--logic", f"RattleLinuxHost={rattle / 'logic/linux/host/src'}"])
    return args


def _run_rattle(cmd: list[str], cwd: Path) -> tuple[int, str, float]:
    started = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr, time.perf_counter() - started


def _run_theorem_entry(entry: CacheEntry) -> tuple[bool, str, float]:
    """Contracts + theorem for an already-written cache entry."""
    root = proof_execroot()
    if root is None:
        return False, "no proof execroot (library theorems / checked logic missing)", 0.0
    lib = root / "bazel-out/k8-fastbuild/bin/external/rattle+"
    source = entry.directory / "src"
    source.mkdir(exist_ok=True)
    main = source / "main.rt"
    main.write_text(entry.source.read_text())
    specs = entry.directory / "specs" / "Lib.antt"
    proofs = entry.directory / "proofs" / "Lib.antt"
    invariants = entry.directory / "proofs" / "Invariants.antt"
    contracts = entry.directory / "kernel.contracts"
    theorem = entry.directory / "kernel.theorem"
    compiler = str(rattle_bin())
    logs: list[str] = []
    started = time.perf_counter()

    contracts_cmd = [
        compiler,
        "contracts",
        "--crate-name",
        "kernel",
        "--library-crates",
        ",".join(LIBRARY_CRATES),
        "--output",
        str(contracts),
        "--threads",
        "4",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
        "--interface",
        str(lib / "library/core/core.rti"),
        "--interface",
        str(lib / "library/std/std.rti"),
    ]
    for crate in LIBRARY_CRATES:
        contracts_cmd.extend(["--contracts", str(lib / "library" / crate / f"{crate}.contracts")])
    contracts_cmd.extend(["--antt", f"Lib.antt={specs}", "--untracked", str(main)])
    code, log, _ = _run_rattle(contracts_cmd, root)
    logs.append(log)
    if code != 0:
        return False, "".join(logs), time.perf_counter() - started

    theorem_cmd = [
        compiler,
        "theorem",
        "--crate-name",
        "kernel",
        "--output",
        str(theorem),
        "--threads",
        "4",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
        "--interface",
        str(lib / "library/core/core.rti"),
        "--interface",
        str(lib / "library/std/std.rti"),
    ]
    for crate in LIBRARY_CRATES:
        theorem_cmd.extend(["--contracts", str(lib / "library" / crate / f"{crate}.contracts")])
    theorem_cmd.extend(
        [
            "--antt",
            f"Lib.antt={proofs}",
            "--antt",
            f"Invariants.antt={invariants}",
            "--spec",
            f"Lib.antt={specs}",
            "--untracked",
            str(main),
        ]
    )
    code, log, _ = _run_rattle(theorem_cmd, root)
    logs.append(log)
    ok = code == 0 and theorem.is_file()
    return ok, "".join(logs), time.perf_counter() - started


def _rattle_run_home() -> Path | None:
    env = os.environ.get("RATTLE_HOME")
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend(
        [
            Path.home() / ".rattle",
            Path("/tmp/rattleup/rattle-x86_64-linux"),
        ]
    )
    for path in candidates:
        if (path / "bin" / "rattle-run").is_file() and (path / "bin" / "rattle").is_file():
            return path
    return None


def _run_theorem_rattle_run(entry: CacheEntry) -> tuple[bool, str, float]:
    """Fall back to `rattle-run --proved --release --build-only`.

    That command includes `rattle theorem`. Used when no Bazel execroot is
    present. A mutated body should make it return non-zero.
    """
    home = _rattle_run_home()
    if home is None:
        return False, "no proof execroot and no rattle-run (set RATTLE_HOME or RATTLE_ROOT)", 0.0
    crate = entry.directory
    (crate / "src").mkdir(exist_ok=True)
    (crate / "src" / "main.rt").write_text(entry.source.read_text())
    binary = crate / "kernel"
    started = time.perf_counter()
    proc = subprocess.run(
        [
            str(home / "bin" / "rattle-run"),
            "--proved",
            "--release",
            "--build-only",
            "--name",
            "kernel",
            "-o",
            str(binary),
            str(crate),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "RATTLE_HOME": str(home)},
    )
    log = proc.stdout + proc.stderr
    ok = proc.returncode == 0 and binary.is_file()
    return ok, log, time.perf_counter() - started


def _direct_proved(entry: CacheEntry) -> CompileResult | None:
    """Prove and verdict the generated program with the Rattle CLI.

    Library theorems and checked logic come from an existing Bazel execroot.
    This path does not rebuild those libraries. Contracts do not receive
    `Invariants.antt`; the theorem step does.
    """
    root = proof_execroot()
    if root is None:
        return None
    lib = root / "bazel-out/k8-fastbuild/bin/external/rattle+"
    source = entry.directory / "src"
    source.mkdir(exist_ok=True)
    main = source / "main.rt"
    main.write_text(entry.source.read_text())
    specs = entry.directory / "specs" / "Lib.antt"
    proofs = entry.directory / "proofs" / "Lib.antt"
    invariants = entry.directory / "proofs" / "Invariants.antt"
    contracts = entry.directory / "kernel.contracts"
    theorem = entry.directory / "kernel.theorem"
    bodies = entry.directory / "kernel.rtb"
    binary = entry.binary
    compiler = str(rattle_bin())
    logs: list[str] = []
    started = time.perf_counter()

    contracts_cmd = [
        compiler,
        "contracts",
        "--crate-name",
        "kernel",
        "--library-crates",
        ",".join(LIBRARY_CRATES),
        "--output",
        str(contracts),
        "--threads",
        "4",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
        "--interface",
        str(lib / "library/core/core.rti"),
        "--interface",
        str(lib / "library/std/std.rti"),
    ]
    for crate in LIBRARY_CRATES:
        contracts_cmd.extend(["--contracts", str(lib / "library" / crate / f"{crate}.contracts")])
    contracts_cmd.extend(["--antt", f"Lib.antt={specs}", "--untracked", str(main)])
    code, log, _ = _run_rattle(contracts_cmd, root)
    logs.append(log)
    if code != 0:
        raise RuntimeError(f"proved contracts failed ({code}):\n{log}")

    theorem_cmd = [
        compiler,
        "theorem",
        "--crate-name",
        "kernel",
        "--output",
        str(theorem),
        "--threads",
        "4",
        "--logic-hashes",
        str(lib / "bazel/logic.hashes"),
        *_logic_args(root, linux_host=False),
        "--checked-logic",
        str(lib / "bazel/checked_logic"),
        "--interface",
        str(lib / "library/core/core.rti"),
        "--interface",
        str(lib / "library/std/std.rti"),
    ]
    for crate in LIBRARY_CRATES:
        theorem_cmd.extend(["--contracts", str(lib / "library" / crate / f"{crate}.contracts")])
    theorem_cmd.extend(
        [
            "--antt",
            f"Lib.antt={proofs}",
            "--antt",
            f"Invariants.antt={invariants}",
            "--spec",
            f"Lib.antt={specs}",
            "--untracked",
            str(main),
        ]
    )
    code, log, theorem_seconds = _run_rattle(theorem_cmd, root)
    logs.append(log)
    if code != 0 or not theorem.is_file():
        raise RuntimeError(f"proved theorem failed ({code}):\n{log}")

    bodies_cmd = [
        compiler,
        "bodies",
        "--crate-name",
        "kernel",
        "--threads",
        "1",
        "--output",
        str(bodies),
        "--interface",
        str(lib / "library/core/core.rti"),
        "--interface",
        str(lib / "library/std/std.rti"),
        "--codegen-interface",
        str(lib / "library/core/core.rtc"),
        "--codegen-interface",
        str(lib / "library/std/std.rtc"),
        "--export-output",
        str(entry.directory / "kernel.rtg"),
        str(main),
    ]
    code, log, _ = _run_rattle(bodies_cmd, root)
    logs.append(log)
    if code != 0 or not bodies.is_file():
        raise RuntimeError(f"proved bodies failed ({code}):\n{log}")

    verdict_cmd = [
        compiler,
        "verdict",
        "--crate-name",
        "kernel",
        "--output",
        str(binary),
        "--threads",
        "4",
        "--logic-hashes",
        str(lib / "bazel/linux_logic.hashes"),
        *_logic_args(root, linux_host=True),
        "--checked-logic",
        str(lib / "bazel/checked_linux_logic"),
        "-O3",
    ]
    for crate in LIBRARY_CRATES:
        verdict_cmd.extend(["--bodies", str(lib / "library" / crate / f"{crate}.rtb")])
    verdict_cmd.extend(["--bodies", str(bodies)])
    for crate in LIBRARY_CRATES:
        verdict_cmd.append(str(lib / "library" / crate / f"{crate}.theorem"))
    verdict_cmd.append(str(theorem))
    code, log, verdict_seconds = _run_rattle(verdict_cmd, root)
    logs.append(log)
    if code != 0 or not binary.is_file():
        raise RuntimeError(f"proved verdict failed ({code}):\n{log}")
    binary.chmod(0o755)
    # The CLI verdict writes the static-PIE executable. Record that success
    # beside it so a cache hit can require the same artifact Bazel produced.
    # A prior Bazel copy of `kernel.verdict` may be mode 0555.
    marker = entry.directory / "kernel.verdict"
    if marker.exists():
        marker.chmod(0o644)
    marker.write_text(
        "rattle verdict -O3\n"
        f"theorem_seconds={theorem_seconds:.3f}\n"
        f"verdict_seconds={verdict_seconds:.3f}\n"
    )
    elapsed = time.perf_counter() - started
    return CompileResult(
        key=entry.key,
        binary=binary,
        source=entry.source,
        cache_hit=False,
        proved=True,
        compile_seconds=elapsed,
        verify_seconds=elapsed,
        verdict="proved-batch-contract",
        log="".join(logs),
    )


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
    marker = entry.directory / "kernel.verdict"
    if marker.exists():
        marker.chmod(0o644)
    shutil.copy2(verdict, marker)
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
    invariants = entry.directory / "proofs" / "Invariants.antt"
    (module / "specs").mkdir(exist_ok=True)
    (module / "proofs").mkdir(exist_ok=True)
    (module / "specs" / "Lib.antt").write_text(specs.read_text())
    (module / "proofs" / "Lib.antt").write_text(proofs.read_text())
    if invariants.is_file():
        (module / "proofs" / "Invariants.antt").write_text(invariants.read_text())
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


def _meta_json(
    result: CompileResult,
    project: Project,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    import json

    spec_project = spec_project or project
    variant = coerce_variant(variant)
    return json.dumps(
        {
            "key": result.key,
            "proved": result.proved,
            "verdict": result.verdict,
            "canonical": project.canonical(),
            "spec_canonical": spec_project.canonical(),
            "spec_from": "pre-optimization",
            "variant": variant.value,
            "cache_hit": result.cache_hit,
        },
        indent=2,
    )
