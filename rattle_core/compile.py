"""Compile generated Rattle kernels, optionally with a proof verdict."""

from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from rattle_core.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    VERDICT_UNPROVED_SO,
    reject_proved_shared_library,
    so_is_not_a_verdict,
)
from rattle_core.cache import CacheEntry, KernelCache, fingerprint
from rattle_core.codegen import coerce_variant, generate_library, generate_program
from rattle_core.ir import IR_VERSION, Project
from rattle_core.toolchain import (
    LIBRARY_CRATES,
    library_rtb,
    library_rtc,
    library_rti,
    rattle_bin,
    rattle_root,
)
from rattle_core.variants import KernelVariant


def needs_simd_lib(source_text: str, proofs_text: str = "") -> bool:
    """True when Rust or AnTT proofs mention `rattle_simd_lib` (F-079).

    Variant E `SELECT a IS NULL` may emit no `rattle_simd_lib::` in Rust
    (`let bits = !in_0_valid`) while proofs still `use Rattle.rattle_simd_lib`.
    """
    blob = f"{source_text}\n{proofs_text}"
    return "rattle_simd_lib" in blob


def _simd_dep(source_text: str, proofs_text: str = "") -> dict | None:
    """Verified `rattle_simd_lib` artifacts when the kernel or proofs need it."""
    if not needs_simd_lib(source_text, proofs_text):
        return None
    from rattle_core.simd_lib import SIMD_PROCESSOR, ensure_verified

    info = ensure_verified()
    info = dict(info)
    info["processor"] = SIMD_PROCESSOR
    return info


def _entry_proofs_text(entry: CacheEntry) -> str:
    proofs = entry.directory / "proofs" / "Lib.antt"
    if proofs.is_file():
        return proofs.read_text()
    return ""


def _add_simd_interfaces(cmd: list[str], dep: dict) -> None:
    cmd.extend(["--interface", dep["rti"], "--codegen-interface", dep["rtc"]])


def _add_simd_contracts(cmd: list[str], dep: dict) -> None:
    cmd.extend(["--contracts", dep["contracts"]])


def _add_simd_processor(cmd: list[str], dep: dict) -> None:
    cmd.extend(["--processor", dep["processor"]])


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


@dataclass
class LibraryCompileResult:
    """Result of linking an unproved C-ABI ``.so``.

    ``proved`` is always False. This is not a ``rattle verdict`` artifact.
    """

    key: str
    shared_object: Path
    source: Path
    abi_path: Path
    cache_hit: bool
    compile_seconds: float
    log: str
    proved: bool = False
    verdict: str = VERDICT_UNPROVED_SO
    proof_boundary: str = PROOF_BOUNDARY_SO
    artifact: str = ARTIFACT_SHARED_LIBRARY

    def __post_init__(self) -> None:
        if self.proved or self.verdict != VERDICT_UNPROVED_SO:
            reject_proved_shared_library()


def kernel_key(
    project: Project,
    proved: bool,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> str:
    spec_project = spec_project or project
    variant = coerce_variant(variant)
    from rattle_core.planner import current_decomposition

    decomp = current_decomposition()
    return fingerprint(
        {
            "ir": IR_VERSION,
            "canonical": project.canonical(),
            "spec_canonical": spec_project.canonical(),
            "proved": proved,
            "rattle": _rattle_id(),
            "compiler": "rattle-spark-0.1.14-simd",
            "variant": variant.value,
            "decomp": decomp.fingerprint,
        }
    )


def contract_bundle(
    project: Project,
    spec_project: Project | None = None,
    variant: KernelVariant | str | None = None,
) -> tuple[str, str, str, str]:
    """Kernel body from the implementation IR; root AnTT spec from pre-opt IR.

    Helper contracts are bound to the body tree by pre-opt subtree origin
    (F-036) falling back to structural identity (F-025). `agrees` /
    `batch_agrees` stay on the original pre-optimization expression so an
    optimizer rewrite cannot hide in both spec and impl. `variant` changes
    only the generated body.
    """
    from rattle_core.specs import generate_invariants, generate_proofs, generate_specs

    spec_project = spec_project or project
    variant = coerce_variant(variant)
    source_text = generate_program(project, spec_project=spec_project, variant=variant)
    specs_text = generate_specs(spec_project, impl_project=project)
    proofs_text = generate_proofs(project, spec_project=spec_project, variant=variant)
    invariants_text = generate_invariants(project, variant=variant)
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


def library_key(project: Project) -> str:
    return fingerprint(
        {
            "ir": IR_VERSION,
            "canonical": project.canonical(),
            "artifact": ARTIFACT_SHARED_LIBRARY,
            "proved": False,
            "link": PROOF_BOUNDARY_SO,
            "rattle": _rattle_id(),
            "compiler": "rattle-spark-abi-0.2-o3-wp",
            "object": "-O3 --whole-program",
        }
    )


def compile_library(
    project: Project,
    cache: KernelCache | None = None,
    proved: bool = False,
) -> LibraryCompileResult:
    """Link a C-ABI ``.so`` with ``rattle object -O3 --whole-program`` and
    ``rattle link --unproved --image``.

    ``proved=True`` is rejected. Rattle does not accept these libraries under
    ``rattle verdict`` or ``rattle verdict --image``.
    """
    if proved:
        reject_proved_shared_library()
    cache = cache or KernelCache()
    key = library_key(project)
    source_text = generate_library(project)
    hit = cache.lookup_library(key)
    if hit is not None and hit.library_source.read_text() == source_text:
        meta = hit.meta.read_text()
        if '"proved": true' in meta or VERDICT_UNPROVED_SO not in meta:
            raise RuntimeError("refusing a library cache entry marked proved")
        return LibraryCompileResult(
            key=key,
            shared_object=hit.shared_object,
            source=hit.library_source,
            abi_path=hit.abi,
            cache_hit=True,
            compile_seconds=0.0,
            log="",
        )

    entry = cache.entry(key)
    entry.library_source.write_text(source_text)
    _write_abi_json(entry, project)
    started = time.perf_counter()
    log = _link_unproved_so(entry)
    elapsed = time.perf_counter() - started
    entry.meta.write_text(
        json_dumps(
            {
                "key": key,
                "proved": False,
                "verdict": VERDICT_UNPROVED_SO,
                "artifact": ARTIFACT_SHARED_LIBRARY,
                "proof_boundary": PROOF_BOUNDARY_SO,
                "not_a_verdict": so_is_not_a_verdict(),
                "canonical": project.canonical(),
                "cache_hit": False,
            }
        )
    )
    return LibraryCompileResult(
        key=key,
        shared_object=entry.shared_object,
        source=entry.library_source,
        abi_path=entry.abi,
        cache_hit=False,
        compile_seconds=elapsed,
        log=log,
    )


def json_dumps(payload: dict) -> str:
    import json

    return json.dumps(payload, indent=2) + "\n"


def _write_abi_json(entry: CacheEntry, project: Project) -> None:
    import json

    out_name, expr = project.outputs[0]
    entry.abi.write_text(
        json.dumps(
            {
                "artifact": ARTIFACT_SHARED_LIBRARY,
                "proof_boundary": PROOF_BOUNDARY_SO,
                "verdict": VERDICT_UNPROVED_SO,
                "proved": False,
                "symbol": "rattle_run_buffers",
                "inputs": [
                    {"name": field.name, "dtype": field.dtype.value}
                    for field in project.inputs
                ],
                "output": {"name": out_name, "dtype": expr.dtype.value},
            },
            indent=2,
        )
        + "\n"
    )


def _link_unproved_so(entry: CacheEntry) -> str:
    """Link an unproved C-ABI ``.so`` with ``-O3 --whole-program`` bodies.

    ``rattle object --baseline`` from source is not portable across library
    layouts and misses the whole-program speedup. This path writes the
    crate's bodies, then ``rattle object -O3 --whole-program`` with every
    crate's ``.rtb`` (including the std library artifacts from
    ``library_rtb``), then ``rattle link --unproved --image``. The result
    is still unproved: ``proved=True`` is rejected before this runs.
    """
    work = entry.directory / "so-build"
    work.mkdir(exist_ok=True)
    source = entry.library_source
    rti = work / "libkernel.rti"
    rtc = work / "libkernel.rtc"
    rtb = work / "libkernel.rtb"
    rtg = work / "libkernel.rtg"
    program = work / "program.rts"
    imports = work / "imports.o"
    image = work / "image.so"
    output = entry.shared_object
    compiler = str(rattle_bin())
    root = rattle_root()
    below: list[str] = []
    bodies: list[str] = [str(rtb)]
    for crate in LIBRARY_CRATES:
        below += [
            "--interface",
            str(library_rti(crate)),
            "--codegen-interface",
            str(library_rtc(crate)),
        ]
        bodies.append(str(library_rtb(crate)))
    common = ["--library-crates", ",".join(LIBRARY_CRATES)]
    logs: list[str] = []

    def run(cmd: list[str]) -> None:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        log = proc.stdout + proc.stderr
        logs.append(log)
        if proc.returncode != 0:
            raise RuntimeError(f"unproved .so step failed ({proc.returncode}): {cmd[1]}\n{log}")

    run(
        [
            compiler,
            "interface",
            "--crate-name",
            "libkernel",
            *below,
            *common,
            "--output",
            str(rti),
            "--codegen-output",
            str(rtc),
            str(source),
        ]
    )
    run(
        [
            compiler,
            "bodies",
            "--crate-name",
            "libkernel",
            "--output",
            str(rtb),
            "--export-output",
            str(rtg),
            *below,
            *common,
            str(source),
        ]
    )
    run(
        [
            compiler,
            "object",
            "-O3",
            "--whole-program",
            "--crate-name",
            "libkernel",
            *below,
            *common,
            "--output",
            str(program),
            *bodies,
        ]
    )
    run(
        [
            compiler,
            "imports",
            "--crate-name",
            "libkernel",
            "--output",
            str(imports),
            str(program),
        ]
    )
    gcc = subprocess.run(
        ["gcc", "-shared", "-fPIC", "-Wl,-z,nodelete", "-o", str(image), str(imports), "-lc"],
        capture_output=True,
        text=True,
    )
    logs.append(gcc.stdout + gcc.stderr)
    if gcc.returncode != 0:
        raise RuntimeError(f"gcc -shared failed ({gcc.returncode}):\n{gcc.stdout}{gcc.stderr}")
    run(
        [
            compiler,
            "link",
            "--unproved",
            "--crate-name",
            "libkernel",
            "--output",
            str(output),
            "--image",
            str(image),
            str(program),
        ]
    )
    if not output.is_file():
        raise RuntimeError("unproved .so link produced no shared object")
    return "\n".join(logs)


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
    if needs_simd_lib(entry.source.read_text(), _entry_proofs_text(entry)):
        return None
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


def _bazel_user() -> str:
    """Bazel cache directory uses ``_bazel_${USER}``, not a hardcoded login."""
    try:
        name = getpass.getuser()
        if name:
            return name
    except Exception:
        pass
    return os.environ.get("USER") or os.environ.get("LOGNAME") or os.environ.get("USERNAME") or "unknown"


def _proof_lib(root: Path) -> Path | None:
    """Directory that holds ``library/*/`` theorems and ``bazel/checked_logic``.

    Consuming workspaces put those under ``bazel-out/.../external/rattle+``.
    A Rattle source tree puts them under ``bazel-bin`` (or ``bazel-out/.../bin``).
    """
    candidates = (
        root / "bazel-out/k8-fastbuild/bin/external/rattle+",
        root / "bazel-bin",
        root / "bazel-out/k8-fastbuild/bin",
    )
    for lib in candidates:
        if (
            (lib / "library/std/std.theorem").is_file()
            and (lib / "library/std/std.rtb").is_file()
            and (lib / "bazel/checked_logic").is_dir()
            and (lib / "bazel/checked_linux_logic").is_dir()
            and (lib / "bazel/logic.hashes").is_file()
            and (lib / "bazel/linux_logic.hashes").is_file()
        ):
            return lib
    return None


def _proof_ready(root: Path) -> bool:
    return _proof_lib(root) is not None


def proof_execroot() -> Path | None:
    """Tree that already holds library theorems and checked logic.

    Looks at ``RATTLE_PROOF_EXECROOT``, ``RATTLE_ROOT`` (including its
    ``bazel-bin``), then ``~/.cache/bazel/_bazel_${USER}``. The Ubuntu
    login is not hardcoded.
    """
    env = os.environ.get("RATTLE_PROOF_EXECROOT")
    if env and _proof_ready(Path(env)):
        return Path(env)
    try:
        from rattle_core.toolchain import RATTLEUP_ROOT

        if _proof_ready(RATTLEUP_ROOT):
            return RATTLEUP_ROOT
    except Exception:
        pass
    try:
        root = rattle_root()
        if _proof_ready(root):
            return root
    except FileNotFoundError:
        pass
    cache = Path.home() / ".cache" / "bazel" / f"_bazel_{_bazel_user()}"
    if not cache.is_dir():
        return None
    for child in sorted(cache.iterdir()):
        root = child / "execroot/_main"
        if _proof_ready(root):
            return root
    return None


def _logic_root(root: Path) -> Path:
    consuming = root / "external/rattle+"
    return consuming if consuming.is_dir() else root


def _logic_args(root: Path, linux_host: bool) -> list[str]:
    args: list[str] = []
    rattle = _logic_root(root)
    for name, rel in _LOGIC:
        if rel is None:
            path = root / "external/rattle++call_table+call_table/src"
            if not path.is_dir():
                path = rattle / "external/rattle++call_table+call_table/src"
            if not path.is_dir():
                path = rattle / "external/+call_table+call_table/src"
            if not path.is_dir():
                path = root / "external/+call_table+call_table/src"
        else:
            path = rattle / rel
            if not path.is_dir() and rel.startswith("antt/"):
                sibling = rattle.parent / rel
                if sibling.is_dir():
                    path = sibling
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
    lib = _proof_lib(root)
    if lib is None:
        return False, "no proof execroot (library theorems / checked logic missing)", 0.0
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
    simd = _simd_dep(main.read_text(), proofs.read_text() if proofs.is_file() else "")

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
    if simd is not None:
        _add_simd_interfaces(contracts_cmd, simd)
        _add_simd_contracts(contracts_cmd, simd)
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
    if simd is not None:
        _add_simd_interfaces(theorem_cmd, simd)
        _add_simd_contracts(theorem_cmd, simd)
        _add_simd_processor(theorem_cmd, simd)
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
    if needs_simd_lib(entry.source.read_text(), _entry_proofs_text(entry)):
        if proof_execroot() is not None:
            return _run_theorem_entry(entry)
        return False, "SIMD kernels need a proof execroot for rattle_simd_lib", 0.0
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
    lib = _proof_lib(root)
    if lib is None:
        return None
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
    simd = _simd_dep(main.read_text(), proofs.read_text() if proofs.is_file() else "")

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
    if simd is not None:
        _add_simd_interfaces(contracts_cmd, simd)
        _add_simd_contracts(contracts_cmd, simd)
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
    if simd is not None:
        _add_simd_interfaces(theorem_cmd, simd)
        _add_simd_contracts(theorem_cmd, simd)
        _add_simd_processor(theorem_cmd, simd)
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
    if simd is not None:
        _add_simd_interfaces(bodies_cmd, simd)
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
    if simd is not None:
        _add_simd_processor(verdict_cmd, simd)
    for crate in LIBRARY_CRATES:
        verdict_cmd.extend(["--bodies", str(lib / "library" / crate / f"{crate}.rtb")])
    if simd is not None:
        verdict_cmd.extend(["--bodies", simd["rtb"]])
    verdict_cmd.extend(["--bodies", str(bodies)])
    for crate in LIBRARY_CRATES:
        verdict_cmd.append(str(lib / "library" / crate / f"{crate}.theorem"))
    if simd is not None:
        verdict_cmd.append(simd["theorem"])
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
