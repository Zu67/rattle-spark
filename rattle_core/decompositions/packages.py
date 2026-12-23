"""Standalone Rattle ``.rt`` / ``.antt`` orig==decomp proof packages.

The package is the same dialect as ``rattle_core.codegen`` / ``specs`` /
``compile.contract_bundle``: kernel body from the decomposed IR, root AnTT
``agrees`` from the original un-decomposed spec, helper ``*_agrees`` bound
by F-036 origin then F-025 structure.

Live ``rattle theorem`` / ``rattle verdict -O3`` run only when ``RATTLE_BIN``
is set (or the toolchain resolves via ``rattle_available()``). When
``RATTLE_BIN`` is unset, packages are still generated as text and
``verdict_claimed`` stays False — that is not a skip of the unit tests, and
it is not a verdict.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rattle_core.compile import contract_bundle, compile_project, run_theorem
from rattle_core.decompositions.engine import Decomposition
from rattle_core.frontends.native import tool_status
from rattle_core.helpers import MAX_INLINE_OPS, op_count
from rattle_core.toolchain import rattle_bin
from rattle_core.variants import KernelVariant

PINNED_COMMIT = "3237c1496bb7566637d2bacf51c67d8c984d4e56"

# Fragments that MUST appear so a later Rattle box cannot hit a dialect drift.
RT_REQUIRED = (
    "#![dialect(Rust)]",
    '#![targets("x86_64-linux")]',
    "fn eval_row(",
    "ensures { specs.agrees result",
    "Err(1)",
)

ANTT_REQUIRED = (
    "unfoldable pub e0_null",
    "unfoldable pub e0_val",
    "unfoldable pub e0_over",
    "abbrev pub agrees",
    "abbrev pub batch_agrees",
    "from std.Bool use cond",
    "from Rattle.core.specs.Numbers.Int use Fits, signed, unsigned, wrapped",
)

PROOF_REQUIRED = (
    "eval_row-returns known = grind",
    "eval_row-returns-then-overflow known = grind",
    "unfolding",
    "from Rattle.kernel.crate.needs use",
)


@dataclass
class DialectReport:
    ok: bool
    missing: list[str] = field(default_factory=list)


@dataclass
class ProofPackage:
    """Four-file Rattle crate plus metadata. Not a verdict until Rattle runs."""

    name: str
    language: str
    proof_class: str
    source_text: str
    specs_text: str
    proofs_text: str
    invariants_text: str
    orig_canonical: str
    decomp_canonical: str
    applied: list[str]
    helper_count: int
    orig_ops: int
    decomp_ops: int
    dialect: DialectReport
    rattle_present: bool
    verdict_claimed: bool = False
    theorem_ok: Optional[bool] = None
    theorem_log: str = ""
    verified_pie: Optional[Path] = None
    notes: list[str] = field(default_factory=list)

    @property
    def orig_eq_decomp_tree(self) -> bool:
        return self.orig_canonical == self.decomp_canonical


def rattle_available() -> bool:
    """True when this process should attempt live ``rattle theorem`` / verdict.

    ``RATTLE_BIN`` (or a built toolchain) is enough to *try*. Tests that need
    a full library execroot still go through ``compile_project(proved=True)``.
    """
    if os.environ.get("RATTLE_BIN"):
        return True
    status = tool_status()
    if status.get("rattle_bin"):
        return True
    try:
        rattle_bin()
        return True
    except FileNotFoundError:
        return False


def check_dialect(source: str, specs: str, proofs: str) -> DialectReport:
    missing: list[str] = []
    for fragment in RT_REQUIRED:
        if fragment not in source:
            missing.append(f"rt:{fragment}")
    for fragment in ANTT_REQUIRED:
        if fragment not in specs:
            missing.append(f"antt:{fragment}")
    for fragment in PROOF_REQUIRED:
        if fragment not in proofs:
            missing.append(f"proofs:{fragment}")
    if "fn h_e" in source:
        if "Err(code) => return Err(code)" not in source and "Err(code) =>" not in source:
            missing.append("rt:helper-Err-propagate")
        if "_agrees : Result" not in specs:
            missing.append("antt:helper-_agrees")
        if "h_e" not in proofs or "-returns known = grind" not in proofs:
            missing.append("proofs:helper-returns")
    if MAX_INLINE_OPS != 5:
        missing.append("helpers:MAX_INLINE_OPS!=5")
    return DialectReport(ok=not missing, missing=missing)


def emit_package(
    decomp: Decomposition,
    *,
    variant: KernelVariant | str | None = None,
) -> ProofPackage:
    """Generate orig-spec / decomp-body texts. Does not run Rattle."""
    source, specs, proofs, invariants = contract_bundle(
        decomp.decomp, spec_project=decomp.orig, variant=variant
    )
    dialect = check_dialect(source, specs, proofs)
    notes = list(decomp.notes)
    if decomp.helper_count:
        notes.append("compositional: each h_eN cone proves *_agrees; eval_row proves agrees")
    notes.append(f"pinned_rattle={PINNED_COMMIT}")
    notes.append(
        "proof: eval_row implements decomp IR; agrees is the original spec "
        "(value, NULL, overflow). AST identity is not assumed."
    )
    return ProofPackage(
        name=decomp.name,
        language=decomp.language,
        proof_class=decomp.proof_class,
        source_text=source,
        specs_text=specs,
        proofs_text=proofs,
        invariants_text=invariants,
        orig_canonical=decomp.orig.canonical(),
        decomp_canonical=decomp.decomp.canonical(),
        applied=list(decomp.applied),
        helper_count=decomp.helper_count,
        orig_ops=op_count(decomp.orig_expr),
        decomp_ops=op_count(decomp.decomp_expr),
        dialect=dialect,
        rattle_present=rattle_available(),
        notes=notes,
    )


def write_package(package: ProofPackage, dest: Path) -> Path:
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "src").mkdir(exist_ok=True)
    (dest / "specs").mkdir(exist_ok=True)
    (dest / "proofs").mkdir(exist_ok=True)
    (dest / "src" / "main.rt").write_text(package.source_text)
    (dest / "specs" / "Lib.antt").write_text(package.specs_text)
    (dest / "proofs" / "Lib.antt").write_text(package.proofs_text)
    (dest / "proofs" / "Invariants.antt").write_text(package.invariants_text)
    (dest / "orig.canonical.txt").write_text(package.orig_canonical + "\n")
    (dest / "decomp.canonical.txt").write_text(package.decomp_canonical + "\n")
    meta = {
        "name": package.name,
        "language": package.language,
        "proof_class": package.proof_class,
        "helper_count": package.helper_count,
        "orig_ops": package.orig_ops,
        "decomp_ops": package.decomp_ops,
        "applied": package.applied,
        "dialect_ok": package.dialect.ok,
        "dialect_missing": package.dialect.missing,
        "rattle_present": package.rattle_present,
        "verdict_claimed": package.verdict_claimed,
        "theorem_ok": package.theorem_ok,
        "pinned_rattle": PINNED_COMMIT,
        "notes": package.notes,
        "not_a_verdict_unless_rattle_ran": True,
    }
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return dest


def prove_package(
    decomp: Decomposition,
    *,
    work: Path | None = None,
    variant: KernelVariant | str | None = None,
    verdict: bool = False,
) -> ProofPackage:
    """Run ``rattle theorem`` (and optionally ``rattle verdict -O3``) when present.

    If ``RATTLE_BIN`` is unset, the package is still emitted and
    ``verdict_claimed`` stays False. Callers must not treat that as a skip of
    the unit tests; live tests use ``skipUnless(rattle_available())`` so a
    Rattle box with ``RATTLE_BIN`` set runs them with zero skips.
    """
    package = emit_package(decomp, variant=variant)
    if work is not None:
        write_package(package, work)
    if not package.dialect.ok:
        raise ValueError(
            f"dialect mismatch in {decomp.name}: {package.dialect.missing}"
        )
    if not rattle_available():
        package.notes.append(
            "RATTLE_BIN unset: package is generated text, not a verdict. "
            "Set RATTLE_BIN to run rattle theorem / rattle verdict -O3."
        )
        return package
    if verdict:
        result = compile_project(
            decomp.decomp,
            proved=True,
            spec_project=decomp.orig,
            variant=variant,
        )
        package.theorem_ok = result.proved
        package.theorem_log = result.log
        package.verdict_claimed = bool(result.proved)
        package.verified_pie = result.binary if result.proved else None
        package.notes.append(
            f"compile_project(proved=True) proved={result.proved} "
            f"verdict={result.verdict!r} seconds={result.verify_seconds:.3f}"
        )
        if work is not None:
            write_package(package, work)
        if not result.proved:
            raise RuntimeError(
                f"rattle verdict -O3 failed for {decomp.name}: {result.log[-2000:]}"
            )
        return package
    ok, log, _elapsed = run_theorem(
        decomp.decomp, spec_project=decomp.orig, work=work, variant=variant
    )
    package.theorem_ok = ok
    package.theorem_log = log
    package.notes.append(f"rattle theorem ok={ok}")
    if work is not None:
        write_package(package, work)
    if not ok:
        raise RuntimeError(f"rattle theorem failed for {decomp.name}: {log[-2000:]}")
    return package
