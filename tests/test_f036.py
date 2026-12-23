"""F-036 / F-086: semantics-preserving rewrites inside surviving helper subtrees.

Constant folding `a + (1 + 2)` inside a 12-add ANSI chain changes helper
`canonical()` forms. Binding uses pre-opt subtree origin; `agrees` stays on
the original pre-optimization root spec.

F-086 mutation gate:
1. Prove the unmodified 12-term fold first (ok == True).
2. Mutate only the helper body in a separate work dir with byte-identical
   specs and proofs.
3. Credit a kill ONLY when the original passes AND the mutant fails a
   functional obligation (not a parse/elaboration/missing-field error or a
   generic `found N errors` match).
4. Negative controls: injecting a missing contract field into both original
   and mutant MUST fail the gate; an unchanged mutant MUST fail the gate.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from rattle_spark.cache import CacheEntry
from rattle_spark.compile import (
    _run_theorem_entry,
    _run_theorem_rattle_run,
    contract_bundle,
    proof_execroot,
)
from rattle_spark.helpers import (
    aligned_plans,
    all_expression_spec_names,
    plan_helpers,
    unfolding_names,
)
from rattle_spark.ir import Arith, Literal, origin_of, walk
from rattle_spark.optimize import optimize
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import OverflowMode

from tests.kernels import add_chain_with_constant_fold
from tests.test_helpers import _mutate_first_helper

_NON_FUNCTIONAL_ERROR_MARKERS = (
    "has no field",
    "no field",
    "projects from",
    "unbound",
    "parse error",
    "syntax error",
    "elaborat",
    "not in scope",
    "doesn't cover",
    "no proof execroot",
    "cannot find",
)

_FUNCTIONAL_OBLIGATION_MARKERS = (
    "`grind` found no proof",
    "grind_qf` finds no proof",
    "the goal fails",
    "has goals that its tactic doesn't prove",
    "FAIL_THEOREM",
)


def _strip_origins(expr) -> None:
    for node in walk(expr):
        if hasattr(node, "_origin"):
            object.__delattr__(node, "_origin")


def _theorem_ready() -> bool:
    if libraries_ready():
        return True
    env = os.environ.get("RATTLE_HOME")
    homes = [Path(env)] if env else []
    homes.append(Path.home() / ".rattle")
    return any((home / "bin" / "rattle-run").is_file() for home in homes)


def _write_bundle(
    work_dir: Path,
    source_text: str,
    specs_text: str,
    proofs_text: str,
    invariants_text: str,
) -> CacheEntry:
    work_dir.mkdir(parents=True, exist_ok=True)
    entry = CacheEntry(key=work_dir.name, directory=work_dir)
    (entry.directory / "specs").mkdir(exist_ok=True)
    (entry.directory / "proofs").mkdir(exist_ok=True)
    entry.source.write_text(source_text)
    (entry.directory / "specs" / "Lib.antt").write_text(specs_text)
    (entry.directory / "proofs" / "Lib.antt").write_text(proofs_text)
    (entry.directory / "proofs" / "Invariants.antt").write_text(invariants_text)
    return entry


def _run_entry_theorem(entry: CacheEntry) -> tuple[bool, str, float]:
    if proof_execroot() is not None:
        return _run_theorem_entry(entry)
    return _run_theorem_rattle_run(entry)


def _is_functional_obligation_failure(log: str) -> bool:
    lower = log.lower()
    if any(marker.lower() in lower for marker in _NON_FUNCTIONAL_ERROR_MARKERS):
        return False
    return any(marker in log for marker in _FUNCTIONAL_OBLIGATION_MARKERS)


def _evaluate_f086_mutation_gate(
    original_source: str,
    mutant_source: str,
    specs_text: str,
    proofs_text: str,
    invariants_text: str,
) -> tuple[bool, str, dict]:
    """Run the F-086 original-passes + functional-obligation-kill gate."""
    with tempfile.TemporaryDirectory(prefix="rattle-f086-") as tmp:
        root = Path(tmp)
        orig_entry = _write_bundle(
            root / "orig", original_source, specs_text, proofs_text, invariants_text
        )
        mut_entry = _write_bundle(
            root / "mut", mutant_source, specs_text, proofs_text, invariants_text
        )
        specs_identical = (
            (orig_entry.directory / "specs" / "Lib.antt").read_bytes()
            == (mut_entry.directory / "specs" / "Lib.antt").read_bytes()
        )
        proofs_identical = (
            (orig_entry.directory / "proofs" / "Lib.antt").read_bytes()
            == (mut_entry.directory / "proofs" / "Lib.antt").read_bytes()
        )
        invariants_identical = (
            (orig_entry.directory / "proofs" / "Invariants.antt").read_bytes()
            == (mut_entry.directory / "proofs" / "Invariants.antt").read_bytes()
        )
        if not (specs_identical and proofs_identical and invariants_identical):
            return (
                False,
                "specs/proofs/invariants were not byte-identical between original and mutant",
                {
                    "specs_identical": specs_identical,
                    "proofs_identical": proofs_identical,
                    "invariants_identical": invariants_identical,
                },
            )

        ok_orig, log_orig, sec_orig = _run_entry_theorem(orig_entry)
        details = {
            "ok_orig": ok_orig,
            "log_orig": log_orig,
            "sec_orig": sec_orig,
            "ok_mut": None,
            "log_mut": "",
            "sec_mut": 0.0,
            "specs_identical": specs_identical,
            "proofs_identical": proofs_identical,
            "invariants_identical": invariants_identical,
        }
        if not ok_orig:
            return (
                False,
                "unmodified original failed theorem; refusing to credit mutation kill",
                details,
            )

        ok_mut, log_mut, sec_mut = _run_entry_theorem(mut_entry)
        details["ok_mut"] = ok_mut
        details["log_mut"] = log_mut
        details["sec_mut"] = sec_mut
        if ok_mut:
            return (
                False,
                "mutant unexpectedly passed theorem; mutation survived",
                details,
            )

        if not _is_functional_obligation_failure(log_mut):
            return (
                False,
                "mutant failed, but not on a functional proof obligation",
                details,
            )

        return (
            True,
            "original proved and mutant killed by functional proof obligation",
            details,
        )


def _inject_missing_contract_field(proofs_text: str) -> str:
    """Inject an F-084-style nonexistent contract-record field reference."""
    target = "-returns known = grind"
    if target not in proofs_text:
        raise AssertionError("expected helper return proof line in proofs/Lib.antt")
    return proofs_text.replace(
        target,
        "-returns known = grind known.if-bytes.len-lt12.is",
        1,
    )


class F036OriginBindingTests(unittest.TestCase):
    def test_inner_fold_keeps_origin_and_preopt_root_spec(self):
        pre = add_chain_with_constant_fold(12)
        self.assertIn("lit:int32:1:0", pre.canonical())
        self.assertIn("lit:int32:2:0", pre.canonical())
        post = optimize(pre).project
        folded = post.outputs[0][1]
        self.assertTrue(
            any(
                isinstance(node, Literal) and node.value == 3
                for node in walk(folded)
            ),
            folded.canonical(),
        )
        self.assertNotIn("lit:int32:1:0", post.canonical())
        self.assertNotEqual(pre.canonical(), post.canonical())

        impl, spec = aligned_plans(folded, pre.outputs[0][1])
        self.assertTrue(impl.helper_indices)
        self.assertTrue(impl.spec_index)
        differed = False
        for index in impl.helper_indices:
            spec_id = impl.spec_ident_of(index)
            self.assertIsNotNone(spec_id, f"helper e{index} unmatched")
            self.assertEqual(
                origin_of(impl.nodes[index].expr),
                origin_of(spec.nodes[spec_id].expr),
            )
            if impl.nodes[index].expr.canonical() != spec.nodes[spec_id].expr.canonical():
                differed = True
        self.assertTrue(differed, "expected at least one helper to differ after folding")

        source, specs, proofs, _inv = contract_bundle(post, spec_project=pre)
        self.assertIn("pos 1", specs)
        self.assertIn("pos 2", specs)
        self.assertIn("3i32", source)
        self.assertIn("abbrev pub agrees", specs)
        self.assertIn("ensures { specs.agrees result", source)
        self.assertIn("fn h_e", source)
        self.assertIn("-returns known = grind", proofs)
        body_plan = plan_helpers(folded)
        self.assertTrue(body_plan.helper_indices)

    def test_eval_row_unfolding_stops_at_callee_helpers(self):
        """F-038: callee helper unfoldable pubs must not leak into eval_row."""
        pre = add_chain_with_constant_fold(50)
        post = optimize(pre).project
        impl, spec = aligned_plans(post.outputs[0][1], pre.outputs[0][1])
        names = unfolding_names(impl, 0, spec_plan=spec)
        self.assertTrue(impl.helper_indices)
        for index in spec.helper_indices:
            ident = spec.ident(index)
            for suffix in ("_val", "_null", "_over"):
                self.assertNotIn(
                    f"{ident}{suffix}",
                    names,
                    f"callee helper {ident}{suffix} leaked into eval_row unfolding",
                )
        self.assertLess(
            len(names),
            50,
            f"eval_row unfolding is not compact: {len(names)} names {names}",
        )
        self.assertLess(len(names), len(all_expression_spec_names(spec)) // 2)
        self.assertGreaterEqual(len(impl.helper_indices), 8)

    def test_canonical_match_fails_without_origin_after_fold(self):
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        _strip_origins(post.outputs[0][1])
        _strip_origins(pre.outputs[0][1])
        with self.assertRaises(RuntimeError) as ctx:
            aligned_plans(post.outputs[0][1], pre.outputs[0][1])
        self.assertIn("F-025: helper roots", str(ctx.exception))

    def test_unsound_helper_mutation_rejected_when_rattle_available(self):
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, specs, proofs, inv = contract_bundle(post, spec_project=pre)
        mutated = _mutate_first_helper(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)
        self.assertIn("pos 1", specs)

        killed, reason, details = _evaluate_f086_mutation_gate(
            source, mutated, specs, proofs, inv
        )
        self.assertTrue(
            killed,
            f"{reason}\nORIG: {details['log_orig'][-1000:]}\nMUT: {details['log_mut'][-1500:]}",
        )
        self.assertTrue(details["ok_orig"])
        self.assertFalse(details["ok_mut"])
        self.assertTrue(details["specs_identical"])
        self.assertTrue(details["proofs_identical"])
        self.assertTrue(details["invariants_identical"])

    def test_f086_negative_control_missing_contract_field_fails_gate(self):
        """Injecting a missing contract field into both original and mutant MUST fail the gate."""
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, specs, proofs, inv = contract_bundle(post, spec_project=pre)
        mutated = _mutate_first_helper(source)
        broken_proofs = _inject_missing_contract_field(proofs)

        killed, reason, details = _evaluate_f086_mutation_gate(
            source, mutated, specs, broken_proofs, inv
        )
        self.assertFalse(killed, f"missing contract field was wrongly credited as a kill: {reason}")
        self.assertFalse(details["ok_orig"])
        self.assertIn("has no field", details["log_orig"])

    def test_f086_negative_control_unchanged_mutant_fails_gate(self):
        """An unchanged mutant (identical helper body) MUST fail the gate."""
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, specs, proofs, inv = contract_bundle(post, spec_project=pre)

        killed, reason, details = _evaluate_f086_mutation_gate(
            source, source, specs, proofs, inv
        )
        self.assertFalse(killed, f"unchanged mutant was wrongly credited as a kill: {reason}")
        self.assertTrue(details["ok_orig"])
        self.assertTrue(details["ok_mut"])


class F036EvalTests(unittest.TestCase):
    def test_fold_preserves_reference_eval(self):
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        from rattle_spark.evaluate import eval_project

        rows = [(1, 2), (None, 2), (3, None), (0, 0), (10, -3)]
        self.assertEqual(eval_project(pre, rows), eval_project(post, rows))
        self.assertTrue(
            any(
                isinstance(node, Arith) and node.overflow is OverflowMode.ANSI
                for node in walk(post.outputs[0][1])
            )
        )


if __name__ == "__main__":
    unittest.main()
