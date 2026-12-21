"""F-036: semantics-preserving rewrites inside surviving helper subtrees.

Constant folding `a + (1 + 2)` inside a 12-add ANSI chain changes helper
`canonical()` forms. Binding uses pre-opt subtree origin; `agrees` stays on
the original pre-optimization root spec.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from rattle_spark.compile import (
    CacheEntry,
    _run_theorem_entry,
    contract_bundle,
    run_theorem,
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


_ELABORATION_MARKERS = (
    "has no field",
    "no field",
    "projects from",
    "syntax",
    "parse",
    "elaborat",
    "not in scope",
    "expected",
    "unknown",
    "unbound",
)
_FUNCTIONAL_MARKERS = (
    "FAIL_THEOREM",
    "grind` found no proof",
    "grind_qf` finds no proof",
    "has goals that its tactic doesn't prove",
)


def mutation_killed(
    orig_ok: bool, orig_log: str, mut_ok: bool, mut_log: str
) -> bool:
    """A kill needs the original proved and the mutant failing a functional
    proof obligation. Parse/elaboration failures never count as kills."""
    if not orig_ok or mut_ok:
        return False
    lowered = mut_log.lower()
    if any(marker in lowered for marker in _ELABORATION_MARKERS):
        return False
    return any(marker in mut_log for marker in _FUNCTIONAL_MARKERS)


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

    def _prove_in_fresh_dir(self, post, pre, source_text, specs_text=None):
        """Prove source_text in its own work dir; return (ok, log, dir)."""
        work = Path(tempfile.mkdtemp(prefix="f036-mutation-"))
        self.addCleanup(shutil.rmtree, work, True)
        ok, log, _seconds = run_theorem(
            post, source_text=source_text, work=work, spec_project=pre
        )
        entry_dir = next(p for p in work.iterdir() if p.is_dir())
        if specs_text is not None:
            (entry_dir / "specs" / "Lib.antt").write_text(specs_text)
            ok, log, _seconds = _run_theorem_entry(
                CacheEntry(key=entry_dir.name, directory=entry_dir)
            )
        return ok, log, entry_dir

    def test_unsound_helper_mutation_rejected_when_rattle_available(self):
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, specs, _proofs, _inv = contract_bundle(post, spec_project=pre)

        # 1. The unmodified 12-term fold must prove.
        ok, log, orig_dir = self._prove_in_fresh_dir(post, pre, source)
        self.assertTrue(ok, log[-2000:])

        # 2. Mutate only the helper body, in a separate work dir, with
        # byte-identical specs and proofs.
        mutated = _mutate_first_helper(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)
        self.assertIn("pos 1", specs)
        mut_ok, mut_log, mut_dir = self._prove_in_fresh_dir(post, pre, mutated)
        self.assertNotEqual(orig_dir, mut_dir)
        for rel in ("specs/Lib.antt", "proofs/Lib.antt", "proofs/Invariants.antt"):
            self.assertEqual(
                (orig_dir / rel).read_bytes(),
                (mut_dir / rel).read_bytes(),
                rel,
            )
        orig_lines = (orig_dir / "src" / "main.rt").read_text().splitlines()
        mut_lines = (mut_dir / "src" / "main.rt").read_text().splitlines()
        self.assertEqual(len(orig_lines), len(mut_lines))
        changed = [(a, b) for a, b in zip(orig_lines, mut_lines) if a != b]
        self.assertTrue(changed)
        for _a, b in changed:
            self.assertIn("Ok((false, 0i32))", b)

        # 3. A kill needs the original to pass and the mutant to fail a
        # functional proof obligation, never a parse/elaboration error.
        self.assertFalse(mut_ok, mut_log[-2000:])
        self.assertTrue(mutation_killed(ok, log, mut_ok, mut_log), mut_log[-2000:])

    def test_kill_check_rejects_missing_contract_field_in_both(self):
        """Negative control (a): an elaboration error is not a kill."""
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, specs, _proofs, _inv = contract_bundle(post, spec_project=pre)
        mutated = _mutate_first_helper(source)
        needle = "((e0_over in_0_null"
        self.assertIn(needle, specs)
        broken = specs.replace(needle, "((e0_over.missing_field in_0_null", 1)
        ok, log, _d = self._prove_in_fresh_dir(post, pre, source, broken)
        mut_ok, mut_log, _d2 = self._prove_in_fresh_dir(post, pre, mutated, broken)
        self.assertFalse(ok, log[-2000:])
        self.assertFalse(mut_ok, mut_log[-2000:])
        self.assertFalse(mutation_killed(ok, log, mut_ok, mut_log))
        # Even if the original had passed, an elaboration failure is not a kill.
        self.assertFalse(mutation_killed(True, "", mut_ok, mut_log))

    def test_kill_check_rejects_unchanged_mutant(self):
        """Negative control (b): an unchanged mutant is not a kill."""
        if not _theorem_ready():
            self.skipTest("Rattle toolchain is not ready")
        pre = add_chain_with_constant_fold(12)
        post = optimize(pre).project
        source, _specs, _proofs, _inv = contract_bundle(post, spec_project=pre)
        ok, log, _d = self._prove_in_fresh_dir(post, pre, source)
        same_ok, same_log, _d2 = self._prove_in_fresh_dir(post, pre, source)
        self.assertTrue(ok, log[-2000:])
        self.assertTrue(same_ok, same_log[-2000:])
        self.assertFalse(mutation_killed(ok, log, same_ok, same_log))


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
