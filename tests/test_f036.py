"""F-036: semantics-preserving rewrites inside surviving helper subtrees.

Constant folding `a + (1 + 2)` inside a 12-add ANSI chain changes helper
`canonical()` forms. Binding uses pre-opt subtree origin; `agrees` stays on
the original pre-optimization root spec.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from rattle_spark.compile import contract_bundle, run_theorem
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
        source, specs, _proofs, _inv = contract_bundle(post, spec_project=pre)
        mutated = _mutate_first_helper(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)
        self.assertIn("pos 1", specs)
        ok, log, _seconds = run_theorem(
            post, source_text=mutated, spec_project=pre
        )
        self.assertFalse(ok, log[-2000:])
        self.assertTrue(
            "FAIL_THEOREM" in log
            or "grind found no proof" in log
            or "found 1 error" in log,
            log[-2000:],
        )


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
