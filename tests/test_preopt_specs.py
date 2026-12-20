"""Specs are generated from pre-optimization IR (translation validation)."""

from __future__ import annotations

import unittest

from rattle_spark.codegen import generate_program
from rattle_spark.compile import contract_bundle
from rattle_spark.ir import Arith, CaseWhen, Literal, Project
from rattle_spark.milestone import case_ir
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_specs
from rattle_spark.types import DataType, OverflowMode


def _dead_branch() -> Project:
    overflow = Arith(
        dtype=DataType.INT32,
        nullable=False,
        op="add",
        left=Literal(dtype=DataType.INT32, nullable=False, value=2147483647),
        right=Literal(dtype=DataType.INT32, nullable=False, value=1),
        overflow=OverflowMode.ANSI,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=False,
        branches=((Literal(dtype=DataType.BOOL, nullable=False, value=False), overflow),),
        otherwise=Literal(dtype=DataType.INT32, nullable=False, value=7),
    )
    return Project(inputs=(), outputs=(("result", expr),), overflow=OverflowMode.ANSI)


class PreoptSpecsTests(unittest.TestCase):
    def test_case_specs_keep_both_thresholds(self):
        specs = generate_specs(case_ir())
        self.assertIn("pos 100", specs)
        self.assertIn("pos 50", specs)
        self.assertIn("ltb_ℤ", specs)

    def test_optimizer_cannot_rewrite_the_spec(self):
        pre = _dead_branch()
        post = optimize(pre).project
        self.assertNotEqual(pre.canonical(), post.canonical())
        source, specs, _proofs, _inv = contract_bundle(post, spec_project=pre)
        self.assertEqual(specs, generate_specs(pre, impl_project=post))
        self.assertEqual(source, generate_program(post, spec_project=pre))
        self.assertNotEqual(specs, generate_specs(post))
        # Optimized kernel dropped the overflowing THEN; the spec still
        # describes the original CASE, so a buggy fold cannot hide in both.
        self.assertNotIn("checked_add", source)
        self.assertIn("pos 7", specs)
        self.assertIn("pos 2147483647", specs)

    def test_shared_spec_impl_fold_would_have_matched(self):
        """Document the bug class this split prevents.

        If specs were emitted from the optimized IR, a wrong constant-fold
        would rewrite spec and impl together and `rattle theorem` would pass.
        """
        pre = _dead_branch()
        post = optimize(pre).project
        self.assertNotEqual(generate_specs(pre), generate_specs(post))
        self.assertIn("7i32", generate_program(post))


if __name__ == "__main__":
    unittest.main()
