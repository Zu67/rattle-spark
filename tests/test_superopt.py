"""Offline verified superopt search: fixed root spec, distinct bodies, mutation."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from rattle_spark.codegen import generate_program
from rattle_spark.compile import contract_bundle
from rattle_spark.optimize import optimize
from rattle_spark.superopt import (
    frozen_root_spec,
    generate_variant_bundle,
    mutate_skip_null_check,
    periodic_columns,
    signed_random_columns,
    specs_are_fixed,
)
from rattle_spark.variants import VARIANTS, KernelVariant
from tests.kernels import int32_ansi_add, milestone_case


class SuperoptVariantTests(unittest.TestCase):
    def test_all_four_variants_are_named(self):
        self.assertEqual([v.value for v in VARIANTS], ["A", "B", "C", "D"])
        self.assertTrue(KernelVariant.B_BRANCHLESS.branchless)
        self.assertTrue(KernelVariant.C_CHUNKED.chunked)
        self.assertTrue(KernelVariant.D_HYBRID.branchless)
        self.assertTrue(KernelVariant.D_HYBRID.unroll)

    def test_case_root_spec_is_byte_identical_across_variants(self):
        pre = milestone_case()
        ok, spec = specs_are_fixed(pre)
        self.assertTrue(ok)
        self.assertIn("abbrev pub agrees", spec)
        self.assertIn("abbrev pub batch_agrees", spec)
        self.assertIn("pos 100", spec)
        self.assertIn("pos 50", spec)
        expected = frozen_root_spec(pre)
        for variant in VARIANTS:
            _opt, source, specs, _proofs, _inv = generate_variant_bundle(pre, variant)
            self.assertEqual(specs, expected, variant.value)
            self.assertIn(f"// superopt-variant: {variant.value}", source)
            self.assertNotIn("axiom", source)
            self.assertNotIn("admit", source)
            self.assertNotIn("sorry", source)

    def test_int32_add_root_spec_is_byte_identical_across_variants(self):
        pre = int32_ansi_add()
        ok, spec = specs_are_fixed(pre)
        self.assertTrue(ok)
        expected = frozen_root_spec(pre)
        for variant in VARIANTS:
            _opt, _source, specs, _proofs, _inv = generate_variant_bundle(pre, variant)
            self.assertEqual(specs, expected, variant.value)

    def test_bodies_differ_from_baseline(self):
        pre = milestone_case()
        optimized = optimize(pre).project
        baseline = generate_program(optimized, spec_project=pre, variant=KernelVariant.A_BASELINE)
        branchless = generate_program(optimized, spec_project=pre, variant=KernelVariant.B_BRANCHLESS)
        chunked = generate_program(optimized, spec_project=pre, variant=KernelVariant.C_CHUNKED)
        hybrid = generate_program(optimized, spec_project=pre, variant=KernelVariant.D_HYBRID)
        self.assertNotEqual(baseline, branchless)
        self.assertNotEqual(baseline, chunked)
        self.assertNotEqual(branchless, hybrid)
        self.assertIn("for row in 0..nrows", baseline)
        self.assertNotIn("nchunks", baseline)
        self.assertIn("nchunks", chunked)
        self.assertIn("0xFFu8", chunked)
        self.assertIn("let a_null = false;", chunked)
        self.assertIn("chunk * 8 + 0usize", hybrid)
        self.assertIn("checked_add", branchless)

    def test_branchless_case_gates_overflow_on_the_live_arm(self):
        pre = milestone_case()
        source = generate_program(
            optimize(pre).project,
            spec_project=pre,
            variant=KernelVariant.B_BRANCHLESS,
        )
        self.assertIn("overflow = if", source)
        self.assertIn("checked_add", source)
        self.assertIn("checked_sub", source)
        self.assertIn("Err(code) => if !t2_taken { return Err(code); }", source)

    def test_contract_bundle_keeps_preopt_spec(self):
        pre = milestone_case()
        post = optimize(pre).project
        a_src, a_specs, _, _ = contract_bundle(post, spec_project=pre, variant="A")
        b_src, b_specs, _, _ = contract_bundle(post, spec_project=pre, variant="B")
        self.assertEqual(a_specs, b_specs)
        self.assertNotEqual(a_src, b_src)
        self.assertEqual(a_specs, generate_variant_bundle(pre, KernelVariant.A_BASELINE)[2])

    def test_mutation_skips_a_null_check(self):
        pre = milestone_case()
        source = generate_program(optimize(pre).project, spec_project=pre)
        mutated = mutate_skip_null_check(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("let a_null = false;", mutated)
        self.assertIn("let a_null = !bit_is_set", source)

    def test_seeded_batches_are_deterministic(self):
        a1, b1 = periodic_columns(64)
        a2, b2 = periodic_columns(64)
        self.assertEqual(a1, a2)
        self.assertEqual(b1, b2)
        self.assertIsNone(a1[0])
        self.assertIsNone(b1[0])
        s1 = signed_random_columns(128)
        s2 = signed_random_columns(128)
        self.assertEqual(s1, s2)
        self.assertTrue(any(v is None for v in s1[0]))
        self.assertTrue(any(v is not None and v < 0 for v in s1[0]))


@unittest.skipUnless(
    os.environ.get("RATTLE_HOME") or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file(),
    "Rattle toolchain is required for the negative mutation theorem",
)
class SuperoptProofTests(unittest.TestCase):
    def test_mutated_case_baseline_is_rejected_by_theorem(self):
        from rattle_spark.compile import run_theorem

        pre = milestone_case()
        post = optimize(pre).project
        source, _specs, _proofs, _inv = contract_bundle(post, spec_project=pre, variant="A")
        mutated = mutate_skip_null_check(source)
        with tempfile.TemporaryDirectory() as tmp:
            ok, log, seconds = run_theorem(
                post,
                source_text=mutated,
                work=Path(tmp),
                spec_project=pre,
                variant="A",
            )
        self.assertFalse(ok, log[-2000:])
        self.assertGreater(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
