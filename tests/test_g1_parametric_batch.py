"""Milestone G1-A: parametric N-column and 8-row chunked batch proofs."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from rattle_spark.codegen import generate_program
from rattle_spark.codec import decode_output, encode_input
from rattle_spark.compile import compile_project, contract_bundle, run_theorem
from rattle_spark.evaluate import eval_project
from rattle_spark.helpers import MAX_INLINE_OPS, op_count, plan_helpers
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_invariants, generate_proofs, generate_specs
from rattle_spark.superopt import (
    mutate_skip_null_check,
    poison_null_lane_values,
    run_kernel_bytes,
    run_negative_mutation,
    theorem_failure_kind,
)
from rattle_spark.types import OverflowError_
from rattle_spark.variants import KernelVariant
from tests.kernels import (
    add_chain,
    dead_false_overflow_else_12add,
    five_col_sum,
    four_col_null_logic,
    int32_ansi_add,
    milestone_case,
    select_a_plus_one,
    three_col_case,
    three_col_mixed_bool_int64,
)

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

EDGE_NROWS = (0, 1, 7, 8, 9, 15, 16, 17, 1000)


def _opt(pre):
    return optimize(pre).project


class ParametricProofShapeTests(unittest.TestCase):
    def test_hardcoded_two_col_loop_row_proof_is_gone(self):
        proofs = generate_proofs(int32_ansi_add())
        self.assertIn("run_batch-loop-row-preserved", proofs)
        self.assertIn("c0_null", proofs)
        self.assertIn("c1_null", proofs)
        self.assertNotIn("known.b_vals.result ≡ c1_vals", proofs.split("pub run_batch-loop-row-preserved")[0])

    def test_one_column_proofs_do_not_name_column_b(self):
        pre = select_a_plus_one()
        proofs = generate_proofs(_opt(pre), spec_project=pre)
        self.assertIn("c0_valid", proofs)
        self.assertIn("c0_null", proofs)
        self.assertNotIn("c1_valid", proofs)
        self.assertNotIn("known.b_vals", proofs)
        self.assertNotIn("known.b_null", proofs)

    def test_three_and_five_column_imports(self):
        three = generate_proofs(three_col_case())
        five = generate_proofs(five_col_sum())
        for name in ("c0_valid", "c1_valid", "c2_valid", "c2_null"):
            self.assertIn(name, three)
        self.assertNotIn("c3_valid", three)
        for name in ("c0_valid", "c4_valid", "c4_null", "c4_val"):
            self.assertIn(name, five)

    def test_chunked_invariants_count_processed_rows(self):
        inv = generate_invariants(int32_ansi_add(), variant=KernelVariant.C_CHUNKED)
        self.assertIn("loop-chunk = λ now.", inv)
        self.assertIn("8 * now.chunk ≤ now.nrows", inv)
        self.assertIn("validity_upto now.bytes.now (8 * now.chunk)", inv)
        self.assertIn("loop-i = λ now.", inv)
        self.assertIn("loop-i-else-all_valid = λ now.", inv)
        self.assertIn("8 * now.chunk + now.i", inv)

    def test_chunked_source_binds_all_valid(self):
        source = generate_program(
            _opt(int32_ansi_add()),
            spec_project=int32_ansi_add(),
            variant=KernelVariant.C_CHUNKED,
        )
        self.assertIn("let all_valid =", source)
        self.assertIn("let nchunks = nrows / 8;", source)
        self.assertIn("for i in 0..8usize", source)
        self.assertNotIn("axiom", source)
        self.assertNotIn("admit", source)
        self.assertNotIn("sorry", source)
        self.assertNotIn("core::panicking::abort", source)

    def test_root_agrees_is_frozen_across_variants(self):
        pre = three_col_case()
        expected = generate_specs(pre, impl_project=_opt(pre))
        self.assertIn("abbrev pub agrees", expected)
        self.assertIn("abbrev pub batch_agrees", expected)
        for variant in KernelVariant:
            if variant.unroll:
                with self.assertRaises(NotImplementedError):
                    generate_proofs(_opt(pre), spec_project=pre, variant=variant)
                continue
            specs = contract_bundle(_opt(pre), spec_project=pre, variant=variant)[1]
            self.assertEqual(specs, expected, variant.value)

    def test_four_col_null_logic_uses_and_or_not_case(self):
        pre = four_col_null_logic()
        specs = generate_specs(pre)
        source = generate_program(_opt(pre), spec_project=pre)
        self.assertEqual(len(pre.inputs), 4)
        self.assertIn("&&", source + specs)
        self.assertIn("e0_null", specs)
        self.assertIn("fn eval_row(", source)

    def test_one_column_chunked_proofs_use_bit_is_set_and_all_valid(self):
        proofs = generate_proofs(
            _opt(select_a_plus_one()),
            spec_project=select_a_plus_one(),
            variant=KernelVariant.C_CHUNKED,
        )
        self.assertIn("known.bit_is_set.ensures.value", proofs)
        self.assertNotIn("known.bit_is_set-else-all_valid.ensures.value", proofs)
        self.assertIn("known.all_valid.is", proofs)
        self.assertNotIn("after-if-a_bits-eq255", proofs)

    def test_mixed_three_col_dense_live_uses_first_column_name(self):
        proofs = generate_proofs(
            _opt(three_col_mixed_bool_int64()),
            spec_project=three_col_mixed_bool_int64(),
            variant=KernelVariant.C_CHUNKED,
        )
        self.assertIn("known.after-if-in_0_bits-eq255", proofs)
        self.assertNotIn("known.after-if-a_bits-eq255", proofs)
        self.assertNotIn("known.after-if-f_bits-eq255", proofs)
        self.assertIn("known.if-all_valid.is", proofs)

    def test_hybrid_batch_proofs_are_not_generated(self):
        with self.assertRaises(NotImplementedError):
            generate_invariants(int32_ansi_add(), variant=KernelVariant.D_HYBRID)
        with self.assertRaises(NotImplementedError):
            generate_proofs(int32_ansi_add(), variant=KernelVariant.D_HYBRID)

    def test_fifteen_op_chain_extracts_helpers(self):
        pre = add_chain(15)
        plan = plan_helpers(pre.outputs[0][1])
        self.assertGreater(op_count(pre.outputs[0][1]), MAX_INLINE_OPS)
        self.assertTrue(plan.helper_indices)
        proofs = generate_proofs(_opt(pre), spec_project=pre)
        self.assertIn("h_e", proofs)
        self.assertIn("eval_row-returns known = grind", proofs)


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for G1-A theorems")
class ParametricTheoremTests(unittest.TestCase):
    def _theorem(self, pre, variant, work):
        ok, log, seconds = run_theorem(
            _opt(pre),
            work=Path(work),
            spec_project=pre,
            variant=variant,
        )
        self.assertTrue(ok, log[-2500:])
        self.assertGreater(seconds, 0.0)
        return seconds

    def test_one_column_flat_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(select_a_plus_one(), KernelVariant.A_BASELINE, tmp)

    def test_three_column_flat_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(three_col_case(), KernelVariant.A_BASELINE, tmp)

    def test_four_column_null_logic_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(four_col_null_logic(), KernelVariant.A_BASELINE, tmp)

    def test_five_column_sum_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(five_col_sum(), KernelVariant.A_BASELINE, tmp)

    def test_chunked_int32_add_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(int32_ansi_add(), KernelVariant.C_CHUNKED, tmp)

    def test_chunked_milestone_case_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(milestone_case(), KernelVariant.C_CHUNKED, tmp)

    def test_chunked_one_column_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(select_a_plus_one(), KernelVariant.C_CHUNKED, tmp)

    def test_chunked_mixed_three_column_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(three_col_mixed_bool_int64(), KernelVariant.C_CHUNKED, tmp)

    def test_chunked_five_column_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(five_col_sum(), KernelVariant.C_CHUNKED, tmp)

    def test_negative_mutation_multi_column(self):
        pre = three_col_case()
        source = generate_program(_opt(pre), spec_project=pre, variant=KernelVariant.A_BASELINE)
        with tempfile.TemporaryDirectory() as tmp:
            rejected, seconds, log = run_negative_mutation(
                pre, KernelVariant.A_BASELINE, source, Path(tmp)
            )
        self.assertTrue(rejected, log)
        self.assertGreater(seconds, 0.0)
        self.assertEqual(theorem_failure_kind(False, log, seconds), "proof")

    def test_negative_mutation_chunked(self):
        pre = int32_ansi_add()
        source = generate_program(_opt(pre), spec_project=pre, variant=KernelVariant.C_CHUNKED)
        mutated = mutate_skip_null_check(source)
        self.assertNotEqual(mutated, source)
        with tempfile.TemporaryDirectory() as tmp:
            rejected, seconds, log = run_negative_mutation(
                pre, KernelVariant.C_CHUNKED, source, Path(tmp)
            )
        self.assertTrue(rejected, log)
        self.assertGreater(seconds, 0.0)
        self.assertEqual(theorem_failure_kind(False, log, seconds), "proof")


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for `rattle verdict -O3`")
class ParametricVerdictTests(unittest.TestCase):
    def _verdict(self, pre, variant):
        compiled = compile_project(
            _opt(pre), proved=True, spec_project=pre, variant=variant
        )
        self.assertTrue(compiled.proved, compiled.log[-2000:])
        self.assertTrue(compiled.binary.is_file())
        marker = compiled.binary.parent / "kernel.verdict"
        self.assertTrue(marker.is_file(), compiled.verdict)
        text = marker.read_text()
        self.assertIn("rattle verdict -O3", text)
        return compiled, text

    def test_one_column_verdict(self):
        self._verdict(select_a_plus_one(), KernelVariant.A_BASELINE)

    def test_three_column_verdict(self):
        self._verdict(three_col_case(), KernelVariant.A_BASELINE)

    def test_four_column_null_logic_verdict(self):
        self._verdict(four_col_null_logic(), KernelVariant.A_BASELINE)

    def test_five_column_verdict(self):
        self._verdict(five_col_sum(), KernelVariant.A_BASELINE)

    def test_chunked_int32_add_verdict(self):
        self._verdict(int32_ansi_add(), KernelVariant.C_CHUNKED)

    def test_chunked_milestone_case_verdict(self):
        self._verdict(milestone_case(), KernelVariant.C_CHUNKED)

    def test_chunked_one_column_verdict(self):
        self._verdict(select_a_plus_one(), KernelVariant.C_CHUNKED)

    def test_chunked_mixed_three_column_verdict(self):
        self._verdict(three_col_mixed_bool_int64(), KernelVariant.C_CHUNKED)

    def test_chunked_five_column_verdict(self):
        self._verdict(five_col_sum(), KernelVariant.C_CHUNKED)


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for kernel execution")
class ParametricRuntimeTests(unittest.TestCase):
    def _columns_from_rows(self, rows, width):
        if not rows:
            return [[] for _ in range(width)]
        return [list(col) for col in zip(*rows)]

    def _expect_encoded(self, project, rows):
        try:
            got = eval_project(project, rows)
        except OverflowError_:
            return 1, []
        return 0, [row[0] for row in got]

    def _run_compiled(self, compiled, fields, rows, poison=False):
        columns = self._columns_from_rows(rows, len(fields))
        payload = encode_input(fields, columns)
        if poison:
            payload = poison_null_lane_values(payload)
        with tempfile.TemporaryDirectory() as tmp:
            raw = run_kernel_bytes(compiled.binary, payload, Path(tmp))
        return decode_output(raw)

    def test_edge_row_counts_match_reference(self):
        pre = int32_ansi_add()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre, variant=KernelVariant.C_CHUNKED)
        self.assertTrue(compiled.proved)
        for nrows in EDGE_NROWS:
            rows = []
            for i in range(nrows):
                a = None if i % 3 == 0 else (i - 4)
                b = None if i % 5 == 0 else (i + 1)
                rows.append((a, b))
            status, _dtype, values = self._run_compiled(compiled, post.inputs, rows, poison=True)
            expect_status, expect_vals = self._expect_encoded(post, rows)
            self.assertEqual(status, expect_status, nrows)
            if status == 0:
                self.assertEqual(values, expect_vals, nrows)

    def test_one_column_poisoned_null_lanes(self):
        pre = select_a_plus_one()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre)
        self.assertTrue(compiled.proved)
        rows = [(None,), (10,), (None,), (-5,), (1,)]
        status, _dtype, values = self._run_compiled(compiled, post.inputs, rows, poison=True)
        self.assertEqual(status, 0)
        self.assertEqual(values, [None, 11, None, -4, 2])

    def test_dead_overflowing_ansi_case_branch(self):
        pre = dead_false_overflow_else_12add()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre)
        self.assertTrue(compiled.proved)
        rows = [(1, 2), (None, 4), (3, None)]
        status, _dtype, values = self._run_compiled(compiled, post.inputs, rows, poison=True)
        expect_status, expect_vals = self._expect_encoded(post, rows)
        self.assertEqual(status, expect_status)
        self.assertEqual(values, expect_vals)

    def test_three_column_chunk_boundaries(self):
        pre = three_col_case()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre, variant=KernelVariant.C_CHUNKED)
        self.assertTrue(compiled.proved)
        rows = []
        for i in range(17):
            rows.append(
                (
                    None if i == 0 else (1 if i % 2 else -1),
                    2147483647 if i % 7 == 0 else i,
                    -2147483648 if i % 8 == 0 else (i + 3),
                )
            )
        status, _dtype, values = self._run_compiled(compiled, post.inputs, rows, poison=True)
        expect_status, expect_vals = self._expect_encoded(post, rows)
        self.assertEqual(status, expect_status)
        if status == 0:
            self.assertEqual(values, expect_vals)


if __name__ == "__main__":
    unittest.main()
