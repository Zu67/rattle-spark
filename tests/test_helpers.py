import re
import unittest

from rattle_spark.codegen import generate_program
from rattle_spark.evaluate import eval_project
from rattle_spark.helpers import MAX_INLINE_OPS, op_count, plan_helpers
from rattle_spark.ir import CaseWhen
from rattle_spark.specs import generate_proofs, generate_specs

from tests.kernels import (
    add_chain,
    bool_and,
    int32_ansi_add,
    milestone_case,
    nested_case_arith,
)


class HelperPlanTests(unittest.TestCase):
    def test_five_ops_is_the_budget(self):
        self.assertEqual(MAX_INLINE_OPS, 5)

    def test_small_add_stays_in_eval_row(self):
        project = int32_ansi_add()
        plan = plan_helpers(project.outputs[0][1])
        self.assertEqual(op_count(project.outputs[0][1]), 1)
        self.assertEqual(plan.helper_indices, frozenset())
        self.assertEqual(plan.nodes[0].index, 0)
        for index, node in enumerate(plan.nodes):
            self.assertEqual(node.index, index)

    def test_twelve_op_chain_extracts_helpers(self):
        project = add_chain(12)
        expr = project.outputs[0][1]
        self.assertEqual(op_count(expr), 12)
        plan = plan_helpers(expr)
        self.assertTrue(plan.helper_indices)
        for node in plan.extra_helpers():
            inlined = plan.inlined_indices(node.index)
            # The helper root itself counts as one op; callees do not.
            self.assertLessEqual(len([i for i in inlined if not _leaf(plan, i)]), MAX_INLINE_OPS)
        root_inlined = plan.inlined_indices(0)
        self.assertLessEqual(
            len([i for i in root_inlined if not _leaf(plan, i)]),
            MAX_INLINE_OPS,
        )

    def test_twenty_op_chain_stays_within_budget(self):
        project = add_chain(20)
        plan = plan_helpers(project.outputs[0][1])
        self.assertGreaterEqual(len(plan.helper_indices), 3)
        for root in (0, *plan.helper_indices):
            inlined_ops = len([i for i in plan.inlined_indices(root) if not _leaf(plan, i)])
            self.assertLessEqual(inlined_ops, MAX_INLINE_OPS, f"function at e{root}")

    def test_milestone_case_is_split(self):
        expr = milestone_case().outputs[0][1]
        self.assertGreater(op_count(expr), MAX_INLINE_OPS)
        plan = plan_helpers(expr)
        self.assertTrue(plan.helper_indices)
        inlined_ops = len([i for i in plan.inlined_indices(0) if not _leaf(plan, i)])
        self.assertLessEqual(inlined_ops, MAX_INLINE_OPS)

    def test_nested_case_is_its_own_helper(self):
        expr = nested_case_arith().outputs[0][1]
        plan = plan_helpers(expr)
        nested_helper = False
        for node in plan.nodes:
            if not isinstance(node.expr, CaseWhen):
                continue
            for child in node.children:
                if isinstance(child.expr, CaseWhen) and child.index in plan.helper_indices:
                    nested_helper = True
        self.assertTrue(nested_helper)
        inlined_ops = len([i for i in plan.inlined_indices(0) if not _leaf(plan, i)])
        self.assertLessEqual(inlined_ops, MAX_INLINE_OPS)


class HelperCodegenTests(unittest.TestCase):
    def test_expression_specs_are_opaque_unfoldable(self):
        specs = generate_specs(int32_ansi_add())
        # Root `e0_*` stay unfoldable so SIMD `run_batch-loop-chunk-preserved`
        # elaborates independent of IR depth (F-038). Helper cones stay abbrev.
        self.assertIn("unfoldable pub e0_null", specs)
        self.assertIn("unfoldable pub e0_val", specs)
        self.assertIn("unfoldable pub e0_over", specs)
        self.assertIn("abbrev pub agrees", specs)
        self.assertIn("abbrev pub batch_agrees", specs)

    def test_twelve_op_emits_helpers_and_agrees(self):
        project = add_chain(12)
        source = generate_program(project)
        specs = generate_specs(project)
        proofs = generate_proofs(project)
        self.assertIn("// 5-op helpers:", source)
        self.assertIn("fn h_e", source)
        self.assertIn("fn eval_row(", source)
        self.assertIn("_agrees result in_0_null in_0_val in_1_null in_1_val", source)
        self.assertIn("ensures { specs.agrees result in_0_null in_0_val in_1_null in_1_val }", source)
        self.assertIn("unfoldable pub e0_null", specs)
        self.assertIn("unfoldable pub e2_null", specs)
        self.assertIn("unfoldable pub e7_over", specs)
        self.assertIn("_agrees : Result", specs)
        self.assertIn("eval_row-returns known = grind", proofs)
        self.assertIn("eval_row-returns-then-overflow known = grind", proofs)
        self.assertIn("h_e7-returns known = grind", proofs)
        self.assertIn("h_e2-returns-in-Err known = grind", proofs)
        self.assertIn("-returns known = grind", proofs)
        self.assertIn("unfolding", proofs)

    def test_nested_case_emits_helpers(self):
        project = nested_case_arith()
        self.assertGreater(op_count(project.outputs[0][1]), 12)
        source = generate_program(project)
        self.assertIn("fn h_e", source)
        self.assertRegex(source, r"if !t\d+_taken")
        # Nested CASE is its own helper, so inner/outer each have a taken
        # flag (often both named t2_taken in separate functions).
        fns_with_taken = [
            chunk
            for chunk in re.split(r"\nfn ", source)
            if re.search(r"t\d+_taken", chunk)
        ]
        self.assertGreaterEqual(len(fns_with_taken), 2)

    def test_helper_call_propagates_err(self):
        source = generate_program(add_chain(12))
        self.assertIn("Err(code) => return Err(code)", source)

    def test_and_contract_body_is_still_generated(self):
        specs = generate_specs(bool_and())
        self.assertIn("unfoldable pub e0_null", specs)
        self.assertIn(
            "cond (e2_null in_0_null in_0_val in_1_null in_1_val) true (cond (e2_val in_0_null in_0_val in_1_null in_1_val) (cond (e1_null in_0_null in_0_val in_1_null in_1_val) true false) false)",
            specs,
        )

    def test_mutated_helper_source_differs(self):
        source = generate_program(add_chain(12))
        mutated = _mutate_first_helper(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)


class HelperEvalTests(unittest.TestCase):
    def test_twelve_op_chain_matches_reference(self):
        project = add_chain(12)
        rows = [
            (1, 2),
            (None, 2),
            (3, None),
            (0, 0),
            (10, -3),
        ]
        got = eval_project(project, rows)
        self.assertEqual(got[0], [_chain_value(1, 2, 12)])
        self.assertEqual(got[1], [None])
        self.assertEqual(got[2], [None])
        self.assertEqual(got[3], [0])
        self.assertEqual(got[4], [_chain_value(10, -3, 12)])

    def test_nested_case_matches_reference(self):
        project = nested_case_arith(extra_adds=2)
        rows = [(5, 1), (-1, 1), (5, -2), (None, 1)]
        got = eval_project(project, rows)
        # inner = a+b+b+b when extra_adds=2
        self.assertEqual(got[0], [5 + 1 + 1 + 1])
        self.assertEqual(got[1], [-1])
        self.assertEqual(got[2], [5 - (-2)])
        self.assertEqual(got[3], [None])


def _leaf(plan, index: int) -> bool:
    from rattle_spark.helpers import is_leaf

    return is_leaf(plan.nodes[index].expr)


def _chain_value(a: int, b: int, ops: int) -> int:
    total = a
    for index in range(ops):
        total = total + (b if index % 2 == 0 else a)
    return total


def _mutate_first_helper(source: str) -> str:
    start = source.index("fn h_e")
    body_open = source.index("{", start)
    close = source.find("\n}\n", body_open)
    chunk = source[body_open:close]
    if "Ok((" not in chunk:
        raise AssertionError("helper has no Ok return to mutate")
    head, _tail = chunk.rsplit("Ok((", 1)
    return source[:body_open] + head + "Ok((false, 0i32))" + source[close:]


if __name__ == "__main__":
    unittest.main()
