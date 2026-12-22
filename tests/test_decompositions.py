"""Verified Python/SQL decompositions: sound rewrites, orig==decomp packages, negatives."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from rattle_core.decompositions import (
    CROSS_WORKLOADS,
    NEGATIVE_CASES,
    PYTHON_WORKLOADS,
    SOUND_RULES,
    SQL_WORKLOADS,
    WORKLOADS,
    decompose,
    emit_package,
    mutate_first_helper_source,
    require_equivalent,
    require_rejected,
)
from rattle_core.decompositions.domain import capture, check_equivalent, sample_rows
from rattle_core.decompositions.engine import RULE_BY_NAME, decompose_pair
from rattle_core.decompositions.negative import mutate_gt_in_project
from rattle_core.decompositions.packages import check_dialect, prove_package
from rattle_core.decompositions.workloads import (
    ADD,
    ADD0,
    CALCULATE,
    DEEP_ARITH,
    DEEP_CASE,
    MUL2,
    PRICING,
    compile_cross,
    compile_python_workload,
    compile_sql_workload,
    cross_ir_equivalent,
)
from rattle_core.evaluate import eval_project
from rattle_core.frontends.python_frontend import compile_python_project
from rattle_core.frontends.sql_frontend import compile_sql_project
from rattle_core.helpers import (
    MAX_INLINE_OPS,
    called_helper_spec_ids,
    op_count,
    unfolding_names,
)
from rattle_core.ir import ir_equivalent
from rattle_core.types import INT32_MAX, OverflowError_

from rattle_core.toolchain import libraries_ready

LIVE_RATTLE = bool(os.environ.get("RATTLE_BIN")) or libraries_ready()


def _proof_unfolding(proofs: str, fn: str) -> str:
    needle = f"pub {fn}-returns "
    lines = proofs.splitlines()
    for index, line in enumerate(lines):
        if line.startswith(needle):
            if index + 1 < len(lines) and lines[index + 1].startswith("unfolding "):
                return lines[index + 1]
            raise AssertionError(f"no unfolding line under {fn}-returns")
    raise AssertionError(f"missing {fn}-returns in proofs/Lib.antt")


def _fn_body(source: str, fn: str) -> str:
    start = source.find(f"fn {fn}(")
    if start < 0:
        raise AssertionError(f"missing fn {fn}")
    rest = source[start:]
    next_fn = rest.find("\nfn ", 1)
    return rest if next_fn < 0 else rest[:next_fn]


class CatalogTests(unittest.TestCase):
    def test_five_op_budget_unchanged(self):
        self.assertEqual(MAX_INLINE_OPS, 5)

    def test_sound_rules_are_named(self):
        names = {rule.name for rule in SOUND_RULES}
        self.assertIn("mul-two", names)
        self.assertIn("add-zero", names)
        self.assertIn("flatten-nested-case", names)
        self.assertTrue(RULE_BY_NAME["mul-two"].changes_operator)

    def test_workloads_cover_python_sql_and_cross(self):
        self.assertGreaterEqual(len(PYTHON_WORKLOADS), 5)
        self.assertGreaterEqual(len(SQL_WORKLOADS), 5)
        self.assertGreaterEqual(len(CROSS_WORKLOADS), 5)
        kinds = {w.kind for w in WORKLOADS}
        self.assertEqual(kinds, {"python", "sql", "cross"})


class PythonDecompositionTests(unittest.TestCase):
    def test_add_identity(self):
        proj = compile_python_workload(ADD).project
        decomp = decompose(proj, name="add", language="python")
        require_equivalent(decomp.orig, decomp.decomp)
        self.assertEqual(eval_project(decomp.decomp, [(2, 3)])[0][0], 5)

    def test_add0_drops_plus_zero(self):
        proj = compile_python_workload(ADD0).project
        decomp = decompose(proj, name="add0", language="python")
        require_equivalent(decomp.orig, decomp.decomp)
        self.assertTrue(any("add-zero" in note for note in decomp.applied))
        self.assertEqual(eval_project(decomp.decomp, [(4, 5)])[0][0], 9)

    def test_mul2_strength_reduction(self):
        proj = compile_python_workload(MUL2).project
        decomp = decompose(proj, name="mul2", language="python")
        require_equivalent(decomp.orig, decomp.decomp)
        self.assertTrue(any("mul-two" in note for note in decomp.applied))
        self.assertEqual(eval_project(decomp.decomp, [(7, 1)])[0][0], 15)
        # Overflow of 2x matches x+x: INT32_MAX is odd so *2 and + both overflow.
        with self.assertRaises(OverflowError_):
            eval_project(decomp.orig, [(INT32_MAX, 0)])
        with self.assertRaises(OverflowError_):
            eval_project(decomp.decomp, [(INT32_MAX, 0)])

    def test_calculate_matches_rows(self):
        proj = compile_python_workload(CALCULATE).project
        decomp = decompose(proj, name="calculate", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=CALCULATE.rows)
        self.assertEqual(eval_project(decomp.decomp, [(101, 50)])[0][0], 353)
        self.assertEqual(eval_project(decomp.decomp, [(100, 50)])[0][0], 50)

    def test_deep_arith_splits_helpers(self):
        proj = compile_python_workload(DEEP_ARITH).project
        self.assertGreater(op_count(proj.outputs[0][1]), 10)
        decomp = decompose(proj, name="deep_arith", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=DEEP_ARITH.rows)
        self.assertGreaterEqual(decomp.helper_count, 1)
        self.assertTrue(decomp.stages)
        for stage in decomp.stages:
            self.assertLessEqual(stage.ops, MAX_INLINE_OPS)

    def test_deep_case_flattens_and_stays_equivalent(self):
        proj = compile_python_workload(DEEP_CASE).project
        decomp = decompose(proj, name="deep_case", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=DEEP_CASE.rows)
        self.assertEqual(eval_project(decomp.decomp, [(101, 1)])[0][0], 101 + 1 + 101 + 1 + 101 + 1 + 101 + 1)
        self.assertEqual(eval_project(decomp.decomp, [(51, 2)])[0][0], 51 * 2 + 2)
        self.assertEqual(eval_project(decomp.decomp, [(1, 3)])[0][0], 4)
        self.assertEqual(eval_project(decomp.decomp, [(-4, 5)])[0][0], -9)

    def test_pricing_repeated_subexpr(self):
        proj = compile_python_workload(PRICING).project
        decomp = decompose(proj, name="pricing", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=PRICING.rows)
        self.assertEqual(eval_project(decomp.decomp, [(11, 10, 1)])[0][0], 11 * 10 + 11 + 5)
        self.assertEqual(eval_project(decomp.decomp, [(1, 10, 0)])[0][0], 10)

    def test_pricing_python_unfolding_inlines_non_callee_helpers(self):
        """CSE + flatten must not leave e8_* opaque in the CASE helper or
        bind eval_row's sibling add helper to a spec node inside that CASE.

        pricing.python shares one bulk CASE object across THEN and ELSE.
        After flatten, eval_row calls the CASE helper and the qty*unit+qty
        helper as siblings; each function's unfolding must stop only at
        helpers its body actually matches.
        """
        proj = compile_python_workload(PRICING).project
        decomp = decompose(proj, name="pricing", language="python")
        impl, spec = decomp.plan, decomp.spec_plan
        self.assertIsNotNone(impl)
        self.assertIsNotNone(spec)
        package = emit_package(decomp)
        self.assertTrue(package.dialect.ok, package.dialect.missing)

        parent: dict[int, int] = {}
        for node in impl.nodes:
            for child in node.children:
                parent[child.index] = node.index

        def impl_ancestors(index: int) -> set[int]:
            found: set[int] = set()
            cur = parent.get(index)
            while cur is not None:
                found.add(cur)
                cur = parent.get(cur)
            return found

        def spec_subtree(spec_i: int) -> set[int]:
            found: set[int] = set()

            def rec(node) -> None:
                found.add(node.index)
                for child in node.children:
                    rec(child)

            rec(spec.nodes[spec_i])
            return found

        helpers = sorted(impl.helper_indices)
        self.assertTrue(helpers)
        for helper in helpers:
            spec_id = impl.spec_ident_of(helper)
            self.assertIsNotNone(spec_id)
            nested_in = spec_subtree(spec_id)
            for other in helpers:
                if other == helper:
                    continue
                other_spec = impl.spec_ident_of(other)
                self.assertIsNotNone(other_spec)
                if other_spec in nested_in and other_spec != spec_id:
                    self.assertIn(
                        helper,
                        impl_ancestors(other),
                        f"spec e{other_spec} sits inside helper e{spec_id} "
                        f"but impl e{other} is not nested under impl e{helper}",
                    )

        def assert_unfolding(root_index: int, fn: str) -> None:
            called = called_helper_spec_ids(impl, root_index)
            names = unfolding_names(impl, root_index, spec_plan=spec)
            line = _proof_unfolding(package.proofs_text, fn)
            for spec_id in called:
                ident = spec.ident(spec_id)
                for suffix in ("_null", "_val", "_over"):
                    opaque = f"{ident}{suffix}"
                    self.assertNotIn(
                        opaque,
                        names,
                        f"{fn} leaked callee helper {opaque}",
                    )
                    self.assertNotIn(opaque, line)
            inlined: list[int] = []

            def walk(node, is_root: bool) -> None:
                if not is_root and node.index in called:
                    return
                inlined.append(node.index)
                for child in node.children:
                    walk(child, False)

            spec_root = impl.spec_ident_of(root_index)
            self.assertIsNotNone(spec_root)
            walk(spec.nodes[spec_root], True)
            for spec_id in inlined:
                ident = spec.ident(spec_id)
                self.assertIn(f"{ident}_null", names, f"{fn} missing {ident}_null")
                self.assertIn(f"{ident}_null", line)
                self.assertIn(f"{ident}_val", names)
                self.assertIn(f"{ident}_val", line)

        for helper in helpers:
            assert_unfolding(helper, impl.helper_fn(helper))
        assert_unfolding(0, "eval_row")
        self.assertIn("match h_e", package.source_text)
        for helper in helpers:
            fn = impl.helper_fn(helper)
            body = _fn_body(package.source_text, fn)
            for other in helpers:
                if other == helper:
                    continue
                callee = impl.helper_fn(other)
                if other in impl_ancestors(helper) or helper in impl_ancestors(other):
                    continue
                self.assertNotIn(
                    f"match {callee}",
                    body,
                    f"{fn} must not call sibling {callee}",
                )

    def test_every_python_workload_domain(self):
        for workload in PYTHON_WORKLOADS:
            with self.subTest(workload.name):
                proj = compile_python_workload(workload).project
                decomp = decompose(proj, name=workload.name, language="python")
                require_equivalent(decomp.orig, decomp.decomp, rows=workload.rows or None)


class SQLDecompositionTests(unittest.TestCase):
    def test_sql_calculate(self):
        proj = compile_sql_workload(CALCULATE).project
        decomp = decompose(proj, name="sql_calculate", language="sql")
        require_equivalent(decomp.orig, decomp.decomp, rows=CALCULATE.rows)

    def test_sql_null_pred_keeps_null(self):
        from rattle_core.decompositions.workloads import SQL_NULL_PRED

        proj = compile_sql_workload(SQL_NULL_PRED).project
        decomp = decompose(proj, name="sql_null_pred", language="sql")
        require_equivalent(decomp.orig, decomp.decomp, rows=SQL_NULL_PRED.rows)
        # IS NULL WHEN: a NULL, b=10 → 0
        self.assertEqual(eval_project(decomp.decomp, [(None, 10)])[0][0], 0)
        self.assertEqual(eval_project(decomp.decomp, [(101, 10)])[0][0], 101 * 3 + 10)

    def test_sql_nullable_pricing(self):
        from rattle_core.decompositions.workloads import SQL_PRICING_NULL

        proj = compile_sql_workload(SQL_PRICING_NULL).project
        decomp = decompose(proj, name="sql_pricing_null", language="sql")
        require_equivalent(decomp.orig, decomp.decomp, rows=SQL_PRICING_NULL.rows)
        self.assertEqual(eval_project(decomp.decomp, [(None, 10, 0)])[0][0], 0)

    def test_every_sql_workload_domain(self):
        for workload in SQL_WORKLOADS:
            with self.subTest(workload.name):
                proj = compile_sql_workload(workload).project
                decomp = decompose(proj, name=workload.name, language="sql")
                require_equivalent(decomp.orig, decomp.decomp, rows=workload.rows or None)


class CrossLanguageTests(unittest.TestCase):
    def test_each_cross_pair_is_ir_equivalent(self):
        for workload in CROSS_WORKLOADS:
            with self.subTest(workload.name):
                self.assertTrue(
                    cross_ir_equivalent(workload),
                    msg=f"python vs sql IR mismatch on {workload.name}",
                )

    def test_cross_decompositions_stay_equivalent(self):
        for workload in CROSS_WORKLOADS:
            with self.subTest(workload.name):
                pair = compile_cross(workload)
                py = decompose(pair["python"].project, name=workload.name, language="python")
                sql = decompose(pair["sql"].project, name=workload.name, language="sql")
                require_equivalent(py.orig, py.decomp)
                require_equivalent(sql.orig, sql.decomp)
                # Decomposed trees remain equivalent after overflow canonicalization.
                self.assertTrue(ir_equivalent(py.decomp, sql.decomp), workload.name)

    def test_python_function_equals_sql_case(self):
        pair = compile_cross(CALCULATE)
        self.assertTrue(ir_equivalent(pair["python"].project, pair["sql"].project))
        self.assertEqual(
            eval_project(pair["python"].project, [(200, 1)])[0][0],
            eval_project(pair["sql"].project, [(200, 1)])[0][0],
        )


class ProofPackageTests(unittest.TestCase):
    def test_emit_matches_rattle_dialect(self):
        proj = compile_python_workload(CALCULATE).project
        decomp = decompose(proj, name="calculate", language="python")
        package = emit_package(decomp)
        self.assertTrue(package.dialect.ok, package.dialect.missing)
        self.assertIn("#![dialect(Rust)]", package.source_text)
        self.assertIn('#![targets("x86_64-linux")]', package.source_text)
        self.assertIn("ensures { specs.agrees result", package.source_text)
        self.assertIn("unfoldable pub e0_null", package.specs_text)
        self.assertIn("abbrev pub agrees", package.specs_text)
        self.assertIn("eval_row-returns known = grind", package.proofs_text)
        self.assertFalse(package.verdict_claimed)

    def test_deep_arith_package_is_compositional(self):
        proj = compile_python_workload(DEEP_ARITH).project
        decomp = decompose(proj, name="deep_arith", language="python")
        package = emit_package(decomp)
        self.assertTrue(package.dialect.ok, package.dialect.missing)
        self.assertGreaterEqual(package.helper_count, 1)
        self.assertIn("fn h_e", package.source_text)
        self.assertIn("_agrees : Result", package.specs_text)
        self.assertIn("h_e", package.proofs_text)
        self.assertIn("-returns known = grind", package.proofs_text)
        self.assertIn("Err(code) => return Err(code)", package.source_text)

    def test_write_package_layout(self):
        proj = compile_sql_workload(ADD).project
        decomp = decompose(proj, name="sql_add", language="sql")
        package = emit_package(decomp)
        with tempfile.TemporaryDirectory() as tmp:
            dest = write_package_dir(package, Path(tmp) / "sql_add")
            self.assertTrue((dest / "src" / "main.rt").is_file())
            self.assertTrue((dest / "specs" / "Lib.antt").is_file())
            self.assertTrue((dest / "proofs" / "Lib.antt").is_file())
            self.assertTrue((dest / "proofs" / "Invariants.antt").is_file())
            self.assertIn("rattle-spark-ir/1", (dest / "orig.canonical.txt").read_text())

    def test_spec_is_orig_not_assuming_ast_identity(self):
        proj = compile_python_workload(MUL2).project
        decomp = decompose(proj, name="mul2", language="python")
        package = emit_package(decomp)
        # orig spec keeps the source mul; body may be x+x. agrees is on orig.
        self.assertIn("abbrev pub agrees", package.specs_text)
        self.assertIn("ensures { specs.agrees result", package.source_text)
        if decomp.orig.canonical() != decomp.decomp.canonical():
            self.assertNotEqual(package.orig_canonical, package.decomp_canonical)

    def test_check_dialect_rejects_garbage(self):
        report = check_dialect("not rattle", "not antt", "not proofs")
        self.assertFalse(report.ok)
        self.assertTrue(report.missing)


def write_package_dir(package, dest: Path):
    from rattle_core.decompositions.packages import write_package

    return write_package(package, dest)


class NegativeControlTests(unittest.TestCase):
    def test_every_unsound_case_is_rejected(self):
        for case in NEGATIVE_CASES:
            with self.subTest(case.name):
                witness = require_rejected(case.orig, case.unsound)
                self.assertNotEqual(witness.orig, witness.decomp, case.name)
                documented = capture(case.orig, case.witness_row)
                unsound = capture(case.unsound, case.witness_row)
                self.assertNotEqual(documented, unsound, case.name)

    def test_cancel_add_sub_overflow_witness(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "overflow-cancel-add-sub")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "overflow")
        self.assertEqual(bad.kind, "value")
        self.assertEqual(bad.value, INT32_MAX)

    def test_mul_zero_null_witness(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-mul-zero")
        orig = capture(case.orig, (None,))
        bad = capture(case.unsound, (None,))
        self.assertEqual(orig.kind, "null")
        self.assertEqual(bad.kind, "value")
        self.assertEqual(bad.value, 0)

    def test_gt_vs_ge_at_boundary(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "predicate-gt-vs-ge")
        orig = capture(case.orig, (100,))
        bad = capture(case.unsound, (100,))
        self.assertEqual(orig.value, 0)
        self.assertEqual(bad.value, 1)

    def test_associate_add_overflow(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "overflow-associate-add")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "overflow")
        self.assertEqual(bad.kind, "value")

    def test_gt_mutation_of_calculate_is_rejected(self):
        proj = compile_python_workload(CALCULATE).project
        mutated = mutate_gt_in_project(proj)
        witness = require_rejected(proj, mutated)
        self.assertIn(100, witness.row)

    def test_helper_source_mutation_differs(self):
        proj = compile_python_workload(DEEP_ARITH).project
        decomp = decompose(proj, name="deep_arith", language="python")
        package = emit_package(decomp)
        self.assertIn("fn h_e", package.source_text)
        mutated = mutate_first_helper_source(package.source_text)
        self.assertNotEqual(package.source_text, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)

    def test_sound_decompose_is_not_rejected(self):
        proj = compile_python_workload(ADD).project
        decomp = decompose(proj, name="add", language="python")
        result = check_equivalent(decomp.orig, decomp.decomp)
        self.assertTrue(result.equivalent)


class DomainCoverageTests(unittest.TestCase):
    def test_sample_rows_include_bounds_and_nulls(self):
        proj = compile_sql_project("a + b", (("a", "i32", True), ("b", "i32", True)))
        rows = sample_rows(proj, cap=4096)
        self.assertTrue(any(r[0] is None or r[1] is None for r in rows))
        self.assertTrue(any(r[0] == INT32_MAX for r in rows))
        self.assertTrue(any(r[0] == -2147483648 for r in rows))

    def test_decompose_pair_records_supplied_trees(self):
        orig = compile_python_project("def f(a: int, b: int) -> int:\n    return a + b\n", width="i32")
        pair = decompose_pair(orig, orig, name="same", language="python")
        self.assertIn(pair.proof_class, {"helpers", "identity"})


@unittest.skipUnless(LIVE_RATTLE, "Rattle toolchain is required for rattle verdict -O3")
class LiveRattleDecompositionTests(unittest.TestCase):
    """Run automatically with zero skips when RATTLE_BIN is set on a Rattle box."""

    def test_add_theorem(self):
        proj = compile_python_workload(ADD).project
        decomp = decompose(proj, name="add", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_deep_arith_verdict_o3(self):
        proj = compile_python_workload(DEEP_ARITH).project
        decomp = decompose(proj, name="deep_arith", language="python")
        package = prove_package(decomp, verdict=True)
        self.assertTrue(package.verdict_claimed)
        self.assertTrue(package.theorem_ok)

    def test_pricing_python_verdict_o3(self):
        proj = compile_python_workload(PRICING).project
        decomp = decompose(proj, name="pricing", language="python")
        package = prove_package(decomp, verdict=True)
        self.assertTrue(package.verdict_claimed)
        self.assertTrue(package.theorem_ok)

    def test_sql_calculate_theorem(self):
        proj = compile_sql_workload(CALCULATE).project
        decomp = decompose(proj, name="sql_calculate", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_mutated_helper_fails_theorem(self):
        proj = compile_python_workload(DEEP_ARITH).project
        decomp = decompose(proj, name="deep_arith", language="python")
        from rattle_core.compile import run_theorem

        source, specs, proofs, _inv = (
            emit_package(decomp).source_text,
            emit_package(decomp).specs_text,
            emit_package(decomp).proofs_text,
            None,
        )
        mutated = mutate_first_helper_source(source)
        ok, log, _ = run_theorem(decomp.decomp, source_text=mutated, spec_project=decomp.orig)
        self.assertFalse(ok, msg=log[-1500:])


class RunnerSmokeTests(unittest.TestCase):
    def test_runner_main_zero(self):
        import io
        from contextlib import redirect_stdout

        from rattle_core.decompositions.runner import main

        with tempfile.TemporaryDirectory() as tmp:
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = main(["--out", tmp])
            self.assertTrue((Path(tmp) / "add.python" / "src" / "main.rt").is_file())
            self.assertIn("negatives rejected", buf.getvalue())
        self.assertEqual(code, 0)
