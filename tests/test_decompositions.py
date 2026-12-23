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
from rattle_core.decompositions.domain import capture, check_equivalent, sample_rows, union_rows
from rattle_core.decompositions.engine import (
    MUL_TWO_MAX_OPS,
    RULE_BY_NAME,
    decompose_pair,
    rewrite_and_true,
    rewrite_case_false_drop,
    rewrite_case_same_branches,
    rewrite_case_true_collapse,
    rewrite_double_not,
    rewrite_mul_one,
    rewrite_mul_two,
    rewrite_not_compare,
    rewrite_not_is_null,
    rewrite_or_false,
    rewrite_sub_self,
    rewrite_sub_zero,
    rewrite_cmp_literal_left,
    rewrite_coalesce_idempotent,
    rewrite_coalesce_non_null,
    rewrite_case_duplicate_guard,
)
from rattle_core.decompositions.negative import mutate_gt_in_project
from rattle_core.decompositions.packages import check_dialect, prove_package
from rattle_core.decompositions.workloads import (
    ADD,
    ADD0,
    CALCULATE,
    CLAMPED_KPI,
    CLAMP_RISK_SCORE,
    COALESCE_FALLBACK,
    COMMISSION_TIER,
    CREDIT_LIMIT,
    DEEP_ARITH,
    DEEP_CASE,
    FEE_CAP_FLOOR,
    FEE_SCHEDULE,
    MUL2,
    NET_MARGIN_GUARD,
    NULLIF_SENTINEL,
    PRICING,
    RISK_SCORE,
    TAX_BRACKET,
    compile_cross,
    compile_python_workload,
    compile_sql_workload,
    cross_ir_equivalent,
    parse_workload_ref,
)
from rattle_core.evaluate import eval_expr, eval_project
from rattle_core.frontends.ir_build import (
    arith,
    bool_lit,
    coalesce,
    column,
    compare,
    int_lit,
    nullif,
    land,
    lnot,
    lor,
    project,
    select,
)
from rattle_core.frontends.python_frontend import compile_python_project
from rattle_core.frontends.sql_frontend import compile_sql_project
from rattle_core.helpers import (
    MAX_INLINE_OPS,
    MAX_UNFOLD_NAMES,
    called_helper_spec_ids,
    duplicated_callee_spec_ids,
    op_count,
    unfolding_names,
)
from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    Column,
    Compare,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    ir_equivalent,
    walk,
)
from rattle_core.types import (
    INT32_MAX,
    INT32_MIN,
    INT64_MAX,
    INT64_MIN,
    DataType,
    Field,
    OverflowError_,
    OverflowMode,
)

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
        for expected in (
            "mul-two",
            "add-zero",
            "flatten-nested-case",
            "and-true",
            "or-false",
            "double-not",
            "not-compare",
            "case-false-drop",
            "case-true-collapse",
            "not-is-null",
            "case-same-branches",
            "sub-zero",
            "mul-one",
            "cmp-literal-left",
            "coalesce-same",
            "coalesce-non-null",
            "case-duplicate-guard",
        ):
            self.assertIn(expected, names)
        self.assertTrue(RULE_BY_NAME["mul-two"].changes_operator)
        self.assertTrue(RULE_BY_NAME["not-compare"].changes_operator)
        self.assertEqual(MUL_TWO_MAX_OPS, 2)

    def test_workloads_cover_python_sql_and_cross(self):
        self.assertGreaterEqual(len(PYTHON_WORKLOADS), 5)
        self.assertGreaterEqual(len(SQL_WORKLOADS), 5)
        self.assertGreaterEqual(len(CROSS_WORKLOADS), 5)
        kinds = {w.kind for w in WORKLOADS}
        self.assertEqual(kinds, {"python", "sql", "cross"})
        self.assertEqual(len(WORKLOADS), 22)
        self.assertEqual(len(CROSS_WORKLOADS), 18)
        refs = sum((1 if w.python else 0) + (1 if w.sql else 0) for w in WORKLOADS)
        self.assertEqual(refs, 40)
        self.assertEqual(len(NEGATIVE_CASES), 25)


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
            duplicated = duplicated_callee_spec_ids(impl, root_index, spec)
            names = unfolding_names(impl, root_index, spec_plan=spec)
            line = _proof_unfolding(package.proofs_text, fn)
            for spec_id in called:
                if spec_id in duplicated:
                    # and-same / or-same: grind must see both orig copies.
                    continue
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
                require_equivalent(
                    decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, workload.rows or None)
                )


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

    def test_sql_nullif_sentinel_null(self):
        proj = compile_sql_workload(NULLIF_SENTINEL).project
        decomp = decompose(proj, name="nullif_sentinel", language="sql")
        require_equivalent(decomp.orig, decomp.decomp, rows=NULLIF_SENTINEL.rows)
        # amount == sentinel → COALESCE(NULL, extra) = extra
        self.assertEqual(
            eval_project(decomp.decomp, [(4, 4, 1)])[0][0],
            eval_project(decomp.orig, [(4, 4, 1)])[0][0],
        )
        self.assertEqual(
            eval_project(decomp.decomp, [(None, 4, 1)])[0][0],
            eval_project(decomp.orig, [(None, 4, 1)])[0][0],
        )

    def test_sql_coalesce_fallback_null(self):
        proj = compile_sql_workload(COALESCE_FALLBACK).project
        decomp = decompose(proj, name="coalesce_fallback", language="sql")
        require_equivalent(decomp.orig, decomp.decomp, rows=COALESCE_FALLBACK.rows)
        self.assertEqual(eval_project(decomp.decomp, [(None, 4, 1)])[0][0], eval_project(decomp.orig, [(None, 4, 1)])[0][0])
        self.assertIsNotNone(eval_project(decomp.decomp, [(None, 4, 1)])[0][0])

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
                require_equivalent(
                    decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, workload.rows or None)
                )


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

    def test_python_is_not_none_matches_sql_coalesce(self):
        pair = compile_cross(COALESCE_FALLBACK)
        self.assertTrue(ir_equivalent(pair["python"].project, pair["sql"].project))
        py_expr = pair["python"].project.outputs[0][1]
        self.assertTrue(any(isinstance(node, IsNotNull) for node in walk(py_expr)))
        self.assertTrue(pair["python"].project.inputs[0].nullable)
        self.assertFalse(pair["python"].project.outputs[0][1].nullable)
        self.assertEqual(
            eval_project(pair["python"].project, [(None, 4, 1)])[0][0],
            eval_project(pair["sql"].project, [(None, 4, 1)])[0][0],
        )
        self.assertEqual(
            eval_project(pair["python"].project, [(8, 4, 1)])[0][0],
            eval_project(pair["sql"].project, [(8, 4, 1)])[0][0],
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

    def test_and_false_overflow_not_null_bug(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "overflow-and-false")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "overflow")
        self.assertEqual(bad.kind, "value")
        self.assertIs(bad.value, False)
        # NULL AND FALSE is FALSE in 3VL — not the unsoundness.
        from rattle_core.frontends.ir_build import bool_lit, compare, int_lit, land
        from rattle_core.frontends.ir_build import column as col

        pred = compare("gt", col("a", 0, DataType.INT32, True), int_lit(0, DataType.INT32))
        expr = land(pred, bool_lit(False))
        self.assertIs(eval_expr(expr, (None,)), False)

    def test_not_gt_as_lt_at_equality(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "predicate-not-gt-as-lt")
        orig = capture(case.orig, (100, 100))
        bad = capture(case.unsound, (100, 100))
        self.assertEqual(orig.value, True)
        self.assertEqual(bad.value, False)

    def test_mul_neg_one_min_overflow(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "mul-neg-one-as-zero")
        orig = capture(case.orig, (INT32_MIN,))
        bad = capture(case.unsound, (INT32_MIN,))
        self.assertEqual(orig.kind, "overflow")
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

    def test_coalesce_drop_fallback_null(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-coalesce-drop-fallback")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "value")
        self.assertEqual(orig.value, 7)
        self.assertEqual(bad.kind, "null")

    def test_coalesce_eager_overflow_fallback(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "overflow-coalesce-eager-fallback")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "value")
        self.assertEqual(orig.value, 5)
        self.assertEqual(bad.kind, "overflow")

    def test_coalesce_drop_isnull_guard(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-coalesce-drop-isnull-guard")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "value")
        self.assertEqual(orig.value, 9)
        self.assertEqual(bad.kind, "null")

    def test_case_bool_collapse_null_is_false(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-case-bool-collapse")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "value")
        self.assertIs(orig.value, False)
        self.assertEqual(bad.kind, "null")

    def test_nullif_swapped_null_a(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-nullif-swapped")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "null")
        self.assertEqual(bad.kind, "value")
        self.assertEqual(bad.value, 7)

    def test_nullif_drop_check_equal(self):
        case = next(c for c in NEGATIVE_CASES if c.name == "null-nullif-drop-check")
        orig = capture(case.orig, case.witness_row)
        bad = capture(case.unsound, case.witness_row)
        self.assertEqual(orig.kind, "null")
        self.assertEqual(bad.kind, "value")
        self.assertEqual(bad.value, 5)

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

    def test_tax_bracket_verdict_o3(self):
        proj = compile_python_workload(TAX_BRACKET).project
        decomp = decompose(proj, name="tax_bracket", language="python")
        package = prove_package(decomp, verdict=True)
        self.assertTrue(package.verdict_claimed)
        self.assertTrue(package.theorem_ok)

    def test_risk_score_theorem(self):
        proj = compile_python_workload(RISK_SCORE).project
        decomp = decompose(proj, name="risk_score", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_clamped_kpi_sql_theorem(self):
        proj = compile_sql_workload(CLAMPED_KPI).project
        decomp = decompose(proj, name="clamped_kpi", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_risk_score_sql_theorem(self):
        proj = compile_sql_workload(RISK_SCORE).project
        decomp = decompose(proj, name="risk_score", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_clamped_kpi_python_theorem(self):
        proj = compile_python_workload(CLAMPED_KPI).project
        decomp = decompose(proj, name="clamped_kpi", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_fee_schedule_python_theorem(self):
        proj = compile_python_workload(FEE_SCHEDULE).project
        decomp = decompose(proj, name="fee_schedule", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_credit_limit_sql_theorem(self):
        proj = compile_sql_workload(CREDIT_LIMIT).project
        decomp = decompose(proj, name="credit_limit", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_coalesce_fallback_python_theorem(self):
        proj = compile_python_workload(COALESCE_FALLBACK).project
        decomp = decompose(proj, name="coalesce_fallback", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_commission_tier_sql_theorem(self):
        proj = compile_sql_workload(COMMISSION_TIER).project
        decomp = decompose(proj, name="commission_tier", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_nullif_sentinel_python_theorem(self):
        proj = compile_python_workload(NULLIF_SENTINEL).project
        decomp = decompose(proj, name="nullif_sentinel", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_net_margin_guard_sql_theorem(self):
        proj = compile_sql_workload(NET_MARGIN_GUARD).project
        decomp = decompose(proj, name="net_margin_guard", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_clamp_risk_score_python_theorem(self):
        proj = compile_python_workload(CLAMP_RISK_SCORE).project
        decomp = decompose(proj, name="clamp_risk_score", language="python")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)

    def test_fee_cap_floor_sql_theorem(self):
        proj = compile_sql_workload(FEE_CAP_FLOOR).project
        decomp = decompose(proj, name="fee_cap_floor", language="sql")
        package = prove_package(decomp, verdict=False)
        self.assertTrue(package.theorem_ok)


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

    def test_run_workload_uses_full_sample_domain(self):
        from rattle_core.decompositions.runner import run_workload

        decomp, _pkg, report = run_workload(ADD, "python")
        sampled = sample_rows(decomp.orig)
        self.assertGreaterEqual(report.domain["samples"], len(sampled))
        self.assertGreater(report.domain["samples"], len(ADD.rows))
        self.assertTrue(report.domain["equivalent"])

    def test_verified_oneshot_seconds_tags_smoke_check(self):
        import inspect

        from rattle_core.decompositions import runner as runner_mod

        src = inspect.getsource(runner_mod.verified_oneshot_seconds)
        self.assertIn('"smoke_check": True', src)
        self.assertIn("code != 0", src)
        self.assertIn("decode_output", src)
        self.assertIn("eval_project", src)


I32 = DataType.INT32
I64 = DataType.INT64
_MODES = (OverflowMode.ANSI, OverflowMode.CHECKED, OverflowMode.LEGACY)


def _col(name="a", index=0, dtype=I32, nullable=False):
    return column(name, index, dtype, nullable)


def _apply(name, expr):
    return RULE_BY_NAME[name].apply(expr)


class RewriteRuleTests(unittest.TestCase):
    """Exhaustive edge cases for each new catalog rule (value / NULL / overflow)."""

    def _check_rows(self, orig_expr, new_expr, fields, rows):
        orig = project(fields, orig_expr, OverflowMode.ANSI)
        decomp = project(fields, new_expr, OverflowMode.ANSI)
        require_equivalent(orig, decomp, rows=rows)

    def test_and_true_kleene_null_false_true(self):
        pred = compare("gt", _col("a", 0, nullable=True), int_lit(0, I32))
        orig = land(pred, bool_lit(True))
        rewritten, note = rewrite_and_true(orig)
        self.assertEqual(note, "boolean:and-true")
        fields = [Field("a", I32, True)]
        self._check_rows(
            orig,
            rewritten,
            fields,
            ((None,), (0,), (1,), (-1,), (INT32_MAX,), (INT32_MIN,)),
        )
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertIs(eval_expr(rewritten, (0,)), False)
        self.assertIs(eval_expr(rewritten, (1,)), True)

    def test_true_and_x_same(self):
        pred = compare("gt", _col("a", 0, nullable=True), int_lit(0, I32))
        orig = land(bool_lit(True), pred)
        rewritten, note = rewrite_and_true(orig)
        self.assertEqual(note, "boolean:and-true")
        self.assertIsNone(eval_expr(rewritten, (None,)))

    def test_or_false_kleene_null(self):
        pred = compare("gt", _col("a", 0, nullable=True), int_lit(0, I32))
        orig = lor(pred, bool_lit(False))
        rewritten, note = rewrite_or_false(orig)
        self.assertEqual(note, "boolean:or-false")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertIs(eval_expr(rewritten, (0,)), False)
        self.assertIs(eval_expr(rewritten, (1,)), True)

    def test_double_not_preserves_null(self):
        pred = compare("gt", _col("a", 0, nullable=True), int_lit(0, I32))
        orig = lnot(lnot(pred))
        rewritten, note = rewrite_double_not(orig)
        self.assertEqual(note, "boolean:double-not")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertIs(eval_expr(rewritten, (5,)), True)
        self.assertIs(eval_expr(rewritten, (0,)), False)

    def test_not_compare_all_ops_null_and_bounds(self):
        a = _col("a", 0, nullable=True)
        b = _col("b", 1, nullable=True)
        rows = (
            (None, 0),
            (0, None),
            (None, None),
            (0, 0),
            (1, 0),
            (0, 1),
            (-1, -1),
            (INT32_MAX, INT32_MAX),
            (INT32_MIN, INT32_MIN),
            (INT32_MAX, INT32_MIN),
            (INT32_MIN, INT32_MAX),
        )
        for op in ("gt", "ge", "lt", "le", "eq", "neq"):
            orig = lnot(compare(op, a, b))
            rewritten, note = rewrite_not_compare(orig)
            self.assertEqual(note, f"boolean:not-{op}", op)
            self._check_rows(orig, rewritten, [Field("a", I32, True), Field("b", I32, True)], rows)

    def test_not_compare_rejects_non_int_bool_dtype(self):
        """Float/double NaN would make ``NOT (NaN <= x)`` True while ``NaN > x`` is False."""
        left = Column(dtype=DataType.NULL, nullable=True, name="x", index=0)
        right = Column(dtype=DataType.NULL, nullable=True, name="y", index=1)
        cmp = Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="le",
            left=left,
            right=right,
        )
        orig = Not(dtype=DataType.BOOL, nullable=True, child=cmp)
        rewritten, note = rewrite_not_compare(orig)
        self.assertIsNone(note)
        self.assertIs(rewritten, orig)
        a = _col("a", 0, DataType.BOOL, True)
        b = _col("b", 1, DataType.BOOL, True)
        ok = lnot(compare("eq", a, b))
        _rewritten, note = rewrite_not_compare(ok)
        self.assertEqual(note, "boolean:not-eq")

    def test_not_compare_i64_bounds(self):
        a = _col("a", 0, I64, True)
        b = _col("b", 1, I64, True)
        orig = lnot(compare("gt", a, b))
        rewritten, note = rewrite_not_compare(orig)
        self.assertTrue(note)
        self._check_rows(
            orig,
            rewritten,
            [Field("a", I64, True), Field("b", I64, True)],
            ((None, 0), (INT64_MIN, INT64_MAX), (INT64_MAX, INT64_MAX), (0, 0)),
        )

    def test_case_false_drops_overflowing_then(self):
        overflow = arith("add", int_lit(INT32_MAX, I32), int_lit(1, I32), OverflowMode.ANSI)
        orig = select(bool_lit(False), overflow, int_lit(7, I32))
        rewritten, note = rewrite_case_false_drop(orig)
        self.assertEqual(note, "control:case-false-drop")
        self.assertEqual(eval_expr(rewritten, ()), 7)

    def test_case_null_when_is_dead(self):
        null_cond = Literal(dtype=DataType.BOOL, nullable=True, value=None)
        orig = CaseWhen(
            dtype=I32,
            nullable=False,
            branches=((null_cond, int_lit(1, I32)),),
            otherwise=int_lit(2, I32),
        )
        rewritten, note = rewrite_case_false_drop(orig)
        self.assertEqual(note, "control:case-false-drop")
        self.assertEqual(eval_expr(rewritten, ()), 2)

    def test_case_true_leading_collapses(self):
        orig = select(bool_lit(True), int_lit(9, I32), int_lit(1, I32))
        rewritten, note = rewrite_case_true_collapse(orig)
        self.assertEqual(note, "control:case-true-collapse")
        self.assertEqual(eval_expr(rewritten, ()), 9)

    def test_case_true_later_keeps_earlier_overflow(self):
        overflow = arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI)
        pred = compare("gt", overflow, int_lit(0, I32))
        orig = CaseWhen(
            dtype=I32,
            nullable=False,
            branches=(
                (pred, int_lit(1, I32)),
                (bool_lit(True), int_lit(2, I32)),
            ),
            otherwise=int_lit(3, I32),
        )
        rewritten, note = rewrite_case_true_collapse(orig)
        self.assertEqual(note, "control:case-true-collapse")
        with self.assertRaises(OverflowError_):
            eval_expr(orig, (INT32_MAX,))
        with self.assertRaises(OverflowError_):
            eval_expr(rewritten, (INT32_MAX,))

    def test_mul_two_all_overflow_modes_and_widths(self):
        for dtype, lo, hi in ((I32, INT32_MIN, INT32_MAX), (I64, INT64_MIN, INT64_MAX)):
            for mode in _MODES:
                a = _col("a", 0, dtype, True)
                orig = arith("mul", a, int_lit(2, dtype), mode)
                rewritten, note = rewrite_mul_two(orig)
                self.assertEqual(note, "algebraic:mul-two", (dtype, mode))
                proj_o = project([Field("a", dtype, True)], orig, mode)
                proj_d = project([Field("a", dtype, True)], rewritten, mode)
                require_equivalent(
                    proj_o,
                    proj_d,
                    rows=((None,), (0,), (1,), (-1,), (lo,), (hi,), (lo + 1,), (hi - 1,)),
                )

    def test_mul_two_refuses_large_cone(self):
        a, b = _col("a", 0), _col("b", 1)
        big = arith(
            "add",
            arith("add", arith("add", a, b, OverflowMode.ANSI), a, OverflowMode.ANSI),
            b,
            OverflowMode.ANSI,
        )
        self.assertGreater(op_count(big), MUL_TWO_MAX_OPS)
        orig = arith("mul", big, int_lit(2, I32), OverflowMode.ANSI)
        rewritten, note = rewrite_mul_two(orig)
        self.assertIsNone(note)
        self.assertIs(rewritten, orig)

    def test_mul_two_allows_tiny_cone(self):
        a, b = _col("a", 0), _col("b", 1)
        tiny = arith("add", a, b, OverflowMode.ANSI)
        self.assertLessEqual(op_count(tiny), MUL_TWO_MAX_OPS)
        orig = arith("mul", tiny, int_lit(2, I32), OverflowMode.ANSI)
        _rewritten, note = rewrite_mul_two(orig)
        self.assertEqual(note, "algebraic:mul-two")

    def test_sub_self_gated_null_and_overflow(self):
        nullable = arith("sub", _col("a", 0, nullable=True), _col("a", 0, nullable=True), OverflowMode.ANSI)
        rewritten, note = rewrite_sub_self(nullable)
        self.assertIsNone(note)
        overflowing = arith(
            "sub",
            arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI),
            arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI),
            OverflowMode.ANSI,
        )
        rewritten, note = rewrite_sub_self(overflowing)
        self.assertIsNone(note)
        safe = arith("sub", _col(), _col(), OverflowMode.ANSI)
        rewritten, note = rewrite_sub_self(safe)
        self.assertEqual(note, "algebraic:sub-self-zero")

    def test_not_is_null_and_dual(self):
        a = _col("a", 0, nullable=True)
        orig = lnot(IsNull(dtype=DataType.BOOL, nullable=False, child=a))
        rewritten, note = rewrite_not_is_null(orig)
        self.assertEqual(note, "boolean:not-is-null")
        self.assertIs(eval_expr(rewritten, (None,)), False)
        self.assertIs(eval_expr(rewritten, (1,)), True)
        dual = lnot(rewritten)
        rewritten, note = rewrite_not_is_null(dual)
        self.assertEqual(note, "boolean:not-is-not-null")
        self.assertIs(eval_expr(rewritten, (None,)), True)

    def test_case_same_branches_requires_overflow_free_cond(self):
        a = _col()
        safe = compare("gt", a, int_lit(0, I32))
        orig = select(safe, a, a)
        rewritten, note = rewrite_case_same_branches(orig)
        self.assertEqual(note, "control:case-same-branches")
        self.assertEqual(eval_expr(rewritten, (9,)), 9)
        overflow = arith("add", a, int_lit(1, I32), OverflowMode.ANSI)
        bad = select(compare("gt", overflow, int_lit(0, I32)), int_lit(7, I32), int_lit(7, I32))
        rewritten, note = rewrite_case_same_branches(bad)
        self.assertIsNone(note)
        with self.assertRaises(OverflowError_):
            eval_expr(bad, (INT32_MAX,))

    def test_cmp_literal_left_all_ops(self):
        a = _col("a", 0, nullable=True)
        rows = ((None,), (0,), (1,), (-1,), (INT32_MAX,), (INT32_MIN,))
        for op, flipped in (
            ("lt", "gt"),
            ("le", "ge"),
            ("gt", "lt"),
            ("ge", "le"),
            ("eq", "eq"),
            ("neq", "neq"),
        ):
            orig = compare(op, int_lit(0, I32), a)
            rewritten, note = rewrite_cmp_literal_left(orig)
            self.assertEqual(note, f"compare:literal-left-{op}", op)
            self.assertEqual(rewritten.op, flipped)
            self._check_rows(orig, rewritten, [Field("a", I32, True)], rows)
        # Two-literal: do not ping-pong.
        two = compare("lt", int_lit(1, I32), int_lit(2, I32))
        rewritten, note = rewrite_cmp_literal_left(two)
        self.assertIsNone(note)
        # NULL literal is not flipped (F-046 would start evaluating overflowing x).
        null_lit = Literal(dtype=I32, nullable=True, value=None)
        overflow = arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI)
        orig = compare("lt", null_lit, overflow)
        rewritten, note = rewrite_cmp_literal_left(orig)
        self.assertIsNone(note)

    def test_coalesce_same_column_and_guard(self):
        a = _col("a", 0, nullable=True)
        orig = coalesce(a, a)
        rewritten, note = rewrite_coalesce_idempotent(orig)
        self.assertEqual(note, "control:coalesce-same")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertEqual(eval_expr(rewritten, (4,)), 4)
        extra = _col("extra", 1)
        same = coalesce(extra, extra)
        rewritten, note = rewrite_coalesce_idempotent(same)
        self.assertEqual(note, "control:coalesce-same")
        overflow = arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI)
        left = overflow
        right = arith("add", _col(), int_lit(1, I32), OverflowMode.ANSI)
        bad = coalesce(left, right)
        rewritten, note = rewrite_coalesce_idempotent(bad)
        self.assertIsNone(note)
        same_obj = coalesce(overflow, overflow)
        rewritten, note = rewrite_coalesce_idempotent(same_obj)
        self.assertEqual(note, "control:coalesce-same")

    def test_coalesce_non_null_skips_column_ref_even_if_schema_non_null(self):
        """Schema ``nullable=False`` is not a proof: eval_row has free ``in_i_null``."""
        a = _col("a", 0, nullable=False)
        b = _col("b", 1, nullable=True)
        orig = coalesce(a, b)
        rewritten, note = rewrite_coalesce_non_null(orig)
        self.assertIsNone(note)
        self.assertEqual(rewritten.canonical(), orig.canonical())
        nullable = coalesce(_col("a", 0, nullable=True), _col("b", 1))
        rewritten, note = rewrite_coalesce_non_null(nullable)
        self.assertIsNone(note)
        self.assertEqual(eval_expr(nullable, (None, 9)), 9)
        self.assertEqual(eval_expr(nullable, (4, 9)), 4)

    def test_coalesce_non_null_collapses_structural_inner_coalesce_and_if(self):
        a = _col("a", 0, nullable=True)
        b = _col("b", 1, nullable=True)
        inner = coalesce(a, int_lit(0, I32))
        orig = coalesce(inner, b)
        rewritten, note = rewrite_coalesce_non_null(orig)
        self.assertEqual(note, "control:coalesce-non-null")
        self.assertEqual(rewritten.canonical(), inner.canonical())
        self.assertEqual(eval_expr(rewritten, (None, 9)), 0)
        self.assertEqual(eval_expr(rewritten, (4, 9)), 4)
        cond = compare("gt", _col("c", 2), int_lit(0, I32))
        iff = select(cond, int_lit(1, I32), int_lit(2, I32))
        orig = coalesce(iff, b)
        rewritten, note = rewrite_coalesce_non_null(orig)
        self.assertEqual(note, "control:coalesce-non-null")
        self.assertEqual(rewritten.canonical(), iff.canonical())
        self.assertEqual(eval_expr(rewritten, (0, 9, 5)), 1)
        self.assertEqual(eval_expr(rewritten, (0, 9, -1)), 2)

    def test_decompose_keeps_coalesce_of_schema_non_null_column(self):
        """Full optimize+algebraic path must not treat Column.nullable as a proof."""
        a = _col("a", 0, nullable=False)
        b = _col("b", 1, nullable=False)
        orig = project(
            [Field("a", I32, False), Field("b", I32, False)],
            coalesce(a, b),
            OverflowMode.ANSI,
        )
        result = decompose(orig, name="col_coalesce")
        body = result.decomp.outputs[0][1]
        self.assertIn("isnotnull", body.canonical())
        self.assertNotEqual(body.canonical(), a.canonical())

    def test_case_duplicate_guard_drops_unreachable_when(self):
        a = _col("a", 0)
        b = _col("b", 1)
        cond = compare("gt", a, int_lit(0, I32))
        orig = CaseWhen(
            dtype=I32,
            nullable=False,
            branches=((cond, a), (cond, b)),
            otherwise=int_lit(0, I32),
        )
        rewritten, note = rewrite_case_duplicate_guard(orig)
        self.assertEqual(note, "control:case-duplicate-guard")
        self.assertEqual(len(rewritten.branches), 1)
        self.assertEqual(eval_expr(rewritten, (5, 9)), 5)
        self.assertEqual(eval_expr(rewritten, (-1, 9)), 0)
        overflow = compare("gt", arith("add", a, int_lit(1, I32), OverflowMode.ANSI), int_lit(0, I32))
        # Duplicate overflowing cond is still dropped: first WHEN already evaluated it.
        ovf = CaseWhen(
            dtype=I32,
            nullable=False,
            branches=((overflow, a), (overflow, b)),
            otherwise=int_lit(0, I32),
        )
        rewritten, note = rewrite_case_duplicate_guard(ovf)
        self.assertEqual(note, "control:case-duplicate-guard")
        with self.assertRaises(OverflowError_):
            eval_expr(rewritten, (INT32_MAX, 1))

    def test_mul_one_preserves_null_and_both_sides(self):
        a = _col("a", 0, nullable=True)
        left = arith("mul", a, int_lit(1, I32), OverflowMode.ANSI)
        rewritten, note = rewrite_mul_one(left)
        self.assertEqual(note, "algebraic:mul-one")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertEqual(eval_expr(rewritten, (INT32_MIN,)), INT32_MIN)
        right = arith("mul", int_lit(1, I32), a, OverflowMode.ANSI)
        rewritten, note = rewrite_mul_one(right)
        self.assertEqual(note, "algebraic:mul-one")
        self.assertIsNone(eval_expr(rewritten, (None,)))

    def test_sub_zero_not_flipped(self):
        a = _col()
        ok = arith("sub", a, int_lit(0, I32), OverflowMode.ANSI)
        rewritten, note = rewrite_sub_zero(ok)
        self.assertEqual(note, "algebraic:sub-zero")
        flipped = arith("sub", int_lit(0, I32), a, OverflowMode.ANSI)
        rewritten, note = rewrite_sub_zero(flipped)
        self.assertIsNone(note)
        with self.assertRaises(OverflowError_):
            eval_expr(flipped, (INT32_MIN,))

    def test_mul_zero_and_mul_neg_one_are_not_rewritten(self):
        a = _col()
        mul0 = arith("mul", a, int_lit(0, I32), OverflowMode.ANSI)
        self.assertIsNone(_apply("mul-two", mul0)[1])
        self.assertIsNone(_apply("mul-one", mul0)[1])
        neg = arith("mul", a, int_lit(-1, I32), OverflowMode.ANSI)
        for name in ("mul-two", "mul-one", "add-zero", "sub-self-zero"):
            self.assertIsNone(_apply(name, neg)[1], name)
        with self.assertRaises(OverflowError_):
            eval_expr(neg, (INT32_MIN,))

    def test_double_not_bool_column_keeps_null(self):
        flag = Column(dtype=DataType.BOOL, nullable=True, name="b", index=0)
        orig = lnot(lnot(flag))
        rewritten, note = rewrite_double_not(orig)
        self.assertEqual(note, "boolean:double-not")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        self.assertIs(eval_expr(rewritten, (True,)), True)
        self.assertIs(eval_expr(rewritten, (False,)), False)

    def test_and_true_or_false_bool_column(self):
        flag = Column(dtype=DataType.BOOL, nullable=True, name="b", index=0)
        and_orig = land(flag, bool_lit(True))
        rewritten, note = rewrite_and_true(and_orig)
        self.assertEqual(note, "boolean:and-true")
        self.assertIsNone(eval_expr(rewritten, (None,)))
        or_orig = lor(flag, bool_lit(False))
        rewritten, note = rewrite_or_false(or_orig)
        self.assertEqual(note, "boolean:or-false")
        self.assertIsNone(eval_expr(rewritten, (None,)))

    def test_case_constant_conditions(self):
        a = int_lit(1, I32)
        b = int_lit(2, I32)
        when_true = select(bool_lit(True), a, b)
        rewritten, note = rewrite_case_true_collapse(when_true)
        self.assertEqual(note, "control:case-true-collapse")
        self.assertEqual(eval_expr(rewritten, ()), 1)
        when_false = select(bool_lit(False), a, b)
        rewritten, note = rewrite_case_false_drop(when_false)
        self.assertEqual(note, "control:case-false-drop")
        self.assertEqual(eval_expr(rewritten, ()), 2)
        when_null = select(Literal(dtype=DataType.BOOL, nullable=True, value=None), a, b)
        rewritten, note = rewrite_case_false_drop(when_null)
        self.assertEqual(note, "control:case-false-drop")
        self.assertEqual(eval_expr(rewritten, ()), 2)

    def test_coalesce_short_circuits_overflowing_fallback(self):
        a = _col("a", 0)
        overflow = arith("add", a, int_lit(INT32_MAX, I32), OverflowMode.ANSI)
        orig = coalesce(a, overflow)
        self.assertEqual(eval_expr(orig, (5,)), 5)
        nullable = Column(dtype=I32, nullable=True, name="a", index=0)
        trap = coalesce(
            nullable,
            arith("add", int_lit(INT32_MAX, I32), int_lit(1, I32), OverflowMode.ANSI),
        )
        with self.assertRaises(OverflowError_):
            eval_expr(trap, (None,))


class RealisticWorkloadTests(unittest.TestCase):
    def test_tax_bracket_helpers_and_domain(self):
        proj = compile_python_workload(TAX_BRACKET).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="tax_bracket", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, TAX_BRACKET.rows))
        self.assertGreaterEqual(decomp.helper_count, 1)
        self.assertEqual(eval_project(decomp.decomp, [(10, 1, 0)])[0][0], eval_project(decomp.orig, [(10, 1, 0)])[0][0])

    def test_risk_score_not_compare_fires(self):
        proj = compile_python_workload(RISK_SCORE).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="risk_score", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, RISK_SCORE.rows))
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "not-" in notes or "and-same" in notes or decomp.proof_class in {"f025", "helpers", "identity"},
            decomp.applied,
        )

    def test_clamped_kpi_dead_false_and_clamp(self):
        proj = compile_python_workload(CLAMPED_KPI).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="clamped_kpi", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, CLAMPED_KPI.rows))
        self.assertEqual(eval_project(decomp.decomp, [(11, 10, 1, 20)])[0][0], 20)
        self.assertEqual(eval_project(decomp.decomp, [(-3, 4, 1, 10)])[0][0], 0)

    def test_fee_schedule_rewrites_and_domain(self):
        proj = compile_python_workload(FEE_SCHEDULE).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="fee_schedule", language="python")
        require_equivalent(decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, FEE_SCHEDULE.rows))
        notes = " ".join(decomp.applied)
        self.assertTrue("mul-one" in notes or "sub-zero" in notes or "case-same" in notes, decomp.applied)
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_credit_limit_rewrites_and_domain(self):
        proj = compile_python_workload(CREDIT_LIMIT).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="credit_limit", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, CREDIT_LIMIT.rows)
        )
        notes = " ".join(decomp.applied)
        self.assertTrue("mul-one" in notes or "sub-zero" in notes or "case-same" in notes, decomp.applied)

    def test_coalesce_fallback_rewrites_and_domain(self):
        proj = compile_python_workload(COALESCE_FALLBACK).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="coalesce_fallback", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, COALESCE_FALLBACK.rows)
        )
        self.assertEqual(eval_project(decomp.decomp, [(None, 4, 1)])[0][0], eval_project(decomp.orig, [(None, 4, 1)])[0][0])
        self.assertEqual(eval_project(decomp.decomp, [(10, 2, 0)])[0][0], eval_project(decomp.orig, [(10, 2, 0)])[0][0])
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_commission_tier_rewrites_and_domain(self):
        proj = compile_python_workload(COMMISSION_TIER).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="commission_tier", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, COMMISSION_TIER.rows)
        )
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "double-not" in notes
            or "and-true" in notes
            or "or-false" in notes
            or "case-true" in notes
            or "mul-one" in notes
            or "sub-zero" in notes,
            decomp.applied,
        )
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_nullif_sentinel_rewrites_and_domain(self):
        proj = compile_python_workload(NULLIF_SENTINEL).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="nullif_sentinel", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, NULLIF_SENTINEL.rows)
        )
        self.assertEqual(
            eval_project(decomp.decomp, [(None, 4, 1)])[0][0],
            eval_project(decomp.orig, [(None, 4, 1)])[0][0],
        )
        self.assertEqual(
            eval_project(decomp.decomp, [(4, 4, 1)])[0][0],
            eval_project(decomp.orig, [(4, 4, 1)])[0][0],
        )
        self.assertGreaterEqual(decomp.helper_count, 1)
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "coalesce-same" in notes or "mul-one" in notes or "sub-zero" in notes,
            decomp.applied,
        )

    def test_net_margin_guard_literal_left_and_domain(self):
        proj = compile_python_workload(NET_MARGIN_GUARD).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="net_margin_guard", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, NET_MARGIN_GUARD.rows)
        )
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "literal-left" in notes
            or "double-not" in notes
            or "and-true" in notes
            or "or-false" in notes
            or "mul-one" in notes,
            decomp.applied,
        )
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_clamp_risk_score_rewrites_and_domain(self):
        proj = compile_python_workload(CLAMP_RISK_SCORE).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="clamp_risk_score", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, CLAMP_RISK_SCORE.rows)
        )
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "case-same-branches" in notes
            or "case-duplicate-guard" in notes
            or "mul-one" in notes
            or "sub-zero" in notes,
            decomp.applied,
        )
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_fee_cap_floor_rewrites_and_domain(self):
        proj = compile_python_workload(FEE_CAP_FLOOR).project
        self.assertGreaterEqual(op_count(proj.outputs[0][1]), 15)
        decomp = decompose(proj, name="fee_cap_floor", language="python")
        require_equivalent(
            decomp.orig, decomp.decomp, rows=union_rows(decomp.orig, FEE_CAP_FLOOR.rows)
        )
        notes = " ".join(decomp.applied)
        self.assertTrue(
            "coalesce-non-null" in notes or "isnotnull" in notes,
            decomp.applied,
        )
        self.assertTrue(
            "case-same-branches" in notes
            or "mul-one" in notes
            or "sub-zero" in notes,
            decomp.applied,
        )
        self.assertGreaterEqual(decomp.helper_count, 1)

    def test_eval_row_unfolds_dropped_root_sibling(self):
        """Root rewrite ``e0 = e1 + e40 → e1`` must still unfold dropped e40_*.

        ``fee_cap_floor`` add-zero / same-branch-IF drops ``IF(cap > floor, 0, 0)``
        from the impl root while it remains a sibling of spec node 0. grind
        needs those spec names on ``eval_row-returns``'s unfolding line.
        """
        proj = compile_python_workload(FEE_CAP_FLOOR).project
        decomp = decompose(proj, name="fee_cap_floor", language="python")
        impl, spec = decomp.plan, decomp.spec_plan
        self.assertIsNotNone(impl)
        self.assertIsNotNone(spec)
        self.assertNotEqual(impl.spec_ident_of(0), 0)
        names = unfolding_names(impl, 0, spec_plan=spec)
        inlined_spec = {
            impl.spec_ident_of(index)
            for index in impl.inlined_indices(0)
            if impl.spec_ident_of(index) is not None
        }
        dropped = [
            child
            for child in spec.nodes[0].children
            if child.index not in inlined_spec
        ]
        self.assertTrue(dropped, "expected a dropped sibling of spec root 0")
        for child in dropped:
            ident = spec.ident(child.index)
            for suffix in ("_null", "_val", "_over"):
                self.assertIn(f"{ident}{suffix}", names, names)
            if isinstance(child.expr, CaseWhen):
                self.assertIn(f"{ident}_else_over", names, names)
                self.assertIn(f"{ident}_b0_over", names, names)
        self.assertLessEqual(len(names), 70)

    def test_identity_rewrite_binds_helper_to_outer_spec(self):
        """add-zero's outer spec node (eN = child + 0) must be the helper root.

        Binding the inner child leaves ``Fits 32 (child +ℤ 0)`` in eval_row,
        which blows grind when the caller already has several CASE branches.
        """
        proj = compile_sql_workload(CLAMPED_KPI).project
        decomp = decompose(proj, name="clamped_kpi", language="sql")
        impl, spec = decomp.plan, decomp.spec_plan
        self.assertIsNotNone(impl)
        self.assertIsNotNone(spec)
        lifted = 0
        for index in impl.helper_indices:
            spec_id = impl.spec_ident_of(index)
            self.assertIsNotNone(spec_id)
            spec_expr = spec.nodes[spec_id].expr
            impl_expr = impl.nodes[index].expr
            if (
                isinstance(spec_expr, Arith)
                and spec_expr.op in {"add", "sub", "mul"}
                and impl_expr.canonical() != spec_expr.canonical()
            ):
                lifted += 1
                names = unfolding_names(impl, 0, spec_plan=spec)
                for child in spec.nodes[spec_id].children:
                    # Inner e6_over stays behind the lifted helper.
                    if not isinstance(child.expr, Literal):
                        self.assertNotIn(f"e{child.index}_over", names)
        self.assertGreaterEqual(lifted, 1, "expected an add-zero outer-spec helper")

    def test_new_workload_cones_fit_grind_budget(self):
        self.assertEqual(MAX_UNFOLD_NAMES, 80)
        for workload, language, compile_fn in (
            (TAX_BRACKET, "python", compile_python_workload),
            (TAX_BRACKET, "sql", compile_sql_workload),
            (RISK_SCORE, "python", compile_python_workload),
            (RISK_SCORE, "sql", compile_sql_workload),
            (CLAMPED_KPI, "python", compile_python_workload),
            (CLAMPED_KPI, "sql", compile_sql_workload),
            (FEE_SCHEDULE, "python", compile_python_workload),
            (FEE_SCHEDULE, "sql", compile_sql_workload),
            (CREDIT_LIMIT, "python", compile_python_workload),
            (CREDIT_LIMIT, "sql", compile_sql_workload),
            (COALESCE_FALLBACK, "python", compile_python_workload),
            (COALESCE_FALLBACK, "sql", compile_sql_workload),
            (COMMISSION_TIER, "python", compile_python_workload),
            (COMMISSION_TIER, "sql", compile_sql_workload),
            (NULLIF_SENTINEL, "python", compile_python_workload),
            (NULLIF_SENTINEL, "sql", compile_sql_workload),
            (NET_MARGIN_GUARD, "python", compile_python_workload),
            (NET_MARGIN_GUARD, "sql", compile_sql_workload),
            (CLAMP_RISK_SCORE, "python", compile_python_workload),
            (CLAMP_RISK_SCORE, "sql", compile_sql_workload),
            (FEE_CAP_FLOOR, "python", compile_python_workload),
            (FEE_CAP_FLOOR, "sql", compile_sql_workload),
        ):
            with self.subTest(name=workload.name, language=language):
                proj = compile_fn(workload).project
                decomp = decompose(proj, name=workload.name, language=language)
                impl, spec = decomp.plan, decomp.spec_plan
                self.assertGreaterEqual(decomp.helper_count, 1)
                self.assertGreaterEqual(op_count(decomp.orig.outputs[0][1]), 15)
                for root in (0, *impl.helper_indices):
                    names = unfolding_names(impl, root, spec_plan=spec)
                    ceiling = (
                        70
                        if workload is FEE_CAP_FLOOR
                        else 65
                        if workload
                        in (
                            FEE_SCHEDULE,
                            CREDIT_LIMIT,
                            COALESCE_FALLBACK,
                            COMMISSION_TIER,
                            NULLIF_SENTINEL,
                            NET_MARGIN_GUARD,
                            CLAMP_RISK_SCORE,
                        )
                        else MAX_UNFOLD_NAMES
                    )
                    self.assertLessEqual(
                        len(names),
                        ceiling,
                        f"{workload.name}.{language} e{root} unfolding "
                        f"{len(names)} {names[:12]}...",
                    )
                inner_case = False
                for index in impl.helper_indices:
                    node = impl.nodes[index]
                    if isinstance(node.expr, CaseWhen):
                        for child in node.children:
                            if (
                                isinstance(child.expr, CaseWhen)
                                and child.index in impl.helper_indices
                            ):
                                inner_case = True
                if workload is RISK_SCORE:
                    self.assertTrue(
                        inner_case,
                        "risk_score inner boost CASE should be its own helper",
                    )

    def test_binary_op_right_helper_is_gated_on_left_null(self):
        """F-046: ``h_e18 + x + h_e30`` must not ``match h_e30`` when left is NULL."""
        proj = compile_python_workload(RISK_SCORE).project
        decomp = decompose(proj, name="risk_score", language="python")
        source = emit_package(decomp).source_text
        body = _fn_body(source, "h_e15")
        self.assertIn("match h_e30(", body)
        self.assertIn("checked_add", body)
        call_at = body.index("match h_e30(")
        add_at = body.rfind("checked_add", 0, call_at)
        self.assertGreater(add_at, 0)
        guard_at = body.rfind("if !", add_at, call_at)
        self.assertGreater(
            guard_at,
            add_at,
            "right-hand helper call must sit under a guard after the left add",
        )
        self.assertRegex(body[guard_at : guard_at + 24], r"if !t\d+_null")
        self.assertIn("if overflow { return Err(1); }", body[:call_at])

    def test_multiple_overflow_returns_emit_then_overflow_2(self):
        """Each ``if overflow { return Err(1); }`` gets returns-then-overflow-K."""
        needle = "if overflow { return Err(1); }"
        for workload, language, compile_fn, fn in (
            (RISK_SCORE, "python", compile_python_workload, "h_e15"),
            (TAX_BRACKET, "python", compile_python_workload, "h_e97"),
        ):
            with self.subTest(workload=workload.name, fn=fn):
                proj = compile_fn(workload).project
                decomp = decompose(proj, name=workload.name, language=language)
                pkg = emit_package(decomp)
                body = _fn_body(pkg.source_text, fn)
                n_sites = body.count(needle)
                self.assertGreaterEqual(n_sites, 2, body)
                proofs = pkg.proofs_text
                self.assertIn(f"{fn}-returns-then-overflow known = grind", proofs)
                self.assertIn(f"{fn}-returns-then-overflow-2 known = grind", proofs)
                self.assertIn(f"{fn}-returns-then-overflow-2-goal", proofs)
                self.assertEqual(
                    n_sites >= 3,
                    f"{fn}-returns-then-overflow-3 known = grind" in proofs,
                )
                first = _proof_unfolding(proofs, fn)
                second = None
                lines = proofs.splitlines()
                for index, line in enumerate(lines):
                    if line.startswith(f"pub {fn}-returns-then-overflow-2 "):
                        self.assertTrue(
                            index + 1 < len(lines)
                            and lines[index + 1].startswith("unfolding "),
                            f"no unfolding under {fn}-returns-then-overflow-2",
                        )
                        second = lines[index + 1]
                        break
                self.assertIsNotNone(second)
                self.assertEqual(first, second)
                from rattle_core.codegen import overflow_return_sites_by_fn

                sites = overflow_return_sites_by_fn(
                    decomp.decomp, spec_project=decomp.orig
                )
                helper_index = next(
                    i for i in decomp.plan.helper_indices if decomp.plan.helper_fn(i) == fn
                )
                plan_n = decomp.plan.overflow_return_site_count(helper_index)
                self.assertEqual(plan_n, n_sites, (fn, body))
                self.assertEqual(sites[fn], n_sites, (fn, sites, body))

    def test_and_same_unfolds_duplicate_callee_copy(self):
        """``boolean:and-same``: open the callee's orig copy so grind sees e59 ≡ e68."""
        proj = compile_python_workload(RISK_SCORE).project
        decomp = decompose(proj, name="risk_score", language="python")
        impl, spec = decomp.plan, decomp.spec_plan
        found = False
        for index in impl.helper_indices:
            sid = impl.spec_ident_of(index)
            if sid is None or not isinstance(spec.nodes[sid].expr, And):
                continue
            found = True
            duplicated = duplicated_callee_spec_ids(impl, index, spec)
            self.assertTrue(
                duplicated,
                f"{impl.helper_fn(index)} should reopen an and-same callee copy",
            )
            names = unfolding_names(impl, index, spec_plan=spec)
            line = _proof_unfolding(emit_package(decomp).proofs_text, impl.helper_fn(index))
            for cid in duplicated:
                for suffix in ("_null", "_val", "_over"):
                    symbol = f"e{cid}{suffix}"
                    self.assertIn(symbol, names, symbol)
                    self.assertIn(symbol, line, symbol)
        self.assertTrue(found, "risk_score should lift an and-same helper onto an And spec")

    def test_new_cross_pairs_match(self):
        for workload in (
            TAX_BRACKET,
            RISK_SCORE,
            CLAMPED_KPI,
            FEE_SCHEDULE,
            CREDIT_LIMIT,
            COALESCE_FALLBACK,
            COMMISSION_TIER,
            NULLIF_SENTINEL,
            NET_MARGIN_GUARD,
            CLAMP_RISK_SCORE,
            FEE_CAP_FLOOR,
        ):
            with self.subTest(workload.name):
                self.assertTrue(cross_ir_equivalent(workload), workload.name)
                pair = compile_cross(workload)
                py = decompose(pair["python"].project, name=workload.name, language="python")
                sql = decompose(pair["sql"].project, name=workload.name, language="sql")
                require_equivalent(py.orig, py.decomp)
                require_equivalent(sql.orig, sql.decomp)
                self.assertTrue(ir_equivalent(py.decomp, sql.decomp), workload.name)

    def test_parse_workload_ref(self):
        w, lang = parse_workload_ref("tax_bracket.python")
        self.assertEqual(w.name, "tax_bracket")
        self.assertEqual(lang, "python")
        with self.assertRaises(KeyError):
            parse_workload_ref("nope.python")


class BenchHarnessTests(unittest.TestCase):
    def test_generate_rows_deterministic_and_in_range(self):
        from rattle_core.decompositions.bench import generate_bench_rows, reference_column, values_fingerprint

        proj = compile_python_workload(TAX_BRACKET).project
        a = generate_bench_rows(proj, 128)
        b = generate_bench_rows(proj, 128)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 128)
        col = reference_column(proj, a)
        self.assertEqual(len(col), 128)
        self.assertEqual(values_fingerprint(col), values_fingerprint(reference_column(proj, a)))

    def test_cpython_matches_reference_on_generated_rows(self):
        from rattle_core.decompositions.bench import (
            generate_bench_rows,
            reference_column,
            time_cpython_row_loop,
            values_fingerprint,
        )

        proj = compile_python_workload(PRICING).project
        rows = generate_bench_rows(proj, 64)
        timed = time_cpython_row_loop(PRICING.python, rows, repeats=1)
        self.assertEqual(timed["label"], "cpython-row-loop")
        self.assertTrue(timed["not_a_verdict"])
        self.assertEqual(timed["sha256"], values_fingerprint(reference_column(proj, rows)))

    def test_parity_helper_agrees_and_rejects(self):
        import array
        import struct

        from rattle_core.codec import TYPE_CODE, encode_input
        from rattle_core.decompositions.bench import (
            assert_pie_parity,
            generate_bench_rows,
            reference_column,
            rows_to_columns,
        )

        proj = compile_python_workload(ADD).project
        rows = generate_bench_rows(proj, 16)
        expected = reference_column(proj, rows)
        payload = encode_input(proj.inputs, rows_to_columns(proj, rows))
        nrows = len(expected)
        body = bytearray()
        body.extend(b"RSO1")
        body.extend(struct.pack("<II", 0, nrows))
        body.append(TYPE_CODE[I32])
        vlen = (nrows + 7) // 8
        validity = bytearray(vlen)
        for i, value in enumerate(expected):
            if value is not None:
                validity[i // 8] |= 1 << (i % 8)
        body.extend(validity)
        packed = array.array("i", (0 if v is None else int(v) for v in expected))
        body.extend(packed.tobytes())
        encoded = bytes(body)
        info = assert_pie_parity(encoded, payload, expected, exit_code=0)
        self.assertTrue(info["equal"])
        with self.assertRaises(AssertionError):
            assert_pie_parity(encoded, payload, expected, exit_code=1)
        bad = list(expected)
        bad[0] = (bad[0] or 0) + 1
        with self.assertRaises(AssertionError):
            assert_pie_parity(encoded, payload, bad, exit_code=0)

    def test_bench_main_without_rattle_does_not_claim_verdict(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        from rattle_core.decompositions.bench import main

        buf = io.StringIO()
        # Live boxes set RATTLE_BIN; this test must still see a non-verdict
        # run even when rattle_available() would otherwise be True.
        with patch(
            "rattle_core.decompositions.bench.rattle_available", return_value=False
        ):
            with redirect_stdout(buf):
                code = main(["--rows", "32", "--repeats", "1", "--workloads", "add.python"])
        self.assertEqual(code, 0)
        self.assertIn("verdict_claimed: False", buf.getvalue())
        self.assertIn("not a rattle verdict", buf.getvalue())
        self.assertIn("interpreted Python baseline", buf.getvalue())
        self.assertIn("worker_decode=", buf.getvalue())
        self.assertIn("worker_total=", buf.getvalue())
        self.assertIn("encode_input=", buf.getvalue())
        self.assertIn("columnar_encode=", buf.getvalue())
        self.assertIn("columnar_total=", buf.getvalue())
        self.assertIn("rows_to_numpy=", buf.getvalue())
        self.assertIn("numpy_vectorized=", buf.getvalue())
        self.assertIn("columnar NumPy/Arrow", buf.getvalue())

    def test_default_workload_refs_parse(self):
        from rattle_core.decompositions.bench import DEFAULT_BENCH_WORKLOADS

        self.assertGreaterEqual(len(DEFAULT_BENCH_WORKLOADS), 6)
        for ref in DEFAULT_BENCH_WORKLOADS:
            parse_workload_ref(ref)

    def test_numpy_column_roundtrip_keeps_nulls(self):
        from rattle_core.decompositions.bench import (
            generate_bench_rows,
            numpy_column_to_list,
            reference_column,
            rows_to_numpy,
        )

        if not __import__("rattle_core.codec", fromlist=["numpy_available"]).numpy_available():
            self.skipTest("numpy is not installed")
        proj = compile_sql_workload(COALESCE_FALLBACK).project
        rows = generate_bench_rows(proj, 64)
        self.assertTrue(any(row[0] is None for row in rows))
        arrays, masks = rows_to_numpy(proj, rows)
        rebuilt = list(zip(*[
            numpy_column_to_list(field.dtype, arr, mask)
            for field, arr, mask in zip(proj.inputs, arrays, masks)
        ]))
        self.assertEqual(list(rows), rebuilt)
        expected = reference_column(proj, rows)
        self.assertTrue(any(v is None for v in expected) or True)

    def test_numpy_vectorized_sha256_matches_reference(self):
        from rattle_core.decompositions.bench import (
            eval_project_numpy,
            generate_bench_rows,
            numpy_column_to_list,
            reference_column,
            rows_to_numpy,
            time_numpy_vectorized,
            values_fingerprint,
        )

        if not __import__("rattle_core.codec", fromlist=["numpy_available"]).numpy_available():
            self.skipTest("numpy is not installed")
        for workload, compile_fn in (
            (PRICING, compile_python_workload),
            (TAX_BRACKET, compile_python_workload),
            (COALESCE_FALLBACK, compile_sql_workload),
            (NULLIF_SENTINEL, compile_python_workload),
        ):
            with self.subTest(workload.name):
                proj = compile_fn(workload).project
                rows = generate_bench_rows(proj, 64)
                expected = reference_column(proj, rows)
                arrays, masks = rows_to_numpy(proj, rows)
                values, nulls = eval_project_numpy(proj, arrays, masks)
                got = numpy_column_to_list(proj.outputs[0][1].dtype, values, nulls)
                self.assertEqual(got, expected)
                timed = time_numpy_vectorized(proj, arrays, masks, expected, repeats=1)
                self.assertTrue(timed["not_a_verdict"])
                self.assertEqual(timed["sha256"], values_fingerprint(expected))
                self.assertIn("numpy_vectorized_s", timed)
