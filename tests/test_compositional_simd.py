"""Compositional Variant E SIMD proof decomposition (strategies A–F)."""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

from rattle_core.decompositions.engine import decompose
from rattle_core.decompositions.packages import emit_package
from rattle_core.decompositions.workloads import (
    CLAMPED_KPI,
    NET_MARGIN_GUARD,
    NULLIF_SENTINEL,
    compile_python_workload,
    compile_sql_workload,
)
from rattle_core.helpers import op_count, plan_helpers
from rattle_core.planner import (
    DecompositionStrategy,
    coerce_strategy,
    plan_simd_decomposition,
    using_decomposition,
)
from rattle_core.simd_lowering import _declared_for_idents, _spec_subtree_idents
from rattle_spark.compile import contract_bundle, run_theorem
from rattle_spark.ir import And, Arith, CaseWhen, Column, Compare, Literal, Or, Project
from rattle_spark.optimize import optimize
from rattle_spark.types import DataType, Field, OverflowMode
from rattle_spark.variants import SIMD_VARIANT
from tests.kernels import add_chain, col, deep_compound_20, lit, nested_case_arith

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

_STRATEGIES = tuple(DecompositionStrategy)
_AXIOM = re.compile(r"\b(axiom|admit|sorry)\b")


def _opt(pre: Project) -> Project:
    return optimize(pre).project


def _simd_bundle(pre: Project):
    return contract_bundle(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)


def _shared_add_diamond(inner_ops: int = 12) -> Project:
    """True DAG: the same add-chain object is both addends of the root."""
    a = col("a", 0)
    one = lit(1)
    shared: Arith | Column = a
    for _ in range(inner_ops):
        shared = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=shared,
            right=one,
            overflow=OverflowMode.ANSI,
        )
    expr = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=shared,
        right=shared,
        overflow=OverflowMode.ANSI,
    )
    return Project(
        (Field("a", DataType.INT32, True),),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def _wide_add_tree(ops: int) -> Project:
    """Balanced binary tree of ANSI adds with ``ops`` internal nodes."""
    a = col("a", 0)
    b = col("b", 1)
    nodes: list = [a if i % 2 == 0 else b for i in range(ops + 1)]
    while len(nodes) > 1:
        nxt: list = []
        for index in range(0, len(nodes) - 1, 2):
            nxt.append(
                Arith(
                    dtype=DataType.INT32,
                    nullable=True,
                    op="add",
                    left=nodes[index],
                    right=nodes[index + 1],
                    overflow=OverflowMode.ANSI,
                )
            )
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", nodes[0]),),
        OverflowMode.ANSI,
    )


def _nullable_case_over_chain(chain_ops: int = 20) -> Project:
    """CASE / nullable predicate whose THEN is a long ANSI chain (helper split)."""
    a = col("a", 0)
    b = col("b", 1)
    chain = add_chain(chain_ops).outputs[0][1]
    pred = Or(
        dtype=DataType.BOOL,
        nullable=True,
        left=Compare(DataType.BOOL, True, "gt", a, lit(0)),
        right=And(
            dtype=DataType.BOOL,
            nullable=True,
            left=Compare(DataType.BOOL, True, "lt", b, lit(50)),
            right=Compare(DataType.BOOL, True, "gt", b, lit(-1)),
        ),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((pred, chain),),
        otherwise=a,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def _assert_well_formed(self: unittest.TestCase, source: str, proofs: str, specs: str) -> None:
    self.assertIn("fn eval_tile8(", source)
    self.assertIn("pub eval_tile8-returns", proofs)
    self.assertIn("abbrev pub eval_tile8_post", specs)
    self.assertIsNone(_AXIOM.search(proofs), proofs[:500])
    self.assertNotIn("RattleAssembly", proofs)
    self.assertIn("#[inline(always)]", source)
    self.assertNotIn("255u8", proofs)
    if "pub eval_tile8_part_0-returns" in proofs:
        self.assertIn("zero_ovf :", proofs)
        self.assertLess(
            proofs.index("zero_ovf :"),
            proofs.index("pub eval_tile8_part_0-returns"),
        )


class StrategyCoerceTests(unittest.TestCase):
    def test_aliases_and_slugs(self):
        self.assertEqual(coerce_strategy("A"), DecompositionStrategy.A_MONOLITHIC)
        self.assertEqual(coerce_strategy("monolithic"), DecompositionStrategy.A_MONOLITHIC)
        self.assertEqual(coerce_strategy("reusable_dag"), DecompositionStrategy.F_REUSABLE_DAG)
        self.assertEqual(coerce_strategy(DecompositionStrategy.D_SPEC_AWARE).slug, "spec_aware")
        with self.assertRaises(ValueError):
            coerce_strategy("not-a-strategy")


class ScalarOptInTests(unittest.TestCase):
    def test_default_leaves_scalar_five_op_helpers_unchanged(self):
        expr = add_chain(24).outputs[0][1]
        baseline = plan_helpers(expr).helper_indices
        with using_decomposition("B", chunk_size=12, apply_to_scalar=False):
            same = plan_helpers(expr).helper_indices
        self.assertEqual(same, baseline)

    def test_apply_to_scalar_adds_coarse_helper_roots(self):
        expr = add_chain(40).outputs[0][1]
        baseline = plan_helpers(expr).helper_indices
        with using_decomposition("B", chunk_size=12, apply_to_scalar=True):
            extra = plan_helpers(expr).helper_indices
        self.assertTrue(baseline <= extra)
        self.assertGreaterEqual(len(extra), len(baseline))


class SmallKernelUnchangedTests(unittest.TestCase):
    def test_default_keeps_small_add_monolithic(self):
        pre = add_chain(8)
        self.assertLessEqual(op_count(pre.outputs[0][1]), 16)
        plan = plan_simd_decomposition(pre.outputs[0][1])
        self.assertTrue(plan.monolithic)
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_well_formed(self, source, proofs, specs)
        self.assertNotIn("fn eval_tile8_part_0(", source)


class DeepChainStrategyTests(unittest.TestCase):
    def test_all_strategies_emit_well_formed_deep_chain(self):
        pre = add_chain(96)
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 80)
        for strategy in _STRATEGIES:
            with self.subTest(strategy=strategy.value), using_decomposition(strategy, chunk_size=12):
                plan = plan_simd_decomposition(pre.outputs[0][1], strategy)
                source, specs, proofs, _inv = _simd_bundle(pre)
                _assert_well_formed(self, source, proofs, specs)
                if strategy is DecompositionStrategy.A_MONOLITHIC:
                    self.assertTrue(plan.monolithic)
                    self.assertNotIn("fn eval_tile8_part_0(", source)
                else:
                    self.assertFalse(plan.monolithic, strategy.title)
                    self.assertIn("fn eval_tile8_part_0(", source)
                    self.assertIn("eval_tile8_part_0_post", specs)
                    self.assertIn("pub eval_tile8_part_0-returns", proofs)
                    self.assertIn("active: u8", source)
                    for chunk in plan.unique_helpers():
                        self.assertGreaterEqual(chunk.ops, 8, chunk.fn_name)
                    if strategy is not DecompositionStrategy.A_MONOLITHIC:
                        self.assertIn("known.args.out.new", proofs)
                        self.assertNotIn("borrow-v_select_i32.new", proofs.split("pub eval_tile8-returns")[0])


class SharedDagStrategyTests(unittest.TestCase):
    def test_strategy_f_deduplicates_canonical_sublemma(self):
        pre = _shared_add_diamond(20)
        expr = pre.outputs[0][1]
        with using_decomposition("F", chunk_size=12):
            plan_f = plan_simd_decomposition(expr, "F")
            src_f, specs_f, proofs_f, _inv = _simd_bundle(pre)
        with using_decomposition("B", chunk_size=12):
            plan_b = plan_simd_decomposition(expr, "B")
            src_b, _specs_b, proofs_b, _inv = _simd_bundle(pre)
        _assert_well_formed(self, src_f, proofs_f, specs_f)
        self.assertTrue(any(chunk.reused for chunk in plan_f.chunks), plan_f.chunks)
        unique_f = {chunk.fn_name for chunk in plan_f.unique_helpers()}
        call_sites = {
            name: src_f.count(f"{name}(") - src_f.count(f"fn {name}(")
            for name in unique_f
        }
        self.assertGreaterEqual(max(call_sites.values(), default=0), 2, call_sites)
        self.assertEqual(src_f.count("fn eval_tile8_part_0("), 1)
        self.assertLessEqual(len(unique_f), max(1, len(plan_b.unique_helpers())))
        self.assertLessEqual(proofs_f.count("pub eval_tile8_part_"), proofs_b.count("pub eval_tile8_part_") + 1)
        reused = next(chunk for chunk in plan_f.chunks if chunk.reused)
        unfold = next(
            line
            for line in specs_f.splitlines()
            if line.startswith("unfolding ")
            and f"{reused.ident}_over" in line
            and f"{reused.site_ident}_over" in line
        )
        self.assertGreater(len(unfold.split()), 4, unfold)
        val_lemma = f"{reused.site_ident}_val_of_{reused.ident}"
        over_lemma = f"{reused.site_ident}_over_of_{reused.ident}"
        self.assertIn(f"pub {val_lemma} :", specs_f)
        self.assertIn(f"pub {over_lemma} :", specs_f)
        self.assertIn(f"pub {reused.ident}_over_of_{reused.site_ident} :", specs_f)
        self.assertIn(f"pub {reused.site_ident}_null_of_{reused.ident} :", specs_f)
        self.assertIn("= λ i.", specs_f)
        self.assertNotRegex(specs_f, r"_val_of_\w+[^\n]*= refl")
        self.assertNotRegex(specs_f, r"_null_of_\w+[^\n]*= refl")
        self.assertIn(over_lemma, proofs_f)

    def test_other_strategies_still_emit_the_diamond(self):
        pre = _shared_add_diamond(20)
        for strategy in _STRATEGIES:
            with self.subTest(strategy=strategy.value), using_decomposition(strategy):
                source, specs, proofs, _inv = _simd_bundle(pre)
                _assert_well_formed(self, source, proofs, specs)


class NestedCaseStrategyTests(unittest.TestCase):
    def test_case_and_nullable_predicates_across_helpers(self):
        pre = _nullable_case_over_chain(24)
        for strategy in (
            DecompositionStrategy.B_FIXED_BUDGET,
            DecompositionStrategy.D_SPEC_AWARE,
            DecompositionStrategy.F_REUSABLE_DAG,
        ):
            with self.subTest(strategy=strategy.value), using_decomposition(strategy, chunk_size=12):
                plan = plan_simd_decomposition(pre.outputs[0][1], strategy)
                source, specs, proofs, _inv = _simd_bundle(pre)
                _assert_well_formed(self, source, proofs, specs)
                self.assertFalse(plan.monolithic)
                self.assertIn("fn eval_tile8_part_0(", source)
                self.assertIn("CaseWhen", type(pre.outputs[0][1]).__name__)
                self.assertIn("_take", source)
                self.assertIn("known.args.out.new", proofs)
                self.assertNotRegex(proofs, r"tile_lane_z known\.in_\d+\.result")
                self.assertRegex(proofs, r"tile_lane_z known\.args\.in_\d+\.now")

    def test_nested_case_arith_splits_under_spec_aware(self):
        pre = nested_case_arith(extra_adds=24)
        with using_decomposition("D", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
            plan = plan_simd_decomposition(_opt(pre).outputs[0][1], "D")
        _assert_well_formed(self, source, proofs, specs)
        self.assertFalse(plan.monolithic)
        self.assertIn("eval_tile8_part_0", source)


def _declared_pub_names(specs: str) -> set[str]:
    names: set[str] = set()
    for line in specs.splitlines():
        for prefix in ("abbrev pub ", "unfoldable pub ", "pub "):
            if line.startswith(prefix) and " :" in line:
                names.add(line[len(prefix) :].split(" :", 1)[0].strip())
                break
    return names


def _dag_bridge_unfoldings(specs: str) -> list[str]:
    lines = specs.splitlines()
    found: list[str] = []
    for index, line in enumerate(lines):
        if "_over_of_" in line and line.startswith("pub ") and " :" in line:
            nxt = lines[index + 1] if index + 1 < len(lines) else ""
            if nxt.startswith("unfolding "):
                found.append(nxt)
    return found


class EmitterHygieneTests(unittest.TestCase):
    def test_proofs_never_emit_rust_integer_suffixes(self):
        pre = deep_compound_20()
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_well_formed(self, source, proofs, specs)
        self.assertNotIn("255u8", proofs)
        diamond = _shared_add_diamond(20)
        with using_decomposition("F", chunk_size=12):
            src_d, specs_d, proofs_d, _inv = _simd_bundle(diamond)
        _assert_well_formed(self, src_d, proofs_d, specs_d)
        self.assertNotIn("255u8", proofs_d)

    def test_strategy_f_unfolding_covers_declared_cone_symbols(self):
        cases = (
            ("clamped_kpi", compile_python_workload(CLAMPED_KPI).project, "python"),
            ("net_margin_guard", compile_sql_workload(NET_MARGIN_GUARD).project, "sql"),
            ("nullif_sentinel", compile_python_workload(NULLIF_SENTINEL).project, "python"),
        )
        lemma_re = re.compile(r"^pub (e\d+)_over_of_(e\d+) :")
        for name, proj, language in cases:
            with self.subTest(name=name):
                decomp = decompose(proj, name=name, language=language)
                with using_decomposition("F"):
                    package = emit_package(decomp, variant=SIMD_VARIANT)
                specs = package.specs_text
                declared = _declared_pub_names(specs)
                spec_plan = decomp.spec_plan
                self.assertIsNotNone(spec_plan)
                covered = 0
                for index, line in enumerate(specs.splitlines()):
                    match = lemma_re.match(line)
                    if not match:
                        continue
                    site, repr_ident = match.group(1), match.group(2)
                    nxt = specs.splitlines()[index + 1]
                    self.assertTrue(nxt.startswith("unfolding "), nxt)
                    unfolded = set(nxt.split()[1:])
                    for symbol in unfolded:
                        self.assertIn(symbol, declared, nxt)
                    want = set(
                        _declared_for_idents(
                            declared,
                            _spec_subtree_idents(spec_plan, site)
                            | _spec_subtree_idents(spec_plan, repr_ident),
                        )
                    )
                    self.assertTrue(want, (site, repr_ident))
                    self.assertTrue(want <= unfolded, sorted(want - unfolded))
                    covered += 1
                if covered == 0:
                    self.assertEqual(_dag_bridge_unfoldings(specs), [])

    def test_case_helper_boundary_does_not_double_wrap_known(self):
        pre = deep_compound_20()
        with using_decomposition("F", chunk_size=12):
            source, _specs, proofs, _inv = _simd_bundle(pre)
        self.assertIn("fn eval_tile8_part_0(", source)
        self.assertIn("_cv_eq", proofs)
        self.assertNotIn("known.(", proofs)
        decomp = decompose(
            compile_python_workload(CLAMPED_KPI).project,
            name="clamped_kpi",
            language="python",
        )
        with using_decomposition("F"):
            package = emit_package(decomp, variant=SIMD_VARIANT)
        self.assertNotIn("known.(", package.proofs_text)

    def test_clamped_kpi_helper_post_symbols_are_declared(self):
        decomp = decompose(
            compile_python_workload(CLAMPED_KPI).project,
            name="clamped_kpi",
            language="python",
        )
        with using_decomposition("F"):
            package = emit_package(decomp, variant=SIMD_VARIANT)
        specs = package.specs_text
        declared = _declared_pub_names(specs)
        ident_re = re.compile(r"\b(e\d+_[a-z0-9_]+)\b")
        posts: list[tuple[str, str]] = []
        lines = specs.splitlines()
        index = 0
        while index < len(lines):
            start = re.match(r"abbrev pub (eval_tile8_part_\d+_post) :", lines[index])
            if start is None:
                index += 1
                continue
            name = start.group(1)
            body = [lines[index]]
            index += 1
            while index < len(lines) and not (
                lines[index].startswith(("abbrev pub ", "unfoldable pub "))
                or (lines[index].startswith("pub ") and " :" in lines[index])
            ):
                body.append(lines[index])
                index += 1
            posts.append((name, "\n".join(body)))
        self.assertTrue(posts, specs)
        for name, body in posts:
            for symbol in ident_re.findall(body):
                self.assertIn(symbol, declared, f"{name} names undeclared {symbol}")
            self.assertNotIn("e3_b0_over", body)
            self.assertNotIn("e3_b0_val", body)
            self.assertNotIn("e3_b0_null", body)

    def test_case_v_select_all_ones_rw_reduces_cond_255(self):
        pre = deep_compound_20()
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_well_formed(self, source, proofs, specs)
        self.assertIn("fn eval_tile8_part_0(", source)
        helper = proofs.split("pub eval_tile8_part_0-returns", 1)[1]
        helper = helper.split("pub eval_tile8-returns", 1)[0]
        self.assertIn("let ht255 : test_bit 255 k ≡ true =", helper)
        self.assertRegex(
            helper,
            r"rw \(h\d+ k hk.*ht255, sym \(tile_lane_z known\.",
        )
        self.assertNotRegex(helper, r"ht255, test_bit-two-pow-sub-one 8 k")

    def test_bool_helper_val_matches_returned_bits_step(self):
        pre = deep_compound_20()
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_well_formed(self, source, proofs, specs)
        self.assertIn("fn eval_tile8_part_0(", source)
        bits_lets = re.findall(r"let (s\d+_bits) = ", source)
        self.assertTrue(bits_lets, source)
        helper_proofs = [
            chunk
            for chunk in re.split(r"pub eval_tile8_part_\d+-returns", proofs)
            if "λ k hk" in chunk
        ]
        bool_helpers = [chunk for chunk in helper_proofs if "_val_out" in chunk]
        self.assertTrue(bool_helpers, proofs[-2500:])
        for chunk in bool_helpers:
            self.assertRegex(chunk, r"tile_bit known\.s\d+_bits\.result k")
            self.assertRegex(chunk, r"\(n\d+_ovf(?:_out)?, n\d+_val_out, n\d+_valid\)")
            self.assertTrue(
                any(f"known.{name}.result" in chunk for name in bits_lets),
                chunk[:800],
            )


class ChainedIntHelperTests(unittest.TestCase):
    def test_linear_chain_helpers_bind_overflow_tuple(self):
        pre = add_chain(25)
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 25)
        for strategy in ("B", "F"):
            with self.subTest(strategy=strategy), using_decomposition(strategy, chunk_size=12):
                plan = plan_simd_decomposition(pre.outputs[0][1], strategy)
                source, specs, proofs, _inv = _simd_bundle(pre)
                _assert_well_formed(self, source, proofs, specs)
                self.assertFalse(plan.monolithic)
                self.assertGreaterEqual(len(plan.unique_helpers()), 2)
                self.assertIn("fn eval_tile8_part_0(", source)
                helpers = proofs.split("pub eval_tile8-returns", 1)[0]
                self.assertRegex(
                    helpers,
                    r"\(n\d+_ovf(?:_out)?, n\d+_val, n\d+_valid\)",
                )
                self.assertRegex(helpers, r"let n\d+_part = h\d+ k hk")
                if re.search(r"let s\d+_ret_ovf = ", source):
                    self.assertRegex(helpers, r"let n\d+_ovf_out :")
                    self.assertRegex(
                        helpers,
                        r"\(n\d+_ovf_out, n\d+_val, n\d+_valid\)",
                    )


class WideTreeFanInTests(unittest.TestCase):
    def test_wide_tree_splits_and_emits_helper_boundary_facts(self):
        pre = _wide_add_tree(31)
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 31)
        with using_decomposition("B", chunk_size=12):
            plan = plan_simd_decomposition(pre.outputs[0][1], "B")
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_well_formed(self, source, proofs, specs)
        self.assertFalse(plan.monolithic)
        self.assertGreaterEqual(len(plan.unique_helpers()), 2)
        for chunk in plan.unique_helpers():
            self.assertGreaterEqual(chunk.ops, 8, chunk)
        self.assertIn("fn eval_tile8_part_0(", source)
        self.assertIn("eval_tile8_part_0_post", specs)
        self.assertRegex(proofs, r"let n\d+_part = h\d+ k hk")
        self.assertRegex(proofs, r"grind_qf only \(n\d+_part\.0")
        self.assertIn("known.args.out.new", proofs)


@unittest.skipUnless(RATTLE, "rattle theorem requires a live Rattle toolchain")
class LiveCompositionalSimdTests(unittest.TestCase):
    def test_deep_chain_proves_with_chunking_not_monolithic(self):
        pre = add_chain(88)
        with using_decomposition("A"):
            ok_a, log_a, _secs = run_theorem(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
        self.assertFalse(ok_a, log_a[-1500:])
        for strategy in ("B", "D", "F"):
            with self.subTest(strategy=strategy), using_decomposition(strategy, chunk_size=12):
                ok, log, _secs = run_theorem(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
                self.assertTrue(ok, f"{strategy} failed: {log[-2000:]}")

    def test_shared_dag_proves_with_reusable_lemmas(self):
        pre = _shared_add_diamond(20)
        with using_decomposition("F", chunk_size=12):
            ok, log, _secs = run_theorem(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
        self.assertTrue(ok, log[-2000:])

    def test_case_split_across_helpers_proves(self):
        pre = _nullable_case_over_chain(20)
        with using_decomposition("D", chunk_size=12):
            ok, log, _secs = run_theorem(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
        self.assertTrue(ok, log[-2000:])


if __name__ == "__main__":
    unittest.main()
