"""Scalability: bounded domains, memoized canonical keys, iterative IR walks."""

from __future__ import annotations

import sys
import time
import unittest
from itertools import product

from rattle_spark.catalyst import (
    CATALYST_BOOL,
    CATALYST_INT,
    CatalystField,
    CatalystNode,
    CatalystSnapshot,
)
from rattle_spark.check import (
    DOMAIN_CAP,
    DOMAIN_MODE_EXHAUSTIVE,
    DOMAIN_MODE_REDUCED_EXHAUSTIVE,
    DOMAIN_MODE_SAMPLED,
    _domain,
    _interesting,
    check_extraction,
)
from rattle_core.planner import plan_simd_decomposition, using_decomposition
from rattle_spark.compile import contract_bundle
from rattle_spark.helpers import op_count, plan_helpers
from rattle_spark.ir import (
    And,
    Arith,
    Column,
    Compare,
    Literal,
    Project,
    walk,
)
from rattle_spark.optimize import optimize
from rattle_spark.variants import SIMD_VARIANT
from rattle_spark.types import (
    INT32_MAX,
    INT32_MIN,
    DataType,
    Field,
    OverflowMode,
)

from tests.kernels import add_chain


def _n_col_pair(n: int) -> tuple[CatalystSnapshot, Project]:
    names = [f"c{i}" for i in range(n)]
    ir_fields = tuple(Field(name, DataType.INT32, True) for name in names)
    cat_fields = tuple(CatalystField(name, CATALYST_INT, True) for name in names)
    cols = [
        Column(dtype=DataType.INT32, nullable=True, name=name, index=i)
        for i, name in enumerate(names)
    ]
    lit100 = Literal(dtype=DataType.INT32, nullable=False, value=100)
    lit50 = Literal(dtype=DataType.INT32, nullable=False, value=50)
    right_col = cols[1] if n > 1 else cols[0]
    expr = And(
        dtype=DataType.BOOL,
        nullable=True,
        left=Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="gt",
            left=cols[0],
            right=lit100,
        ),
        right=Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="lt",
            left=right_col,
            right=lit50,
        ),
    )
    project = Project(ir_fields, (("result", expr),), OverflowMode.ANSI)

    def attr(name: str) -> CatalystNode:
        return CatalystNode(
            "AttributeReference", CATALYST_INT, True, attrs=(("name", name),)
        )

    def cat_lit(value: int) -> CatalystNode:
        return CatalystNode("Literal", CATALYST_INT, False, attrs=(("value", value),))

    gt = CatalystNode(
        "GreaterThan", CATALYST_BOOL, True, children=(attr(names[0]), cat_lit(100))
    )
    lt_name = names[1] if n > 1 else names[0]
    lt = CatalystNode(
        "LessThan", CATALYST_BOOL, True, children=(attr(lt_name), cat_lit(50))
    )
    both = CatalystNode("And", CATALYST_BOOL, True, children=(gt, lt))
    snapshot = CatalystSnapshot(
        overflow=OverflowMode.ANSI,
        inputs=cat_fields,
        outputs=(("result", both),),
        source="SELECT c0 > 100 AND c1 < 50",
    )
    return snapshot, project


def _shared_add_dag(ops: int) -> Arith | Column:
    leaf = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
    one = Literal(dtype=DataType.INT32, nullable=False, value=1)
    expr: Arith | Column = leaf
    for _ in range(ops):
        expr = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=expr,
            right=one,
            overflow=OverflowMode.ANSI,
        )
    return expr


class DomainCapTests(unittest.TestCase):
    def test_small_domain_is_exact_cartesian(self):
        snapshot, project = _n_col_pair(2)
        rows = list(_domain(snapshot, project))
        extras = {100, 50}
        axes = [_interesting(DataType.INT32, extras) for _ in range(2)]
        self.assertEqual(rows, list(product(*axes)))
        self.assertLessEqual(len(rows), DOMAIN_CAP)
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)
        self.assertEqual(result.domain_mode, DOMAIN_MODE_EXHAUSTIVE)
        self.assertEqual(result.domain_rows, len(rows))
        self.assertEqual(result.samples, result.domain_rows)

    def test_six_and_ten_column_domains_are_capped(self):
        for n in (6, 10):
            snapshot, project = _n_col_pair(n)
            started = time.perf_counter()
            rows = list(_domain(snapshot, project))
            elapsed = time.perf_counter() - started
            self.assertLess(elapsed, 1.0, f"{n}-col domain took {elapsed:.3f}s")
            self.assertLessEqual(len(rows), DOMAIN_CAP)
            self.assertGreater(len(rows), n)
            self.assertIn(tuple(None for _ in range(n)), rows)
            for i in range(n):
                col_vals = {row[i] for row in rows}
                self.assertIn(None, col_vals)
                for bound in (INT32_MIN, INT32_MAX, -1, 0, 1, 50, 100):
                    self.assertIn(bound, col_vals, f"{n}-col axis {i} missing {bound}")
            honest = check_extraction(snapshot, project)
            self.assertTrue(honest.equivalent, honest.witness)
            self.assertLessEqual(honest.samples, DOMAIN_CAP)
            self.assertEqual(honest.domain_rows, honest.samples)
            self.assertIn(
                honest.domain_mode,
                (DOMAIN_MODE_REDUCED_EXHAUSTIVE, DOMAIN_MODE_SAMPLED),
            )
            payload = honest.as_dict()
            self.assertEqual(payload["domain_mode"], honest.domain_mode)
            self.assertEqual(payload["domain_rows"], honest.domain_rows)

    def test_ten_bool_columns_keep_boolean_sentinels(self):
        n = 10
        names = [f"b{i}" for i in range(n)]
        ir_fields = tuple(Field(name, DataType.BOOL, True) for name in names)
        cat_fields = tuple(CatalystField(name, CATALYST_BOOL, True) for name in names)
        cols = [
            Column(dtype=DataType.BOOL, nullable=True, name=name, index=i)
            for i, name in enumerate(names)
        ]
        expr = cols[0]
        for col in cols[1:]:
            expr = And(dtype=DataType.BOOL, nullable=True, left=expr, right=col)
        project = Project(ir_fields, (("result", expr),), OverflowMode.ANSI)
        snapshot = CatalystSnapshot(
            overflow=OverflowMode.ANSI,
            inputs=cat_fields,
            outputs=(
                (
                    "result",
                    CatalystNode(
                        "And",
                        CATALYST_BOOL,
                        True,
                        children=tuple(
                            CatalystNode(
                                "AttributeReference",
                                CATALYST_BOOL,
                                True,
                                attrs=(("name", name),),
                            )
                            for name in names[:2]
                        ),
                    ),
                ),
            ),
            source="SELECT b0 AND b1 AND ...",
        )
        started = time.perf_counter()
        rows = list(_domain(snapshot, project))
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 1.0)
        self.assertLessEqual(len(rows), DOMAIN_CAP)
        self.assertIn(tuple(None for _ in range(n)), rows)
        for i in range(n):
            col_vals = {row[i] for row in rows}
            self.assertTrue(any(item is None for item in col_vals))
            self.assertTrue(any(item is False for item in col_vals))
            self.assertTrue(any(item is True for item in col_vals))
            self.assertFalse(any(type(item) is int for item in col_vals))


class DomainModeReportingTests(unittest.TestCase):
    def test_two_column_check_is_exhaustive(self):
        snapshot, project = _n_col_pair(2)
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)
        self.assertEqual(result.domain_mode, DOMAIN_MODE_EXHAUSTIVE)
        self.assertEqual(result.domain_rows, result.samples)
        self.assertGreater(result.domain_rows, 50)
        self.assertEqual(result.as_dict()["domain_mode"], "exhaustive")

    def test_four_column_zero_threshold_is_reduced_exhaustive(self):
        # Full INT32 interesting axes exceed DOMAIN_CAP at 4 columns; the
        # compact axes (type bounds + 0/±1) still fit, so the checker records
        # reduced_exhaustive rather than sampled.
        n = 4
        names = [f"c{i}" for i in range(n)]
        ir_fields = tuple(Field(name, DataType.INT32, True) for name in names)
        cat_fields = tuple(CatalystField(name, CATALYST_INT, True) for name in names)
        cols = [
            Column(dtype=DataType.INT32, nullable=True, name=name, index=i)
            for i, name in enumerate(names)
        ]
        zero = Literal(dtype=DataType.INT32, nullable=False, value=0)
        expr = Compare(
            dtype=DataType.BOOL,
            nullable=True,
            op="gt",
            left=cols[0],
            right=zero,
        )
        for col in cols[1:]:
            expr = And(
                dtype=DataType.BOOL,
                nullable=True,
                left=expr,
                right=Compare(
                    dtype=DataType.BOOL,
                    nullable=True,
                    op="gt",
                    left=col,
                    right=zero,
                ),
            )
        project = Project(ir_fields, (("result", expr),), OverflowMode.ANSI)

        def attr(name: str) -> CatalystNode:
            return CatalystNode(
                "AttributeReference", CATALYST_INT, True, attrs=(("name", name),)
            )

        cat_zero = CatalystNode("Literal", CATALYST_INT, False, attrs=(("value", 0),))
        node = CatalystNode("GreaterThan", CATALYST_BOOL, True, children=(attr(names[0]), cat_zero))
        for name in names[1:]:
            node = CatalystNode(
                "And",
                CATALYST_BOOL,
                True,
                children=(
                    node,
                    CatalystNode(
                        "GreaterThan", CATALYST_BOOL, True, children=(attr(name), cat_zero)
                    ),
                ),
            )
        snapshot = CatalystSnapshot(
            overflow=OverflowMode.ANSI,
            inputs=cat_fields,
            outputs=(("result", node),),
            source="SELECT c0 > 0 AND c1 > 0 AND ...",
        )
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)
        self.assertEqual(result.domain_mode, DOMAIN_MODE_REDUCED_EXHAUSTIVE)
        self.assertEqual(result.domain_rows, result.samples)
        self.assertLessEqual(result.domain_rows, DOMAIN_CAP)
        self.assertGreater(result.domain_rows, n)

    def test_ten_column_check_is_sampled(self):
        snapshot, project = _n_col_pair(10)
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)
        self.assertEqual(result.domain_mode, DOMAIN_MODE_SAMPLED)
        self.assertEqual(result.domain_rows, result.samples)
        self.assertEqual(result.domain_rows, DOMAIN_CAP)
        self.assertEqual(result.as_dict()["domain_rows"], DOMAIN_CAP)


class CanonicalMemoTests(unittest.TestCase):
    def test_canonical_format_is_stable(self):
        expr = _shared_add_dag(2)
        self.assertEqual(
            expr.canonical(),
            "arith:add:ansi(arith:add:ansi(col:0:a:int32:1,lit:int32:1:0),lit:int32:1:0)",
        )
        self.assertEqual(getattr(expr, "_canonical"), expr.canonical())

    def test_canonical_is_linear_on_shared_dag(self):
        nodes: list = []
        leaf = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
        one = Literal(dtype=DataType.INT32, nullable=False, value=1)
        expr: Arith | Column = leaf
        nodes.append(leaf)
        for _ in range(1000):
            expr = Arith(
                dtype=DataType.INT32,
                nullable=True,
                op="add",
                left=expr,
                right=one,
                overflow=OverflowMode.ANSI,
            )
            nodes.append(expr)
        started = time.perf_counter()
        keys = [node.canonical() for node in nodes]
        elapsed = time.perf_counter() - started
        self.assertEqual(len(keys), 1001)
        self.assertEqual(len(set(keys)), 1001)
        self.assertLess(elapsed, 1.0, f"canonical over 1000-op DAG took {elapsed:.3f}s")
        self.assertTrue(keys[-1].startswith("arith:add:ansi("))
        self.assertEqual(getattr(expr, "_canonical"), keys[-1])
        warmed = time.perf_counter()
        again = [node.canonical() for node in nodes]
        self.assertEqual(again, keys)
        self.assertLess(time.perf_counter() - warmed, 0.2)


class DeepChainTests(unittest.TestCase):
    def test_five_thousand_op_chain_is_iterative(self):
        project = add_chain(5000)
        expr = project.outputs[0][1]
        self.assertEqual(op_count(expr), 5000)
        listed = list(walk(expr))
        self.assertGreater(len(listed), 5000)
        canonical = expr.canonical()
        self.assertTrue(canonical.startswith("arith:add:ansi("))
        optimized = optimize(project)
        self.assertEqual(op_count(optimized.project.outputs[0][1]), 5000)
        plan = plan_helpers(expr)
        self.assertTrue(plan.helper_indices)
        for root in (0, *plan.helper_indices):
            inlined = plan.inlined_indices(root)
            self.assertTrue(inlined)

    def test_thousand_op_variant_e_bundle_at_default_recursion_limit(self):
        sys.setrecursionlimit(1000)
        project = add_chain(1000)
        expr = project.outputs[0][1]
        self.assertGreaterEqual(op_count(expr), 1000)
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = contract_bundle(
                optimize(project).project,
                spec_project=project,
                variant=SIMD_VARIANT,
            )
        self.assertIn("fn eval_tile8(", source)
        self.assertIn("e0_val", specs)
        self.assertIn("pub eval_tile8-returns", proofs)
        self.assertNotIn("axiom", proofs)
        self.assertNotIn("admit", proofs)
        self.assertNotIn("sorry", proofs)

    def test_plan_simd_decomposition_scales_on_linear_chains(self):
        for strategy in ("B", "F"):
            elapsed: list[float] = []
            for n in (500, 2000, 5000):
                expr = add_chain(n).outputs[0][1]
                started = time.perf_counter()
                with using_decomposition(strategy, chunk_size=12):
                    plan = plan_simd_decomposition(expr, strategy)
                took = time.perf_counter() - started
                elapsed.append(took)
                self.assertFalse(plan.monolithic, n)
                self.assertGreaterEqual(plan.helper_count, n // 16)
                for chunk in plan.unique_helpers():
                    self.assertGreaterEqual(chunk.ops, 8, chunk)
            self.assertLess(
                elapsed[-1],
                0.5,
                f"5000-op {strategy} plan took {elapsed[-1]:.3f}s",
            )
            self.assertLess(
                elapsed[-1],
                max(0.05, elapsed[0]) * 30,
                f"{strategy} plan times {elapsed} look quadratic",
            )


if __name__ == "__main__":
    unittest.main()
