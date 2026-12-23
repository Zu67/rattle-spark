"""F-025 helper/spec index alignment and EXT-01 structural checks.

When a dead CASE branch folds, helper functions are planned on the optimized
body and bound to the pre-optimization spec tree by subtree origin (F-036)
falling back to structural identity (F-025). `agrees` stays on the original
CASE, including a dead overflowing THEN.
"""

from __future__ import annotations

import re
import unittest

from rattle_spark.compile import contract_bundle
from rattle_spark.evaluate import eval_project
from rattle_spark.helpers import aligned_plans, plan_helpers
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_specs
from rattle_spark.types import OverflowError_

from tests.kernels import (
    DEAD_CASE_KERNELS,
    add_chain,
    dead_false_overflow_else_12add,
    dead_false_overflow_when_12add,
    dead_null_overflow_else_12add,
    dead_true_12add_else_overflow,
)
from tests.test_helpers import _mutate_first_helper

try:
    from pyspark.sql import SparkSession
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None


class F025AlignmentTests(unittest.TestCase):
    def test_identity_alignment_when_trees_match(self):
        project = add_chain(12)
        impl, spec = aligned_plans(project.outputs[0][1], project.outputs[0][1])
        self.assertEqual(impl.helper_indices, spec.helper_indices)
        self.assertFalse(impl.spec_index)
        self.assertEqual(sorted(impl.helper_fn(i) for i in impl.helper_indices), ["h_e2", "h_e7"])

    def test_each_dead_case_folds_and_keeps_overflow_in_root_spec(self):
        for name, builder in DEAD_CASE_KERNELS.items():
            with self.subTest(name=name):
                pre = builder()
                post = optimize(pre).project
                self.assertNotEqual(pre.canonical(), post.canonical(), name)
                source, specs, proofs, _inv = contract_bundle(post, spec_project=pre)
                self.assertIn("pos 2147483647", specs, name)
                self.assertIn("abbrev pub agrees", specs, name)
                helpers = re.findall(r"fn (h_e\d+)\(", source)
                self.assertTrue(helpers, f"{name} should still split the live 12-add")
                for fn in helpers:
                    ident = fn[len("h_") :]
                    self.assertIn(f"abbrev pub {ident}_agrees", specs, f"{name} {fn}")
                    self.assertIn(f"ensures {{ specs.{ident}_agrees", source, f"{name} {fn}")
                    self.assertIn(f"{fn}-returns known = grind", proofs, f"{name} {fn}")
                self.assertIn("ensures { specs.agrees result", source, name)
                # Body must not evaluate the dead overflowing add.
                self.assertNotIn("2147483647", source, name)

    def test_false_else_12add_maps_helpers_onto_preopt_else_chain(self):
        pre = dead_false_overflow_else_12add()
        post = optimize(pre).project
        impl, spec = aligned_plans(post.outputs[0][1], pre.outputs[0][1])
        self.assertTrue(impl.spec_index)
        self.assertTrue(impl.helper_indices)
        for index in impl.helper_indices:
            spec_id = impl.spec_ident_of(index)
            self.assertIsNotNone(spec_id)
            self.assertIn(spec_id, spec.helper_indices)
            self.assertEqual(
                impl.nodes[index].expr.canonical(),
                spec.nodes[spec_id].expr.canonical(),
            )
        # Pre-opt root is the CASE; body root is the 12-add chain, matching ELSE.
        self.assertNotEqual(pre.outputs[0][1].canonical(), post.outputs[0][1].canonical())
        self.assertIsNotNone(impl.spec_ident_of(0))
        self.assertNotEqual(impl.spec_ident_of(0), 0)
        body_plan = plan_helpers(post.outputs[0][1])
        self.assertEqual(body_plan.helper_fn(min(body_plan.helper_indices)), "h_e2")
        # After alignment, helper names are the pre-opt else-chain indices.
        aligned_names = {impl.helper_fn(i) for i in impl.helper_indices}
        self.assertNotEqual(aligned_names, {"h_e2", "h_e7"})

    def test_root_spec_is_not_the_optimized_tree(self):
        pre = dead_false_overflow_else_12add()
        post = optimize(pre).project
        specs = generate_specs(pre, impl_project=post)
        self.assertNotEqual(specs, generate_specs(post))
        self.assertIn("pos 2147483647", specs)
        self.assertNotIn("pos 2147483647", generate_specs(post))


class EXT01StructuralTests(unittest.TestCase):
    def test_reference_eval_matches_on_null_boundary_and_overflow_rows(self):
        pre = dead_false_overflow_else_12add()
        post = optimize(pre).project
        rows = [
            (None, 1),
            (0, 0),
            (1, -1),
            (100, 50),
            (-10, 3),
        ]
        pre_out = eval_project(pre, rows)
        post_out = eval_project(post, rows)
        self.assertEqual(pre_out, post_out)
        # The 12-add chain: a+b+a+b+... 12 additions starting from a.
        self.assertEqual(pre_out[1], [_chain_value(0, 0, 12)])
        self.assertEqual(pre_out[0], [None])

        overflow_row = [(2000000000, 2000000000)]
        with self.assertRaises(OverflowError_):
            eval_project(pre, overflow_row)
        with self.assertRaises(OverflowError_):
            eval_project(post, overflow_row)

    def test_mutated_live_helper_keeps_preopt_root_spec(self):
        pre = dead_false_overflow_else_12add()
        post = optimize(pre).project
        source, specs, _proofs, _inv = contract_bundle(post, spec_project=pre)
        mutated = _mutate_first_helper(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("Ok((false, 0i32))", mutated)
        self.assertIn("pos 2147483647", specs)
        self.assertIn("abbrev pub agrees", specs)

    def test_all_four_dead_cases_are_distinct(self):
        canons = [builder().canonical() for builder in DEAD_CASE_KERNELS.values()]
        self.assertEqual(len(canons), len(set(canons)))
        self.assertEqual(len(DEAD_CASE_KERNELS), 4)
        # Touch the other two builders so imports stay live under -q.
        self.assertTrue(dead_null_overflow_else_12add().outputs)
        self.assertTrue(dead_false_overflow_when_12add().outputs)
        self.assertTrue(dead_true_12add_else_overflow().outputs)


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class EXT01SparkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-ext01")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.ansi.enabled", "true")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_12add_matches_spark_on_null_and_boundary_rows(self):
        pre = dead_false_overflow_else_12add()
        rows = [(None, 1), (0, 0), (1, -1), (100, 50), (-10, 3), (10, 20), (-100, 4)]
        expect = eval_project(pre, rows)
        values_sql = ", ".join(
            f"(CAST({a if a is not None else 'NULL'} AS INT), CAST({b} AS INT))"
            for a, b in rows
        )
        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW ext01_input AS "
            f"SELECT * FROM VALUES {values_sql} AS t(a, b)"
        )
        terms = ["a"]
        for index in range(12):
            terms.append("b" if index % 2 == 0 else "a")
        collected = self.spark.sql(f"SELECT {'+'.join(terms)} AS result FROM ext01_input").collect()
        spark_rows = [[row[0]] for row in collected]
        self.assertEqual(spark_rows, expect)

    def test_12add_overflow_raises_in_ansi_spark(self):
        self.spark.sql(
            "CREATE OR REPLACE TEMP VIEW ext01_overflow AS "
            "SELECT * FROM VALUES (CAST(2000000000 AS INT), CAST(2000000000 AS INT)) AS t(a, b)"
        )
        terms = ["a"]
        for index in range(12):
            terms.append("b" if index % 2 == 0 else "a")
        with self.assertRaises(Exception):
            self.spark.sql(f"SELECT {'+'.join(terms)} AS result FROM ext01_overflow").collect()


def _chain_value(a: int, b: int, ops: int) -> int:
    total = a
    for index in range(ops):
        total = total + (b if index % 2 == 0 else a)
    return total


if __name__ == "__main__":
    unittest.main()
