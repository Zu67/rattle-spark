"""Catalyst-vs-IR checker: honest extraction passes, three escape classes fail."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from rattle_spark.catalyst import (
    CATALYST_INT,
    CatalystField,
    CatalystNode,
    CatalystSnapshot,
)
from rattle_spark.check import (
    CHECK_BUDGET_SECONDS,
    check_extraction,
    expected_dropped_predicate_witness,
    expected_off_by_one_witness,
    expected_unsigned_witness,
    mutate_drop_lt_predicate,
    mutate_gt_to_ge,
    mutate_signed_to_unsigned,
    run_escape_class_suite,
)
from rattle_spark.ir import Arith, Column, Project
from rattle_spark.milestone import case_ir, case_snapshot
from rattle_spark.types import DataType, Field, OverflowMode


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "case_snapshot.json"


class ExtractCheckTests(unittest.TestCase):
    def test_honest_case_agrees(self):
        result = check_extraction(case_snapshot(), case_ir())
        self.assertTrue(result.equivalent, result.witness)
        self.assertGreater(result.samples, 50)

    def test_frozen_fixture_matches_snapshot(self):
        frozen = CatalystSnapshot.from_json_text(FIXTURE.read_text())
        self.assertEqual(frozen.to_json(), case_snapshot().to_json())
        result = check_extraction(frozen, case_ir())
        self.assertTrue(result.equivalent, result.witness)

    def test_off_by_one_witness_at_a_100(self):
        result = check_extraction(case_snapshot(), mutate_gt_to_ge(case_ir()))
        self.assertFalse(result.equivalent)
        self.assertIsNotNone(result.witness)
        self.assertEqual(result.witness.assignment["a"], 100)
        self.assertIn("off-by-one", result.witness.note)
        self.assertEqual(result.witness.assignment, expected_off_by_one_witness())
        # Honest CASE at a=100 takes ELSE; `>=` wrongly takes THEN.
        self.assertNotEqual(result.witness.catalyst, result.witness.ir)

    def test_signed_unsigned_witness_is_negative(self):
        result = check_extraction(case_snapshot(), mutate_signed_to_unsigned(case_ir()))
        self.assertFalse(result.equivalent)
        self.assertIsNotNone(result.witness)
        self.assertLess(result.witness.assignment["a"], 0)
        self.assertIn("signed-unsigned", result.witness.note)
        self.assertEqual(result.witness.assignment, expected_unsigned_witness())

    def test_dropped_predicate_witness_at_threshold(self):
        result = check_extraction(case_snapshot(), mutate_drop_lt_predicate(case_ir()))
        self.assertFalse(result.equivalent)
        self.assertIsNotNone(result.witness)
        self.assertEqual(result.witness.assignment, expected_dropped_predicate_witness())
        self.assertIn("dropped-predicate", result.witness.note)

    def test_escape_class_suite_and_budget(self):
        started = time.perf_counter()
        failures = run_escape_class_suite()
        elapsed = time.perf_counter() - started
        self.assertEqual(failures, [])
        self.assertLess(elapsed, CHECK_BUDGET_SECONDS, f"checker took {elapsed:.4f}s")

    def test_multi_output_compares_every_name_and_value(self):
        snapshot, honest = _two_output_pair()
        result = check_extraction(snapshot, honest)
        self.assertTrue(result.equivalent, result.witness)

        renamed = Project(
            inputs=honest.inputs,
            outputs=(honest.outputs[0], ("wrong", honest.outputs[1][1])),
            overflow=honest.overflow,
        )
        names = check_extraction(snapshot, renamed)
        self.assertFalse(names.equivalent)
        self.assertIsNotNone(names.witness)
        self.assertIn("output name mismatch", names.witness.note)

        a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
        b = Column(dtype=DataType.INT32, nullable=True, name="b", index=1)
        mutated_second = Project(
            inputs=honest.inputs,
            outputs=(
                honest.outputs[0],
                (
                    "a_copy",
                    Arith(
                        dtype=DataType.INT32,
                        nullable=True,
                        op="add",
                        left=a,
                        right=b,
                        overflow=OverflowMode.ANSI,
                    ),
                ),
            ),
            overflow=honest.overflow,
        )
        values = check_extraction(snapshot, mutated_second)
        self.assertFalse(values.equivalent, "second-output mutation must be caught")
        self.assertIsNotNone(values.witness)
        self.assertIn("output a_copy", values.witness.note)


def _two_output_pair():
    a_attr = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "a"),))
    b_attr = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "b"),))
    add = CatalystNode("Add", CATALYST_INT, True, children=(a_attr, b_attr))
    snapshot = CatalystSnapshot(
        overflow=OverflowMode.ANSI,
        inputs=(
            CatalystField("a", CATALYST_INT, True),
            CatalystField("b", CATALYST_INT, True),
        ),
        outputs=(("sum", add), ("a_copy", a_attr)),
    )
    a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.INT32, nullable=True, name="b", index=1)
    honest = Project(
        inputs=(Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        outputs=(
            (
                "sum",
                Arith(
                    dtype=DataType.INT32,
                    nullable=True,
                    op="add",
                    left=a,
                    right=b,
                    overflow=OverflowMode.ANSI,
                ),
            ),
            ("a_copy", a),
        ),
        overflow=OverflowMode.ANSI,
    )
    return snapshot, honest


if __name__ == "__main__":
    unittest.main()

