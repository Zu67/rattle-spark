"""Catalyst-vs-IR checker: honest extraction passes, three escape classes fail."""

from __future__ import annotations

import time
import unittest
from pathlib import Path

from rattle_spark.catalyst import CatalystSnapshot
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
from rattle_spark.milestone import case_ir, case_snapshot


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


if __name__ == "__main__":
    unittest.main()
