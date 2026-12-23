"""Pre-push adversarial gate: sampled-row differential check, not SMT/theorem."""

from __future__ import annotations

import time
import unittest

from rattle_spark.gate import GATE_BUDGET_SECONDS, run_gate


class AdversarialGateTests(unittest.TestCase):
    def test_gate_passes_under_budget(self):
        started = time.perf_counter()
        failures = run_gate()
        elapsed = time.perf_counter() - started
        self.assertEqual(failures, [])
        self.assertLess(elapsed, GATE_BUDGET_SECONDS, f"gate took {elapsed:.4f}s")


if __name__ == "__main__":
    unittest.main()
