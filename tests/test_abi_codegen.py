import unittest

from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_SO,
    reject_proved_shared_library,
)
from rattle_spark.codegen import generate_library, generate_program
from rattle_spark.kernels import int_add_project, milestone1_case_project
from rattle_spark.types import DataType, OverflowMode


class AbiCodegenTests(unittest.TestCase):
    def test_library_is_not_a_verdict_artifact(self):
        src = generate_library(int_add_project(DataType.INT32, OverflowMode.ANSI))
        self.assertIn(f"artifact: {ARTIFACT_SHARED_LIBRARY}", src)
        self.assertIn(f"proof-boundary: {PROOF_BOUNDARY_SO}", src)
        self.assertIn("not-a-verdict", src)
        self.assertIn("rattle_run_buffers", src)
        self.assertIn("rattle_proof_boundary", src)
        self.assertIn("pub struct RattleBatch", src)
        self.assertNotIn("fn main()", src)
        self.assertNotIn("std::fs::read", src)
        self.assertNotIn("ensures { specs.agrees", src)

    def test_static_pie_keeps_main_and_batch_contract(self):
        src = generate_program(int_add_project(DataType.INT32, OverflowMode.ANSI))
        self.assertIn("artifact: static-pie", src)
        self.assertIn("fn main()", src)
        self.assertIn("ensures { specs.agrees", src)
        self.assertIn("ensures { specs.batch_agrees", src)
        self.assertNotIn("rattle_run_buffers", src)

    def test_library_reuses_eval_row(self):
        src = generate_library(milestone1_case_project())
        self.assertIn("fn eval_row(", src)
        self.assertIn("checked_add", src)
        self.assertIn("checked_sub", src)
        self.assertIn("in_0_valid", src)
        self.assertIn("in_1_values", src)

    def test_int64_legacy_library_uses_wrapping_add(self):
        src = generate_library(int_add_project(DataType.INT64, OverflowMode.LEGACY))
        self.assertIn("wrapping_add", src)
        self.assertNotIn("checked_add", src)
        self.assertIn("*const i64", src)

    def test_reject_proved_shared_library(self):
        with self.assertRaises(ValueError) as ctx:
            reject_proved_shared_library()
        self.assertIn("not an end-to-end", str(ctx.exception))
        self.assertIn("rattle verdict", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
