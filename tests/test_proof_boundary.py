"""Keep the proved static-PIE vs unproved .so boundary explicit."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path

from rattle_spark.boundary import (
    ARTIFACT_SHARED_LIBRARY,
    PROOF_BOUNDARY_PIE,
    PROOF_BOUNDARY_SO,
    VERDICT_UNPROVED_SO,
    describe_artifact,
)
from rattle_spark.cache import KernelCache
from rattle_spark.codegen import generate_library, generate_program
from rattle_spark.compile import (
    _bazel_user,
    _logic_args,
    _proof_lib,
    _run_theorem_entry,
    compile_library,
    compile_project,
    proof_execroot,
)
from rattle_spark.kernels import int_add_project
from rattle_spark.toolchain import libraries_ready
from rattle_spark.types import DataType, OverflowMode


class ProofBoundaryTests(unittest.TestCase):
    def test_describe_artifact_labels(self):
        pie = describe_artifact(proved=True, kind="static-pie", verdict="proved-batch-contract")
        so = describe_artifact(proved=False, kind=ARTIFACT_SHARED_LIBRARY, verdict=VERDICT_UNPROVED_SO)
        self.assertIn(PROOF_BOUNDARY_PIE, pie)
        self.assertIn("proved=true", pie)
        self.assertIn(PROOF_BOUNDARY_SO, so)
        self.assertIn("proved=false", so)
        self.assertNotIn(PROOF_BOUNDARY_PIE, so)

    def test_generated_sources_do_not_cross_the_boundary(self):
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        pie = generate_program(project)
        so = generate_library(project)
        self.assertIn("fn main()", pie)
        self.assertIn("run_batch", pie)
        self.assertIn("b'K'", pie)
        self.assertNotIn("rattle_run_buffers", pie)
        self.assertIn("rattle_run_buffers", so)
        self.assertNotIn("fn main()", so)
        self.assertIn(PROOF_BOUNDARY_SO, so)

    def test_unproved_so_and_unproved_pie_are_distinct_cache_keys(self):
        if not libraries_ready():
            self.skipTest("Rattle toolchain is not ready")
        project = int_add_project(DataType.INT32, OverflowMode.ANSI)
        tmp = tempfile.TemporaryDirectory()
        cache = KernelCache(Path(tmp.name))
        try:
            pie = compile_project(project, cache=cache, proved=False)
            so = compile_library(project, cache=cache, proved=False)
            self.assertNotEqual(pie.key, so.key)
            self.assertTrue(pie.binary.is_file())
            self.assertTrue(so.shared_object.is_file())
            self.assertNotEqual(pie.binary, so.shared_object)
            self.assertEqual(so.verdict, VERDICT_UNPROVED_SO)
            self.assertFalse(so.proved)
            self.assertIn("unproved", pie.verdict)
        finally:
            tmp.cleanup()

    def test_proof_execroot_is_portable(self):
        source = inspect.getsource(proof_execroot) + inspect.getsource(_proof_lib) + inspect.getsource(
            _bazel_user
        )
        self.assertNotIn("_bazel_ubuntu", source)
        self.assertIn("_bazel_", inspect.getsource(proof_execroot))
        self.assertIn("bazel-bin", inspect.getsource(_proof_lib))
        self.assertIn("USER", inspect.getsource(_bazel_user))

    def test_run_theorem_entry_uses_proof_lib_and_call_table_fallback(self):
        theorem = inspect.getsource(_run_theorem_entry)
        self.assertIn("_proof_lib(root)", theorem)
        self.assertNotIn('root / "bazel-out/k8-fastbuild/bin/external/rattle+"', theorem)
        logic = inspect.getsource(_logic_args)
        self.assertIn("external/+call_table+call_table/src", logic)


if __name__ == "__main__":
    unittest.main()
