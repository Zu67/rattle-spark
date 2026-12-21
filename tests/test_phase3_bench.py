"""Phase 3 harness contract: refuse unproved .so; skip-rattle never claims a verdict."""

from __future__ import annotations

import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

from rattle_spark.codegen import generate_program
from rattle_spark.phase3 import (
    MUL_ADD,
    PHASE3_QUERIES,
    add_project,
    analyze_query,
    c_kernel_source,
    interpret_args,
    prove_or_refuse,
    query_project,
)
from rattle_spark.optimize import optimize
from rattle_spark.variants import SIMD_VARIANT
from rattle_spark.verified_exec import (
    QUIT,
    UnprovedArtifactError,
    require_verified_pie,
    verdict_marker_path,
)


class RejectUnprovedSoTests(unittest.TestCase):
    def test_suffix_so_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            so = Path(tmp) / "kernel.so"
            so.write_bytes(b"\x7fELFnot-a-real-elf")
            so.chmod(so.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(UnprovedArtifactError) as ctx:
                require_verified_pie(so)
            msg = str(ctx.exception)
            self.assertIn("unproved .so", msg)
            self.assertIn("Never substitute", msg)

    def test_compiled_shared_object_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "lib.c"
            so = Path(tmp) / "libadd.so"
            src.write_text("int add(int a, int b) { return a + b; }\n")
            proc = subprocess.run(
                ["gcc", "-shared", "-fPIC", "-o", str(so), str(src)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            marker = verdict_marker_path(so)
            marker.write_text("rattle verdict -O3\n")  # even a fake marker must not save a .so
            with self.assertRaises(UnprovedArtifactError) as ctx:
                require_verified_pie(so)
            self.assertIn(".so", str(ctx.exception))

    def test_missing_verdict_marker_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            pie = Path(tmp) / "kernel"
            pie.write_text("#!/bin/sh\nexit 0\n")
            pie.chmod(pie.stat().st_mode | stat.S_IXUSR)
            with self.assertRaises(UnprovedArtifactError) as ctx:
                require_verified_pie(pie)
            self.assertIn("kernel.verdict", str(ctx.exception))

    def test_executable_with_verdict_marker_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            pie = Path(tmp) / "kernel"
            pie.write_text("#!/bin/sh\nexit 0\n")
            pie.chmod(pie.stat().st_mode | stat.S_IXUSR)
            marker = verdict_marker_path(pie)
            marker.write_text("rattle verdict -O3 static-PIE\n")
            info = require_verified_pie(pie)
            self.assertTrue(info.sha256)
            self.assertIn("rattle verdict", info.verdict_text.lower())
            self.assertNotIn(".so", info.binary.suffix)


class CodegenOptsTests(unittest.TestCase):
    def test_run_batch_stays_inline_never_and_helpers_inline_always(self):
        src = generate_program(optimize(add_project()).project, spec_project=add_project())
        self.assertIn("#[inline(never)]\nfn run_batch", src)
        self.assertIn("#[inline(always)]\nfn load_i32", src)
        self.assertIn("#[inline(always)]\nfn store_i32", src)
        self.assertIn("#[inline(always)]\nfn read_byte", src)
        self.assertIn("#[inline(always)]\nfn eval_row", src)
        self.assertIn('"--worker"', src)
        self.assertIn("b'Q'", src)
        self.assertIn("ensures { specs.batch_agrees result bytes.now }", src)
        self.assertIn("ensures { specs.agrees result", src)

    def test_eval_tile8_is_inlinable_but_contracts_remain(self):
        src = generate_program(
            optimize(add_project()).project,
            spec_project=add_project(),
            variant=SIMD_VARIANT,
        )
        self.assertIn("#[inline(always)]\n#[total]\n#[never_panics]\nfn eval_tile8", src)
        self.assertIn("ensures { specs.eval_tile8_post", src)
        self.assertIn("rattle_simd_lib::v_add_i32_checked", src)


class HarnessModeTests(unittest.TestCase):
    def test_default_mode_requires_verified_pie(self):
        # Hide Rattle explicitly so this holds on live-Rattle boxes too:
        # default mode must refuse rather than fall back to an unproved path.
        from unittest import mock

        mode = interpret_args(False, False)
        self.assertTrue(mode.require_verified_pie)
        with mock.patch("rattle_spark.phase3.rattle_available", return_value=False):
            with self.assertRaises(UnprovedArtifactError) as ctx:
                prove_or_refuse(
                    optimize(add_project()).project,
                    add_project(),
                    SIMD_VARIANT,
                    Path("/tmp/rattle-phase3-no-rattle"),
                    mode,
                )
        self.assertIn("rattle verdict -O3", str(ctx.exception))

    def test_skip_rattle_does_not_claim_verified(self):
        mode = interpret_args(True, False)
        info = prove_or_refuse(
            optimize(add_project()).project,
            add_project(),
            SIMD_VARIANT,
            Path("/tmp/rattle-phase3-skip"),
            mode,
        )
        self.assertFalse(info["proved"])
        self.assertEqual(info["label"], "pending-box-rattle")
        self.assertIsNone(info["binary"])
        self.assertIn("Do not" if False else "pending-box-rattle", info["label"])
        self.assertIn("No verified-executable timings", info["note"])

    def test_verify_mode_alias(self):
        self.assertTrue(interpret_args(False, True).allow_unverified_proxy)

    def test_phase3_queries_include_mul_add_and_case(self):
        names = [q.name for q in PHASE3_QUERIES]
        self.assertIn("int32_ansi_add", names)
        self.assertIn(MUL_ADD.name, names)
        self.assertIn("g1_case_gt100", names)
        self.assertIn("g1_five_col_compound", names)
        self.assertIn("a * b + c", MUL_ADD.sql)

    def test_c_kernel_has_same_null_overflow_contract_hooks(self):
        src = c_kernel_source(MUL_ADD)
        self.assertIn("__builtin_mul_overflow", src)
        self.assertIn("__builtin_add_overflow", src)
        self.assertIn("rattle_run_buffers", src)
        self.assertIn("-O3 -march=native", src)


class SkipRattleAnalyzeTests(unittest.TestCase):
    def test_analyze_add_skip_rattle_labels_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = analyze_query(
                PHASE3_QUERIES[0],
                Path(tmp),
                mode=interpret_args(True, False),
                nrows=64,
                repeats=1,
                warmups=0,
                llvm_proxy=False,
            )
        self.assertEqual(report["mode"], "verify-harness")
        self.assertTrue(report["c_o3_native"]["not_a_verdict"])
        self.assertGreater(report["c_o3_native"]["fileio_median_s"], 0)
        e = report["verified_pie"]["E"]
        self.assertFalse(e["proved"])
        self.assertEqual(e["label"], "pending-box-rattle")
        self.assertTrue(report["llvm_o3_proxy"].get("skipped"))

    def test_query_projects_are_single_output(self):
        for query in PHASE3_QUERIES:
            project = query_project(query)
            self.assertEqual(len(project.outputs), 1, query.name)


class WorkerProtocolScriptTests(unittest.TestCase):
    def test_quit_constant(self):
        self.assertEqual(QUIT, b"QUIT")
        self.assertEqual(len(QUIT), 4)


if __name__ == "__main__":
    unittest.main()


class F090OutputCheckNegativeControls(unittest.TestCase):
    """Each corrupted reply must fail its own comparison (F-090)."""

    @classmethod
    def setUpClass(cls):
        from rattle_spark.codec import encode_input
        from rattle_spark.phase3 import PHASE3_QUERIES, query_project, reference_result, synthetic_columns

        cls.query = PHASE3_QUERIES[0]
        cols = synthetic_columns(cls.query, 64)
        project = query_project(cls.query)
        cls.payload = encode_input(project.inputs, cols)
        cls.other_cols = [list(c) for c in cols]
        # A different payload of the same size: change one non-null value.
        for c in cls.other_cols:
            for i, v in enumerate(c):
                if v is not None:
                    c[i] = v + 1
                    break
        cls.other_payload = encode_input(project.inputs, cls.other_cols)
        overflow, values = reference_result(cls.query, cls.payload)
        assert not overflow
        cls.good = cls._encode(values)
        _o, other_values = reference_result(cls.query, cls.other_payload)
        cls.stale = cls._encode(other_values)
        assert len(cls.good) == len(cls.stale) and cls.good != cls.stale

    @staticmethod
    def _encode(values):
        nrows = len(values)
        vlen = (nrows + 7) // 8
        valid = bytearray(vlen)
        raw = bytearray()
        for i, v in enumerate(values):
            if v is not None:
                valid[i // 8] |= 1 << (i % 8)
            raw += int(0 if v is None else v).to_bytes(4, "little", signed=True)
        return b"RSO1" + (0).to_bytes(4, "little") + nrows.to_bytes(4, "little") + bytes([1]) + bytes(valid) + bytes(raw)

    def _check(self, payload, code, out):
        from rattle_spark.phase3 import check_against_reference

        check_against_reference(self.query, "test", payload, code, out)

    def test_good_output_passes(self):
        self._check(self.payload, 0, self.good)

    def test_header_only_rso1_is_rejected(self):
        from rattle_spark.phase3 import OutputMismatch
        from rattle_spark.verified_exec import ReplyValidationError, validate_rso1_reply

        header_only = b"RSO1" + (0).to_bytes(8, "little")
        with self.assertRaises(ReplyValidationError):
            validate_rso1_reply(self.payload, header_only)
        with self.assertRaises(OutputMismatch):
            self._check(self.payload, 0, header_only)
        # Only its own comparison fails: the good output still passes.
        self._check(self.payload, 0, self.good)

    def test_stale_same_size_output_is_rejected(self):
        from rattle_spark.phase3 import OutputMismatch

        with self.assertRaises(OutputMismatch):
            self._check(self.payload, 0, self.stale)
        self._check(self.other_payload, 0, self.stale)

    def test_flipped_validity_bit_is_rejected(self):
        from rattle_spark.phase3 import OutputMismatch

        bad = bytearray(self.good)
        bad[13] ^= 0b0000_0010  # flip validity of row 1 (row 0 is NULL in this fixture)
        with self.assertRaises(OutputMismatch):
            self._check(self.payload, 0, bytes(bad))
        self._check(self.payload, 0, self.good)

    def test_unexpected_nonzero_exit_is_rejected(self):
        from rattle_spark.phase3 import OutputMismatch

        with self.assertRaises(OutputMismatch):
            self._check(self.payload, 10, self.good)  # exit 10 on non-overflowing input
        with self.assertRaises(OutputMismatch):
            self._check(self.payload, 3, self.good)
        self._check(self.payload, 0, self.good)

    def test_overflow_exit_10_accepted_only_when_reference_overflows(self):
        from rattle_spark.codec import encode_input
        from rattle_spark.phase3 import OutputMismatch, query_project, reference_result

        project = query_project(self.query)
        cols = [[2**31 - 1] * 9, [1] * 9]
        payload = encode_input(project.inputs, cols)
        self.assertTrue(reference_result(self.query, payload)[0])
        overflow_reply = b"RSO1" + (1).to_bytes(4, "little") + (0).to_bytes(4, "little")
        self._check(payload, 10, overflow_reply)
        with self.assertRaises(OutputMismatch):
            self._check(payload, 0, overflow_reply)
