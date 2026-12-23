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


class F109SharedOneshotTimerTests(unittest.TestCase):
    """F-109 / EXT-13: C, proxy and PIE one-shot share one timer with identical boundaries."""

    DELAY_S = 0.030

    @classmethod
    def setUpClass(cls):
        from rattle_spark.phase3 import PHASE3_QUERIES, compile_c_fileio, rsk1_for, reference_result

        cls._tmp = tempfile.TemporaryDirectory(prefix="f109-")
        root = Path(cls._tmp.name)
        cls.query = PHASE3_QUERIES[0]
        cls.payload = rsk1_for(cls.query, 20_000)
        overflow, values = reference_result(cls.query, cls.payload)
        assert not overflow
        cls.good = F090OutputCheckNegativeControls._encode(values)
        cls.c_binary, _s, _log = compile_c_fileio(cls.query, root / "c")
        # Stand-in for the one-shot PIE file boundary: same CLI `<bin> in out`,
        # copies a fixed correct RSO1 to argv[2]. (Timing-boundary test only.)
        cls.pie_binary = cls._script(root / "pie_like", f"cp {root / 'good.rso1'} \"$2\"\n")
        (root / "good.rso1").write_bytes(cls.good)
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    @staticmethod
    def _script(path: Path, body: str) -> Path:
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def _time_all(self, repeats=7):
        from rattle_spark.phase3 import time_c_fileio, time_proxy_oneshot, time_pie_oneshot
        from rattle_spark.verified_exec import VerifiedPie

        pie = VerifiedPie(
            binary=self.pie_binary,
            verdict_path=self.pie_binary.parent / "kernel.verdict",
            verdict_text="rattle verdict -O3 (timing stand-in)",
            sha256="",
            file_type="shell script stand-in",
        )
        c = time_c_fileio(self.c_binary, self.payload, self.root / "tc", repeats=repeats, warmups=2)
        proxy = time_proxy_oneshot(self.pie_binary, self.payload, self.root / "tp", repeats=repeats, warmups=2)
        p = time_pie_oneshot(pie, self.payload, self.root / "tpie", tag="E", repeats=repeats, warmups=2)
        return c, proxy, p

    def test_all_oneshot_paths_call_the_shared_timer(self):
        from unittest import mock
        import rattle_spark.phase3 as phase3

        real = phase3.run_fileio_oneshot
        calls = []

        def spy(binary, src, dst, payload):
            calls.append(Path(binary))
            return real(binary, src, dst, payload)

        with mock.patch.object(phase3, "run_fileio_oneshot", side_effect=spy):
            self._time_all(repeats=2)
        self.assertIn(self.c_binary, calls)
        self.assertGreaterEqual(calls.count(self.pie_binary), 2)  # proxy + PIE

    def test_injected_readback_delay_moves_c_proxy_and_pie_equally(self):
        import statistics
        from unittest import mock

        base = [statistics.median(s) for s in self._time_all()]
        real_read = Path.read_bytes
        delay = self.DELAY_S

        def slow_read(path):
            data = real_read(path)
            if path.suffix == ".rso1":
                import time as _t

                _t.sleep(delay)
            return data

        with mock.patch.object(Path, "read_bytes", slow_read):
            delayed = [statistics.median(s) for s in self._time_all()]
        shifts = [d - b for d, b in zip(delayed, base)]
        for name, shift in zip(("C", "proxy", "PIE"), shifts):
            # Readback is inside the timed region for every engine.
            self.assertGreaterEqual(shift, 0.8 * delay, f"{name} shift {shift:.4f}s")
        # ...and it moves every engine by the same amount (within 25% of the delay).
        self.assertLessEqual(max(shifts) - min(shifts), 0.25 * delay, shifts)

    def test_injected_stale_unlink_delay_is_outside_timing_for_all(self):
        import statistics
        from unittest import mock

        base = [statistics.median(s) for s in self._time_all()]
        real_unlink = Path.unlink
        delay = self.DELAY_S

        def slow_unlink(path, *a, **k):
            if path.suffix == ".rso1":
                import time as _t

                _t.sleep(delay)
            return real_unlink(path, *a, **k)

        with mock.patch.object(Path, "unlink", slow_unlink):
            delayed = [statistics.median(s) for s in self._time_all()]
        for name, b, d in zip(("C", "proxy", "PIE"), base, delayed):
            self.assertLess(d - b, 0.5 * delay, f"{name}: unlink leaked into timing ({b:.4f}->{d:.4f})")

    def test_bad_stale_and_corrupt_outputs_still_fail_through_shared_timer(self):
        from rattle_spark.phase3 import OutputChecker, OutputMismatch, time_c_fileio, time_pie_oneshot
        from rattle_spark.verified_exec import VerifiedPie

        root = self.root
        good_path = root / "good.rso1"
        cases = {
            "header_only": (f"printf 'RSO1\\000\\000\\000\\000\\000\\000\\000\\000' > \"$2\"\n", 0),
            "truncated": (f"head -c 20 {good_path} > \"$2\"\n", 0),
            "no_output_stale_left": ("exit 0\n", 0),
            "exit3": (f"cp {good_path} \"$2\"\nexit 3\n", 0),
        }
        for name, (body, _code) in cases.items():
            for engine in ("c", "pie"):
                with self.subTest(case=name, engine=engine):
                    binary = self._script(root / f"bad_{name}_{engine}", body)
                    work = root / f"bad_{name}_{engine}_work"
                    work.mkdir(exist_ok=True)
                    # Leave a stale, correct, same-size output from an earlier run.
                    prefix = "c" if engine == "c" else "oneshot"
                    (work / f"{prefix}_out.rso1").write_bytes(self.good)
                    checker = OutputChecker(self.query, prefer_spark=False)
                    with self.assertRaises(OutputMismatch):
                        if engine == "c":
                            time_c_fileio(binary, self.payload, work, repeats=1, warmups=0, checker=checker)
                        else:
                            pie = VerifiedPie(binary, root / "kernel.verdict", "rattle verdict", "", "script")
                            time_pie_oneshot(pie, self.payload, work, tag="E", repeats=1, warmups=0, checker=checker)
        # Control: the good stand-in passes through the same path.
        checker = OutputChecker(self.query, prefer_spark=False)
        time_c_fileio(self.pie_binary, self.payload, root / "good_ctl", repeats=1, warmups=0, checker=checker)


class F110WorkerTimesTests(unittest.TestCase):
    def test_ipc_equals_wall_and_decode_is_reported_separately(self):
        from rattle_spark.verified_exec import WorkerTimes

        t = WorkerTimes(wall_s=0.010, encode_s=0.0, ipc_s=0.010, decode_s=0.002)
        self.assertEqual(t.ipc_s, t.wall_s)
        self.assertAlmostEqual(t.ipc_plus_encode_s, 0.012)

    def test_run_batch_sets_ipc_to_t1_minus_t0(self):
        import inspect
        from rattle_spark import verified_exec

        src = inspect.getsource(verified_exec.VerifiedWorker.run_batch)
        self.assertIn("ipc_s=t1 - t0", src)
        self.assertNotRegex(src, r"ipc_s=.*- decode_s")

    def test_eval_batch_numpy_is_separate_from_run_batch(self):
        import inspect
        from rattle_spark import verified_exec

        src = inspect.getsource(verified_exec.VerifiedWorker)
        self.assertIn("def eval_batch_numpy", src)
        self.assertIn("encode_input_numpy", src)
        self.assertIn("decode_output_numpy", src)
        self.assertIn("def eval_batch", src)
        self.assertIn("total_s", inspect.getsource(verified_exec.WorkerTimes))
