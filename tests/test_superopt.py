"""Offline verified superopt search: fixed root spec, distinct bodies, mutation."""

from __future__ import annotations

import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rattle_spark.codegen import generate_program
from rattle_spark.compile import _bazel_user, contract_bundle
from rattle_spark.optimize import optimize
from rattle_spark.codec import encode_input
from rattle_spark.evaluate import eval_project
from rattle_core.cache import published_path
from rattle_spark.superopt import (
    HERE,
    VariantResult,
    _encode_rso1,
    bench_engines,
    compile_c_kernel,
    fused_c_sources,
    frozen_root_spec,
    generate_variant_bundle,
    mixed_null_edge_rows,
    mutate_skip_null_check,
    periodic_columns,
    poison_null_lane_values,
    prove_variant,
    rattle_ready,
    run_kernel_bytes,
    run_negative_mutation,
    search,
    signed_random_columns,
    simd_c_sources,
    specs_are_fixed,
    theorem_failure_kind,
    variant_result_report,
)
from rattle_spark.variants import VARIANTS, KernelVariant
from tests.kernels import int32_ansi_add, milestone_case


class SuperoptVariantTests(unittest.TestCase):
    def test_all_four_variants_are_named(self):
        self.assertEqual([v.value for v in VARIANTS], ["A", "B", "C", "D"])
        self.assertTrue(KernelVariant.B_BRANCHLESS.branchless)
        self.assertTrue(KernelVariant.C_CHUNKED.chunked)
        self.assertTrue(KernelVariant.D_HYBRID.branchless)
        self.assertTrue(KernelVariant.D_HYBRID.unroll)

    def test_case_root_spec_is_byte_identical_across_variants(self):
        pre = milestone_case()
        ok, spec = specs_are_fixed(pre)
        self.assertTrue(ok)
        self.assertIn("abbrev pub agrees", spec)
        self.assertIn("abbrev pub batch_agrees", spec)
        self.assertIn("pos 100", spec)
        self.assertIn("pos 50", spec)
        expected = frozen_root_spec(pre)
        for variant in VARIANTS:
            _opt, source, specs, _proofs, _inv = generate_variant_bundle(pre, variant)
            self.assertEqual(specs, expected, variant.value)
            self.assertIn(f"// superopt-variant: {variant.value}", source)
            self.assertNotIn("axiom", source)
            self.assertNotIn("admit", source)
            self.assertNotIn("sorry", source)

    def test_int32_add_root_spec_is_byte_identical_across_variants(self):
        pre = int32_ansi_add()
        ok, spec = specs_are_fixed(pre)
        self.assertTrue(ok)
        expected = frozen_root_spec(pre)
        for variant in VARIANTS:
            _opt, _source, specs, _proofs, _inv = generate_variant_bundle(pre, variant)
            self.assertEqual(specs, expected, variant.value)

    def test_bodies_differ_from_baseline(self):
        pre = milestone_case()
        optimized = optimize(pre).project
        baseline = generate_program(optimized, spec_project=pre, variant=KernelVariant.A_BASELINE)
        branchless = generate_program(optimized, spec_project=pre, variant=KernelVariant.B_BRANCHLESS)
        chunked = generate_program(optimized, spec_project=pre, variant=KernelVariant.C_CHUNKED)
        hybrid = generate_program(optimized, spec_project=pre, variant=KernelVariant.D_HYBRID)
        self.assertNotEqual(baseline, branchless)
        self.assertNotEqual(baseline, chunked)
        self.assertNotEqual(branchless, hybrid)
        self.assertIn("for row in 0..nrows", baseline)
        self.assertNotIn("nchunks", baseline)
        self.assertIn("nchunks", chunked)
        self.assertIn("0xFFu8", chunked)
        self.assertIn("let in_0_null = false;", chunked)
        self.assertIn("chunk * 8 + 0usize", hybrid)
        self.assertIn("checked_add", branchless)

    def test_branchless_case_gates_overflow_on_the_live_arm(self):
        pre = milestone_case()
        source = generate_program(
            optimize(pre).project,
            spec_project=pre,
            variant=KernelVariant.B_BRANCHLESS,
        )
        self.assertIn("overflow = if", source)
        self.assertIn("checked_add", source)
        self.assertIn("checked_sub", source)
        self.assertIn("Err(code) => if !t2_taken { return Err(code); }", source)

    def test_contract_bundle_keeps_preopt_spec(self):
        pre = milestone_case()
        post = optimize(pre).project
        a_src, a_specs, _, _ = contract_bundle(post, spec_project=pre, variant="A")
        b_src, b_specs, _, _ = contract_bundle(post, spec_project=pre, variant="B")
        self.assertEqual(a_specs, b_specs)
        self.assertNotEqual(a_src, b_src)
        self.assertEqual(a_specs, generate_variant_bundle(pre, KernelVariant.A_BASELINE)[2])

    def test_mutation_skips_a_null_check(self):
        pre = milestone_case()
        source = generate_program(optimize(pre).project, spec_project=pre)
        mutated = mutate_skip_null_check(source)
        self.assertNotEqual(source, mutated)
        self.assertIn("let in_0_null = false;", mutated)
        self.assertIn("let in_0_null = !bit_is_set", source)

    def test_seeded_batches_are_deterministic(self):
        a1, b1 = periodic_columns(64)
        a2, b2 = periodic_columns(64)
        self.assertEqual(a1, a2)
        self.assertEqual(b1, b2)
        self.assertIsNone(a1[0])
        self.assertIsNone(b1[0])
        s1 = signed_random_columns(128)
        s2 = signed_random_columns(128)
        self.assertEqual(s1, s2)
        self.assertTrue(any(v is None for v in s1[0]))
        self.assertTrue(any(v is not None and v < 0 for v in s1[0]))

    def test_c_baselines_use_syscalls_not_stdio(self):
        io_h = (HERE / "benchmarks" / "native_io.h").read_text()
        self.assertIn("open(path, O_RDONLY)", io_h)
        self.assertIn("fstat(", io_h)
        self.assertIn("read(fd, buf, n)", io_h)
        self.assertIn("write(fd, buf, n)", io_h)
        self.assertNotIn("fopen(", io_h)
        self.assertNotIn("fwrite(", io_h)
        for name in (
            "native_case.c",
            "native_add.c",
            "native_case_simd.c",
            "native_add_simd.c",
        ):
            text = (HERE / "benchmarks" / name).read_text()
            self.assertNotIn("fopen(", text, name)
            self.assertNotIn("fwrite(", text, name)
            self.assertNotIn("fread(", text, name)
            self.assertIn('#include "native_io.h"', text)

    def test_c_baselines_write_one_packed_rso1_buffer(self):
        io_h = (HERE / "benchmarks" / "native_io.h").read_text()
        self.assertIn("alloc_rso1_i32", io_h)
        self.assertNotIn("pack_rso1_i32", io_h)
        self.assertIn("13 + valid_len + (size_t)nrows * 4", io_h)
        for name in (
            "native_case.c",
            "native_add.c",
            "native_case_simd.c",
            "native_add_simd.c",
        ):
            text = (HERE / "benchmarks" / name).read_text()
            self.assertIn("alloc_rso1_i32", text, name)
            self.assertNotIn("pack_rso1_i32", text, name)
            self.assertNotIn("calloc(valid_len", text, name)

    def test_simd_c_vectorizes_mixed_null_chunks(self):
        for name in ("native_case_simd.c", "native_add_simd.c"):
            text = (HERE / "benchmarks" / name).read_text()
            self.assertNotIn("av == 0xFFu", text, name)
            self.assertNotIn("== 0xFFu &&", text, name)
            self.assertIn("valid0[bi] & valid1[bi]", text, name)
            self.assertIn("_mm256_movemask_ps", text, name)
            self.assertIn("mask8_from_bits", text, name)

    def test_simd_c_matches_reference_with_poisoned_null_lanes(self):
        import shutil

        compiler = "gcc" if shutil.which("gcc") else "clang"
        if not shutil.which(compiler):
            self.skipTest("no C compiler")
        rows = mixed_null_edge_rows()
        cases = (
            (milestone_case(), fused_c_sources("milestone_case"), simd_c_sources("milestone_case")),
            (int32_ansi_add(), fused_c_sources("int32_ansi_add"), simd_c_sources("int32_ansi_add")),
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for pre, scalar_src, simd_src in cases:
                payload = poison_null_lane_values(
                    encode_input(list(pre.inputs), list(zip(*rows)))
                )
                expect = _encode_rso1([row[0] for row in eval_project(pre, rows)])
                for src in (scalar_src, simd_src):
                    built = compile_c_kernel(src, compiler, tmp_path / f"{src.stem}.bin")
                    got = run_kernel_bytes(built["path"], payload, tmp_path)
                    self.assertEqual(got, expect, src.name)

    def test_bench_loop_does_not_pass_time_flag(self):
        source = inspect.getsource(bench_engines)
        self.assertNotIn("timed=True", source)
        self.assertIn("timed=False", source)
        self.assertIn("collect_io_splits", inspect.getsource(search))

    def test_rattle_ready_checks_execroot_and_root(self):
        with patch.dict(os.environ, {"RATTLE_PROOF_EXECROOT": "/tmp/execroot"}, clear=False):
            self.assertTrue(rattle_ready())
        with patch.dict(os.environ, {"RATTLE_ROOT": "/tmp/rattle"}, clear=False):
            self.assertTrue(rattle_ready())

    def test_bazel_user_uses_getpass(self):
        import getpass

        self.assertEqual(_bazel_user(), getpass.getuser())

    def test_toolchain_error_raises_runtime_error(self):
        pre = milestone_case()
        source = generate_program(optimize(pre).project, spec_project=pre)
        with patch(
            "rattle_spark.superopt.run_theorem",
            return_value=(
                False,
                "no proof execroot and no rattle-run (set RATTLE_HOME or RATTLE_ROOT)",
                0.0,
            ),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                run_negative_mutation(
                    pre, KernelVariant.A_BASELINE, source, Path("/tmp/mut")
                )
        self.assertIn("toolchain", str(ctx.exception))
        self.assertEqual(
            theorem_failure_kind(
                False,
                "no proof execroot and no rattle-run (set RATTLE_HOME or RATTLE_ROOT)",
                0.0,
            ),
            "toolchain",
        )
        self.assertEqual(
            theorem_failure_kind(False, "FAIL_THEOREM tactic doesn't prove\nfound 1 error", 1.2),
            "proof",
        )


def _write_copy_stub(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('#!/bin/sh\ncp "$1" "$2"\n')
    path.chmod(0o755)
    return path.resolve()


def _write_rso1_stub(path: Path) -> Path:
    """File-to-file stub that writes a well-formed INT32 RSO1 (8 zeros)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = _encode_rso1([0] * 8)
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"open(sys.argv[2], 'wb').write({blob!r})\n"
    )
    path.chmod(0o755)
    return path.resolve()


class SuperoptOutOfRepoCacheTests(unittest.TestCase):
    def test_prove_variant_keeps_absolute_binary_for_external_cache(self):
        pre = int32_ansi_add()
        with tempfile.TemporaryDirectory() as tmp:
            binary = _write_copy_stub(Path(tmp) / "external-cache" / "kernel")
            compiled = type(
                "Compiled",
                (),
                {"proved": True, "binary": binary, "log": "", "verdict": "ok"},
            )()
            with (
                patch("rattle_spark.superopt.compile_project", return_value=compiled),
                patch(
                    "rattle_spark.superopt._elf_kind",
                    return_value="ELF 64-bit LSB pie executable, static-pie",
                ),
            ):
                vr = prove_variant(
                    "int32_ansi_add",
                    pre,
                    KernelVariant.A_BASELINE,
                    Path(tmp) / "work",
                    proved=True,
                )
            self.assertTrue(vr.proved)
            self.assertEqual(vr.binary, str(binary))
            self.assertTrue(Path(vr.binary).is_absolute())
            serialized = variant_result_report(vr)
            self.assertEqual(serialized["binary"], published_path(binary))
            here = Path.cwd()
            try:
                os.chdir(tmp)
                run_dir = Path(tmp) / "run"
                run_dir.mkdir()
                got = run_kernel_bytes(Path(vr.binary), b"payload", run_dir)
                self.assertEqual(got, b"payload")
            finally:
                os.chdir(here)

    def test_workspace_style_published_path_is_not_executable(self):
        style = Path(os.sep) / "workspace" / ".rattle-cache" / "deadbeef" / "kernel"
        mangled = published_path(style)
        self.assertTrue(mangled)
        here = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                self.assertFalse(Path(mangled).is_file())
                with self.assertRaises(FileNotFoundError):
                    Path(mangled).resolve(strict=True)
            finally:
                os.chdir(here)

    def test_search_executes_out_of_repo_cache_and_redacts_report(self):
        pre = int32_ansi_add()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            binary = _write_rso1_stub(tmp_path / "external-cache" / "kernel")

            def fake_prove(name, project, variant, work, proved=True):
                ok = variant is KernelVariant.A_BASELINE
                return VariantResult(
                    variant=variant.value,
                    title=variant.title,
                    kernel=name,
                    source_changed=not ok,
                    spec_unchanged=True,
                    proved=ok,
                    rejected=not ok,
                    binary=str(binary) if ok else "",
                    reason="ok" if ok else "skipped",
                )

            with (
                patch("rattle_spark.superopt.prove_variant", side_effect=fake_prove),
                patch("rattle_spark.superopt.available_c_compilers", return_value=[]),
                patch(
                    "rattle_spark.superopt.run_negative_mutation",
                    return_value=(True, 0.1, "rejected"),
                ),
            ):
                report = search(
                    kernels={"int32_ansi_add": pre},
                    sizes=(8,),
                    prove=True,
                    work=tmp_path / "work",
                )
            rec = report["kernels"]["int32_ansi_add"]
            self.assertEqual(rec["variants"]["A"]["binary"], published_path(binary))
            self.assertTrue(Path(binary).is_file())
            self.assertTrue(Path(binary).is_absolute())
            run_dir = tmp_path / "run"
            run_dir.mkdir()
            got = run_kernel_bytes(binary, b"ignored", run_dir)
            self.assertTrue(got.startswith(b"RSO1"), got[:16])

    def test_relative_report_path_fails_from_foreign_cwd(self):
        with tempfile.TemporaryDirectory(dir=str(HERE)) as inner:
            binary = _write_copy_stub(Path(inner) / "kernel")
            rel = published_path(binary)
            self.assertFalse(Path(rel).is_absolute())
            here = Path.cwd()
            with tempfile.TemporaryDirectory() as outside:
                try:
                    os.chdir(outside)
                    self.assertTrue(Path(str(binary)).is_file())
                    self.assertFalse(Path(rel).is_file())
                    run_dir = Path(outside) / "run"
                    run_dir.mkdir()
                    got = run_kernel_bytes(Path(str(binary)), b"xyz", run_dir)
                    self.assertEqual(got, b"xyz")
                finally:
                    os.chdir(here)


@unittest.skipUnless(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file(),
    "Rattle toolchain is required for the negative mutation theorem",
)
class SuperoptProofTests(unittest.TestCase):
    def test_mutated_case_baseline_is_rejected_by_theorem(self):
        from rattle_spark.compile import run_theorem

        pre = milestone_case()
        post = optimize(pre).project
        source, _specs, _proofs, _inv = contract_bundle(post, spec_project=pre, variant="A")
        mutated = mutate_skip_null_check(source)
        with tempfile.TemporaryDirectory() as tmp:
            ok, log, seconds = run_theorem(
                post,
                source_text=mutated,
                work=Path(tmp),
                spec_project=pre,
                variant="A",
            )
        self.assertFalse(ok, log[-2000:])
        self.assertGreater(seconds, 0.0)


if __name__ == "__main__":
    unittest.main()
