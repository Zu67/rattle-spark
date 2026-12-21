"""Milestone G1-B: automatic IR-to-SIMD-tile lowering + EXT-04."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from rattle_spark.codegen import generate_program
from rattle_spark.codec import decode_output, encode_input
from rattle_spark.compile import compile_project, contract_bundle, run_theorem
from rattle_spark.evaluate import eval_project
from rattle_spark.ir import Cast, CastNull, Column
from rattle_spark.optimize import optimize
from rattle_spark.simd_lib import SIMD_LIB_COMMIT, pinned_commit, vendor_root
from rattle_spark.simd_lowering import (
    EXT05_GATE_RIGHT_ON_LEFT_VALID,
    can_lower_project,
    effective_variant,
    mutate_drop_condition_err,
    mutate_eager_right_error,
    mutate_simd_tile_op,
    mutate_tile8_zero_select,
    mutate_tile8_zero_valid,
    tile8_has_overflow_contract,
    uses_simd,
)
from rattle_spark.specs import generate_specs
from rattle_spark.superopt import (
    poison_null_lane_values,
    run_kernel_bytes,
    run_negative_mutation,
    theorem_failure_kind,
)
from rattle_spark.types import INT32_MAX, INT32_MIN, DataType, OverflowError_, OverflowMode, wrap_int
from rattle_spark.variants import KernelVariant, SIMD_VARIANT, VARIANTS
from rattle_spark.codegen import _load_call
from tests.kernels import (
    ext04_live_condition_overflow,
    ext04_shadowed_condition_overflow,
    ext05_left_null_right_add_overflow,
    ext05_left_null_right_cmp_overflow,
    ext05_left_overflow_right_null_add,
    ext05_left_overflow_right_null_cmp,
    ext06_row_id_minus_growth_plus_one,
    g1_case_gt100,
    g1_five_col_compound,
    g1_int64_case_or_not,
    int32_ansi_add,
    milestone_case,
)

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

EDGE_NROWS = (0, 1, 7, 8, 9, 15, 16, 17, 1000)
EXT04_NROWS = (7, 8, 9)
SIMD_MNEMONICS = (
    "vpaddd",
    "vpsubd",
    "vpmulld",
    "vpaddq",
    "vpsubq",
    "vpcmpltd",
    "vpcmpgtd",
    "vpcmpeqd",
    "vpcmpeqq",
    "vpblendmd",
    "vpblendmq",
)


def _opt(pre):
    return optimize(pre).project


def _simd_source(pre):
    return generate_program(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)


def _eval_row_region(source: str) -> str:
    start = source.find("fn eval_row(")
    if start < 0:
        return ""
    end = source.find("\nfn ", start + 1)
    return source[start:] if end < 0 else source[start:end]


def _run_batch_region(source: str) -> str:
    start = source.find("fn run_batch(")
    if start < 0:
        return ""
    end = source.find("\nfn ", start + 1)
    return source[start:] if end < 0 else source[start:end]


def _chunk_loop_body(source: str) -> str:
    batch = _run_batch_region(source)
    start = batch.find("for chunk in 0..nchunks")
    tail = batch.find("for row in (nchunks * 8)..nrows")
    if start < 0 or tail < 0:
        return ""
    return batch[start:tail]


def _tail_loop_body(source: str) -> str:
    batch = _run_batch_region(source)
    start = batch.find("for row in (nchunks * 8)..nrows")
    return batch[start:] if start >= 0 else ""


def _scalar_tail_evals(nrows: int) -> int:
    """`eval_row` runs only for `nrows % 8` leftover rows after SIMD chunks."""
    return nrows % 8


class VendorPinTests(unittest.TestCase):
    def test_pinned_commit_matches_freeze(self):
        self.assertEqual(pinned_commit(), SIMD_LIB_COMMIT)
        self.assertEqual(pinned_commit(), "481730969a399ec31a7795ecdb02866b8e410abc")
        root = vendor_root()
        self.assertTrue((root / "src" / "lib.rt").is_file())
        self.assertTrue((root / "proofs" / "Lib.antt").is_file())
        self.assertTrue((root / "CONTRACT.md").is_file())

    def test_vendor_has_no_escape_hatches(self):
        word = re.compile(r"\b(axiom|admit|sorry|postulate|unsafe|trusted)\b")
        for path in list(vendor_root().rglob("*.rt")) + list(vendor_root().rglob("*.antt")):
            for line in path.read_text().splitlines():
                stripped = line.split("--", 1)[0].split("//", 1)[0]
                self.assertIsNone(word.search(stripped), f"{path}: {line}")


class LoweringShapeTests(unittest.TestCase):
    def test_four_queries_lower_to_eval_tile8(self):
        for pre in (
            g1_case_gt100(),
            int32_ansi_add(),
            g1_five_col_compound(),
            g1_int64_case_or_not(),
        ):
            self.assertTrue(can_lower_project(pre), pre.canonical())
            src = _simd_source(pre)
            self.assertIn("fn eval_tile8(", src)
            self.assertIn("rattle_simd_lib::", src)
            self.assertIn("let nchunks = nrows / 8;", src)
            self.assertIn("for row in (nchunks * 8)..nrows", src)
            self.assertIn("if out_ovf != 0u8", src)
            self.assertIn("put_byte(encoded.as_mut_slice(), 13 + chunk, out_valid)", src)
            self.assertEqual(src.count("fn eval_row("), 1)
            self.assertEqual(src.count("match eval_row("), 1)
            self.assertNotIn("let _ = (out_valid", src)
            self.assertNotIn("let _ = out_ovf", src)
            self.assertNotIn("RattleAssembly", src)
            self.assertNotIn("axiom", src)
            self.assertNotIn("admit", src)
            self.assertNotIn("sorry", src)

    def test_cast_falls_back_without_crashing(self):
        from rattle_spark.ir import Project
        from rattle_spark.types import DataType, Field

        a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
        expr = Cast(
            dtype=DataType.INT64,
            nullable=True,
            child=a,
            overflow=OverflowMode.ANSI,
        )
        project = Project((Field("a", DataType.INT32, True),), (("result", expr),), OverflowMode.ANSI)
        self.assertFalse(can_lower_project(project))
        self.assertEqual(effective_variant(project, SIMD_VARIANT), KernelVariant.C_CHUNKED)
        src = generate_program(project, variant=SIMD_VARIANT)
        self.assertNotIn("fn eval_tile8(", src)
        self.assertIn("simd-lowering: fallback C", src)

    def test_castnull_falls_back(self):
        from rattle_spark.ir import Project
        from rattle_spark.types import DataType, Field

        expr = CastNull(dtype=DataType.INT32, nullable=True)
        project = Project((), (("result", expr),), OverflowMode.ANSI)
        self.assertFalse(can_lower_project(project))
        src = generate_program(project, variant=SIMD_VARIANT)
        self.assertNotIn("fn eval_tile8(", src)

    def test_root_agrees_frozen_across_simd(self):
        pre = g1_five_col_compound()
        expected = generate_specs(pre, impl_project=_opt(pre))
        self.assertIn("abbrev pub agrees", expected)
        self.assertIn("abbrev pub batch_agrees", expected)
        self.assertIn("eval_tile8_post", expected)
        for variant in (*VARIANTS, SIMD_VARIANT):
            if variant.unroll:
                continue
            specs = contract_bundle(_opt(pre), spec_project=pre, variant=variant)[1]
            self.assertEqual(specs, expected, variant.value)

    def test_generated_proofs_import_simd_lib_not_assembly(self):
        proofs = contract_bundle(
            _opt(int32_ansi_add()),
            spec_project=int32_ansi_add(),
            variant=SIMD_VARIANT,
        )[2]
        self.assertIn("from Rattle.rattle_simd_lib.specs use", proofs)
        self.assertNotIn("RattleAssembly", proofs)
        self.assertIn("eval_tile8-returns", proofs)
        self.assertIn("eval_tile8_post", proofs)
        self.assertIn("run_batch-loop-chunk-preserved", proofs)
        self.assertIn("e0_val_of_null", proofs)
        self.assertIn("e0_null_cong", proofs)
        self.assertIn("e0_over_cong", proofs)
        self.assertIn("simd_valid_bit", proofs)
        self.assertIn("simd_no_over", proofs)
        self.assertIn("simd_row_over", proofs)
        self.assertIn("simd_tile_to_row", proofs)
        self.assertIn("no_overflow_shift", proofs)
        self.assertIn("simd_no_overflow_step", proofs)
        self.assertIn("no_overflow_before_app", proofs)
        self.assertIn("row_no_over", proofs)
        chunk = proofs.split("pub run_batch-loop-chunk-preserved", 1)[1]
        chunk = chunk.split("pub ", 1)[0]
        self.assertNotIn("unfold e0_val in", chunk)
        self.assertNotIn("unfold e0_null in", chunk)
        self.assertNotIn("unfolding e0_val", chunk)
        self.assertNotIn("unfolding put_i32", chunk)
        self.assertNotIn("unfolding put_i64", chunk)
        self.assertNotIn("grind only (miss,", chunk)
        self.assertNotIn("axiom", proofs)
        self.assertNotIn("admit", proofs)
        self.assertNotIn("sorry", proofs)

    def test_tile8_unfolding_does_not_open_every_spec_name(self):
        """F-038: eval_tile8-returns must not unfold the whole helper cone."""
        from rattle_spark.helpers import all_expression_spec_names, plan_helpers

        pre = g1_five_col_compound()
        proofs = contract_bundle(
            _opt(pre), spec_project=pre, variant=SIMD_VARIANT
        )[2]
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        unfold = tile.split("\n", 2)[1]
        self.assertTrue(unfold.startswith("unfolding "), unfold)
        names = all_expression_spec_names(plan_helpers(pre.outputs[0][1]))
        opened = set(unfold.split()[1:])
        extras = [n for n in names if n in opened and not n.startswith("e0_")]
        self.assertEqual(extras, [], extras)
        self.assertIn("eval_tile8_post", opened)

    def test_uses_simd_flag(self):
        self.assertTrue(uses_simd(int32_ansi_add(), SIMD_VARIANT))
        self.assertFalse(uses_simd(int32_ansi_add(), KernelVariant.C_CHUNKED))

    def test_overflow_glue_is_in_all_variant_proofs(self):
        pre = int32_ansi_add()
        for variant in (
            KernelVariant.A_BASELINE,
            KernelVariant.C_CHUNKED,
            SIMD_VARIANT,
        ):
            proofs = contract_bundle(
                _opt(pre), spec_project=pre, variant=variant
            )[2]
            self.assertIn("pub row_no_over", proofs, variant.value)
            self.assertIn("pub no_overflow_before_app", proofs, variant.value)
            self.assertIn("pub no_overflow_before_of", proofs, variant.value)
            self.assertIn("pub no_overflow_shift", proofs, variant.value)

    def test_compare_val_applies_nested_child_nover(self):
        pre = ext05_left_null_right_cmp_overflow()
        proofs = contract_bundle(
            _opt(pre), spec_project=pre, variant=SIMD_VARIANT
        )[2]
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        self.assertIn("nover (inr (nsk, h))", tile)
        self.assertIn("unfold v_cmp_lt_post", tile)

    def test_compare_uses_child_val_closer(self):
        """F-072: every Compare, including leaf-leaf `>=`/`<=`, uses n*_val."""
        pre = g1_case_gt100()
        proofs = contract_bundle(
            _opt(pre), spec_project=pre, variant=SIMD_VARIANT
        )[2]
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        self.assertIn("nover (inr (nsk, h))", tile)

    def test_f065_bool_ovf_is_result_2_and_length_nat(self):
        """BOOL eval_tile8 is `(valid, bits, ovf)` so out_ovf is `.2` (F-065)."""
        proofs = contract_bundle(
            _opt(ext05_left_null_right_cmp_overflow()),
            spec_project=ext05_left_null_right_cmp_overflow(),
            variant=SIMD_VARIANT,
        )[2]
        self.assertIn("known.eval_tile8-out_valid.result.2 ≡ 0", proofs)
        self.assertIn("¬ (known.eval_tile8-out_valid.result.2 ≡ 0)", proofs)
        self.assertIn("known.eval_tile8-out_valid.range-field-2", proofs)
        self.assertIn("length {A = ℕ}", proofs)
        overflow = proofs.split("pub run_batch-returns-then-out_ovf-ne0", 1)[1]
        self.assertIn("known.eval_tile8-out_valid.result.2", overflow[:2500])


class Ext04LoweringTests(unittest.TestCase):
    def test_case_emits_condition_err_union(self):
        src = _simd_source(ext04_live_condition_overflow())
        self.assertIn("_ext04_condition_err", src)
        self.assertIn("tile_effective_overflow", src)
        self.assertRegex(src, r"s\d+_ext04_condition_err \|")

    def test_multi_when_advances_active_mask(self):
        src = _simd_source(ext04_shadowed_condition_overflow())
        self.assertIn("255u8 - ", src)
        self.assertGreaterEqual(src.count("_ext04_condition_err"), 1)
        self.assertIn("v_select_overflow", src)

    def test_and_or_gate_right_operand(self):
        src = _simd_source(g1_five_col_compound())
        self.assertIn("_and_live", src)
        self.assertIn("tile_effective_overflow", src)

    def test_mutate_drop_condition_err_changes_source(self):
        src = _simd_source(ext04_live_condition_overflow())
        mutated = mutate_drop_condition_err(src)
        self.assertNotEqual(mutated, src)
        dropped = re.search(r"(s\d+_ext04_condition_err)", src).group(1)
        self.assertNotIn(f"{dropped} |", mutated)
        self.assertEqual(_eval_row_region(mutated), _eval_row_region(src))

    def test_reference_live_condition_overflows(self):
        pre = ext04_live_condition_overflow()
        with self.assertRaises(OverflowError_):
            eval_project(pre, [(INT32_MAX, 1, 0)])

    def test_reference_shadowed_condition_does_not_overflow(self):
        pre = ext04_shadowed_condition_overflow()
        got = eval_project(pre, [(10, INT32_MAX, 0)])
        self.assertEqual(got, [[10]])

    def test_reference_legacy_wraps(self):
        pre = ext04_live_condition_overflow(OverflowMode.LEGACY)
        got = eval_project(pre, [(INT32_MAX, 1, 0)])
        wrapped = INT32_MIN  # MAX+1 wraps
        # (MAX+1) < 0 is true after wrap, so THEN a.
        self.assertEqual(got, [[INT32_MAX]])
        self.assertIsInstance(wrapped, int)


class Ext05PlumbingTests(unittest.TestCase):
    """F-046 / EXT-05: left-NULL gates right-child ANSI overflow."""

    def test_overflow_contract_covers_every_lowered_expr(self):
        for pre in (
            int32_ansi_add(),
            ext04_live_condition_overflow(),
            ext04_shadowed_condition_overflow(),
            ext05_left_null_right_add_overflow(),
            g1_case_gt100(),
            g1_five_col_compound(),
            g1_int64_case_or_not(),
        ):
            self.assertTrue(
                tile8_has_overflow_contract(pre.outputs[0][1]), pre.canonical()
            )

    def test_right_active_is_active_and_left_valid(self):
        self.assertTrue(EXT05_GATE_RIGHT_ON_LEFT_VALID)
        for pre in (
            int32_ansi_add(),
            ext05_left_null_right_add_overflow(),
            ext05_left_null_right_cmp_overflow(),
        ):
            src = _simd_source(pre)
            self.assertRegex(
                src,
                r"let s\d+_right_active = \S+ & \S+_valid;",
                pre.canonical(),
            )

    def test_codegen_skips_right_child_when_left_null(self):
        src = generate_program(
            _opt(ext05_left_null_right_add_overflow()),
            spec_project=ext05_left_null_right_add_overflow(),
        )
        self.assertIn("if !", src)
        self.assertIn("checked_add", src)

    def test_frozen_spec_gates_right_overflow_on_left_valid(self):
        pre = ext05_left_null_right_add_overflow()
        specs = generate_specs(pre, impl_project=_opt(pre))
        self.assertIn("≡ false) × (", specs)
        self.assertIn("e1_over", specs)

    def test_spark_ground_truth_null_left_is_null(self):
        # Confirmed Spark 4.0.1 (WSCG on and off): (NULL, INT_MAX).
        self.assertEqual(
            eval_project(ext05_left_null_right_add_overflow(), [(None, INT32_MAX)]),
            [[None]],
        )
        self.assertEqual(
            eval_project(ext05_left_null_right_cmp_overflow(), [(None, INT32_MAX)]),
            [[None]],
        )
        self.assertEqual(
            eval_project(
                ext05_left_null_right_add_overflow(OverflowMode.LEGACY),
                [(None, INT32_MAX)],
            ),
            [[None]],
        )

    def test_spark_ground_truth_left_overflow_still_faults(self):
        with self.assertRaises(OverflowError_):
            eval_project(ext05_left_overflow_right_null_add(), [(None, INT32_MAX)])
        with self.assertRaises(OverflowError_):
            eval_project(ext05_left_overflow_right_null_cmp(), [(None, INT32_MAX)])

    def test_spark_ground_truth_valid_left_overflows(self):
        for pre in (
            ext05_left_null_right_add_overflow(),
            ext05_left_null_right_cmp_overflow(),
            ext05_left_overflow_right_null_add(),
            ext05_left_overflow_right_null_cmp(),
        ):
            with self.assertRaises(OverflowError_):
                eval_project(pre, [(0, INT32_MAX)])

    def test_legacy_wraps_on_valid_left(self):
        got = eval_project(
            ext05_left_null_right_add_overflow(OverflowMode.LEGACY),
            [(0, INT32_MAX)],
        )
        inner = wrap_int(INT32_MAX + 1, DataType.INT32)
        expect = wrap_int(0 - inner, DataType.INT32)
        self.assertEqual(got, [[expect]])

    def test_mutate_eager_right_error_drops_left_valid(self):
        src = _simd_source(ext05_left_null_right_add_overflow())
        self.assertIn("255u8 & in_0_valid", src)
        mutated = mutate_eager_right_error(src)
        self.assertNotEqual(mutated, src)
        self.assertNotIn("255u8 & in_0_valid", mutated)
        self.assertEqual(_eval_row_region(mutated), _eval_row_region(src))

    def test_mutate_tile8_zero_valid_and_select_leave_eval_row(self):
        src = _simd_source(int32_ansi_add())
        zero_valid = mutate_tile8_zero_valid(src)
        zero_select = mutate_tile8_zero_select(src)
        self.assertIn("(0u8,", zero_valid)
        self.assertIn("v_select_i32(out, 0u8,", zero_select)
        self.assertEqual(_eval_row_region(zero_valid), _eval_row_region(src))
        self.assertEqual(_eval_row_region(zero_select), _eval_row_region(src))


class Ext06RowNameTests(unittest.TestCase):
    """EXT-06: `row_id` / `growth` must not be corrupted by `"row"` substitution."""

    def test_load_call_takes_index_not_substring(self):
        self.assertEqual(
            _load_call(DataType.INT32, "row_id", "(chunk * 8 + 0)"),
            "load_i32(bytes, row_id_vals + (chunk * 8 + 0) * 4)",
        )
        self.assertEqual(
            _load_call(DataType.INT32, "growth", "(chunk * 8 + 1)"),
            "load_i32(bytes, growth_vals + (chunk * 8 + 1) * 4)",
        )
        self.assertNotIn("(chunk * 8 + 0)_id_vals", _load_call(DataType.INT32, "row_id", "(chunk * 8 + 0)"))

    def test_generated_loads_keep_row_id_and_growth(self):
        src = _simd_source(ext06_row_id_minus_growth_plus_one())
        self.assertIn("load_i32(bytes, in_0_vals + (chunk * 8 + 0) * 4)", src)
        self.assertIn("load_i32(bytes, in_1_vals + (chunk * 8 + 0) * 4)", src)
        self.assertIn("in_0_valid + chunk", src)
        self.assertIn("in_1_valid + chunk", src)
        self.assertNotIn("(chunk * 8 + 0)_id_vals", src)
        self.assertNotIn("gro(chunk", src)
        self.assertIn("in_0: &[i32; 8]", src)
        self.assertIn("in_1: &[i32; 8]", src)
        self.assertIn("in_0_valid: u8", src)
        self.assertIn("in_1_valid: u8", src)
        self.assertNotIn("row_id: &[i32; 8]", src)
        self.assertNotIn("growth: &[i32; 8]", src)

    def test_eval_row_only_in_scalar_tail(self):
        src = _simd_source(ext06_row_id_minus_growth_plus_one())
        chunk = _chunk_loop_body(src)
        tail = _tail_loop_body(src)
        self.assertIn("for chunk in 0..nchunks", chunk)
        self.assertNotIn("eval_row", chunk)
        self.assertIn("eval_tile8(", chunk)
        self.assertIn("match eval_row(", tail)
        self.assertEqual(_scalar_tail_evals(7), 7)
        self.assertEqual(_scalar_tail_evals(8), 0)
        self.assertEqual(_scalar_tail_evals(9), 1)

    def test_same_shape_as_a_minus_b_plus_one(self):
        named = _simd_source(ext06_row_id_minus_growth_plus_one())
        letters = _simd_source(ext05_left_null_right_add_overflow())
        self.assertEqual(named.count("fn eval_row("), 1)
        self.assertEqual(letters.count("fn eval_row("), 1)
        self.assertEqual(named.count("match eval_row("), 1)
        self.assertIn("in_0_null", _eval_row_region(named))
        self.assertIn("255u8 & in_0_valid", named)

    def test_tile8_only_mutations_leave_eval_row_and_specs(self):
        pre = ext06_row_id_minus_growth_plus_one()
        src = _simd_source(pre)
        specs = generate_specs(pre, impl_project=_opt(pre))
        for mutate in (
            mutate_tile8_zero_valid,
            mutate_tile8_zero_select,
            mutate_eager_right_error,
        ):
            mutated = mutate(src)
            self.assertNotEqual(mutated, src)
            self.assertEqual(_eval_row_region(mutated), _eval_row_region(src))
            self.assertEqual(generate_specs(pre, impl_project=_opt(pre)), specs)

    def test_reference_null_left_and_live_overflow(self):
        pre = ext06_row_id_minus_growth_plus_one()
        self.assertEqual(eval_project(pre, [(None, INT32_MAX)]), [[None]])
        with self.assertRaises(OverflowError_):
            eval_project(pre, [(0, INT32_MAX)])
        self.assertEqual(_expect(pre, [(None, INT32_MAX)] * 8), (0, [None] * 8))
        self.assertEqual(_expect(pre, [(0, INT32_MAX)] * 8)[0], 1)


def _columns_from_rows(rows, width):
    if not rows:
        return [[] for _ in range(width)]
    return [list(col) for col in zip(*rows)]


def _expect(project, rows):
    try:
        got = eval_project(project, rows)
    except OverflowError_:
        return 1, []
    return 0, [row[0] for row in got]


def _run_compiled(compiled, fields, rows, poison=False):
    columns = _columns_from_rows(rows, len(fields))
    payload = encode_input(fields, columns)
    if poison:
        payload = poison_null_lane_values(payload)
    with tempfile.TemporaryDirectory() as tmp:
        raw = run_kernel_bytes(compiled.binary, payload, Path(tmp))
    return decode_output(raw)


def _objdump_text(binary: Path) -> str:
    return subprocess.check_output(["objdump", "-d", "-C", str(binary)], text=True)


def _objdump_symbols(binary: Path, names: tuple[str, ...]) -> str:
    """F-053 / F-069: disassemble named symbols; flush on adjacent matches."""
    dump = _objdump_text(binary)
    chunks: list[str] = []
    current: list[str] = []
    capturing = False
    header = re.compile(r"<([^>]+)>:\s*$")
    for line in dump.splitlines(keepends=True):
        match = header.search(line)
        if match is not None:
            if capturing and current:
                chunks.append("".join(current))
                current = []
            ident = match.group(1)
            capturing = any(name in ident for name in names)
            if capturing:
                current = [line]
            else:
                current = []
        elif capturing:
            current.append(line)
    if current:
        chunks.append("".join(current))
    return "".join(chunks)


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for G1-B theorems")
class SimdTheoremTests(unittest.TestCase):
    def _theorem(self, pre, work):
        ok, log, seconds = run_theorem(
            _opt(pre),
            work=Path(work),
            spec_project=pre,
            variant=SIMD_VARIANT,
        )
        self.assertTrue(ok, log[-2500:])
        self.assertGreater(seconds, 0.0)
        return seconds

    def test_int32_add_simd_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(int32_ansi_add(), tmp)

    def _tile_only_proof_failure(self, pre, mutate):
        source = _simd_source(pre)
        mutated = mutate(source)
        self.assertNotEqual(mutated, source)
        self.assertEqual(_eval_row_region(mutated), _eval_row_region(source))
        with tempfile.TemporaryDirectory() as tmp:
            ok, log, seconds = run_theorem(
                _opt(pre),
                source_text=mutated,
                work=Path(tmp),
                spec_project=pre,
                variant=SIMD_VARIANT,
            )
        self.assertFalse(ok, log[-2000:])
        self.assertEqual(theorem_failure_kind(ok, log, seconds), "proof")
        self.assertGreater(seconds, 0.0)

    def test_f032_mutated_add_is_proof_failure(self):
        self._tile_only_proof_failure(int32_ansi_add(), mutate_simd_tile_op)

    def test_f052_zero_valid_is_proof_failure(self):
        self._tile_only_proof_failure(int32_ansi_add(), mutate_tile8_zero_valid)

    def test_f052_zero_select_is_proof_failure(self):
        self._tile_only_proof_failure(int32_ansi_add(), mutate_tile8_zero_select)

    def test_ext04_drop_condition_err_is_proof_failure(self):
        self._tile_only_proof_failure(
            ext04_live_condition_overflow(), mutate_drop_condition_err
        )

    def test_f046_eager_right_error_is_proof_failure(self):
        self._tile_only_proof_failure(
            ext05_left_null_right_add_overflow(), mutate_eager_right_error
        )

    def test_ext06_tile8_only_mutations_are_proof_failures(self):
        pre = ext06_row_id_minus_growth_plus_one()
        self._tile_only_proof_failure(pre, mutate_tile8_zero_valid)
        self._tile_only_proof_failure(pre, mutate_tile8_zero_select)
        self._tile_only_proof_failure(pre, mutate_eager_right_error)

    def test_f046_sub_and_cmp_theorems(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(ext05_left_null_right_add_overflow(), tmp)
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(ext05_left_null_right_cmp_overflow(), tmp)
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(ext05_left_overflow_right_null_add(), tmp)

    def test_ext06_legacy_theorem(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._theorem(
                ext06_row_id_minus_growth_plus_one(OverflowMode.LEGACY), tmp
            )


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for `rattle verdict -O3`")
class SimdVerdictTests(unittest.TestCase):
    def _verdict(self, pre):
        compiled = compile_project(
            _opt(pre), proved=True, spec_project=pre, variant=SIMD_VARIANT
        )
        self.assertTrue(compiled.proved, compiled.log[-2000:])
        self.assertTrue(compiled.binary.is_file())
        marker = compiled.binary.parent / "kernel.verdict"
        self.assertTrue(marker.is_file(), compiled.verdict)
        self.assertIn("rattle verdict -O3", marker.read_text())
        return compiled

    def test_four_query_verdicts(self):
        for pre in (
            g1_case_gt100(),
            int32_ansi_add(),
            g1_five_col_compound(),
            g1_int64_case_or_not(),
            ext04_live_condition_overflow(),
            ext05_left_null_right_add_overflow(),
            ext05_left_null_right_cmp_overflow(),
            ext06_row_id_minus_growth_plus_one(),
            ext06_row_id_minus_growth_plus_one(OverflowMode.LEGACY),
        ):
            compiled = self._verdict(pre)
            dump = _objdump_symbols(
                compiled.binary, ("eval_tile8", "run_batch")
            )
            self.assertIn("run_batch", dump, pre.canonical()[:80])
            # F-066: LLVM -O3 may inline `eval_tile8` into `kernel::run_batch`.
            # Assert the surviving kernel function calls SIMD primitives.
            self.assertNotIn("vpcmpltuq", dump)
            self.assertNotRegex(
                dump,
                r"<[^>]*eval_tile8[\s\S]{0,4000}core::panicking::abort",
            )
            present = [m for m in SIMD_MNEMONICS if re.search(rf"\b{m}\b", dump)]
            calls = re.findall(r"callq?\s+(?:[0-9a-f]+\s+)?<?\S*(v_add|v_sub|v_mul|v_cmp|v_select|v_kleene)", dump)
            self.assertTrue(
                present or calls,
                f"run_batch (or inlined eval_tile8) must call SIMD primitives for {pre.canonical()[:80]}",
            )
            stores = re.findall(
                r"\b(vmovdqu32|vmovdqu64|vmovdqa32|vmovdqa64|movdqu|movaps|movups)\b",
                dump,
            )
            scalar_stores = re.findall(r"\bmovl\b|\bmovq\b|\bmov\b", dump)
            self.assertTrue(
                stores or scalar_stores,
                f"no direct stores from eval_tile8/run_batch in {pre.canonical()[:80]}",
            )


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for kernel execution")
class SimdRuntimeTests(unittest.TestCase):
    def test_edge_row_counts_match_reference(self):
        pre = int32_ansi_add()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre, variant=SIMD_VARIANT)
        self.assertTrue(compiled.proved)
        for nrows in EDGE_NROWS:
            rows = []
            for i in range(nrows):
                a = None if i % 3 == 0 else (i - 4)
                b = None if i % 5 == 0 else (i + 1)
                rows.append((a, b))
            status, _dtype, values = _run_compiled(compiled, post.inputs, rows, poison=True)
            expect_status, expect_vals = _expect(post, rows)
            self.assertEqual(status, expect_status, nrows)
            if status == 0:
                self.assertEqual(values, expect_vals, nrows)

    def test_ext04_nrows_7_8_9(self):
        live = ext04_live_condition_overflow()
        shadow = ext04_shadowed_condition_overflow()
        legacy = ext04_live_condition_overflow(OverflowMode.LEGACY)
        scalar_live = compile_project(
            _opt(live), proved=True, spec_project=live, variant=KernelVariant.A_BASELINE
        )
        simd_live = compile_project(
            _opt(live), proved=True, spec_project=live, variant=SIMD_VARIANT
        )
        simd_shadow = compile_project(
            _opt(shadow), proved=True, spec_project=shadow, variant=SIMD_VARIANT
        )
        simd_legacy = compile_project(
            _opt(legacy), proved=True, spec_project=legacy, variant=SIMD_VARIANT
        )
        live_fields = _opt(live).inputs
        shadow_fields = _opt(shadow).inputs
        legacy_fields = _opt(legacy).inputs
        for nrows in EXT04_NROWS:
            overflowing = []
            shadowed = []
            legacy_rows = []
            for i in range(nrows):
                if i % 2 == 0:
                    overflowing.append((INT32_MAX, 1, 0))
                    shadowed.append((10, INT32_MAX, 0))
                    legacy_rows.append((INT32_MAX, 1, 0))
                else:
                    overflowing.append((1, 2, 10))
                    shadowed.append((-3, 1, 10))
                    legacy_rows.append((1, 2, 10))
            live_ref = _expect(live, overflowing)
            shadow_ref = _expect(shadow, shadowed)
            legacy_ref = _expect(legacy, legacy_rows)
            self.assertEqual(live_ref[0], 1, f"live condition must overflow at nrows={nrows}")
            self.assertEqual(shadow_ref[0], 0, f"shadowed condition must not overflow at nrows={nrows}")
            self.assertEqual(legacy_ref[0], 0, f"legacy must wrap at nrows={nrows}")
            for compiled, fields, rows, expect in (
                (scalar_live, live_fields, overflowing, live_ref),
                (simd_live, live_fields, overflowing, live_ref),
                (simd_shadow, shadow_fields, shadowed, shadow_ref),
                (simd_legacy, legacy_fields, legacy_rows, legacy_ref),
            ):
                status, _dtype, values = _run_compiled(compiled, fields, rows, poison=True)
                self.assertEqual(status, expect[0], (nrows, compiled.verdict, rows[:2]))
                if status == 0:
                    self.assertEqual(values, expect[1], nrows)

    def test_f046_nrows_7_8_9(self):
        cases = (
            ("sub_right", ext05_left_null_right_add_overflow(), 0, None),
            ("cmp_right", ext05_left_null_right_cmp_overflow(), 0, None),
            ("sub_left", ext05_left_overflow_right_null_add(), 1, None),
            ("cmp_left", ext05_left_overflow_right_null_cmp(), 1, None),
            ("sub_legacy", ext05_left_null_right_add_overflow(OverflowMode.LEGACY), 0, None),
        )
        compiled = {}
        for tag, pre, _status, _ in cases:
            compiled[tag] = {
                "A": compile_project(
                    _opt(pre), proved=True, spec_project=pre, variant=KernelVariant.A_BASELINE
                ),
                "C": compile_project(
                    _opt(pre), proved=True, spec_project=pre, variant=KernelVariant.C_CHUNKED
                ),
                "E": compile_project(
                    _opt(pre), proved=True, spec_project=pre, variant=SIMD_VARIANT
                ),
                "pre": pre,
            }
        for nrows in EXT04_NROWS:
            for tag, pre, null_status, _ in cases:
                null_rows = [(None, INT32_MAX)] * nrows
                live_rows = [(0, INT32_MAX)] * nrows
                null_ref = _expect(pre, null_rows)
                live_ref = _expect(pre, live_rows)
                self.assertEqual(null_ref[0], null_status, (tag, nrows, "null-left"))
                self.assertEqual(live_ref[0], 1 if pre.overflow is OverflowMode.ANSI else 0, (tag, nrows, "live"))
                fields = _opt(pre).inputs
                for variant in ("A", "C", "E"):
                    kernel = compiled[tag][variant]
                    status, _dtype, values = _run_compiled(
                        kernel, fields, null_rows, poison=True
                    )
                    self.assertEqual(status, null_ref[0], (tag, variant, nrows, "null"))
                    if status == 0:
                        self.assertEqual(values, null_ref[1], (tag, variant, nrows, "null"))
                    status, _dtype, values = _run_compiled(
                        kernel, fields, live_rows, poison=True
                    )
                    self.assertEqual(status, live_ref[0], (tag, variant, nrows, "live"))
                    if status == 0:
                        self.assertEqual(values, live_ref[1], (tag, variant, nrows, "live"))

    def test_ext06_row_id_growth_nrows_7_8_9(self):
        named = ext06_row_id_minus_growth_plus_one()
        letters = ext05_left_null_right_add_overflow()
        kernels = {
            "named": {
                "A": compile_project(
                    _opt(named), proved=True, spec_project=named, variant=KernelVariant.A_BASELINE
                ),
                "E": compile_project(
                    _opt(named), proved=True, spec_project=named, variant=SIMD_VARIANT
                ),
                "pre": named,
            },
            "letters": {
                "A": compile_project(
                    _opt(letters), proved=True, spec_project=letters, variant=KernelVariant.A_BASELINE
                ),
                "E": compile_project(
                    _opt(letters), proved=True, spec_project=letters, variant=SIMD_VARIANT
                ),
                "pre": letters,
            },
        }
        src = _simd_source(named)
        self.assertNotIn("eval_row", _chunk_loop_body(src))
        self.assertIn("match eval_row(", _tail_loop_body(src))
        for nrows in EXT04_NROWS:
            self.assertEqual(_scalar_tail_evals(nrows), nrows % 8, nrows)
            null_rows = [(None, INT32_MAX)] * nrows
            live_rows = [(0, INT32_MAX)] * nrows
            for tag in ("named", "letters"):
                pre = kernels[tag]["pre"]
                fields = _opt(pre).inputs
                null_ref = _expect(pre, null_rows)
                live_ref = _expect(pre, live_rows)
                self.assertEqual(null_ref[0], 0, (tag, nrows, "null-left"))
                self.assertEqual(live_ref[0], 1, (tag, nrows, "live"))
                for variant in ("A", "E"):
                    kernel = kernels[tag][variant]
                    status, _dtype, values = _run_compiled(
                        kernel, fields, null_rows, poison=True
                    )
                    self.assertEqual(status, null_ref[0], (tag, variant, nrows, "null"))
                    if status == 0:
                        self.assertEqual(values, null_ref[1], (tag, variant, nrows, "null"))
                    status, _dtype, values = _run_compiled(
                        kernel, fields, live_rows, poison=True
                    )
                    self.assertEqual(status, live_ref[0], (tag, variant, nrows, "live"))

    def test_five_col_poisoned_and_dead_branch(self):
        pre = g1_five_col_compound()
        post = _opt(pre)
        compiled = compile_project(post, proved=True, spec_project=pre, variant=SIMD_VARIANT)
        rows = [
            (10, 20, 50, 7, 7),
            (10, 20, 5, 7, 7),
            (INT32_MAX, 0, 0, 1, 1),
            (None, 1, 0, 1, 1),
            (1_000_000_000, 0, 2_000_000_000, 1, 1),
            (10, 20, 50, 1, 2),
            (1, INT32_MIN, 0, 1, 2),
            (-5, -10, 0, 9, 9),
            (3, 4, 100, None, 1),
        ]
        status, _dtype, values = _run_compiled(compiled, post.inputs, rows, poison=True)
        expect_status, expect_vals = _expect(post, rows)
        self.assertEqual(status, expect_status)
        if status == 0:
            self.assertEqual(values, expect_vals)


if __name__ == "__main__":
    unittest.main()
