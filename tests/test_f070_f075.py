"""Regression tests for unseen-SQL generalization findings F-069–F-075."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from rattle_spark.codegen import generate_library, generate_program
from rattle_spark.compile import compile_project, contract_bundle, needs_simd_lib, run_theorem
from rattle_spark.evaluate import eval_project
from rattle_spark.helpers import op_count
from rattle_spark.idents import col_ident
from rattle_spark.simd_lowering import (
    can_lower_project,
    mutate_tile8_zero_valid,
    uses_simd,
)
from rattle_spark.specs import generate_specs
from rattle_spark.superopt import theorem_failure_kind
from rattle_spark.types import INT32_MAX, INT32_MIN, DataType, OverflowError_, OverflowMode
from rattle_spark.variants import SIMD_VARIANT
from tests.kernels import (
    ADVERSARIAL_COL_NAMES,
    adversarial_column_names,
    bool_and,
    bool_and_gt_zero,
    bool_not,
    bool_or,
    case_nested_arith_nolit,
    compound_plus_literal,
    deep_compound_20,
    ge_then_nested_arith,
    le_ge_bool_compound,
    literal_plus_compound,
    n_col_sum,
    select_is_not_null,
    select_is_null,
)
from tests.test_g1_simd_lowering import (
    _expect,
    _objdump_symbols,
    _opt,
    _run_compiled,
    _simd_source,
)

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

EDGE_NROWS = (0, 1, 7, 8, 9)


def _simd_proofs(pre) -> str:
    return contract_bundle(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)[2]


def _tile_unfolding(proofs: str) -> str:
    tile = proofs.split("pub eval_tile8-returns", 1)[1]
    return tile.split("\n", 2)[1]


class F069ObjdumpTests(unittest.TestCase):
    def test_adjacent_matching_symbols_are_both_kept(self):
        dump = (
            "0000000000001000 <kernel::eval_tile8>:\n"
            "  1000: ret\n"
            "0000000000001100 <kernel::run_batch>:\n"
            "  1100: callq kernel::eval_tile8\n"
            "  1104: ret\n"
            "0000000000001200 <rattle_simd_lib::v_add_i32_checked>:\n"
            "  1200: vpaddd %ymm0, %ymm1, %ymm2\n"
        )
        with mock.patch(
            "tests.test_g1_simd_lowering._objdump_text", return_value=dump
        ):
            text = _objdump_symbols(Path("/dev/null"), ("eval_tile8", "run_batch"))
        self.assertIn("<kernel::eval_tile8>:", text)
        self.assertIn("<kernel::run_batch>:", text)
        self.assertNotIn("v_add_i32_checked", text)
        self.assertNotIn("vpaddd", text)


class F070IdentManglingTests(unittest.TestCase):
    def test_col_ident_is_index_stable(self):
        self.assertEqual(col_ident(0), "in_0")
        self.assertEqual(col_ident(7), "in_7")
        with self.assertRaises(ValueError):
            col_ident(-1)

    def test_adversarial_sql_names_are_mangled_everywhere(self):
        pre = adversarial_column_names()
        src = generate_program(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
        lib = generate_library(_opt(pre))
        specs = generate_specs(pre, impl_project=_opt(pre))
        proofs = _simd_proofs(pre)
        for index, name in enumerate(ADVERSARIAL_COL_NAMES):
            ident = col_ident(index)
            self.assertIn(f"{ident}_null: bool", src)
            self.assertIn(f"{ident}_valid", src)
            self.assertIn(f"{ident}_null", specs)
            self.assertIn(f"{ident}_val", specs)
            self.assertIn(f"pub {ident}_valid:", lib)
            self.assertNotIn(f"{name}_null: bool", src)
            self.assertNotIn(f"{name}_valid: u8", src)
            if name != "out":
                self.assertNotIn(f"pub {name}_valid:", lib)
                self.assertNotIn(f"pub {name}_values:", lib)
        self.assertIn("agrees result in_0_null", specs)
        self.assertNotIn("agrees result chunk_null", specs)
        self.assertIn("in_0_valid", proofs)
        self.assertTrue(can_lower_project(pre))
        self.assertTrue(uses_simd(pre, SIMD_VARIANT))

    def test_sql_field_names_stay_on_the_project(self):
        pre = adversarial_column_names()
        self.assertEqual(
            [field.name for field in pre.inputs], list(ADVERSARIAL_COL_NAMES)
        )


class F071LiteralCompoundTests(unittest.TestCase):
    def test_checked_arith_proof_names_lit8(self):
        for pre in (compound_plus_literal(), literal_plus_compound()):
            proofs = _simd_proofs(pre)
            tile = proofs.split("pub eval_tile8-returns", 1)[1]
            self.assertIn("lit8 (pos 1) k hk", tile, pre.canonical()[:80])
            self.assertNotIn("lit8 _ k hk", tile, pre.canonical()[:80])

    def test_val_grind_does_not_dump_both_widths(self):
        for pre in (
            compound_plus_literal(),
            ge_then_nested_arith(),
            n_col_sum(8),
            deep_compound_20(),
        ):
            tile = _simd_proofs(pre).split("pub eval_tile8-returns", 1)[1]
            self.assertNotIn(
                "wrapped_fits32, wrapped_fits64", tile, pre.canonical()[:80]
            )
            self.assertNotIn("fits32_yes, fits64_yes", tile, pre.canonical()[:80])
            self.assertNotIn(
                "zero-test_bit, test_bit-bit_and _ _ k, wrapped_fits32",
                tile,
                pre.canonical()[:80],
            )
            self.assertNotIn("zero_lane, fits32_yes, fits64_yes", tile)

    def test_reference_eval_matches_plus_one(self):
        pre = compound_plus_literal()
        self.assertEqual(eval_project(pre, [(1, 2)]), [[4]])
        self.assertEqual(eval_project(pre, [(None, 2)]), [[None]])
        with self.assertRaises(OverflowError_):
            eval_project(pre, [(INT32_MAX, 0)])


class F072CompareTileTests(unittest.TestCase):
    def test_ge_le_use_two_step_eq_post(self):
        ge = _simd_proofs(ge_then_nested_arith())
        le = _simd_proofs(le_ge_bool_compound())
        self.assertIn("v_cmp_eq_post", _tile_unfolding(ge))
        self.assertIn("v_cmp_eq_post", _tile_unfolding(le))
        self.assertIn("unfold v_cmp_eq_post", ge)
        self.assertIn("v_cmp_gt_post", ge)
        self.assertIn("v_cmp_lt_post", le)
        # F-072: `bit_or` + both `v_cmp_*` posts live inside `grind_qf only`.
        self.assertIn("test_bit-bit_or _ _ k", le)
        self.assertRegex(
            le,
            r"grind_qf only \([\s\S]*?h\d+\.1 k hk[\s\S]*?test_bit-bit_or _ _ k",
        )
        self.assertIn("known.s", le)
        self.assertIn("_cmp.is", le)

    def test_ge_reference_eval(self):
        pre = ge_then_nested_arith()
        self.assertEqual(eval_project(pre, [(5, 3, 1)]), [[10]])
        self.assertEqual(eval_project(pre, [(2, 3, 1)]), [[4]])
        self.assertEqual(eval_project(pre, [(None, 3, 1)]), [[None]])


class F073CaseNestedArithTests(unittest.TestCase):
    def test_legacy_case_unfolds_over_instead_of_bare_o(self):
        pre = case_nested_arith_nolit(OverflowMode.LEGACY, dtype=DataType.INT64)
        proofs = _simd_proofs(pre)
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        self.assertRegex(tile, r"unfold e\d+_over")
        self.assertNotIn("λ o. grind_qf only (o)", tile)
        self.assertNotIn("absurd (grind_qf only (na, zero-test_bit k))", tile)
        self.assertIn("o, na, zero-test_bit k", tile)

    def test_ansi_nolit_uses_child_val_apps(self):
        pre = case_nested_arith_nolit()
        proofs = _simd_proofs(pre)
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        self.assertIn("n", tile)
        self.assertIn("_val", tile)
        self.assertEqual(eval_project(pre, [(5, 3, 1)]), [[7]])
        self.assertEqual(eval_project(pre, [(1, 3, 1)]), [[3]])


class F074WellFormedTreeTests(unittest.TestCase):
    def test_eight_and_ten_column_well_formed_is_balanced(self):
        for n in (8, 10):
            specs = generate_specs(n_col_sum(n))
            line = next(
                row for row in specs.splitlines() if row.startswith("well_formed bytes =")
            )
            self.assertIn(") && (", line, line)
            self.assertIn("header_ok bytes", line)
            self.assertIn(f"c{n - 1}_ok bytes", line)
            self.assertTrue(can_lower_project(n_col_sum(n)))

    def test_init_counted_and_formed_stay_shallow(self):
        proofs = _simd_proofs(n_col_sum(8))
        init = proofs.split("pub run_batch-loop-chunk-init", 1)[1]
        init = init.split("pub ", 1)[0]
        self.assertIn(
            "grind_qf only (known.nrows.is, known.read_u32.ensures.value)", init
        )
        self.assertNotRegex(init, r"let counted :[^\n]+ = grind in")
        self.assertIn("let hdr_ok : header_ok known.args.bytes.now ≡ true", init)
        self.assertIn("let c0_ok_prf : c0_ok known.args.bytes.now ≡ true", init)
        self.assertIn("let c7_ok_prf : c7_ok known.args.bytes.now ≡ true", init)
        self.assertIn("and_true", init)
        self.assertNotRegex(init, r"let formed : well_formed[^\n]+ = grind in")
        # run_batch binds `blen`, `magic_N` and `{col}_tag` once, so the crate
        # names these early-return hypotheses after those bindings (F-074/F-084).
        self.assertIn("known.if-blen-lt12.is", init)
        self.assertNotIn("known.if-len-lt12.is", init)
        self.assertNotIn("known.if-bytes.len-lt12.is", init)
        self.assertIn("known.if-ncols-ne8.is", init)
        self.assertNotIn("known.if-ncols-ne-8.is", init)
        self.assertIn("known.if-magic_0-ne82.is", init)
        self.assertIn("known.if-magic_1-ne83.is", init)
        self.assertIn("known.if-magic_2-ne75.is", init)
        self.assertIn("known.if-magic_3-ne49.is", init)
        self.assertNotIn("known.if-read_byte-ne", init)
        self.assertIn("known.if-not-blen.is", init)
        self.assertNotIn("known.if-not-len.is", init)
        self.assertNotIn("known.if-not-12usize", init)
        self.assertIn("known.if-in_0_end-blen.is", init)
        self.assertNotIn("known.if-in_0_end-len.is", init)
        self.assertNotIn("known.if-in_0_end-gt-bytes.len", init)
        self.assertIn("known.if-in_0_tag-ne1.is", init)
        self.assertIn("known.if-in_1_tag-ne1.is", init)
        self.assertNotIn("known.if-read_byte-ne-1u8", init)

    def test_eight_column_reference_eval(self):
        pre = n_col_sum(8)
        row = tuple(range(8))
        self.assertEqual(eval_project(pre, [row]), [[sum(row)]])
        null_row = (None,) + tuple(range(1, 8))
        self.assertEqual(eval_project(pre, [null_row]), [[None]])


class F075DeepCompoundTests(unittest.TestCase):
    def test_twenty_plus_ops_and_no_bare_grind_in_bit_not8(self):
        pre = deep_compound_20()
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 20)
        self.assertTrue(can_lower_project(pre))
        proofs = _simd_proofs(pre)
        unfold = _tile_unfolding(proofs)
        self.assertIn("v_cmp_eq_post", unfold)
        self.assertNotRegex(proofs, r"bit_not8_law [^\n]*\(grind\)")
        self.assertIn("lt256_255", proofs)
        self.assertIn("grind (bit_and-le_right)", proofs)
        self.assertIn("bit_or-lt-two-pow 8 x y hx hy", proofs)
        self.assertNotRegex(proofs, r"bit_and_lt256 x y hx = grind\n")
        self.assertNotRegex(proofs, r"bit_or_lt256 x y hx hy = grind\n")

    def test_reference_eval_nested_case(self):
        pre = deep_compound_20()
        self.assertEqual(eval_project(pre, [(5, 1, 2, 3)]), [[2]])
        self.assertEqual(eval_project(pre, [(1, 5, 1, 0)]), [[15]])

    def test_leaf_over_stays_abbrev_so_zero_ovf_matches(self):
        specs = generate_specs(compound_plus_literal())
        self.assertRegex(specs, r"abbrev pub e\d+_over : .*?\n\S+ .* = ⊥")
        proofs = _simd_proofs(compound_plus_literal())
        self.assertIn("zero_ovf", proofs)


class F078BoolSimdGlueTests(unittest.TestCase):
    CASES = (
        bool_and(),
        bool_or(),
        bool_not(),
        bool_and_gt_zero(),
        bool_and(OverflowMode.LEGACY),
        bool_or(OverflowMode.LEGACY),
        bool_not(OverflowMode.LEGACY),
        bool_and_gt_zero(OverflowMode.LEGACY),
    )

    def test_bool_column_bits_use_crate_result(self):
        for pre in self.CASES:
            proofs = _simd_proofs(pre)
            self.assertRegex(
                proofs,
                r"tile_bit known\.in_\d+_bits\.result",
                pre.canonical()[:80],
            )
            self.assertNotRegex(
                proofs,
                r"tile_bit known\.in_\d+_bits \d",
                pre.canonical()[:80],
            )
            self.assertIn("load_bool-in_0_b0", proofs, pre.canonical()[:80])
            self.assertIn("load_bool-in_0_b7", proofs, pre.canonical()[:80])
            self.assertNotIn("known.load_bool-in_0.ensures", proofs)
            self.assertNotIn("known.load_bool-in_0.result", proofs)
            self.assertNotIn("known.args.in_0_valid.range", proofs)
            self.assertNotIn("known.args.in_0_bits.range", proofs)
            self.assertTrue(can_lower_project(pre), pre.canonical()[:80])
            self.assertTrue(uses_simd(pre, SIMD_VARIANT), pre.canonical()[:80])

    def test_bool_arg_range_is_ranges_args_not_dot_range(self):
        for pre in (bool_and(), bool_or(), bool_and_gt_zero()):
            proofs = _simd_proofs(pre)
            self.assertIn(
                "known.ranges.in_0_valid", proofs, pre.canonical()[:80]
            )
            self.assertNotIn(
                "known.ranges.args.in_0_valid", proofs, pre.canonical()[:80]
            )
            self.assertNotIn("known.args.in_0_valid.range", proofs)

    def test_bool_reference_eval(self):
        self.assertEqual(eval_project(bool_and(), [(True, True)]), [[True]])
        self.assertEqual(eval_project(bool_and(), [(True, False)]), [[False]])
        self.assertEqual(eval_project(bool_and(), [(None, True)]), [[None]])
        self.assertEqual(eval_project(bool_or(), [(False, True)]), [[True]])
        self.assertEqual(eval_project(bool_not(), [(True,)]), [[False]])
        self.assertEqual(eval_project(bool_not(), [(None,)]), [[None]])
        self.assertEqual(eval_project(bool_and_gt_zero(), [(True, 1)]), [[True]])
        self.assertEqual(eval_project(bool_and_gt_zero(), [(True, -1)]), [[False]])
        self.assertEqual(eval_project(bool_and_gt_zero(), [(False, 1)]), [[False]])


class F079IsNullSimdDepTests(unittest.TestCase):
    CASES = (
        select_is_null(),
        select_is_not_null(),
        select_is_null(OverflowMode.LEGACY),
        select_is_not_null(OverflowMode.LEGACY),
    )

    def test_isnull_proofs_pull_simd_lib_without_rust_call(self):
        for pre in self.CASES:
            src = generate_program(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)
            proofs = _simd_proofs(pre)
            self.assertNotIn("rattle_simd_lib::", src, pre.canonical()[:80])
            self.assertIn("from Rattle.rattle_simd_lib.specs use", proofs, pre.canonical()[:80])
            self.assertFalse(needs_simd_lib(src), pre.canonical()[:80])
            self.assertTrue(needs_simd_lib(src, proofs), pre.canonical()[:80])
            self.assertTrue(can_lower_project(pre), pre.canonical()[:80])
            self.assertTrue(uses_simd(pre, SIMD_VARIANT), pre.canonical()[:80])

    def test_isnull_val_uses_bit_not8_not_wrapped_fits(self):
        proofs = _simd_proofs(select_is_null())
        tile = proofs.split("pub eval_tile8-returns", 1)[1]
        self.assertIn("bit_not8_law", tile)
        self.assertIn("_isnull.is", tile)
        self.assertNotIn("wrapped_fits32", tile)
        self.assertNotIn("wrapped_fits64", tile)
        self.assertNotIn("fits32_yes", tile)
        self.assertNotIn("zero_lane", tile)
        self.assertIn("known.if-blen-lt12.is", proofs)
        self.assertNotIn("known.if-bytes.len-lt12.is", proofs)

    def test_isnull_reference_eval(self):
        self.assertEqual(eval_project(select_is_null(), [(None,)]), [[True]])
        self.assertEqual(eval_project(select_is_null(), [(1,)]), [[False]])
        self.assertEqual(eval_project(select_is_not_null(), [(None,)]), [[False]])
        self.assertEqual(eval_project(select_is_not_null(), [(1,)]), [[True]])


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for Variant E theorems")
class UnseenSqlTheoremTests(unittest.TestCase):
    def _theorem(self, pre):
        with tempfile.TemporaryDirectory() as tmp:
            ok, log, seconds = run_theorem(
                _opt(pre),
                work=Path(tmp),
                spec_project=pre,
                variant=SIMD_VARIANT,
            )
        self.assertTrue(ok, log[-2500:])
        self.assertGreater(seconds, 0.0)

    def test_f071_compound_plus_literal(self):
        self._theorem(compound_plus_literal())
        self._theorem(literal_plus_compound())

    def test_f072_ge_and_le(self):
        self._theorem(ge_then_nested_arith())
        self._theorem(le_ge_bool_compound())

    def test_f073_case_nested_arith(self):
        self._theorem(case_nested_arith_nolit())
        self._theorem(case_nested_arith_nolit(OverflowMode.LEGACY, DataType.INT32))
        self._theorem(case_nested_arith_nolit(OverflowMode.LEGACY, DataType.INT64))

    def test_f074_eight_and_ten_columns(self):
        self._theorem(n_col_sum(8))
        self._theorem(n_col_sum(10))

    def test_f075_twenty_op_compound(self):
        self._theorem(deep_compound_20())
        self._theorem(deep_compound_20(OverflowMode.LEGACY))

    def test_f070_adversarial_names(self):
        self._theorem(adversarial_column_names())

    def test_f078_bool_columns(self):
        for pre in (
            bool_and(),
            bool_or(),
            bool_not(),
            bool_and_gt_zero(),
            bool_and(OverflowMode.LEGACY),
            bool_or(OverflowMode.LEGACY),
            bool_not(OverflowMode.LEGACY),
            bool_and_gt_zero(OverflowMode.LEGACY),
        ):
            self._theorem(pre)

    def test_f079_is_null(self):
        self._theorem(select_is_null())
        self._theorem(select_is_not_null())
        self._theorem(select_is_null(OverflowMode.LEGACY))
        self._theorem(select_is_not_null(OverflowMode.LEGACY))

    def test_eval_tile8_only_mutation_is_proof_failure(self):
        pre = compound_plus_literal()
        source = _simd_source(pre)
        mutated = mutate_tile8_zero_valid(source)
        self.assertNotEqual(mutated, source)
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


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for `rattle verdict -O3`")
class UnseenSqlVerdictTests(unittest.TestCase):
    CASES = (
        ("F-071-right-lit", compound_plus_literal()),
        ("F-071-left-lit", literal_plus_compound()),
        ("F-072-ge", ge_then_nested_arith()),
        ("F-072-le-ge-bool", le_ge_bool_compound()),
        ("F-073-ansi-nolit", case_nested_arith_nolit()),
        ("F-073-legacy-i32", case_nested_arith_nolit(OverflowMode.LEGACY)),
        ("F-074-8col", n_col_sum(8)),
        ("F-074-10col", n_col_sum(10)),
        ("F-075-20op", deep_compound_20()),
        ("F-070-idents", adversarial_column_names()),
        ("F-078-and", bool_and()),
        ("F-078-or", bool_or()),
        ("F-079-isnull", select_is_null()),
        ("F-079-isnotnull", select_is_not_null()),
    )

    def test_verdict_o3_table(self):
        for tag, pre in self.CASES:
            compiled = compile_project(
                _opt(pre), proved=True, spec_project=pre, variant=SIMD_VARIANT
            )
            self.assertTrue(compiled.proved, f"{tag}: {compiled.log[-2000:]}")
            marker = compiled.binary.parent / "kernel.verdict"
            self.assertTrue(marker.is_file(), tag)
            self.assertIn("rattle verdict -O3", marker.read_text(), tag)
            dump = _objdump_symbols(compiled.binary, ("eval_tile8", "run_batch"))
            self.assertIn("run_batch", dump, tag)


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for kernel execution")
class UnseenSqlRuntimeTests(unittest.TestCase):
    def _parity(self, pre, row_builder):
        compiled = compile_project(
            _opt(pre), proved=True, spec_project=pre, variant=SIMD_VARIANT
        )
        self.assertTrue(compiled.proved, compiled.log[-2000:])
        for nrows in EDGE_NROWS:
            rows = [row_builder(i) for i in range(nrows)]
            status, _dtype, values = _run_compiled(
                compiled, _opt(pre).inputs, rows, poison=True
            )
            expect_status, expect_vals = _expect(pre, rows)
            self.assertEqual(status, expect_status, nrows)
            if status == 0:
                self.assertEqual(values, expect_vals, nrows)

    def test_f071_edge_rows(self):
        self._parity(
            compound_plus_literal(),
            lambda i: (None if i % 3 == 0 else i - 4, None if i % 5 == 0 else i + 1),
        )

    def test_f073_edge_rows(self):
        self._parity(
            case_nested_arith_nolit(),
            lambda i: (
                None if i % 3 == 0 else i - 2,
                None if i % 5 == 0 else i + 3,
                None if i % 7 == 0 else 1,
            ),
        )

    def test_f074_eight_col_edge_rows(self):
        self._parity(
            n_col_sum(8),
            lambda i: tuple(None if (i + j) % 11 == 0 else (i + j) % 50 for j in range(8)),
        )

    def test_f075_deep_edge_rows(self):
        self._parity(
            deep_compound_20(),
            lambda i: (
                None if i % 3 == 0 else i - 1,
                None if i % 5 == 0 else i + 2,
                None if i % 7 == 0 else i,
                None if i % 4 == 0 else 3 - i,
            ),
        )

    def test_boundary_overflows(self):
        pre = compound_plus_literal()
        compiled = compile_project(
            _opt(pre), proved=True, spec_project=pre, variant=SIMD_VARIANT
        )
        status, _, _ = _run_compiled(
            compiled, _opt(pre).inputs, [(INT32_MAX, 0)], poison=False
        )
        self.assertEqual(status, 1)
        status, _, values = _run_compiled(
            compiled, _opt(pre).inputs, [(INT32_MIN + 5, -1)], poison=False
        )
        self.assertEqual(status, 0)
        self.assertEqual(values, [INT32_MIN + 5])


if __name__ == "__main__":
    unittest.main()
