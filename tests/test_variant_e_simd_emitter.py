"""Variant E SIMD proof-emitter: nested CASE, literals, Kleene-OR, tile parts."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path

from rattle_core.helpers import op_count
from rattle_core.planner import using_decomposition
from rattle_spark.compile import contract_bundle, run_theorem
from rattle_spark.ir import And, Arith, CaseWhen, Compare, Or, Project, antt_int
from rattle_spark.optimize import optimize
from rattle_spark.simd_lowering import can_lower_project, uses_simd
from rattle_spark.types import DataType, Field, OverflowMode
from rattle_spark.variants import SIMD_VARIANT
from tests.kernels import (
    add_chain,
    col,
    ext04_live_condition_overflow,
    g1_case_gt100,
    lit,
    nested_case_arith,
)
from tests.test_variant_e_case_proofs import nested_bool_case, nested_int_case, triple_when_case

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

_AXIOM = re.compile(r"\b(axiom|admit|sorry)\b")
_INT_VAL_LANE_Z = re.compile(
    r"let n\w+_val :[^=]*lane_z known\.",
)


def _opt(pre: Project) -> Project:
    return optimize(pre).project


def _simd_bundle(pre: Project):
    return contract_bundle(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)


def _tile(proofs: str) -> str:
    if "pub eval_tile8-returns" not in proofs:
        return proofs
    return proofs.split("pub eval_tile8-returns", 1)[1]


def _helpers(proofs: str) -> str:
    if "pub eval_tile8_part_0-returns" not in proofs:
        return ""
    return proofs.split("pub eval_tile8-returns", 1)[0]


def _eval_tile8_fn(source: str) -> str:
    """Body of composing / monolithic `eval_tile8`, not `eval_tile8_part_i`."""
    start = source.rfind("fn eval_tile8(")
    if start < 0:
        return ""
    return source[start:]


def _gt(left, value: int):
    return Compare(DataType.BOOL, True, "gt", left, lit(value))


def _assert_variant_e(pre: Project, source: str, proofs: str) -> None:
    msg = pre.canonical()[:120]
    assert can_lower_project(pre), msg
    assert uses_simd(pre, SIMD_VARIANT), msg
    assert "fn eval_tile8(" in source, msg
    assert "pub eval_tile8-returns" in proofs, msg
    assert _AXIOM.search(proofs) is None, proofs[:500]


def five_arm_nested_case(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    """Five-WHEN outer CASE whose first arm is itself a nested CASE."""
    a, b = col("a", 0), col("b", 1)
    inner = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_gt(b, 0), lit(5)),),
        otherwise=lit(-5),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (_gt(a, 100), inner),
            (_gt(a, 50), lit(-1)),
            (_gt(a, 20), lit(2)),
            (_gt(a, 10), lit(3)),
            (_gt(a, 0), lit(4)),
        ),
        otherwise=lit(0),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def nested_case_arith_mode(
    extra_adds: int = 24,
    overflow: OverflowMode = OverflowMode.ANSI,
) -> Project:
    """Nested CASE over a long arithmetic chain, ANSI or wrapping."""
    pre = nested_case_arith(extra_adds=extra_adds)
    if overflow is OverflowMode.ANSI:
        return pre
    a = col("a", 0)
    b = col("b", 1)
    inner = a
    for _ in range(extra_adds + 1):
        inner = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=inner,
            right=b,
            overflow=overflow,
        )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                _gt(a, 0),
                CaseWhen(
                    dtype=DataType.INT32,
                    nullable=True,
                    branches=((_gt(b, 0), inner),),
                    otherwise=Arith(
                        DataType.INT32,
                        True,
                        "sub",
                        a,
                        b,
                        overflow,
                    ),
                ),
            ),
        ),
        otherwise=a,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        overflow,
    )


def ansi_add_neg_lit(dtype: DataType = DataType.INT32) -> Project:
    """ANSI `a + (-5)` so `fits_i32` / `fits_i64` see a `negsuc` literal."""
    a = col("a", 0, dtype)
    expr = Arith(
        dtype=dtype,
        nullable=True,
        op="add",
        left=a,
        right=lit(-5, dtype),
        overflow=OverflowMode.ANSI,
    )
    return Project(
        (Field("a", dtype, True),),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def ansi_sub_pos_lit(dtype: DataType = DataType.INT32) -> Project:
    """ANSI `a - 5`; `eN_val` for the literal is an `abbrev` `pos 5`."""
    a = col("a", 0, dtype)
    expr = Arith(
        dtype=dtype,
        nullable=True,
        op="sub",
        left=a,
        right=lit(5, dtype),
        overflow=OverflowMode.ANSI,
    )
    return Project(
        (Field("a", dtype, True),),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def ansi_gated_literal_arith(op: str, lit_value: int) -> Project:
    """Nested CASE whose inner THEN ends in `chain {op} lit`, so `nfi`/`yes` fire."""
    a, b = col("a", 0), col("b", 1)
    inner = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=a,
        right=b,
        overflow=OverflowMode.ANSI,
    )
    for _ in range(8):
        inner = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=inner,
            right=b,
            overflow=OverflowMode.ANSI,
        )
    inner = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op=op,
        left=inner,
        right=lit(lit_value),
        overflow=OverflowMode.ANSI,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                _gt(a, 0),
                CaseWhen(
                    dtype=DataType.INT32,
                    nullable=True,
                    branches=((_gt(b, 0), inner),),
                    otherwise=a,
                ),
            ),
        ),
        otherwise=a,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def case_column_arms() -> Project:
    """CASE whose THEN and ELSE are input columns (not SIMD lets)."""
    a, b = col("a", 0), col("b", 1)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_gt(a, 0), a),),
        otherwise=b,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def nested_bool_shared_skip_col() -> Project:
    """Two-WHEN BOOL CASE: skipped WHEN 0 uses `a`, WHEN 1's nested THEN also uses `a`."""
    a, b = col("a", 0), col("b", 1)
    inner = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((_gt(a, 10), lit(True, DataType.BOOL)),),
        otherwise=lit(False, DataType.BOOL),
    )
    expr = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=(
            (_gt(a, 100), lit(True, DataType.BOOL)),
            (_gt(b, 0), inner),
        ),
        otherwise=lit(False, DataType.BOOL),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def kleene_or_chain(ops: int) -> Project:
    """Left-associated Kleene-OR of nullable booleans."""
    a = col("a", 0, DataType.BOOL)
    b = col("b", 1, DataType.BOOL)
    expr = a
    for index in range(ops):
        expr = Or(
            DataType.BOOL,
            True,
            expr,
            b if index % 2 == 0 else a,
        )
    return Project(
        (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def gated_case_inside_compare() -> Project:
    """AND-gated INT CASE used as the left child of Compare."""
    a, b = col("a", 0), col("b", 1)
    inner = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_gt(b, 0), a),),
        otherwise=b,
    )
    cmp = Compare(DataType.BOOL, True, "gt", inner, lit(0))
    expr = And(
        DataType.BOOL,
        True,
        _gt(a, 0),
        cmp,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def bool_case_inside_kleene_or() -> Project:
    """BOOL CASE used as an operand of Kleene-OR."""
    a, b = col("a", 0), col("b", 1)
    cond = Compare(DataType.BOOL, True, "gt", a, lit(0))
    then = Compare(DataType.BOOL, True, "gt", b, lit(1))
    otherwise = Compare(DataType.BOOL, True, "lt", a, lit(5))
    inner = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((cond, then),),
        otherwise=otherwise,
    )
    expr = Or(
        DataType.BOOL,
        True,
        inner,
        Compare(DataType.BOOL, True, "eq", b, lit(0)),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def bool_nested_or_case() -> Project:
    """BOOL nested CASE whose predicates are Kleene-OR."""
    a, b = col("a", 0), col("b", 1)
    pred_inner = Or(
        DataType.BOOL,
        True,
        _gt(b, 0),
        _gt(a, 10),
    )
    inner = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((pred_inner, lit(True, DataType.BOOL)),),
        otherwise=lit(False, DataType.BOOL),
    )
    pred_outer = Or(
        DataType.BOOL,
        True,
        _gt(a, 0),
        And(DataType.BOOL, True, _gt(b, -1), _gt(a, -10)),
    )
    expr = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((pred_outer, inner),),
        otherwise=lit(False, DataType.BOOL),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


class NestedIntCaseLaneFramingTests(unittest.TestCase):
    """Nested CASE helpers conclude `tile_lane`; parent goals after `v_select` are `lane_z`."""

    def test_nested_int_val_lemmas_use_tile_lane_not_lane_z(self):
        pre = nested_int_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertRegex(tile, r"let n\d+_val :(?:(?!=).)*tile_lane ", re.DOTALL)
        self.assertIsNone(_INT_VAL_LANE_Z.search(tile), tile[:2000])
        self.assertRegex(
            tile,
            r"sym \(tile_lane_z known\.borrow-v_select_i32-\d+\.new k\)",
        )

    def test_five_arm_nested_case_bridges_tile_lane(self):
        for overflow in (OverflowMode.ANSI, OverflowMode.LEGACY):
            with self.subTest(overflow=overflow.semantic_name):
                pre = five_arm_nested_case(overflow)
                source, _specs, proofs, _inv = _simd_bundle(pre)
                _assert_variant_e(pre, source, proofs)
                tile = _tile(proofs)
                self.assertIsNone(_INT_VAL_LANE_Z.search(tile), tile[:2000])
                self.assertRegex(
                    tile,
                    r"n\d+_val_eq, sym \(tile_lane_z known\.borrow-v_select_i32-\d+\.new k\)",
                )
                self.assertIn("tile_lane_z", tile)

    def test_deep_nested_case_helpers_keep_tile_lane_framing(self):
        pre = nested_case_arith_mode(extra_adds=24, overflow=OverflowMode.ANSI)
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 20)
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("fn eval_tile8_part_0(", source)
        body = proofs
        self.assertIsNone(_INT_VAL_LANE_Z.search(body), body[:2500])
        self.assertIn("tile_lane_z", body)
        self.assertIn("eval_tile8_part_0_post", specs)

    def test_case_column_arm_uses_args_now_not_in_n_result(self):
        for pre in (
            case_column_arms(),
            g1_case_gt100(),
            ext04_live_condition_overflow(),
        ):
            with self.subTest(canonical=pre.canonical()[:80]):
                source, _specs, proofs, _inv = _simd_bundle(pre)
                _assert_variant_e(pre, source, proofs)
                tile = _tile(proofs)
                self.assertRegex(tile, r"tile_lane_z known\.args\.in_\d+\.now")
                self.assertNotRegex(proofs, r"tile_lane_z known\.in_\d+\.result")
        tile = _tile(_simd_bundle(case_column_arms())[2])
        self.assertRegex(tile, r"tile_lane_z known\.args\.in_0\.now")
        self.assertRegex(tile, r"tile_lane_z known\.args\.in_1\.now")


class AnsiNegsucLiteralTests(unittest.TestCase):
    """Negative INT literals rewrite as `negsuc`, never `sym rv_hit` against `pos`."""

    def test_ansi_add_neg_lit_i32_uses_negsuc_not_sym_hit(self):
        pre = ansi_add_neg_lit(DataType.INT32)
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIn(antt_int(-5), tile)
        self.assertIn("negsuc 4", specs)
        self.assertIn("fits_i32", tile)
        self.assertRegex(tile, r"let n\d+_val : \(e\d+_val .* ≡ negsuc 4")
        self.assertNotRegex(tile, r"rw \(sym rv_hit\)")
        self.assertNotRegex(tile, r"rw \(sym lv_hit\)")
        self.assertIn("lit8 (negsuc 4) k hk", tile)
        self.assertIn("fits_i32 ((e1_val", tile)

    def test_ansi_add_neg_lit_i64_uses_negsuc(self):
        pre = ansi_add_neg_lit(DataType.INT64)
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIn("negsuc 4", tile)
        self.assertIn("fits_i64", tile)
        self.assertNotRegex(tile, r"rw \(sym rv_hit\)")
        self.assertNotRegex(tile, r"rw \(sym lv_hit\)")
        self.assertIn("(-5i64)", source)

    def test_nested_case_negative_literals_rewrite_with_rv_hit(self):
        tile = _tile(_simd_bundle(nested_int_case())[2])
        self.assertIn("lit8 (negsuc 4) k hk", tile)
        self.assertRegex(tile, r"(?<!sym )rv_hit")
        self.assertNotRegex(tile, r"sym rv_hit")
        self.assertNotRegex(tile, r"sym lv_hit")

    def test_ansi_sub_and_add_neg_omit_literal_rv_hit_in_fits(self):
        gated = (
            ansi_gated_literal_arith("sub", 5),
            ansi_gated_literal_arith("add", -5),
        )
        for pre in (
            ansi_sub_pos_lit(),
            ansi_add_neg_lit(),
            ansi_add_neg_lit(DataType.INT64),
            *gated,
        ):
            with self.subTest(canonical=pre.canonical()[:80]):
                tile = _tile(_simd_bundle(pre)[2])
                self.assertNotRegex(
                    tile,
                    r"let nfi : fits_i(?:32|64)[\s\S]{0,800}?rw \(rv_hit\)",
                )
                self.assertNotRegex(
                    tile,
                    r"let nfi : fits_i(?:32|64)[\s\S]{0,800}?rw \(lv_hit\)",
                )
                self.assertNotRegex(
                    tile,
                    r"let yes : fits_i(?:32|64)[\s\S]{0,800}?rw \(rv_hit\)",
                )
                self.assertNotRegex(
                    tile,
                    r"let yes : fits_i(?:32|64)[\s\S]{0,800}?rw \(lv_hit\)",
                )
        for pre, lit_enc in (
            (gated[0], "pos 5"),
            (gated[1], "negsuc 4"),
        ):
            with self.subTest(gated=lit_enc):
                tile = _tile(_simd_bundle(pre)[2])
                self.assertIn("let nfi : fits_i32", tile)
                self.assertRegex(
                    tile,
                    rf"let nfi : fits_i32[\s\S]{{0,800}}?rw \(sym lv_hit\) \(grind only \([^)]*lit8 \({re.escape(lit_enc)}\)",
                )
                self.assertNotIn("rw (rv_hit)", tile)


class NestedCaseBranchRewriteTests(unittest.TestCase):
    """CASE branch `rw` lists only name endpoints that still occur in the goal."""

    def test_int_case_keeps_bit_at_eq_with_v_select(self):
        tile = _tile(_simd_bundle(nested_int_case())[2])
        self.assertIn("unfold v_select_post", tile)
        self.assertRegex(tile, r"rw \([^)]*bit_at_eq _ k")

    def test_bool_case_omits_bit_at_eq(self):
        tile = _tile(_simd_bundle(nested_bool_case())[2])
        self.assertNotIn("unfold v_select_post", tile)
        self.assertNotRegex(
            tile,
            r"rw \(hbits\d+_\d+(?:, hbits\d+_\d+)*, bit_at_eq _ k",
        )

    def test_deep_nested_case_rw_has_no_leading_comma(self):
        for overflow, extra in (
            (OverflowMode.ANSI, 24),
            (OverflowMode.LEGACY, 24),
        ):
            with self.subTest(overflow=overflow.semantic_name):
                pre = nested_case_arith_mode(extra_adds=extra, overflow=overflow)
                proofs = _simd_bundle(pre)[2]
                self.assertNotIn("rw [,", proofs)
                self.assertNotIn("rw (,", proofs)
                self.assertIsNone(re.search(r"rw\s*[\[(]\s*,", proofs))

    def test_multi_arm_taken_rewrites_keep_prior_false_facts(self):
        tile = _tile(_simd_bundle(triple_when_case())[2])
        self.assertRegex(tile, r"rw \([^)]*nv0_sk")
        self.assertGreaterEqual(tile.count("vtkhit"), 2)

    def test_nested_case_skip_facts_use_cond_false_not_bare_rw(self):
        for pre, val_kind in (
            (nested_int_case(), "z"),
            (nested_bool_case(), "b"),
            (nested_bool_shared_skip_col(), "b"),
        ):
            with self.subTest(canonical=pre.canonical()[:80]):
                source, _specs, proofs, _inv = _simd_bundle(pre)
                _assert_variant_e(pre, source, proofs)
                tile = _tile(proofs)
                self.assertRegex(proofs, r"cond_false_z : \(b : Bool\) \(t e : ℤ\)")
                self.assertRegex(proofs, r"cond_false_b : \(b : Bool\) \(t e : Bool\)")
                self.assertRegex(proofs, r"cond_true_z : \(b : Bool\) \(t e : ℤ\)")
                self.assertRegex(proofs, r"cond_true_b : \(b : Bool\) \(t e : Bool\)")
                self.assertNotRegex(
                    proofs,
                    r"cond_(?:false|true)_[zb] :[\s\S]{0,80}?unfolding cond",
                )
                self.assertRegex(tile, r"let nv0_sk :")
                self.assertRegex(tile, rf"cond_false_{val_kind} _ _ _ nv0_sk")
                self.assertRegex(tile, r"cond_false_b _ _ _ nv0_sk")
                self.assertRegex(tile, rf"cond_true_{val_kind} _ _ _ vtkhit")
                self.assertRegex(tile, r"cond_true_b _ _ _ vtkhit")
                self.assertNotRegex(
                    tile,
                    r"rw \((?:[^()]|\([^()]*\))*(?<!_ )nv\d+_sk\b",
                )
                self.assertNotRegex(
                    tile,
                    r"rw \((?:[^()]|\([^()]*\))*(?<!_ )vtkhit\d+\b",
                )


class BoolNestedCaseBitFramingTests(unittest.TestCase):
    """BOOL nested CASE lemmas stay on `tile_bit`; `test_bit` is the crate bit."""

    def test_bool_nested_val_lemmas_use_tile_bit(self):
        pre = nested_bool_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertRegex(tile, r"let n\d+_val :(?:(?!=\n).)*tile_bit ", re.DOTALL)
        conclusions = re.findall(
            r"let n\d+_val :[^=\n]*(?:→[^=\n]*)?=\s*\n",
            tile,
        )
        for decl in conclusions:
            if "tile_bit" in decl:
                self.assertNotRegex(
                    decl.rsplit("→", 1)[-1],
                    r"^ \(test_bit ",
                    decl,
                )
        self.assertIn("tile_bit_eq :", proofs)

    def test_bool_nested_or_case_hbL_is_tile_bit(self):
        pre = bool_nested_or_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertRegex(tile, r"let hbL : tile_bit ")
        self.assertNotRegex(tile, r"let hbL : test_bit ")
        self.assertIn("tile_bit_eq _ k", tile)

    def test_bool_case_inside_kleene_or_unfolds_child_case(self):
        pre = bool_case_inside_kleene_or()
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("v_kleene_or_post", proofs)
        self.assertRegex(proofs, r"unfold e\d+_b0_null")
        self.assertRegex(proofs, r"unfold e\d+_b0_val")
        self.assertRegex(
            proofs,
            r"grind_qf only \(n\d+_valid [^)]*tile_bit_eq _ k\)",
        )
        self.assertRegex(
            proofs,
            r"grind_qf only \(n\d+_val nlefts hvbit, hvbit, hbit, n\d+_valid nlefts, hvskip, tile_bit_eq _ k\)",
        )
        self.assertIn("kleene_or_val", proofs)
        self.assertIn("kleene_or_valid", proofs)
        self.assertNotIn("axiom", proofs)

    def test_gated_case_inside_compare_passes_hactive(self):
        pre = gated_case_inside_compare()
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("v_kleene_and_post", proofs)
        self.assertRegex(
            proofs,
            r"let n\d+_valid :\s*\(¬ e\d+_b0_over[\s\S]*?\) → "
            r"\(test_bit known\.s\d+_and_live\.result k ≡ true\) →",
        )
        self.assertRegex(
            proofs,
            r"grind_qf only \(n\d+_valid nlefts hactive",
        )
        self.assertRegex(
            proofs,
            r"absurd \(grind only \([^)]*zero-test_bit k",
        )
        self.assertRegex(
            proofs,
            r"absurd \(grind only \([^)]*known\.s\d+_else\.is",
        )
        self.assertNotIn("axiom", proofs)

    def test_theorem_does_not_unfold_tile_bit_globally(self):
        proofs = _simd_bundle(nested_bool_case())[2]
        header = proofs.split("eval_tile8-returns known", 1)[0]
        unfold = [line for line in header.splitlines() if line.startswith("unfolding ")]
        self.assertTrue(unfold, header[-800:])
        last = unfold[-1]
        self.assertNotRegex(last, r"(?<![\w-])tile_bit(?!_eq)")
        self.assertNotRegex(last, r"(?<![\w-])bit_at(?!_eq)")


class NullableAnsiArithRwTests(unittest.TestCase):
    """Nullable ANSI chains peel with `sym (test_bit-bit_and)` then the live crate.

    AnTT `rw (e1, e2) h` applies ``e2`` first. The live crate rewrite must be
    the last tuple element so `sym (test_bit-bit_and)` still sees `bit_and`.
    """

    def test_monolithic_chain_live_and_uses_sym_peel(self):
        pre = add_chain(10)
        with using_decomposition("A"):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertNotIn("fn eval_tile8_part_0(", source)
        self.assertRegex(
            proofs,
            r"rw \(sym \(test_bit-bit_and .+\), sym known\.s\d+_live\.is\)",
        )
        self.assertNotRegex(
            proofs,
            r"rw \(sym known\.s\d+_live\.is, test_bit-bit_and ",
        )
        self.assertIn("e0_over", specs)
        self.assertIn("pub eval_tile8-returns", proofs)


class AnsiCaseOverUnfoldTests(unittest.TestCase):
    """ANSI CASE overflow `inl`/`inr` open the unfoldable `eN_b0_over` coproduct."""

    def test_nested_int_case_unfolds_b0_over(self):
        source, specs, proofs, _inv = _simd_bundle(nested_int_case())
        _assert_variant_e(nested_int_case(), source, proofs)
        self.assertRegex(specs, r"unfoldable pub e\d+_b0_over ")
        tile = _tile(proofs)
        self.assertRegex(tile, r"unfold e\d+_b0_over")
        header = proofs.split("eval_tile8-returns known", 1)[0]
        self.assertRegex(header, r"e\d+_b0_over")

    def test_case_inside_helper_still_unfolds_b0_over(self):
        pre = nested_case_arith_mode(extra_adds=24)
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("fn eval_tile8_part_0(", source)
        self.assertRegex(specs, r"unfoldable pub e\d+_b0_over ")
        self.assertRegex(proofs, r"unfold e\d+_b0_over")
        for chunk in re.split(r"pub eval_tile8(?:_part_\d+)?-returns", proofs):
            if "λ k hk" not in chunk:
                continue
            if "_b0_over" in chunk or "CaseWhen" in type(pre.outputs[0][1]).__name__:
                pass
        self.assertRegex(proofs, r"unfolding [^\n]*_b0_over")


class KleeneOrDecomposedBitsTests(unittest.TestCase):
    """Kleene-OR wrap crates (`_bits`) match helper / `eval_tile8` posts under A and F."""

    def test_monolithic_kleene_or_bridges_wrap_crate(self):
        pre = kleene_or_chain(8)
        with using_decomposition("A"):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertNotIn("fn eval_tile8_part_0(", source)
        tile = _tile(proofs)
        self.assertRegex(tile, r"let n0_val_out :")
        self.assertRegex(tile, r"tile_bit known\.s\d+_bits\.result k ≡ \(e0_val ")
        self.assertRegex(tile, r"let masked = n0_val_out nover hvt")
        self.assertRegex(
            tile,
            r"let n0_val :[^=]*tile_bit known\.v_kleene_or-[^.]+\.result\.0 k ≡ \(e0_val ",
        )
        self.assertIn("v_kleene_or_post", proofs)
        self.assertRegex(
            proofs,
            r"rw \(sym \(test_bit-bit_and .+\)\) live_peel",
        )
        self.assertRegex(
            proofs,
            r"rw \(sym \(test_bit-bit_and .+\)\) off_peel",
        )

    def test_strategy_f_kleene_or_helpers_return_wrap_bits(self):
        pre = kleene_or_chain(50)
        self.assertGreaterEqual(op_count(pre.outputs[0][1]), 50)
        with using_decomposition("F", chunk_size=12):
            source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("fn eval_tile8_part_0(", source)
        self.assertIn("eval_tile8_part_0_post", specs)
        helpers = _helpers(proofs)
        self.assertIn("_val_out", helpers)
        self.assertRegex(helpers, r"\(n\d+_ovf(?:_out)?, n\d+_val_out, n\d+_valid\)")
        self.assertRegex(
            helpers,
            r"tile_bit known\.s\d+_bits\.result k ≡ \(e\d+_val ",
        )
        self.assertNotRegex(
            helpers,
            r"let n\d+_val_out :[^=]*tile_bit known\.v_kleene_or",
        )
        tile = _tile(proofs)
        self.assertRegex(tile, r"let n0_val_out :")
        self.assertRegex(tile, r"tile_bit known\.s\d+_bits\.result k ≡ \(e0_val ")
        # Composing eval_tile8_post is (out_bits, out_valid, out_ovf) on a
        # (valid, bits, ovf) return, so valid is result.0.
        self.assertRegex(
            _eval_tile8_fn(source),
            r"ensures \{ specs\.eval_tile8_post [^}]*result\.1 result\.0 result\.2",
        )
        self.assertRegex(
            source,
            r"fn eval_tile8_part_0\([^)]*\)[^{]*ensures \{ specs\.eval_tile8_part_0_post [^}]*result\.0 result\.1 result\.2",
        )
        # Nested-helper overflow wrap crate (`sN_ret_ovf`) is what the helper
        # post's out_ovf names; n*_ovf_out rewrites the inner result.2 onto it.
        if re.search(r"let s\d+_ret_ovf = ", source):
            self.assertRegex(helpers, r"let n\d+_ovf_out :")
            self.assertRegex(
                helpers,
                r"test_bit known\.s\d+_ret_ovf\.result k ≡ true",
            )
            self.assertRegex(
                helpers,
                r"\(n\d+_ovf_out, n\d+_val_out, n\d+_valid\)",
            )
            # `grind_qf` is quantifier-free and cannot instantiate
            # `test_bit-bit_or _ _ k`; `rw` does, as on `n*_val_out`.
            self.assertRegex(
                proofs,
                r"rw \(known\.s\d+_ret_ovf\.is, test_bit-bit_or _ _ k, "
                r"zero-test_bit k\) \(grind_qf only \(hk\)\)",
            )
            self.assertNotRegex(
                proofs,
                r"grind_qf only \(known\.s\d+_ret_ovf\.is, test_bit-bit_or",
            )
            # wrap_bit is inner ≡ wrap; the n*_ovf_out goal names the wrap
            # crate, so rewrite with the reversed path.
            self.assertRegex(proofs, r"rw \(sym wrap_bit\) n\d+_ovf")
            self.assertNotRegex(proofs, r"rw wrap_bit n\d+_ovf")
        # Overflow hit projects e0_over from n0_ovf instead of grinding
        # the Kleene-OR spec (`e1_over`, `e5_null`, …) under `only`.
        self.assertRegex(
            tile,
            r"inl hit ↦ inl \(\s*elim n0_ovf(?:_out)? \[",
        )
        self.assertNotRegex(
            tile,
            r"inl hit ↦ inl \([^)]*grind only \(hit,",
        )

    def test_strategy_d_kleene_or_also_bridges_wrap_crate(self):
        pre = kleene_or_chain(50)
        with using_decomposition("D", chunk_size=12):
            source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIn("fn eval_tile8_part_0(", source)
        self.assertIn("_val_out", proofs)
        self.assertRegex(proofs, r"tile_bit known\.s\d+_bits\.result k")


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for Variant E theorems")
class VariantESimdEmitterTheoremTests(unittest.TestCase):
    def _theorem(self, pre: Project, strategy: str = "A", chunk_size: int = 12) -> None:
        with tempfile.TemporaryDirectory() as tmp, using_decomposition(
            strategy, chunk_size=chunk_size
        ):
            ok, log, seconds = run_theorem(
                _opt(pre),
                work=Path(tmp),
                spec_project=pre,
                variant=SIMD_VARIANT,
            )
        self.assertTrue(ok, log[-2500:])
        self.assertGreater(seconds, 0.0)

    def test_five_arm_nested_case(self):
        self._theorem(five_arm_nested_case())

    def test_ansi_add_neg_lit(self):
        self._theorem(ansi_add_neg_lit())

    def test_bool_nested_or_case(self):
        self._theorem(bool_nested_or_case())

    def test_kleene_or_chain_monolithic(self):
        self._theorem(kleene_or_chain(8), strategy="A")

    def test_kleene_or_chain_strategy_f(self):
        self._theorem(kleene_or_chain(50), strategy="F")

    def test_bool_case_inside_kleene_or(self):
        self._theorem(bool_case_inside_kleene_or())

    def test_gated_case_inside_compare(self):
        self._theorem(gated_case_inside_compare())

    def test_nullable_ansi_chain_monolithic(self):
        self._theorem(add_chain(10), strategy="A")


if __name__ == "__main__":
    unittest.main()
