"""Variant E SIMD CASE proof-emitter regressions (nested CASE, negsuc, taken)."""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path

from rattle_core.simd_lowering import _cond_fact_rw, _csv
from rattle_spark.compile import contract_bundle, run_theorem
from rattle_spark.ir import (
    And,
    CaseWhen,
    Compare,
    IsNull,
    Literal,
    Or,
    Project,
    antt_int,
)
from rattle_spark.optimize import optimize
from rattle_spark.simd_lowering import can_lower_project, uses_simd
from rattle_spark.types import DataType, Field, OverflowMode
from rattle_spark.variants import KernelVariant, SIMD_VARIANT
from tests.kernels import col, g1_case_gt100, lit, milestone_case, nested_case_arith

RATTLE = bool(
    os.environ.get("RATTLE_HOME")
    or os.environ.get("RATTLE_PROOF_EXECROOT")
    or os.environ.get("RATTLE_ROOT")
    or (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
)

_LEADING_COMMA_RW = re.compile(r"rw\s*[\[(]\s*,")
_BARE_OVER = re.compile(r"(?<![.\w])_over\b")
_BARE_B0_OVER = re.compile(r"(?<![.\w])_b0_over\b")
_ELIM_HL = re.compile(r"\belim\s+hl\b")
_HL_BOTTOM = re.compile(r"inl hl\s*↦\s*elim hl")
_TAKEN_FALSE_GRIND = re.compile(
    r"let \w+ : test_bit known\.(\w+_taken)\.result k ≡ false =\s*"
    r"rw \(known\.\1\.is, test_bit-bit_or _ _ k\)\s*"
    r"\(grind_qf only \(([^)]+)\)\)",
)
_RV_HIT = re.compile(
    r"let rv_hit = n(\w+)_val in[\s\S]{0,400}?lit8 \((pos \d+|negsuc \d+)\) k hk"
)
_LEAF_VAL_EQ = re.compile(
    r"let n(\d+)_val : \(e\1_val .* ≡ (pos \d+|negsuc \d+) ="
)


def _opt(pre):
    return optimize(pre).project


def _simd_bundle(pre):
    return contract_bundle(_opt(pre), spec_project=pre, variant=SIMD_VARIANT)


def _tile(proofs: str) -> str:
    return proofs.split("pub eval_tile8-returns", 1)[1]


def _gt(left, value: int):
    return Compare(DataType.BOOL, True, "gt", left, lit(value))


def _lt(left, value: int):
    return Compare(DataType.BOOL, True, "lt", left, lit(value))


def nested_int_case() -> Project:
    """Int-valued nested CASE with positive and negative literals."""
    a, b = col("a", 0), col("b", 1)
    inner_then = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_gt(b, 0), lit(5)),),
        otherwise=lit(-5),
    )
    inner_else = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_lt(a, 0), lit(-1)),),
        otherwise=lit(0),
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((_gt(a, 0), inner_then),),
        otherwise=inner_else,
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def nested_bool_case() -> Project:
    """Boolean nested CASE (bit-ops, not v_select)."""
    a, b = col("a", 0), col("b", 1)
    inner = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((_gt(b, 0), lit(True, DataType.BOOL)),),
        otherwise=lit(False, DataType.BOOL),
    )
    expr = CaseWhen(
        dtype=DataType.BOOL,
        nullable=True,
        branches=((_gt(a, 0), inner),),
        otherwise=lit(False, DataType.BOOL),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def triple_when_case() -> Project:
    """Three WHEN branches so `_taken` is a nested bit-or."""
    a = col("a", 0)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (_gt(a, 100), lit(5)),
            (_gt(a, 50), lit(-5)),
            (_gt(a, 0), lit(1)),
        ),
        otherwise=lit(0),
    )
    return Project(
        (Field("a", DataType.INT32, True),),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def nullable_pred_no_else_case() -> Project:
    """Nullable predicates, including a CASE with no ELSE (NULL default)."""
    a, b = col("a", 0), col("b", 1)
    null_a = IsNull(DataType.BOOL, False, a)
    null_b = IsNull(DataType.BOOL, False, b)
    either = Or(DataType.BOOL, True, null_a, null_b)
    both = And(DataType.BOOL, True, null_a, null_b)
    inner = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((both, lit(-5)),),
        otherwise=None,
    )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=((either, inner), (null_a, lit(5))),
        otherwise=lit(0),
    )
    return Project(
        (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        (("result", expr),),
        OverflowMode.ANSI,
    )


def _assert_variant_e(pre, source: str, proofs: str) -> None:
    self_msg = pre.canonical()[:120]
    assert can_lower_project(pre), self_msg
    assert uses_simd(pre, SIMD_VARIANT), self_msg
    assert "fn eval_tile8(" in source, self_msg
    assert "pub eval_tile8-returns" in proofs, self_msg
    assert "axiom" not in proofs, self_msg
    assert "admit" not in proofs, self_msg
    assert "sorry" not in proofs, self_msg


class CsvHelperTests(unittest.TestCase):
    def test_drops_empty_entries(self):
        self.assertEqual(_csv("", "bit_at_eq _ k", "", "tv0"), "bit_at_eq _ k, tv0")
        self.assertEqual(_csv(*reversed([])), "")
        self.assertEqual(_csv("h1 k hk, ", "bit_at_eq _ k"), "h1 k hk, bit_at_eq _ k")

    def test_cond_fact_rw_uses_wildcard_lemma_apps(self):
        self.assertEqual(_cond_fact_rw("z", False, "nv0_sk"), "cond_false_z _ _ _ nv0_sk")
        self.assertEqual(_cond_fact_rw("b", True, "vtkhit1"), "cond_true_b _ _ _ vtkhit1")
        self.assertEqual(
            _csv(_cond_fact_rw("b", False, "nv0_sk"), _cond_fact_rw("b", True, "vtkhit1")),
            "cond_false_b _ _ _ nv0_sk, cond_true_b _ _ _ vtkhit1",
        )

    def test_antt_int_encodes_sign(self):
        self.assertEqual(antt_int(5), "pos 5")
        self.assertEqual(antt_int(-5), "negsuc 4")
        self.assertEqual(antt_int(0), "pos 0")
        self.assertEqual(antt_int(-1), "negsuc 0")


class NestedCaseProofTests(unittest.TestCase):
    def test_nested_int_case_does_not_elim_hl_against_bottom(self):
        pre = nested_int_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIsNone(_ELIM_HL.search(tile), tile[:1500])
        self.assertIsNone(_HL_BOTTOM.search(tile), tile[:1500])
        self.assertNotIn("elim hl [ ]", proofs)
        self.assertIn("_take", source)
        self.assertIn("eval_tile8", source)

    def test_nested_bool_case_does_not_elim_hl_against_bottom(self):
        pre = nested_bool_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIsNone(_ELIM_HL.search(tile), tile[:1500])
        self.assertIsNone(_HL_BOTTOM.search(tile), tile[:1500])
        self.assertGreaterEqual(source.count("_take"), 1)

    def test_deep_nested_arith_case_has_no_empty_hl_elim(self):
        pre = nested_case_arith(extra_adds=0)
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertIsNone(_ELIM_HL.search(proofs))
        self.assertIsNone(_HL_BOTTOM.search(proofs))


class NegsucImportTests(unittest.TestCase):
    def test_negative_literals_import_negsuc_in_variant_e(self):
        for pre in (nested_int_case(), triple_when_case(), nullable_pred_no_else_case()):
            source, specs, proofs, _inv = _simd_bundle(pre)
            _assert_variant_e(pre, source, proofs)
            tile = _tile(proofs)
            self.assertIn("negsuc", tile, pre.canonical()[:80])
            self.assertIn("from RattleIntegers.Integer use negsuc", proofs)
            self.assertIn("negsuc", specs)
            self.assertRegex(source, r"-\d+i32")

    def test_positive_only_kernel_need_not_spell_negsuc_in_tile(self):
        pre = g1_case_gt100()
        proofs = _simd_bundle(pre)[2]
        tile = _tile(proofs)
        self.assertNotIn("negsuc", tile)


class MultiWhenTakenTests(unittest.TestCase):
    def test_three_when_taken_bit_or_only_lists_are_complete(self):
        pre = triple_when_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        self.assertGreaterEqual(source.count(" | "), 2)
        self.assertGreaterEqual(source.count("_taken"), 2)
        matches = list(_TAKEN_FALSE_GRIND.finditer(_tile(proofs)))
        self.assertGreaterEqual(len(matches), 2, _tile(proofs)[:2500])
        by_name: dict[str, list[set[str]]] = {}
        for match in matches:
            facts = {item.strip() for item in match.group(2).split(",") if item.strip()}
            by_name.setdefault(match.group(1), []).append(facts)
            self.assertIn("zero-test_bit k", facts, match.group(0))
            self.assertTrue(
                any("_taken.is" in name for name in facts),
                match.group(0),
            )
            take_false = [name for name in facts if re.fullmatch(r"n(?:v)?\d+", name)]
            self.assertTrue(take_false, match.group(0))
            max_i = max(int(re.search(r"\d+", name).group()) for name in take_false)
            if max_i >= 1:
                self.assertTrue(
                    any(re.fullmatch(r"n(?:v)?0", name) for name in take_false),
                    f"later `_taken` bit-or omitted the first WHEN take-false: {match.group(0)}",
                )
                self.assertGreaterEqual(
                    len(take_false),
                    2,
                    f"later `_taken` bit-or must keep prior take-false facts: {match.group(0)}",
                )
                self.assertGreaterEqual(
                    sum(1 for name in facts if "_taken.is" in name),
                    2,
                    match.group(0),
                )
                prior_false = [
                    name
                    for name in facts
                    if name not in take_false
                    and name != "zero-test_bit k"
                    and "test_bit-bit_or" not in name
                    and "_taken.is" not in name
                ]
                self.assertTrue(
                    prior_false or "test_bit-bit_or _ _ k" in facts,
                    "later `_taken` bit-or must pass a prior accumulated-false "
                    f"fact or `test_bit-bit_or`: {match.group(0)}",
                )
        self.assertGreaterEqual(len(by_name), 2, sorted(by_name))

    def test_g1_two_when_taken_includes_zero_test_bit(self):
        pre = g1_case_gt100()
        proofs = _simd_bundle(pre)[2]
        matches = list(_TAKEN_FALSE_GRIND.finditer(_tile(proofs)))
        self.assertTrue(matches, _tile(proofs)[:2000])
        for match in matches:
            self.assertIn("zero-test_bit k", match.group(2))


class BoolNestedRwTests(unittest.TestCase):
    def test_bool_nested_case_rw_has_no_leading_comma(self):
        pre = nested_bool_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIsNone(_LEADING_COMMA_RW.search(tile), tile)
        self.assertNotIn("rw [,", tile)
        self.assertNotIn("rw (,", tile)
        self.assertNotIn("[, ", tile)
        self.assertNotIn("(, ", tile)
        self.assertNotIn("unfold v_select_post", tile)
        self.assertIn("rw (", tile)
        # BOOL CASE val closer rewrites `_bits` before applying the child
        # `n*_val`, so `test_bit take k` is not required to occur in the goal.
        # The `_bits` lets already orient outer ≡ inner — do not `sym` them.
        self.assertRegex(tile, r"let hbits\d+_\d+ : tile_bit known\.\w+_bits\.result k ≡")
        self.assertRegex(
            tile,
            r"rw \(hbits\d+_\d+(?:, hbits\d+_\d+)*, cond_true_b _ _ _ vtkhit\d+\)",
        )
        self.assertNotRegex(
            tile,
            r"rw \(hbits\d+_\d+(?:, hbits\d+_\d+)*, bit_at_eq _ k",
        )
        self.assertNotRegex(tile, r"rw \(sym hbits")
        self.assertNotRegex(tile, r"rw \(sym ebits")
        # CASE `n0_*` are `e0_b0_*`; the BOOL miss closer converts to
        # `e0_over` / `e0_null` / `e0_val` with the CASE bridges.
        self.assertRegex(tile, r"let n_b0 : ¬ \(e0_b0_over ")
        self.assertRegex(tile, r"n_b0 \(e0_b0_of_over ")
        self.assertIn("n0_valid n_b0", tile)
        self.assertIn("n0_val_out n_b0", tile)
        self.assertRegex(
            tile,
            r"let hv : test_bit known\.\w+\.result k ≡ cond \(e0_null ",
        )
        self.assertRegex(tile, r"rw \(e0_null_b0 ")
        self.assertRegex(
            tile,
            r"let val_eq : e0_val .* ≡ e0_b0_val ",
        )
        self.assertRegex(tile, r"rw \(e0_val_b0 ")

    def test_nested_int_case_rw_has_no_leading_comma(self):
        tile = _tile(_simd_bundle(nested_int_case())[2])
        self.assertIsNone(_LEADING_COMMA_RW.search(tile), tile)
        self.assertNotIn("rw [,", tile)
        self.assertNotIn("rw (,", tile)
        # Nested CASE then-arm: `eN_val ≡ eN_b0_val` and a crate-specific
        # `tile_lane_z` (a wildcard `_` also matches input `lane_z`).
        # Leaf `lit8` closers rewrite with `rv_hit` (`eN_val ≡ pos/negsuc`);
        # `sym rv_hit` would look for the literal in a goal that still has
        # the spec name.
        self.assertRegex(
            tile,
            r"let n\d+_val_eq : e\d+_val .* ≡ e\d+_b0_val ",
        )
        self.assertRegex(
            tile,
            r"n\d+_val_eq, sym \(tile_lane_z known\.borrow-v_select_i32-\d+\.new k\)",
        )
        self.assertRegex(tile, r"(?<!sym )rv_hit")
        self.assertNotRegex(tile, r"sym rv_hit")


class HypothesisScopeTests(unittest.TestCase):
    def test_no_nNone_valid_or_bare_over_names(self):
        kernels = (
            nested_int_case(),
            nested_bool_case(),
            triple_when_case(),
            nullable_pred_no_else_case(),
            milestone_case(),
            g1_case_gt100(),
        )
        for pre in kernels:
            source, _specs, proofs, _inv = _simd_bundle(pre)
            _assert_variant_e(pre, source, proofs)
            tile = _tile(proofs)
            self.assertNotIn("nNone_valid", proofs, pre.canonical()[:80])
            self.assertNotIn("nNone_val", proofs, pre.canonical()[:80])
            self.assertNotIn("eNone_over", proofs, pre.canonical()[:80])
            self.assertIsNone(_BARE_OVER.search(tile), tile[:2000])
            self.assertIsNone(_BARE_B0_OVER.search(tile), tile[:2000])

    def test_nested_case_child_overflow_uses_b0(self):
        tile = _tile(_simd_bundle(nested_int_case())[2])
        self.assertRegex(tile, r"let vnthen\w* : ¬ e\d+_b0_over ")
        self.assertRegex(tile, r"let vnelse : ¬ e\d+_b0_over ")
        self.assertNotRegex(tile, r"let vnthen\w* : ¬ e\d+_over ")
        self.assertNotRegex(tile, r"let vnelse : ¬ e\d+_over ")

    def test_nullable_predicate_case_stays_in_scope(self):
        pre = nullable_pred_no_else_case()
        source, _specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertNotIn("nNone_valid", tile)
        self.assertIn("zero-test_bit k", tile)
        self.assertIn("_take", source)
        self.assertIn("_miss", source)
        # No-ELSE `_nl = 255 - miss`: `taken_sets` / `taken_clears` the miss
        # mask, not an earlier `_take`.
        self.assertRegex(
            tile,
            r"rw \(known\.\w+_nl\.is\) \(taken_sets known\.\w+_miss\.result",
        )
        self.assertRegex(
            tile,
            r"rw \(known\.\w+_nl\.is\) \(taken_clears known\.\w+_miss\.result",
        )
        self.assertIn("zero_lane k hk", tile)
        self.assertNotIn("grind_qf only (hvalid, zero_lane)", tile)
        # Prior WHEN spec-taken false is a local `nv0_sk` let. Child
        # `n*_val` / `n*_valid` rewrite it through `cond_false_*` so the
        # outer `cond` reduces without rewriting `not (tile_bit …)` inside
        # opaque child spec arguments. Valid closers are Bool `cond`.
        self.assertRegex(tile, r"let nv0_sk :")
        self.assertRegex(
            tile,
            r"rw \(hcv\d+_\d+(?:, hcv\d+_\d+)*, cond_false_b _ _ _ nv0_sk, cond_true_b _ _ _ vtkhit1\)",
        )
        self.assertRegex(tile, r"cond_false_z _ _ _ nv0_sk")
        self.assertRegex(tile, r"cond_true_z _ _ _ vtkhit1")
        self.assertNotRegex(
            tile,
            r"rw \(hcv\d+_\d+(?:, hcv\d+_\d+)*, nv0_sk, vtkhit1\)",
        )
        self.assertNotRegex(tile, r"rw \([^)]*vtkhit1, nv0_sk\)")
        # Nested-child closer spells the child's crate; leaf `lit8` rewrites
        # with `rv_hit` so the spec becomes the AnTT integer `lit8` proves.
        self.assertRegex(
            tile,
            r"n\d+_val_eq, sym \(tile_lane_z known\.borrow-v_select_i32-\d+\.new k\)",
        )
        self.assertRegex(tile, r"(?<!sym )rv_hit")
        self.assertNotRegex(tile, r"sym rv_hit")


class RvHitLiteralTests(unittest.TestCase):
    def test_positive_and_negative_literals_share_antt_encoding(self):
        pre = nested_int_case()
        source, specs, proofs, _inv = _simd_bundle(pre)
        _assert_variant_e(pre, source, proofs)
        tile = _tile(proofs)
        self.assertIn("lit8 (pos 5) k hk", tile)
        self.assertIn("lit8 (negsuc 4) k hk", tile)
        self.assertIn("let rv_hit = n", tile)
        self.assertNotIn("sym rv_hit", tile)
        self.assertIn("(-5i32)", source)
        self.assertIn("5i32", source)
        self.assertIn("negsuc 4", specs)
        self.assertIn("pos 5", specs)
        leaf = {idx: term for idx, term in _LEAF_VAL_EQ.findall(tile)}
        self.assertIn("pos 5", leaf.values())
        self.assertIn("negsuc 4", leaf.values())
        hits = list(_RV_HIT.finditer(tile))
        self.assertGreaterEqual(len(hits), 2, tile[:2500])
        for match in hits:
            idx, term = match.group(1), match.group(2)
            if idx in leaf:
                self.assertEqual(leaf[idx], term, match.group(0))

    def test_triple_when_rewrites_use_matching_literals(self):
        tile = _tile(_simd_bundle(triple_when_case())[2])
        self.assertIn("lit8 (pos 5) k hk", tile)
        self.assertIn("lit8 (negsuc 4) k hk", tile)
        self.assertIn("lit8 (pos 1) k hk", tile)
        self.assertRegex(tile, r"(?<!sym )rv_hit")
        self.assertNotRegex(tile, r"sym rv_hit")
        self.assertNotRegex(
            tile,
            r"rv_hit, sym \(tile_lane_z known\.",
        )


class ScalarStillEmitsNegsucTests(unittest.TestCase):
    def test_scalar_variant_a_already_imports_negsuc(self):
        proofs = contract_bundle(
            _opt(nested_int_case()),
            spec_project=nested_int_case(),
            variant=KernelVariant.A_BASELINE,
        )[2]
        self.assertNotIn("eval_tile8-returns", proofs)


@unittest.skipUnless(RATTLE, "Rattle toolchain is required for Variant E theorems")
class VariantECaseTheoremTests(unittest.TestCase):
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

    def test_nested_int_case(self):
        self._theorem(nested_int_case())

    def test_nested_bool_case(self):
        self._theorem(nested_bool_case())

    def test_triple_when_case(self):
        self._theorem(triple_when_case())

    def test_nullable_pred_no_else_case(self):
        self._theorem(nullable_pred_no_else_case())
