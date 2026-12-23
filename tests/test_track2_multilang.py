"""Track 2: experimental frontends, shared IR, and strict language semantics."""

from __future__ import annotations

import unittest

from rattle_core.codegen import generate_program
from rattle_core.errors import SemanticsError, UnsupportedLanguageFeatureError
from rattle_core.evaluate import eval_project
from rattle_core.frontends.c_frontend import compile_c, compile_c_project
from rattle_core.frontends.js_frontend import compile_js, compile_js_project
from rattle_core.frontends.native import (
    OVERFLOW,
    calculate_python_ref,
    eval_or_overflow,
    gcc_checked_i32,
    node_checked,
    node_i32_wrapping,
    node_plain_number,
    python_wrapping,
    tool_status,
)
from rattle_core.frontends.python_frontend import compile_python, compile_python_project
from rattle_core.frontends.sql_frontend import compile_sql, compile_sql_project
from rattle_core.frontends.workloads import (
    CALCULATE,
    I32_SCHEMA,
    WORKLOADS,
    compile_workload,
    projects_equivalent,
)
from rattle_core.ir import (
    Arith,
    Column,
    ir_equivalent,
    semantic_canonical,
)
from rattle_core.loc_metrics import loc_table
from rattle_core.optimize import optimize
from rattle_core.specs import generate_specs
from rattle_core.types import INT32_MAX, INT32_MIN, DataType, OverflowError_, OverflowMode
from rattle_core.variants import KernelVariant
from rattle_spark.ir import Column as SparkColumn
from rattle_spark.types import OverflowMode as SparkOverflow


TOOLS = tool_status()


class ReexportCompatTests(unittest.TestCase):
    def test_spark_ir_is_core_ir(self):
        self.assertIs(SparkColumn, Column)
        self.assertIs(SparkOverflow, OverflowMode)

    def test_checked_is_not_legacy(self):
        self.assertTrue(OverflowMode.CHECKED.traps)
        self.assertFalse(OverflowMode.CHECKED.wraps)
        self.assertTrue(OverflowMode.LEGACY.wraps)
        self.assertTrue(OverflowMode.WRAPPING.wraps)
        self.assertEqual(OverflowMode.ANSI.semantic_name, "checked")
        self.assertEqual(OverflowMode.LEGACY.semantic_name, "wrapping")


class FrontendPositiveTests(unittest.TestCase):
    def test_python_calculate_ternary(self):
        proj = compile_python_project(CALCULATE.python, width="i32")
        self.assertEqual(eval_project(proj, [(101, 50)])[0][0], 353)
        self.assertEqual(eval_project(proj, [(100, 50)])[0][0], 50)

    def test_python_if_else_return_blocks(self):
        src = """
def calculate(a: int, b: int) -> int:
    if a > 100:
        return a * 3 + b
    else:
        return a - b
"""
        proj = compile_python_project(src, width="i32")
        self.assertTrue(ir_equivalent(proj, compile_python_project(CALCULATE.python, width="i32")))

    def test_python_local_assignment(self):
        src = """
def add(a: int, b: int) -> int:
    s = a + b
    return s
"""
        proj = compile_python_project(src, width="i32")
        self.assertEqual(eval_project(proj, [(2, 3)])[0][0], 5)

    def test_python_bool_and_or_not(self):
        src = """
def flag(a: int, b: int) -> bool:
    return a > 0 and b > 0 or not (a == b)
"""
        proj = compile_python_project(src, width="i32")
        self.assertEqual(eval_project(proj, [(1, 2)])[0][0], True)
        self.assertEqual(eval_project(proj, [(0, 0)])[0][0], False)
        self.assertEqual(eval_project(proj, [(0, 1)])[0][0], True)
        self.assertEqual(eval_project(proj, [(1, 1)])[0][0], True)

    def test_python_unary_minus(self):
        src = """
def neg(a: int, b: int) -> int:
    return -a + b
"""
        proj = compile_python_project(src, width="i32")
        self.assertEqual(eval_project(proj, [(5, 1)])[0][0], -4)

    def test_python_i64_width(self):
        src = """
def add(a: int, b: int) -> int:
    return a + b
"""
        proj = compile_python_project(src, width="i64")
        self.assertEqual(proj.inputs[0].dtype, DataType.INT64)

    def test_js_i32_default_is_checked(self):
        result = compile_js("function add(a: i32, b: i32): i32 { return a + b; }")
        self.assertIs(result.overflow, OverflowMode.CHECKED)
        self.assertIs(result.semantics.overflow, OverflowMode.CHECKED)
        self.assertEqual(eval_or_overflow(result.project, (INT32_MAX, 1)), OVERFLOW)

    def test_js_function_and_arrow(self):
        fn = compile_js_project(
            "function calculate(a: i32, b: i32): i32 { return a > 100 ? a * 3 + b : a - b; }",
            overflow=OverflowMode.CHECKED,
        )
        arrow = compile_js_project(
            "(a: i32, b: i32): i32 => a > 100 ? a * 3 + b : a - b",
            overflow=OverflowMode.CHECKED,
        )
        self.assertTrue(ir_equivalent(fn, arrow))

    def test_js_if_else_and_let(self):
        src = """
function add(a: i32, b: i32): i32 {
  let s = a + b;
  return s;
}
"""
        proj = compile_js_project(src, overflow=OverflowMode.CHECKED)
        self.assertEqual(eval_project(proj, [(8, 1)])[0][0], 9)

    def test_c_if_else_and_local(self):
        src = """
int32_t add(int32_t a, int32_t b) {
  int32_t s = a + b;
  return s;
}
"""
        proj = compile_c_project(src)
        self.assertEqual(eval_project(proj, [(8, 1)])[0][0], 9)

    def test_c_int64_default_checked(self):
        src = "int64_t add(int64_t a, int64_t b) { return a + b; }"
        result = compile_c(src)
        self.assertIs(result.overflow, OverflowMode.CHECKED)
        self.assertEqual(result.project.inputs[0].dtype, DataType.INT64)

    def test_sql_select_optional(self):
        bare = compile_sql_project("a + b", I32_SCHEMA)
        sel = compile_sql_project("SELECT a + b", I32_SCHEMA)
        self.assertTrue(ir_equivalent(bare, sel))


class EquivalenceTests(unittest.TestCase):
    def test_all_workloads_share_ir(self):
        for workload in WORKLOADS:
            with self.subTest(workload.name):
                results = compile_workload(workload)
                ok, canons = projects_equivalent(results)
                self.assertTrue(ok, canons)
                langs = list(results)
                for lang in langs[1:]:
                    self.assertTrue(
                        ir_equivalent(results[langs[0]].project, results[lang].project),
                        lang,
                    )

    def test_calculate_backend_artifacts_match(self):
        results = compile_workload(CALCULATE)
        rts = {lang: generate_program(res.project) for lang, res in results.items()}
        specs = {lang: generate_specs(res.project) for lang, res in results.items()}
        simds = {
            lang: generate_program(res.project, variant=KernelVariant.E_SIMD)
            for lang, res in results.items()
        }
        # Overflow token ansi vs checked differs in fingerprints; SIMD/codegen
        # follow the IR overflow tag. Semantic-normalized IR matches, so the
        # checked vs ansi programs differ only by that tag in comments.
        py_rt = rts["python"]
        self.assertIn("checked_mul", py_rt)
        self.assertIn("checked_add", py_rt)
        self.assertIn("checked_sub", py_rt)
        self.assertIn("Fits", specs["python"])
        self.assertIn("eval_tile8", simds["python"])
        self.assertIn("rattle_simd_lib", simds["python"])
        # JS/C share CHECKED so their generated programs match Python.
        self.assertEqual(rts["python"], rts["javascript"])
        self.assertEqual(rts["python"], rts["c"])
        self.assertEqual(specs["python"], specs["javascript"])
        self.assertEqual(simds["python"], simds["c"])
        # SQL ANSI vs CHECKED: same structure after normalization.
        self.assertEqual(
            semantic_canonical(results["sql"].project),
            semantic_canonical(results["python"].project),
        )
        self.assertIn("checked_mul", rts["sql"])

    def test_optimize_preserves_calculate(self):
        proj = compile_workload(CALCULATE)["python"].project
        opt = optimize(proj).project
        for row in CALCULATE.rows:
            self.assertEqual(eval_project(proj, [row]), eval_project(opt, [row]))


class PythonRejectTests(unittest.TestCase):
    def _err(self, src, feature, cls=UnsupportedLanguageFeatureError, **kwargs):
        with self.assertRaises(cls) as ctx:
            compile_python(src, width="i32", **kwargs)
        self.assertEqual(ctx.exception.feature, feature)

    def test_division(self):
        self._err("def f(a: int, b: int) -> int:\n    return a / b", "division")

    def test_floor_division(self):
        self._err("def f(a: int, b: int) -> int:\n    return a // b", "floor-division")

    def test_modulo(self):
        self._err("def f(a: int, b: int) -> int:\n    return a % b", "modulo")

    def test_float(self):
        self._err("def f(a: int, b: int) -> int:\n    return 1.5", "float")

    def test_string(self):
        self._err("def f(a: int, b: int) -> int:\n    return 'x'", "string")

    def test_for_loop(self):
        self._err("def f(a: int, b: int) -> int:\n    for i in a:\n        return a", "loops")

    def test_while_loop(self):
        self._err("def f(a: int, b: int) -> int:\n    while True:\n        return a", "loops")

    def test_mutation_reassign(self):
        self._err("def f(a: int, b: int) -> int:\n    x = a\n    x = b\n    return x", "mutation")

    def test_mutation_param(self):
        self._err("def f(a: int, b: int) -> int:\n    a = b\n    return a", "mutation")

    def test_mutation_augassign(self):
        self._err("def f(a: int, b: int) -> int:\n    a += b\n    return a", "mutation")

    def test_call(self):
        self._err("def f(a: int, b: int) -> int:\n    return abs(a)", "calls")

    def test_untyped_param(self):
        self._err("def f(a, b: int) -> int:\n    return a", "untyped-param", SemanticsError)

    def test_none(self):
        self._err("def f(a: int, b: int) -> int:\n    return None", "dynamic-None")

    def test_chained_comparison(self):
        self._err("def f(a: int, b: int) -> bool:\n    return a < b < 3", "chained-comparison")

    def test_truthy_int(self):
        self._err("def f(a: int, b: int) -> int:\n    if a:\n        return a\n    return b", "truthy-int")

    def test_legacy_overflow(self):
        self._err(
            "def f(a: int, b: int) -> int:\n    return a + b",
            "overflow-wrapping",
            SemanticsError,
            overflow=OverflowMode.LEGACY,
        )

    def test_power(self):
        self._err("def f(a: int, b: int) -> int:\n    return a ** 2", "power")

    def test_lambda(self):
        self._err("def f(a: int, b: int) -> int:\n    return (lambda x: x)", "lambda")


class JsRejectTests(unittest.TestCase):
    def _err(self, src, feature, cls=UnsupportedLanguageFeatureError, **kwargs):
        with self.assertRaises(cls) as ctx:
            compile_js(src, **kwargs)
        self.assertEqual(ctx.exception.feature, feature)

    def test_loose_eq(self):
        self._err("function f(a: i32, b: i32): i32 { return a == b ? 1 : 0; }", "loose-equality")

    def test_loose_neq(self):
        self._err("function f(a: i32, b: i32): i32 { return a != b ? 1 : 0; }", "loose-inequality")

    def test_division(self):
        self._err("function f(a: i32, b: i32): i32 { return a / b; }", "division")

    def test_modulo(self):
        self._err("function f(a: i32, b: i32): i32 { return a % b; }", "modulo")

    def test_null(self):
        self._err("function f(a: i32, b: i32): i32 { return null; }", "null")

    def test_undefined(self):
        self._err("function f(a: i32, b: i32): i32 { return undefined; }", "undefined")

    def test_bigint_literal(self):
        self._err("function f(a: i32, b: i32): i32 { return 1n; }", "bigint")

    def test_increment(self):
        self._err("function f(a: i32, b: i32): i32 { return a++; }", "increment")

    def test_decrement(self):
        self._err("function f(a: i32, b: i32): i32 { return a--; }", "decrement")

    def test_for_loop(self):
        self._err("function f(a: i32, b: i32): i32 { for (;;) { return a; } }", "loops")

    def test_float(self):
        self._err("function f(a: i32, b: i32): i32 { return 1.5; }", "float")

    def test_object(self):
        self._err("function f(a: i32, b: i32): i32 { return {}; }", "object")

    def test_sql_legacy(self):
        self._err(
            "function f(a: i32, b: i32): i32 { return a + b; }",
            "sql-legacy",
            SemanticsError,
            overflow=OverflowMode.LEGACY,
        )

    def test_i64_wrapping(self):
        self._err(
            "function f(a: i64, b: i64): i64 { return a + b; }",
            "i64-wrapping",
            SemanticsError,
            overflow=OverflowMode.WRAPPING,
        )


class CRejectTests(unittest.TestCase):
    def _err(self, src, feature, cls=UnsupportedLanguageFeatureError, **kwargs):
        with self.assertRaises(cls) as ctx:
            compile_c(src, **kwargs)
        self.assertEqual(ctx.exception.feature, feature)

    def test_pointer_param(self):
        self._err("int32_t f(int32_t *a, int32_t b) { return b; }", "pointers")

    def test_array(self):
        self._err("int32_t f(int32_t a, int32_t b) { int32_t xs[2] = a; return a; }", "arrays")

    def test_unsigned(self):
        self._err("uint32_t f(uint32_t a, uint32_t b) { return a + b; }", "unsigned")

    def test_division(self):
        self._err("int32_t f(int32_t a, int32_t b) { return a / b; }", "division")

    def test_modulo(self):
        self._err("int32_t f(int32_t a, int32_t b) { return a % b; }", "modulo")

    def test_shift(self):
        self._err("int32_t f(int32_t a, int32_t b) { return a << 1; }", "shifts")

    def test_mixed_width(self):
        self._err(
            "int64_t f(int32_t a, int64_t b) { return b; }",
            "mixed-width",
            SemanticsError,
        )

    def test_loop(self):
        self._err("int32_t f(int32_t a, int32_t b) { while (1) { return a; } }", "loops")

    def test_null(self):
        self._err("int32_t f(int32_t a, int32_t b) { return NULL; }", "NULL")

    def test_bare_int(self):
        self._err("int f(int a, int b) { return a + b; }", "bare-int")

    def test_side_effect_inc(self):
        self._err("int32_t f(int32_t a, int32_t b) { return a++; }", "side-effects")

    def test_legacy(self):
        self._err(
            "int32_t f(int32_t a, int32_t b) { return a + b; }",
            "overflow-wrapping",
            SemanticsError,
            overflow=OverflowMode.LEGACY,
        )


class OverflowNullabilityTests(unittest.TestCase):
    def test_python_checked_overflow(self):
        proj = compile_python_project(
            "def add(a: int, b: int) -> int:\n    return a + b", width="i32"
        )
        with self.assertRaises(OverflowError_):
            eval_project(proj, [(INT32_MAX, 1)])
        self.assertEqual(eval_or_overflow(proj, (INT32_MAX, 1)), OVERFLOW)

    def test_calculate_overflow_on_taken_branch(self):
        proj = compile_python_project(CALCULATE.python, width="i32")
        # a = INT32_MAX > 100 → a * 3 + b overflows
        self.assertEqual(eval_or_overflow(proj, (INT32_MAX, 0)), OVERFLOW)
        # a = 100 is else branch: 100 - 0, no overflow
        self.assertEqual(eval_or_overflow(proj, (100, 0)), 100)

    def test_js_wrapping_i32_opt_in(self):
        src = "function add(a: i32, b: i32): i32 { return a + b; }"
        proj = compile_js_project(src, overflow="wrapping")
        wrapped = eval_project(proj, [(INT32_MAX, 1)])[0][0]
        self.assertEqual(wrapped, python_wrapping("add", INT32_MAX, 1, DataType.INT32))
        self.assertEqual(wrapped, INT32_MIN)

    def test_semantic_canonical_does_not_rewrite_column_named_ansi(self):
        src = "def f(ansi: int) -> int:\n    return ansi + 1"
        py = compile_python_project(src, width="i32")
        sql = compile_sql_project(
            "ansi + 1", (("ansi", "i32", False),), overflow=OverflowMode.ANSI
        )
        py_canon = semantic_canonical(py)
        sql_canon = semantic_canonical(sql)
        self.assertIn("col:0:ansi:", py_canon)
        self.assertIn("col:0:ansi:", sql_canon)
        self.assertNotIn("col:0:checked:", py_canon)
        self.assertIn("arith:add:checked", py_canon)
        self.assertIn("arith:add:checked", sql_canon)
        self.assertTrue(py_canon.startswith("rattle-spark-ir/1|checked|"))
        self.assertTrue(sql_canon.startswith("rattle-spark-ir/1|checked|"))
        self.assertTrue(ir_equivalent(py, sql))
        # Blind string replace would also smash the input list ``ansi:int32``.
        self.assertIn("in[ansi:int32:0]", py_canon)

    def test_python_assignment_overflow_is_eager(self):
        src = """
def f(a: int, b: int) -> int:
    x = a * 3
    return x + b if a > 100 else a - b
"""
        proj = compile_python_project(src, width="i32")
        # Unlike the ternary-only form, the multiply always runs.
        self.assertEqual(eval_or_overflow(proj, (INT32_MAX, 0)), OVERFLOW)

    def test_sql_nullable_is_not_forced_on_other_languages(self):
        py = compile_python_project(CALCULATE.python, width="i32")
        self.assertFalse(py.inputs[0].nullable)
        sql_null = compile_sql_project(
            CALCULATE.sql, (("a", "i32", True), ("b", "i32", True))
        )
        self.assertTrue(sql_null.inputs[0].nullable)
        self.assertFalse(ir_equivalent(py, sql_null))


class F097SqlThreeValuedNullRejectTests(unittest.TestCase):
    """F-097: non-SQL frontends must not silently use SQL 3VL for None/null."""

    def _reject_sql_3vl(self, fn, *args, **kwargs):
        with self.assertRaises(SemanticsError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.feature, "sql-3vl-null")
        self.assertIn("None == None", ctx.exception.reason)
        self.assertIn("TypeError", ctx.exception.reason)
        return ctx.exception

    def test_python_nullable_true_eq(self):
        src = "def f(a: int, b: int) -> bool:\n    return a == b"
        self._reject_sql_3vl(compile_python, src, width="i32", nullable=True)

    def test_python_nullable_true_add(self):
        src = "def f(a: int, b: int) -> int:\n    return a + 1"
        self._reject_sql_3vl(compile_python, src, width="i32", nullable=True)

    def test_python_nullable_true_plain_int_return(self):
        src = "def f(a: int, b: int) -> int:\n    return a"
        self._reject_sql_3vl(compile_python, src, width="i32", nullable=True)

    def test_python_optional_int_eq(self):
        src = """
from typing import Optional
def f(a: Optional[int], b: Optional[int]) -> bool:
    return a == b
"""
        self._reject_sql_3vl(compile_python, src, width="i32")

    def test_python_union_none_add(self):
        src = """
def f(a: int | None, b: int | None) -> int:
    return a + 1
"""
        self._reject_sql_3vl(compile_python, src, width="i32")

    def test_python_optional_return_annotation(self):
        src = """
from typing import Optional
def f(a: int, b: int) -> Optional[int]:
    return a + b
"""
        self._reject_sql_3vl(compile_python, src, width="i32")

    def test_js_nullable_true(self):
        src = "function f(a: i32, b: i32): i32 { return a + b; }"
        self._reject_sql_3vl(compile_js, src, nullable=True)

    def test_c_nullable_true(self):
        src = "int32_t f(int32_t a, int32_t b) { return a + b; }"
        self._reject_sql_3vl(compile_c, src, nullable=True)

    def test_python_optional_coalesce_is_allowed(self):
        src = """
from typing import Optional
def f(a: Optional[int], b: int) -> int:
    return a if a is not None else b
"""
        proj = compile_python_project(src, width="i32")
        self.assertTrue(proj.inputs[0].nullable)
        self.assertFalse(proj.outputs[0][1].nullable)
        self.assertEqual(eval_project(proj, [(None, 7)])[0][0], 7)
        self.assertEqual(eval_project(proj, [(3, 7)])[0][0], 3)

    def test_sql_nullif_matches_python(self):
        py = compile_python_project(
            "from typing import Optional\n"
            "def f(a: Optional[int], b: int) -> int:\n"
            "    cleaned = None if a == b else a\n"
            "    return cleaned if cleaned is not None else b\n",
            width="i32",
        )
        sql = compile_sql_project(
            "COALESCE(NULLIF(a, b), b)", (("a", "i32", True), ("b", "i32", False))
        )
        self.assertTrue(ir_equivalent(py, sql))
        self.assertEqual(eval_project(py, [(None, 4)])[0][0], 4)
        self.assertEqual(eval_project(sql, [(None, 4)])[0][0], 4)
        self.assertEqual(eval_project(py, [(4, 4)])[0][0], 4)
        self.assertEqual(eval_project(sql, [(4, 4)])[0][0], 4)
        self.assertEqual(eval_project(py, [(3, 4)])[0][0], 3)

    def test_sql_coalesce_matches_python(self):
        py = compile_python_project(
            "from typing import Optional\n"
            "def f(a: Optional[int], b: int) -> int:\n"
            "    return a if a is not None else b\n",
            width="i32",
        )
        sql = compile_sql_project("COALESCE(a, b)", (("a", "i32", True), ("b", "i32", False)))
        self.assertTrue(ir_equivalent(py, sql))
        self.assertEqual(eval_project(py, [(None, 4)])[0][0], 4)
        self.assertEqual(eval_project(sql, [(None, 4)])[0][0], 4)

    def test_sql_if_matches_python_ternary(self):
        py = compile_python_project(
            "def f(a: int, b: int) -> int:\n"
            "    return a if a > 0 else b\n",
            width="i32",
        )
        sql = compile_sql_project(
            "IF(a > 0, a, b)", (("a", "i32", False), ("b", "i32", False))
        )
        self.assertTrue(ir_equivalent(py, sql))
        self.assertEqual(eval_project(py, [(5, 9)])[0][0], 5)
        self.assertEqual(eval_project(sql, [(-1, 9)])[0][0], 9)
        # Spark ANSI: NULL cond takes falseValue. SQL frontend keeps 3VL.
        sql_null = compile_sql_project(
            "IF(a > 0, a, b)", (("a", "i32", True), ("b", "i32", False))
        )
        self.assertEqual(eval_project(sql_null, [(None, 9)])[0][0], 9)

    def test_sql_three_valued_null_still_supported(self):
        eq = compile_sql_project("a = b", (("a", "i32", True), ("b", "i32", True)))
        self.assertTrue(eq.inputs[0].nullable)
        self.assertIsNone(eval_project(eq, [(None, None)])[0][0])
        self.assertIsNone(eval_project(eq, [(None, 1)])[0][0])
        add = compile_sql_project("a + 1", (("a", "i32", True),))
        self.assertIsNone(eval_project(add, [(None,)])[0][0])
        self.assertEqual(eval_project(add, [(2,)])[0][0], 3)


class DifferentialTests(unittest.TestCase):
    def test_python_oracle_calculate(self):
        proj = compile_python_project(CALCULATE.python, width="i32")
        for row in list(CALCULATE.rows) + [(INT32_MAX, 0), (INT32_MAX, 1), (INT32_MIN, 0)]:
            self.assertEqual(
                eval_or_overflow(proj, row),
                calculate_python_ref(row[0], row[1]),
                row,
            )

    @unittest.skipUnless(TOOLS.get("node"), "node not installed on this VM")
    def test_js_default_checked_matches_plain_node(self):
        """Default JS i32 is CHECKED: match real Node on in-range, trap on overflow.

        The Node oracle is plain ``Number`` arithmetic with no ``| 0`` wrapper.
        """
        add_src = "function add(a: i32, b: i32): i32 { return a + b; }"
        add = compile_js(add_src)
        self.assertIs(add.overflow, OverflowMode.CHECKED)
        for a, b in ((1, 2), (100, 200), (-10, 3), (INT32_MAX, 0)):
            self.assertEqual(
                eval_project(add.project, [(a, b)])[0][0],
                node_plain_number("a + b", a, b),
                (a, b),
            )
        self.assertEqual(eval_or_overflow(add.project, (INT32_MAX, 1)), OVERFLOW)
        node_sum = node_plain_number("a + b", INT32_MAX, 1)
        self.assertEqual(node_sum, INT32_MAX + 1)
        self.assertNotEqual(node_sum, INT32_MIN)
        mul_src = "function mul(a: i32, b: i32): i32 { return a * b; }"
        mul = compile_js_project(mul_src)
        self.assertEqual(eval_or_overflow(mul, (65536, 65536)), OVERFLOW)
        self.assertEqual(node_plain_number("a * b", 65536, 65536), 65536 * 65536)

    @unittest.skipUnless(TOOLS.get("node"), "node not installed on this VM")
    def test_node_checked_calculate(self):
        proj = compile_js_project(
            CALCULATE.javascript, overflow=OverflowMode.CHECKED
        )
        expr = "a > 100n ? a * 3n + b : a - b"
        for row in list(CALCULATE.rows) + [(INT32_MAX, 0)]:
            self.assertEqual(
                eval_or_overflow(proj, row),
                node_checked(expr, row[0], row[1], 32),
                row,
            )

    @unittest.skipUnless(TOOLS.get("node"), "node not installed on this VM")
    def test_node_wrapping_add(self):
        src = "function add(a: i32, b: i32): i32 { return a + b; }"
        proj = compile_js_project(src, overflow=OverflowMode.WRAPPING)
        for a, b in ((1, 2), (INT32_MAX, 1), (INT32_MIN, -1)):
            self.assertEqual(
                eval_project(proj, [(a, b)])[0][0],
                node_i32_wrapping("a + b", a, b),
                (a, b),
            )

    @unittest.skipUnless(TOOLS.get("gcc"), "gcc/clang not installed on this VM")
    def test_gcc_checked_calculate(self):
        proj = compile_c_project(CALCULATE.c)
        expr = "a > 100 ? (int64_t)a * 3 + (int64_t)b : (int64_t)a - (int64_t)b"
        for row in list(CALCULATE.rows) + [(INT32_MAX, 0)]:
            self.assertEqual(
                eval_or_overflow(proj, row),
                gcc_checked_i32(expr, row[0], row[1]),
                row,
            )


class LocMetricsTests(unittest.TestCase):
    def test_reuse_table(self):
        table = loc_table()
        self.assertGreater(table["shared_core"]["physical"], 1000)
        self.assertGreater(table["frontends"]["python_frontend.py"]["physical"], 50)
        self.assertGreater(table["overall_reuse_pct"], 80.0)


if __name__ == "__main__":
    unittest.main()
