"""Catalyst ``If`` freeze/eval matches extract.py and ANSI Spark SQL.

``IF(cond, t, f)`` and ``NULLIF(a, b)`` (lowered by Catalyst to
``If(EqualTo(a, b), Literal(null), a)``) share this node.
"""

from __future__ import annotations

import unittest

from rattle_core.frontends.ir_build import column, select
from rattle_core.ir import CaseWhen, CastNull, Literal, Project
from rattle_spark.catalyst import (
    CATALYST_BOOL,
    CATALYST_INT,
    CATALYST_LONG,
    CATALYST_NULL,
    CatalystField,
    CatalystNode,
    CatalystSnapshot,
    Unsupported,
    eval_catalyst,
    eval_snapshot,
    freeze_expr,
    freeze_plan,
)
from rattle_spark.check import check_extraction
from rattle_spark.extract import extract_plan
from rattle_spark.types import DataType, Field, OverflowError_, OverflowMode

from tests.test_leaf_relation import (
    INT,
    JNode,
    JType,
    _alias,
    _attr,
    _leaf,
    _project,
)

I32 = DataType.INT32
ANSI = OverflowMode.ANSI
INT32_MAX = 2**31 - 1
NULL = "NullType"
BOOL = "BooleanType"


def _int_type() -> JType:
    return JType(INT)


def _bool_type() -> JType:
    return JType(BOOL)


def _null_type() -> JType:
    return JType(NULL)


def _lit(value, *, dtype=None, nullable: bool | None = None) -> JNode:
    dtype = dtype or _int_type()
    if nullable is None:
        nullable = value is None
    return JNode("Literal", value=value, dtype=dtype, nullable=nullable)


def _cmp(cls: str, left: JNode, right: JNode) -> JNode:
    return JNode(
        cls,
        left=left,
        right=right,
        dtype=_bool_type(),
        nullable=left.nullable() or right.nullable(),
        children=[left, right],
    )


def _if_node(
    pred: JNode,
    true_v: JNode,
    false_v: JNode,
    *,
    dtype=None,
    nullable: bool | None = None,
) -> JNode:
    dtype = dtype or true_v.dataType()
    if nullable is None:
        nullable = true_v.nullable() or false_v.nullable()
    return JNode(
        "If",
        children=[pred, true_v, false_v],
        dtype=dtype,
        nullable=nullable,
    )


def _add(left: JNode, right: JNode) -> JNode:
    return JNode(
        "Add",
        left=left,
        right=right,
        dtype=left.dataType(),
        nullable=left.nullable() or right.nullable(),
        children=[left, right],
    )


def _snapshot(inputs, outputs, overflow=ANSI) -> CatalystSnapshot:
    return CatalystSnapshot(overflow=overflow, inputs=tuple(inputs), outputs=tuple(outputs))


class IfEvalTests(unittest.TestCase):
    def test_true_false_null_predicate(self):
        cond = CatalystNode("AttributeReference", CATALYST_BOOL, True, attrs=(("name", "c"),))
        a = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "b"),))
        node = CatalystNode("If", CATALYST_INT, False, children=(cond, a, b))
        self.assertEqual(eval_catalyst(node, {"c": True, "a": 1, "b": 2}, ANSI), 1)
        self.assertEqual(eval_catalyst(node, {"c": False, "a": 1, "b": 2}, ANSI), 2)
        # NULL predicate takes falseValue (Spark ANSI / CASE WHEN).
        self.assertEqual(eval_catalyst(node, {"c": None, "a": 1, "b": 2}, ANSI), 2)

    def test_nullif_equal_and_null_left(self):
        a = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "b"),))
        eq = CatalystNode("EqualTo", CATALYST_BOOL, True, children=(a, b))
        null = CatalystNode("Literal", CATALYST_INT, True, attrs=(("value", None),))
        node = CatalystNode("If", CATALYST_INT, True, children=(eq, null, a))
        self.assertIsNone(eval_catalyst(node, {"a": 5, "b": 5}, ANSI))
        self.assertEqual(eval_catalyst(node, {"a": 5, "b": 7}, ANSI), 5)
        self.assertIsNone(eval_catalyst(node, {"a": None, "b": 7}, ANSI))
        self.assertIsNone(eval_catalyst(node, {"a": None, "b": None}, ANSI))

    def test_unchosen_overflow_is_skipped(self):
        cond = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "c"),))
        a = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "a"),))
        one = CatalystNode("Literal", CATALYST_INT, False, attrs=(("value", 1),))
        add = CatalystNode("Add", CATALYST_INT, False, children=(a, one))
        node = CatalystNode("If", CATALYST_INT, False, children=(cond, add, a))
        self.assertEqual(eval_catalyst(node, {"c": False, "a": INT32_MAX}, ANSI), INT32_MAX)
        with self.assertRaises(OverflowError_):
            eval_catalyst(node, {"c": True, "a": INT32_MAX}, ANSI)
        with self.assertRaises(OverflowError_):
            eval_catalyst(add, {"a": INT32_MAX}, ANSI)

    def test_bool_and_bigint(self):
        cond = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "c"),))
        a = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "b"),))
        node = CatalystNode("If", CATALYST_BOOL, False, children=(cond, a, b))
        self.assertIs(eval_catalyst(node, {"c": True, "a": True, "b": False}, ANSI), True)
        x = CatalystNode("AttributeReference", CATALYST_LONG, False, attrs=(("name", "x"),))
        y = CatalystNode("Literal", CATALYST_LONG, False, attrs=(("value", 1),))
        long_node = CatalystNode("If", CATALYST_LONG, False, children=(cond, x, y))
        self.assertEqual(eval_catalyst(long_node, {"c": False, "x": 9}, ANSI), 1)


class IfFreezeTests(unittest.TestCase):
    def test_freeze_expr_if_and_nullif_shape(self):
        a = _attr("a", nullable=False)
        b = _attr("b", nullable=False)
        pred = _cmp("GreaterThan", a, _lit(0, nullable=False))
        frozen = freeze_expr(_if_node(pred, a, b, nullable=False))
        self.assertEqual(frozen.cls, "If")
        self.assertEqual(frozen.dtype, CATALYST_INT)
        self.assertFalse(frozen.nullable)
        self.assertEqual(len(frozen.children), 3)
        eq = _cmp("EqualTo", a, b)
        null = _lit(None, nullable=True)
        nullif = freeze_expr(_if_node(eq, null, a, nullable=True))
        self.assertEqual(nullif.cls, "If")
        self.assertTrue(nullif.nullable)
        self.assertEqual(nullif.children[1].cls, "Literal")
        self.assertIsNone(nullif.children[1].get("value"))

    def test_freeze_rejects_non_bool_predicate(self):
        a = _attr("a")
        b = _attr("b")
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_if_node(a, a, b, nullable=a.nullable() or b.nullable()))
        self.assertIn("boolean", str(ctx.exception.reason))

    def test_freeze_rejects_dtype_mismatch(self):
        a = _attr("a", nullable=False)
        flag = JNode(
            "AttributeReference",
            name="flag",
            dtype=_bool_type(),
            nullable=False,
        )
        pred = _cmp("GreaterThan", a, _lit(0, nullable=False))
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_if_node(pred, a, flag, dtype=_int_type(), nullable=False))
        self.assertIn("dtype mismatch", str(ctx.exception.reason))

    def test_freeze_rejects_nullability_mismatch(self):
        a = _attr("a", nullable=False)
        b = _attr("b", nullable=False)
        pred = _cmp("GreaterThan", a, _lit(0, nullable=False))
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_if_node(pred, a, b, nullable=True))
        self.assertIn("nullability", str(ctx.exception.reason))

    def test_freeze_plan_project_over_leaf(self):
        a = _attr("a", nullable=False, expr_id=1)
        b = _attr("b", nullable=False, expr_id=2)
        pred = _cmp("GreaterThan", a, _lit(0, nullable=False))
        leaf = _leaf("LocalRelation", [a, b])
        plan = _project([_alias("result", _if_node(pred, a, b, nullable=False))], leaf)
        snapshot = freeze_plan(plan, ANSI)
        self.assertEqual(snapshot.outputs[0][0], "result")
        self.assertEqual(snapshot.outputs[0][1].cls, "If")
        extracted = extract_plan(plan, ANSI)
        self.assertIsInstance(extracted.outputs[0][1], CaseWhen)
        self.assertEqual(eval_snapshot(snapshot, (3, 4)), [3])
        self.assertEqual(eval_snapshot(snapshot, (-1, 4)), [4])
        from rattle_spark.evaluate import eval_project

        self.assertEqual(eval_project(extracted, [(3, 4)])[0][0], 3)
        self.assertEqual(eval_project(extracted, [(-1, 4)])[0][0], 4)

    def test_extract_promotes_nulltype_branch_to_castnull(self):
        a = _attr("a", nullable=False, expr_id=1)
        pred = _cmp("EqualTo", a, _lit(3, nullable=False))
        null = JNode(
            "Literal",
            value=None,
            dtype=_null_type(),
            nullable=True,
        )
        leaf = _leaf("LocalRelation", [a])
        plan = _project(
            [_alias("result", _if_node(pred, null, a, dtype=_int_type(), nullable=True))],
            leaf,
        )
        extracted = extract_plan(plan, ANSI)
        expr = extracted.outputs[0][1]
        self.assertIsInstance(expr, CaseWhen)
        self.assertIsInstance(expr.branches[0][1], CastNull)
        self.assertEqual(expr.branches[0][1].dtype, I32)
        from rattle_spark.evaluate import eval_project

        self.assertIsNone(eval_project(extracted, [(3,)])[0][0])
        self.assertEqual(eval_project(extracted, [(1,)])[0][0], 1)

    def test_untyped_null_result_is_unsupported_not_keyerror(self):
        a = _attr("a", nullable=True, expr_id=1)
        null = JNode("Literal", value=None, dtype=_null_type(), nullable=True)
        eq = _cmp("EqualTo", null, null)
        node = _if_node(eq, null, null, dtype=_null_type(), nullable=True)
        frozen = freeze_expr(node)
        self.assertEqual(frozen.dtype, CATALYST_NULL)
        leaf = _leaf("LocalRelation", [a])
        plan = _project([_alias("result", node)], leaf)
        with self.assertRaises(Unsupported) as ctx:
            extract_plan(plan, ANSI)
        self.assertNotIsInstance(ctx.exception, KeyError)
        self.assertIn("NULL", str(ctx.exception.reason).upper())


class IfCheckTests(unittest.TestCase):
    def test_snapshot_agrees_with_case_ir(self):
        cond = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "c"),))
        a_attr = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "a"),))
        b_attr = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "b"),))
        node = CatalystNode("If", CATALYST_INT, False, children=(cond, a_attr, b_attr))
        snapshot = _snapshot(
            (
                CatalystField("c", CATALYST_BOOL, False),
                CatalystField("a", CATALYST_INT, False),
                CatalystField("b", CATALYST_INT, False),
            ),
            (("result", node),),
        )
        c = column("c", 0, DataType.BOOL, False)
        a = column("a", 1, I32, False)
        b = column("b", 2, I32, False)
        project = Project(
            inputs=(Field("c", DataType.BOOL, False), Field("a", I32, False), Field("b", I32, False)),
            outputs=(("result", select(c, a, b)),),
            overflow=ANSI,
        )
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)


class CodegenNullTypeTests(unittest.TestCase):
    def test_generate_program_null_dtype_is_value_error_not_keyerror(self):
        from rattle_core.codegen import generate_program

        expr = Literal(dtype=DataType.NULL, nullable=True, value=None)
        project = Project(
            inputs=(Field("a", I32, False),),
            outputs=(("result", expr),),
            overflow=ANSI,
        )
        with self.assertRaises(ValueError) as ctx:
            generate_program(project)
        self.assertNotIsInstance(ctx.exception, KeyError)
        self.assertIn("NULL", str(ctx.exception).upper())


try:
    from pyspark.sql import SparkSession
    from pyspark.sql.types import IntegerType, StructField, StructType
except ImportError:  # pragma: no cover - optional Spark
    SparkSession = None
    IntegerType = StructField = StructType = None  # type: ignore[misc, assignment]

from rattle_spark.engine import execute_sql, explain_sql
from rattle_spark.extract import extract_sql
from rattle_spark.toolchain import libraries_ready


@unittest.skipUnless(SparkSession is not None, "pyspark is required")
class SparkIfNullIfTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-if-nullif")
            .config("spark.ui.enabled", "false")
            .config("spark.sql.shuffle.partitions", "1")
            .config("spark.sql.ansi.enabled", "true")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")
        schema = StructType(
            [
                StructField("a", IntegerType(), True),
                StructField("b", IntegerType(), True),
                StructField("c", IntegerType(), False),
            ]
        )
        cls.spark.createDataFrame(
            [
                (None, None, 3),
                (None, 2, 3),
                (1, 2, 3),
                (-1, 5, 0),
                (5, 5, 1),
                (2147483647, 0, 1),
            ],
            schema,
        ).createOrReplaceTempView("base")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_extract_if_and_nullif(self):
        iff = extract_sql(self.spark, "SELECT IF(a > 0, a, b) AS result FROM base", ANSI)
        self.assertEqual(iff.project.outputs[0][0], "result")
        self.assertEqual(iff.snapshot.outputs[0][1].cls, "If")
        self.assertEqual(len(iff.snapshot.outputs[0][1].children), 3)
        nullif = extract_sql(self.spark, "SELECT NULLIF(a, b) AS result FROM base", ANSI)
        self.assertEqual(nullif.snapshot.outputs[0][1].cls, "If")

    def test_explain_supported(self):
        for sql in (
            "SELECT IF(a > 0, a, b) AS result FROM base",
            "SELECT NULLIF(a, b) AS result FROM base",
        ):
            explained = explain_sql(self.spark, sql)
            self.assertTrue(explained["supported"], explained)

    def test_execute_if_and_nullif_route_through_rattle_when_ready(self):
        for sql in (
            "SELECT IF(a > 0, a, b) AS result FROM base",
            "SELECT NULLIF(a, b) AS result FROM base",
        ):
            live = [tuple(row) for row in self.spark.sql(sql).collect()]
            if not libraries_ready():
                result = execute_sql(self.spark, sql)
                self.assertEqual(result.rows, live)
                continue
            result = execute_sql(self.spark, sql)
            self.assertEqual(result.backend, "rattle", result.fallback_reason)
            self.assertEqual(result.rows, live)
        if not libraries_ready():
            self.skipTest("Rattle toolchain is not ready; freeze/extract already proved If")

    def test_if_null_predicate_and_mixed_nullability_match_spark(self):
        sql = "SELECT IF(a > 0, a, b) AS result FROM base"
        live = [tuple(row) for row in self.spark.sql(sql).collect()]
        extracted = extract_sql(self.spark, sql, ANSI)
        from rattle_spark.evaluate import eval_project

        rows = [
            (None, None, 3),
            (None, 2, 3),
            (1, 2, 3),
            (-1, 5, 0),
            (5, 5, 1),
            (2147483647, 0, 1),
        ]
        self.assertEqual([tuple(row) for row in eval_project(extracted.project, rows)], live)

    def test_nullif_nulls_match_spark(self):
        sql = "SELECT NULLIF(a, b) AS result FROM base"
        live = [tuple(row) for row in self.spark.sql(sql).collect()]
        extracted = extract_sql(self.spark, sql, ANSI)
        from rattle_spark.evaluate import eval_project

        rows = [
            (None, None, 3),
            (None, 2, 3),
            (1, 2, 3),
            (-1, 5, 0),
            (5, 5, 1),
            (2147483647, 0, 1),
        ]
        self.assertEqual([tuple(row) for row in eval_project(extracted.project, rows)], live)

    def test_ansi_overflow_taken_vs_skipped_branch(self):
        taken = "SELECT IF(c > 0, a + 2147483647, c) AS result FROM base"
        skipped = "SELECT IF(c > 0, c, a + 2147483647) AS result FROM base"
        with self.assertRaises(Exception):
            self.spark.sql(taken).collect()
        live_skip = [tuple(row) for row in self.spark.sql(skipped).collect()]
        extracted = extract_sql(self.spark, skipped, ANSI)
        from rattle_spark.evaluate import eval_project

        rows = [
            (None, None, 3),
            (None, 2, 3),
            (1, 2, 3),
            (-1, 5, 0),
            (5, 5, 1),
            (2147483647, 0, 1),
        ]
        self.assertEqual([tuple(row) for row in eval_project(extracted.project, rows)], live_skip)

    def test_untyped_nullif_null_does_not_keyerror(self):
        for sql in (
            "SELECT NULLIF(NULL, a) AS result FROM base",
            "SELECT NULLIF(NULL, 3) AS result FROM base",
            "SELECT NULLIF(NULL, NULL) AS result FROM base",
            "SELECT IF(a > 0, NULL, NULL) AS result FROM base",
        ):
            live = [tuple(row) for row in self.spark.sql(sql).collect()]
            explained = explain_sql(self.spark, sql)
            result = execute_sql(self.spark, sql)
            self.assertEqual(result.rows, live, sql)
            self.assertNotIn("DataType.NULL", str(result.fallback_reason))
            self.assertNotIn("KeyError", str(explained.get("fallback_reason", "")))


if __name__ == "__main__":
    unittest.main()
