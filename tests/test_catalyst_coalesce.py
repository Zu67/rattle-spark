"""Catalyst ``Coalesce`` freeze/eval matches extract.py and ANSI Spark SQL."""

from __future__ import annotations

import unittest

from rattle_core.frontends.ir_build import coalesce, column
from rattle_core.ir import Project
from rattle_spark.catalyst import (
    CATALYST_BOOL,
    CATALYST_INT,
    CATALYST_LONG,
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


def _int_type() -> JType:
    return JType(INT)


def _coalesce_node(children: list[JNode], *, dtype=None, nullable: bool | None = None) -> JNode:
    dtype = dtype or _int_type()
    if nullable is None:
        nullable = all(child.nullable() for child in children)
    return JNode("Coalesce", children=children, dtype=dtype, nullable=nullable)


def _snapshot(inputs, outputs, overflow=ANSI) -> CatalystSnapshot:
    return CatalystSnapshot(overflow=overflow, inputs=tuple(inputs), outputs=tuple(outputs))


class CoalesceEvalTests(unittest.TestCase):
    def test_two_arg_picks_first_non_null(self):
        a = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "b"),))
        node = CatalystNode("Coalesce", CATALYST_INT, True, children=(a, b))
        env = {"a": None, "b": 7}
        self.assertEqual(eval_catalyst(node, env, ANSI), 7)
        env = {"a": 3, "b": 7}
        self.assertEqual(eval_catalyst(node, env, ANSI), 3)
        env = {"a": None, "b": None}
        self.assertIsNone(eval_catalyst(node, env, ANSI))

    def test_three_arg_walks_until_non_null(self):
        a = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "b"),))
        c = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "c"),))
        node = CatalystNode("Coalesce", CATALYST_INT, False, children=(a, b, c))
        self.assertEqual(eval_catalyst(node, {"a": None, "b": None, "c": 9}, ANSI), 9)
        self.assertEqual(eval_catalyst(node, {"a": None, "b": 2, "c": 9}, ANSI), 2)
        self.assertEqual(eval_catalyst(node, {"a": 1, "b": 2, "c": 9}, ANSI), 1)

    def test_overflow_of_fallback_is_skipped(self):
        a = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "a"),))
        one = CatalystNode("Literal", CATALYST_INT, False, attrs=(("value", 1),))
        add = CatalystNode("Add", CATALYST_INT, False, children=(a, one))
        node = CatalystNode("Coalesce", CATALYST_INT, False, children=(a, add))
        self.assertEqual(eval_catalyst(node, {"a": INT32_MAX}, ANSI), INT32_MAX)
        with self.assertRaises(OverflowError_):
            eval_catalyst(add, {"a": INT32_MAX}, ANSI)

    def test_bool_and_bigint(self):
        a = CatalystNode("AttributeReference", CATALYST_BOOL, True, attrs=(("name", "a"),))
        b = CatalystNode("AttributeReference", CATALYST_BOOL, False, attrs=(("name", "b"),))
        node = CatalystNode("Coalesce", CATALYST_BOOL, False, children=(a, b))
        self.assertIs(eval_catalyst(node, {"a": None, "b": True}, ANSI), True)
        x = CatalystNode("AttributeReference", CATALYST_LONG, True, attrs=(("name", "x"),))
        y = CatalystNode("Literal", CATALYST_LONG, False, attrs=(("value", 1),))
        long_node = CatalystNode("Coalesce", CATALYST_LONG, False, children=(x, y))
        self.assertEqual(eval_catalyst(long_node, {"x": None}, ANSI), 1)


class CoalesceFreezeTests(unittest.TestCase):
    def test_freeze_expr_two_and_three_arg(self):
        a = _attr("a", nullable=True)
        b = _attr("b", nullable=False)
        frozen = freeze_expr(_coalesce_node([a, b], nullable=False))
        self.assertEqual(frozen.cls, "Coalesce")
        self.assertEqual(frozen.dtype, CATALYST_INT)
        self.assertFalse(frozen.nullable)
        self.assertEqual(len(frozen.children), 2)
        c = _attr("c", nullable=True)
        frozen3 = freeze_expr(_coalesce_node([a, c, b], nullable=False))
        self.assertEqual(len(frozen3.children), 3)

    def test_freeze_rejects_one_arg(self):
        a = _attr("a")
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_coalesce_node([a], nullable=a.nullable()))
        self.assertIn("at least two", str(ctx.exception.reason))

    def test_freeze_rejects_dtype_mismatch(self):
        a = _attr("a")
        flag = JNode(
            "AttributeReference",
            name="flag",
            dtype=JType("BooleanType"),
            nullable=False,
        )
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_coalesce_node([a, flag], dtype=_int_type(), nullable=False))
        self.assertIn("dtype mismatch", str(ctx.exception.reason))

    def test_freeze_rejects_nullability_mismatch(self):
        a = _attr("a", nullable=False)
        b = _attr("b", nullable=False)
        with self.assertRaises(Unsupported) as ctx:
            freeze_expr(_coalesce_node([a, b], nullable=True))
        self.assertIn("nullability", str(ctx.exception.reason))

    def test_freeze_plan_project_over_leaf(self):
        a = _attr("a", nullable=True, expr_id=1)
        b = _attr("b", nullable=False, expr_id=2)
        leaf = _leaf("LocalRelation", [a, b])
        plan = _project([_alias("result", _coalesce_node([a, b], nullable=False))], leaf)
        snapshot = freeze_plan(plan, ANSI)
        self.assertEqual(snapshot.outputs[0][0], "result")
        self.assertEqual(snapshot.outputs[0][1].cls, "Coalesce")
        extracted = extract_plan(plan, ANSI)
        self.assertEqual(eval_snapshot(snapshot, (None, 4)), [4])
        self.assertEqual(eval_snapshot(snapshot, (3, 4)), [3])
        from rattle_spark.evaluate import eval_project

        self.assertEqual(eval_project(extracted, [(None, 4)])[0][0], 4)
        self.assertEqual(eval_project(extracted, [(3, 4)])[0][0], 3)


class CoalesceCheckTests(unittest.TestCase):
    def test_snapshot_agrees_with_case_ir(self):
        a_attr = CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", "a"),))
        b_attr = CatalystNode("AttributeReference", CATALYST_INT, False, attrs=(("name", "b"),))
        coal = CatalystNode("Coalesce", CATALYST_INT, False, children=(a_attr, b_attr))
        snapshot = _snapshot(
            (
                CatalystField("a", CATALYST_INT, True),
                CatalystField("b", CATALYST_INT, False),
            ),
            (("result", coal),),
        )
        a = column("a", 0, I32, True)
        b = column("b", 1, I32, False)
        project = Project(
            inputs=(Field("a", I32, True), Field("b", I32, False)),
            outputs=(("result", coalesce(a, b)),),
            overflow=ANSI,
        )
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)

    def test_three_arg_snapshot_agrees(self):
        attrs = [
            CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", name),))
            for name in ("a", "b", "c")
        ]
        coal = CatalystNode("Coalesce", CATALYST_INT, True, children=tuple(attrs))
        snapshot = _snapshot(
            tuple(CatalystField(name, CATALYST_INT, True) for name in ("a", "b", "c")),
            (("result", coal),),
        )
        cols = [column(name, i, I32, True) for i, name in enumerate(("a", "b", "c"))]
        project = Project(
            inputs=tuple(Field(name, I32, True) for name in ("a", "b", "c")),
            outputs=(("result", coalesce(*cols)),),
            overflow=ANSI,
        )
        result = check_extraction(snapshot, project)
        self.assertTrue(result.equivalent, result.witness)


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
class SparkCoalesceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("rattle-spark-coalesce")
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
            [(None, None, 3), (None, 2, 3), (1, 2, 3), (None, 2147483647, 0)],
            schema,
        ).createOrReplaceTempView("base")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_extract_coalesce_two_and_three_arg(self):
        two = extract_sql(self.spark, "SELECT COALESCE(a, b) AS result FROM base", ANSI)
        self.assertEqual(two.project.outputs[0][0], "result")
        self.assertEqual(two.snapshot.outputs[0][1].cls, "Coalesce")
        three = extract_sql(self.spark, "SELECT COALESCE(a, b, c) AS result FROM base", ANSI)
        self.assertEqual(three.snapshot.outputs[0][1].cls, "Coalesce")
        self.assertEqual(len(three.snapshot.outputs[0][1].children), 3)

    def test_explain_supported(self):
        explained = explain_sql(self.spark, "SELECT COALESCE(a, b) AS result FROM base")
        self.assertTrue(explained["supported"], explained)

    def test_execute_routes_through_rattle_when_ready(self):
        sql = "SELECT COALESCE(a, b) AS result FROM base"
        live = [tuple(row) for row in self.spark.sql(sql).collect()]
        if not libraries_ready():
            result = execute_sql(self.spark, sql)
            self.assertEqual(result.rows, live)
            self.skipTest("Rattle toolchain is not ready; freeze/extract already proved Coalesce")
        result = execute_sql(self.spark, sql)
        self.assertEqual(result.backend, "rattle", result.fallback_reason)
        self.assertEqual(result.rows, live)

    def test_multi_arg_and_nulls_match_spark(self):
        sql = "SELECT COALESCE(a, b, c) AS result FROM base"
        live = [tuple(row) for row in self.spark.sql(sql).collect()]
        extracted = extract_sql(self.spark, sql, ANSI)
        from rattle_spark.evaluate import eval_project

        rows = [(None, None, 3), (None, 2, 3), (1, 2, 3), (None, 2147483647, 0)]
        ir_rows = [tuple(row) for row in eval_project(extracted.project, rows)]
        self.assertEqual(ir_rows, live)
        if libraries_ready():
            result = execute_sql(self.spark, sql)
            self.assertEqual(result.backend, "rattle", result.fallback_reason)
            self.assertEqual(result.rows, live)

    def test_overflow_fallback_skipped_like_spark(self):
        sql = "SELECT COALESCE(c, a + 2147483647) AS result FROM base"
        live = [tuple(row) for row in self.spark.sql(sql).collect()]
        extracted = extract_sql(self.spark, sql, ANSI)
        from rattle_spark.evaluate import eval_project

        rows = [(None, None, 3), (None, 2, 3), (1, 2, 3), (None, 2147483647, 0)]
        self.assertEqual([tuple(row) for row in eval_project(extracted.project, rows)], live)


if __name__ == "__main__":
    unittest.main()
