"""Project children must be optimized leaf scans; otherwise extraction is unsound."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from rattle_spark.catalyst import (
    LEAF_SCAN_RELATIONS,
    Unsupported,
    UnsupportedPlanError,
    freeze_plan,
    require_leaf_relation,
    require_source_binding,
    simple_name,
    strip_aliases,
)
from rattle_spark.engine import execute_sql, explain_sql
from rattle_spark.extract import extract_plan, extract_sql
from rattle_spark.types import OverflowError_, OverflowMode


INT = "IntegerType"


class JName:
    def __init__(self, name: str):
        self._name = name

    def getSimpleName(self) -> str:
        return self._name


class JExprId:
    def __init__(self, ident: int):
        self._id = ident

    def id(self) -> int:
        return self._id


class JOption:
    def __init__(self, value=None):
        self._value = value

    def isDefined(self) -> bool:
        return self._value is not None

    def get(self):
        return self._value


class JDesc:
    def __init__(self, name: str):
        self._name = name

    def qualifiedName(self) -> str:
        return self._name

    def identifier(self) -> "JDesc":
        return self

    def unquotedString(self) -> str:
        return self._name

    def table(self) -> str:
        return self._name.split(".")[-1]


class JSeq:
    def __init__(self, items):
        self._items = list(items)

    def size(self) -> int:
        return len(self._items)

    def apply(self, index: int):
        return self._items[index]


class JType:
    def __init__(self, name: str):
        self._name = name

    def getClass(self) -> JName:
        return JName(self._name)


class JNode:
    def __init__(
        self,
        cls: str,
        *,
        child=None,
        children=None,
        output=None,
        project_list=None,
        name: str | None = None,
        dtype=None,
        nullable: bool = True,
        left=None,
        right=None,
        value=None,
        expose_children: bool = True,
        expr_id: int = 0,
        desc=None,
        identifier: str | None = None,
    ):
        self._cls = cls
        self._child = child
        if children is not None:
            self._children = list(children)
        elif child is not None:
            self._children = [child]
        else:
            self._children = []
        self._output = list(output or [])
        self._project_list = list(project_list or [])
        self._name = name
        self._dtype = dtype
        self._nullable = nullable
        self._left = left
        self._right = right
        self._value = value
        self._expose_children = expose_children
        self._expr_id = expr_id
        self._desc = desc
        self._identifier = identifier

    def getClass(self) -> JName:
        return JName(self._cls)

    def child(self):
        return self._child

    def output(self) -> JSeq:
        return JSeq(self._output)

    def projectList(self) -> JSeq:
        return JSeq(self._project_list)

    def name(self):
        return self._name

    def dataType(self):
        return self._dtype

    def nullable(self) -> bool:
        return self._nullable

    def left(self):
        return self._left

    def right(self):
        return self._right

    def value(self):
        return self._value

    def predicate(self):
        if len(self._children) < 1:
            raise AttributeError("predicate")
        return self._children[0]

    def trueValue(self):
        if len(self._children) < 2:
            raise AttributeError("trueValue")
        return self._children[1]

    def falseValue(self):
        if len(self._children) < 3:
            raise AttributeError("falseValue")
        return self._children[2]

    def exprId(self) -> JExprId:
        return JExprId(self._expr_id)

    def desc(self):
        return self._desc

    def identifier(self):
        if self._identifier is None:
            raise AttributeError("identifier")
        return self._identifier

    def catalogTable(self):
        catalog = getattr(self, "_catalog", None)
        if catalog is None and "_catalog" not in self.__dict__:
            raise AttributeError("catalogTable")
        return JOption(catalog)

    def __getattr__(self, item: str):
        if item == "children" and self._expose_children:
            return lambda: JSeq(self._children)
        raise AttributeError(item)


def _int_type() -> JType:
    return JType(INT)


def _attr(name: str, dtype: JType | None = None, nullable: bool = True, expr_id: int = 0) -> JNode:
    return JNode(
        "AttributeReference",
        name=name,
        dtype=dtype or _int_type(),
        nullable=nullable,
        expr_id=expr_id,
    )


def _alias(name: str, body: JNode) -> JNode:
    return JNode("Alias", name=name, child=body, dtype=body.dataType(), nullable=body.nullable())


def _add(left: JNode, right: JNode) -> JNode:
    return JNode(
        "Add",
        left=left,
        right=right,
        dtype=left.dataType(),
        nullable=left.nullable() or right.nullable(),
    )


def _leaf(cls: str, fields: list[JNode], *, expose_children: bool = True, extra_children=None) -> JNode:
    return JNode(
        cls,
        output=fields,
        children=[] if extra_children is None else extra_children,
        expose_children=expose_children,
    )


def _project(exprs: list[JNode], child: JNode, output: list[JNode] | None = None) -> JNode:
    return JNode("Project", project_list=exprs, child=child, output=output)


def _unary(cls: str, child: JNode, *, output=None) -> JNode:
    return JNode(cls, child=child, output=output if output is not None else getattr(child, "_output", []))


def _add_project(child: JNode, fields: list[JNode] | None = None) -> JNode:
    cols = fields if fields is not None else [_attr("a"), _attr("b")]
    return _project([_alias("result", _add(cols[0], cols[1]))], child)


def _identity_project(fields: list[JNode], child: JNode) -> JNode:
    return _project(list(fields), child, output=fields)


def _cast_identity_project(fields: list[JNode], child: JNode) -> JNode:
    exprs = []
    for field in fields:
        cast = JNode("Cast", child=field, dtype=field.dataType(), nullable=field.nullable())
        exprs.append(_alias(field.name(), cast))
    return _project(exprs, child, output=fields)


def _assert_unsupported_child(plan: JNode, cls: str) -> None:
    expected = f"unsupported Project child {cls}"
    for fn in (extract_plan, freeze_plan):
        try:
            fn(plan, OverflowMode.ANSI)
        except Unsupported as exc:
            if exc.reason != expected:
                raise AssertionError(f"{fn.__name__}: {exc.reason!r} != {expected!r}") from exc
        else:
            raise AssertionError(f"{fn.__name__} accepted Project({cls})")


class RequireLeafRelationTests(unittest.TestCase):
    def test_allowlisted_leaf_without_children_passes(self):
        for cls in sorted(LEAF_SCAN_RELATIONS):
            with self.subTest(cls=cls):
                node = _leaf(cls, [_attr("a")], expose_children=False)
                self.assertIs(require_leaf_relation(node), node)

    def test_allowlisted_leaf_with_empty_children_passes(self):
        node = _leaf("LocalRelation", [_attr("a")], extra_children=[])
        self.assertIs(require_leaf_relation(node), node)

    def test_allowlisted_name_with_child_plans_is_rejected(self):
        inner = _leaf("LocalRelation", [_attr("a")])
        fake = _leaf("LocalRelation", [_attr("a")], extra_children=[inner])
        with self.assertRaises(Unsupported) as ctx:
            require_leaf_relation(fake)
        self.assertEqual(ctx.exception.reason, "unsupported Project child LocalRelation")

    def test_range_and_unresolved_are_not_allowlisted(self):
        for cls in ("Range", "UnresolvedRelation", "OneRowRelation"):
            with self.subTest(cls=cls):
                with self.assertRaises(Unsupported) as ctx:
                    require_leaf_relation(_leaf(cls, [_attr("id")]))
                self.assertEqual(ctx.exception.reason, f"unsupported Project child {cls}")

    def test_strip_aliases_does_not_hide_filter_inside_view(self):
        rel = _leaf("LocalRelation", [_attr("a"), _attr("b")])
        wrapped = _unary("View", _unary("Filter", rel))
        exposed = strip_aliases(wrapped)
        self.assertEqual(simple_name(exposed), "Filter")
        with self.assertRaises(Unsupported) as ctx:
            require_leaf_relation(exposed)
        self.assertEqual(ctx.exception.reason, "unsupported Project child Filter")


class ExtractAndFreezeLeafTests(unittest.TestCase):
    def test_project_over_local_relation_extracts(self):
        fields = [_attr("a"), _attr("b")]
        plan = _add_project(_leaf("LocalRelation", fields), fields)
        project = extract_plan(plan, OverflowMode.ANSI)
        self.assertEqual([field.name for field in project.inputs], ["a", "b"])
        self.assertEqual(project.outputs[0][0], "result")
        snapshot = freeze_plan(plan, OverflowMode.ANSI)
        self.assertEqual([field.name for field in snapshot.inputs], ["a", "b"])
        self.assertEqual(snapshot.outputs[0][0], "result")

    def test_project_over_subquery_alias_of_local_relation_extracts(self):
        fields = [_attr("a"), _attr("b")]
        child = _unary("SubqueryAlias", _leaf("LocalRelation", fields), output=fields)
        plan = _add_project(child, fields)
        extract_plan(plan, OverflowMode.ANSI)
        freeze_plan(plan, OverflowMode.ANSI)

    def test_project_over_view_of_local_relation_extracts(self):
        fields = [_attr("a"), _attr("b")]
        child = _unary("View", _leaf("LocalRelation", fields), output=fields)
        plan = _add_project(child, fields)
        extract_plan(plan, OverflowMode.ANSI)
        freeze_plan(plan, OverflowMode.ANSI)

    def test_values_temp_view_cast_projects_extract(self):
        """Spark VALUES views are View(Project(Cast(attr)) / Project(attr) / LocalRelation)."""
        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        inner = _identity_project(fields, _unary("SubqueryAlias", rel, output=fields))
        view_body = _cast_identity_project(fields, inner)
        child = _unary("View", view_body, output=fields)
        plan = _add_project(child, fields)
        extract_plan(plan, OverflowMode.ANSI)
        freeze_plan(plan, OverflowMode.ANSI)

    def test_passthrough_project_over_local_relation_extracts(self):
        fields = [_attr("a"), _attr("b")]
        child = _identity_project(fields, _leaf("LocalRelation", fields))
        plan = _add_project(child, fields)
        extract_plan(plan, OverflowMode.ANSI)
        freeze_plan(plan, OverflowMode.ANSI)

    def test_allowlisted_scan_classes_extract(self):
        fields = [_attr("a"), _attr("b")]
        for cls in (
            "LogicalRelation",
            "InMemoryRelation",
            "DataSourceV2Relation",
            "DataSourceV2ScanRelation",
            "HiveTableRelation",
            "ExternalRDD",
            "LogicalRDD",
        ):
            with self.subTest(cls=cls):
                plan = _add_project(_leaf(cls, fields), fields)
                extract_plan(plan, OverflowMode.ANSI)
                freeze_plan(plan, OverflowMode.ANSI)

    def test_filter_is_rejected_by_extract_and_freeze(self):
        fields = [_attr("a"), _attr("b")]
        child = _unary("Filter", _leaf("LocalRelation", fields), output=fields)
        _assert_unsupported_child(_add_project(child, fields), "Filter")

    def test_unsupported_project_children(self):
        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        cases = {
            "GlobalLimit": _unary("GlobalLimit", rel, output=fields),
            "LocalLimit": _unary("LocalLimit", rel, output=fields),
            "Join": _unary("Join", rel, output=fields),
            "Sort": _unary("Sort", rel, output=fields),
            "Aggregate": _unary("Aggregate", rel, output=fields),
            "Distinct": _unary("Distinct", rel, output=fields),
            "Union": _unary("Union", rel, output=fields),
            "Window": _unary("Window", rel, output=fields),
            "Sample": _unary("Sample", rel, output=fields),
            "Project": _add_project(rel, fields),
            "Range": _leaf("Range", fields),
        }
        for cls, child in cases.items():
            with self.subTest(cls=cls):
                _assert_unsupported_child(_add_project(child, fields), cls)

    def test_project_over_view_of_filter_is_rejected(self):
        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        child = _unary("View", _unary("Filter", rel, output=fields), output=fields)
        _assert_unsupported_child(_add_project(child, fields), "Filter")

    def test_passthrough_project_does_not_hide_filter(self):
        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        filt = _unary("Filter", rel, output=fields)
        child = _unary("View", _cast_identity_project(fields, _identity_project(fields, filt)), output=fields)
        _assert_unsupported_child(_add_project(child, fields), "Filter")

    def test_identity_project_over_sort_is_rejected_as_sort(self):
        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        inner = _identity_project([_attr("result")], _unary("Sort", rel, output=fields))
        _assert_unsupported_child(_add_project(inner, fields), "Sort")

    def test_extract_sql_rejects_filter_before_checker(self):
        fields = [_attr("a"), _attr("b")]
        child = _unary("Filter", _leaf("LocalRelation", fields), output=fields)
        plan = _add_project(child, fields)
        spark = MagicMock()
        qe = spark.sql.return_value._jdf.queryExecution()
        qe.optimizedPlan.return_value = plan
        qe.analyzed.return_value = plan
        with self.assertRaises(Unsupported) as ctx:
            extract_sql(spark, "SELECT a + b AS result FROM t WHERE a > 0", OverflowMode.ANSI)
        self.assertEqual(ctx.exception.reason, "unsupported Project child Filter")

    def test_constant_project_over_pruned_empty_leaf_fails_closed(self):
        """Catalyst may fold `SELECT 1 + 1 FROM t` and prune every input column."""
        one = JNode("Literal", value=1, dtype=_int_type(), nullable=False)
        two = _add(one, one)
        rel = _leaf("LocalRelation", [])
        plan = _project([_alias("result", two)], rel)
        with self.assertRaises(Unsupported) as ctx:
            extract_plan(plan, OverflowMode.ANSI)
        self.assertEqual(ctx.exception.reason, "input relation has no columns")
        with self.assertRaises(Unsupported) as ctx:
            freeze_plan(plan, OverflowMode.ANSI)
        self.assertEqual(ctx.exception.reason, "input relation has no columns")

    def test_empty_passthrough_project_does_not_hide_a_scan(self):
        fields = [_attr("a"), _attr("b")]
        empty = _project([], _leaf("LocalRelation", fields), output=[])
        _assert_unsupported_child(_add_project(empty, fields), "Project")

    def test_reassociated_add_null_int_max_does_not_overflow(self):
        """F-054: `(b + a) + 1` is NULL; analyzed `(b + 1) + a` overflows."""
        from rattle_spark.catalyst import eval_snapshot

        fields = [_attr("a"), _attr("b")]
        rel = _leaf("LocalRelation", fields)
        one = JNode("Literal", value=1, dtype=_int_type(), nullable=False)
        analyzed = _project(
            [_alias("result", _add(_add(fields[1], one), fields[0]))], rel, output=fields
        )
        optimized = _project(
            [_alias("result", _add(_add(fields[1], fields[0]), one))], rel, output=fields
        )
        row_null = {"a": None, "b": 2147483647}
        row_zero = {"a": 0, "b": 2147483647}
        with self.assertRaises(OverflowError_):
            eval_snapshot(freeze_plan(analyzed, OverflowMode.ANSI), row_null)
        self.assertEqual(eval_snapshot(freeze_plan(optimized, OverflowMode.ANSI), row_null), [None])
        with self.assertRaises(OverflowError_):
            eval_snapshot(freeze_plan(optimized, OverflowMode.ANSI), row_zero)


def _identity_view(fields: list[JNode], leaf: JNode, name: str = "t") -> JNode:
    view = _unary("View", leaf, output=fields)
    view._desc = JDesc(name)
    return _unary("SubqueryAlias", view, output=fields)


def _catalog_alias(fields: list[JNode], leaf: JNode, identifier: str) -> JNode:
    alias = _unary("SubqueryAlias", leaf, output=fields)
    alias._identifier = identifier
    return alias


def _spark_with_table(leaf: JNode):
    spark = MagicMock()
    spark.table.return_value._jdf.queryExecution().optimizedPlan.return_value = leaf
    return spark


class SourceBindingTests(unittest.TestCase):
    def test_identity_view_over_leaf_binds(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        leaf = _leaf("LogicalRDD", fields)
        analyzed = _add_project(_identity_view(fields, leaf), fields)
        optimized = _add_project(leaf, fields)
        self.assertEqual(require_source_binding(analyzed, optimized, _spark_with_table(leaf)), "t")

    def test_parquet_identity_view_binds(self):
        fields = [_attr("a", expr_id=7), _attr("b", expr_id=8)]
        leaf = _leaf("LogicalRelation", fields)
        analyzed = _add_project(_identity_view(fields, leaf, "pq"), fields)
        optimized = _add_project(leaf, fields)
        self.assertEqual(
            require_source_binding(analyzed, optimized, _spark_with_table(leaf)), "pq"
        )

    def test_view_wrapping_project_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        rel = _leaf("LogicalRDD", fields)
        inner = _add_project(rel, fields)
        view = _unary("View", inner, output=fields)
        view._desc = JDesc("v")
        analyzed = _add_project(_unary("SubqueryAlias", view, output=fields), fields)
        optimized = _add_project(rel, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(rel))
        self.assertEqual(ctx.exception.reason, "unsupported Project child Project")

    def test_passthrough_rename_under_view_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        rel = _leaf("LogicalRDD", fields)
        renamed = _identity_project(fields, rel)
        view = _unary("View", renamed, output=fields)
        view._desc = JDesc("w")
        analyzed = _add_project(_unary("SubqueryAlias", view, output=fields), fields)
        optimized = _add_project(rel, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(rel))
        self.assertEqual(ctx.exception.reason, "unsupported Project child Project")

    def test_subquery_project_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        rel = _leaf("LogicalRDD", fields)
        child = _unary("SubqueryAlias", _identity_project(fields, rel), output=fields)
        analyzed = _add_project(child, fields)
        optimized = _add_project(rel, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(rel))
        self.assertEqual(ctx.exception.reason, "unsupported Project child Project")

    def test_cte_root_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        rel = _leaf("LogicalRDD", fields)
        analyzed = _unary("WithCTE", _add_project(rel, fields), output=fields)
        optimized = _add_project(rel, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(rel))
        self.assertEqual(ctx.exception.reason, "unsupported Project child WithCTE")

    def test_filter_under_project_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        rel = _leaf("LogicalRDD", fields)
        child = _unary("Filter", rel, output=fields)
        analyzed = _add_project(child, fields)
        optimized = _add_project(child, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(rel))
        self.assertEqual(ctx.exception.reason, "unsupported Project child Filter")

    def test_table_plan_project_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        leaf = _leaf("LogicalRDD", fields)
        analyzed = _add_project(_identity_view(fields, leaf), fields)
        optimized = _add_project(leaf, fields)
        table_project = _identity_project(fields, leaf)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(table_project))
        self.assertEqual(ctx.exception.reason, "unsupported Project child Project")

    def test_exprid_mismatch_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        other = [_attr("a", expr_id=10), _attr("b", expr_id=11)]
        leaf = _leaf("LogicalRDD", fields)
        table_leaf = _leaf("LogicalRDD", other)
        analyzed = _add_project(_identity_view(fields, leaf), fields)
        optimized = _add_project(leaf, fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(table_leaf))
        self.assertEqual(ctx.exception.reason, "optimized leaf does not match the source table")

    def test_direct_catalog_leaf_binds(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        leaf = _leaf("LogicalRelation", fields)
        analyzed = _add_project(_catalog_alias(fields, leaf, "spark_catalog.default.mt"), fields)
        optimized = _add_project(leaf, fields)
        self.assertEqual(
            require_source_binding(analyzed, optimized, _spark_with_table(leaf)),
            "spark_catalog.default.mt",
        )

    def test_qualified_catalog_leaf_binds_via_catalog_table(self):
        fields = [_attr("a", expr_id=3), _attr("b", expr_id=4)]
        leaf = _leaf("LogicalRelation", fields)
        leaf._catalog = JDesc("spark_catalog.default.bt")
        analyzed = _add_project(_catalog_alias(fields, leaf, "bt"), fields)
        optimized = _add_project(leaf, fields)
        self.assertEqual(
            require_source_binding(analyzed, optimized, _spark_with_table(leaf)),
            "spark_catalog.default.bt",
        )

    def test_direct_local_relation_without_table_is_rejected(self):
        fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        leaf = _leaf("LocalRelation", fields)
        analyzed = _add_project(_catalog_alias(fields, leaf, "v"), fields)
        optimized = _add_project(leaf, fields)
        spark = MagicMock()
        spark.table.side_effect = Exception("TABLE_OR_VIEW_NOT_FOUND")
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, spark)
        self.assertEqual(ctx.exception.reason, "source table 'v' is not a leaf relation")

    def test_view_output_exprid_mismatch_is_rejected(self):
        leaf_fields = [_attr("a", expr_id=1), _attr("b", expr_id=2)]
        view_fields = [_attr("a", expr_id=9), _attr("b", expr_id=2)]
        leaf = _leaf("LogicalRDD", leaf_fields)
        view = _unary("View", leaf, output=view_fields)
        view._desc = JDesc("t")
        analyzed = _add_project(_unary("SubqueryAlias", view, output=view_fields), view_fields)
        optimized = _add_project(leaf, leaf_fields)
        with self.assertRaises(UnsupportedPlanError) as ctx:
            require_source_binding(analyzed, optimized, _spark_with_table(leaf))
        self.assertEqual(ctx.exception.reason, "view output does not match the leaf relation")


class EngineFallbackTests(unittest.TestCase):
    def _spark_with_plan(self, plan: JNode):
        spark = MagicMock()
        spark.conf.get.return_value = "true"
        frame = MagicMock()
        qe = frame._jdf.queryExecution()
        qe.optimizedPlan.return_value = plan
        qe.analyzed.return_value = plan
        frame.columns = ["result"]
        frame.collect.return_value = [(3,)]
        spark.sql.return_value = frame
        return spark

    def test_filter_falls_back_in_execute_sql_and_explain_sql(self):
        fields = [_attr("a"), _attr("b")]
        child = _unary("Filter", _leaf("LocalRelation", fields), output=fields)
        plan = _add_project(child, fields)
        spark = self._spark_with_plan(plan)
        sql = "SELECT a + b AS result FROM t WHERE a > 0"
        with patch("rattle_spark.engine.libraries_ready", return_value=True):
            result = execute_sql(spark, sql)
        self.assertEqual(result.backend, "spark")
        self.assertEqual(result.fallback_reason, "unsupported Project child Filter")
        self.assertEqual(result.rows, [(3,)])

        explained = explain_sql(spark, sql)
        self.assertFalse(explained["supported"])
        self.assertEqual(explained["backend"], "spark")
        self.assertEqual(explained["fallback_reason"], "unsupported Project child Filter")

    def test_nested_project_falls_back_in_explain_sql(self):
        fields = [_attr("a"), _attr("b")]
        inner = _add_project(_leaf("LocalRelation", fields), fields)
        plan = _add_project(inner, fields)
        spark = self._spark_with_plan(plan)
        explained = explain_sql(spark, "SELECT result FROM (SELECT a + b AS result FROM t) s")
        self.assertFalse(explained["supported"])
        self.assertEqual(explained["fallback_reason"], "unsupported Project child Project")


if __name__ == "__main__":
    unittest.main()
