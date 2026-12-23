"""Frozen snapshot of an optimized Catalyst expression tree.

Live Spark executes `QueryExecution.optimizedPlan()`, not `analyzed()`.
Extraction still freezes and translates that optimized tree (F-054). Input
binding also inspects `analyzed()` and `spark.table(source).optimizedPlan()`
so inlined views, subqueries, and CTEs fail closed instead of loading the
wrong columns (F-058 / F-059).
The snapshot stores Spark class names (`GreaterThan`, `And`, `CaseWhen`, ...)
and is independent of `rattle-spark-ir/1`. A checker interprets this tree
with Spark 4.3 semantics and compares that interpretation to the extracted IR.
The snapshot walker records class names; it does not map them to IR operators.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

from rattle_spark.types import (
    DataType,
    OverflowError_,
    OverflowMode,
    SqlValue,
    fits_int,
    wrap_int,
)

CATALYST_INT = "IntegerType"
CATALYST_LONG = "LongType"
CATALYST_BOOL = "BooleanType"
CATALYST_NULL = "NullType"

_CMP = {
    "EqualTo": lambda left, right: left == right,
    "LessThan": lambda left, right: left < right,
    "LessThanOrEqual": lambda left, right: left <= right,
    "GreaterThan": lambda left, right: left > right,
    "GreaterThanOrEqual": lambda left, right: left >= right,
}

_ARITH = {
    "Add": lambda left, right: left + right,
    "Subtract": lambda left, right: left - right,
    "Multiply": lambda left, right: left * right,
}


class Unsupported(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class UnsupportedPlanError(Unsupported):
    """Plan shape is outside the extractable leaf-projection subset."""


@dataclass(frozen=True)
class CatalystField:
    name: str
    dtype: str
    nullable: bool

    def to_json(self) -> dict:
        return {"name": self.name, "dtype": self.dtype, "nullable": self.nullable}

    @staticmethod
    def from_json(payload: dict) -> "CatalystField":
        return CatalystField(payload["name"], payload["dtype"], bool(payload["nullable"]))


@dataclass(frozen=True)
class CatalystNode:
    """One optimized Catalyst expression, frozen without IR operator names."""

    cls: str
    dtype: str
    nullable: bool
    attrs: tuple[tuple[str, object], ...] = ()
    children: tuple["CatalystNode", ...] = ()

    def get(self, key: str, default: object = None) -> object:
        for name, value in self.attrs:
            if name == key:
                return value
        return default

    def to_json(self) -> dict:
        return {
            "cls": self.cls,
            "dtype": self.dtype,
            "nullable": self.nullable,
            "attrs": {key: value for key, value in self.attrs},
            "children": [child.to_json() for child in self.children],
        }

    @staticmethod
    def from_json(payload: dict) -> "CatalystNode":
        attrs = tuple(sorted((str(key), _json_attr(value)) for key, value in payload.get("attrs", {}).items()))
        children = tuple(CatalystNode.from_json(child) for child in payload.get("children", []))
        return CatalystNode(
            cls=payload["cls"],
            dtype=payload["dtype"],
            nullable=bool(payload["nullable"]),
            attrs=attrs,
            children=children,
        )


@dataclass(frozen=True)
class CatalystSnapshot:
    """Frozen optimized projection, captured before IR extraction."""

    overflow: OverflowMode
    inputs: tuple[CatalystField, ...]
    outputs: tuple[tuple[str, CatalystNode], ...]
    source: str = ""

    def to_json(self) -> dict:
        return {
            "overflow": self.overflow.value,
            "source": self.source,
            "inputs": [field.to_json() for field in self.inputs],
            "outputs": [{"name": name, "expr": expr.to_json()} for name, expr in self.outputs],
        }

    def to_json_text(self) -> str:
        return json.dumps(self.to_json(), indent=2, sort_keys=True) + "\n"

    @staticmethod
    def from_json(payload: dict) -> "CatalystSnapshot":
        outputs = tuple((item["name"], CatalystNode.from_json(item["expr"])) for item in payload["outputs"])
        return CatalystSnapshot(
            overflow=OverflowMode(payload["overflow"]),
            inputs=tuple(CatalystField.from_json(field) for field in payload["inputs"]),
            outputs=outputs,
            source=str(payload.get("source", "")),
        )

    @staticmethod
    def from_json_text(text: str) -> "CatalystSnapshot":
        return CatalystSnapshot.from_json(json.loads(text))


def simple_name(obj: Any) -> str:
    return obj.getClass().getSimpleName().rstrip("$")


def spark_dtype_name(java_type: Any) -> str:
    name = simple_name(java_type)
    if name not in {CATALYST_BOOL, CATALYST_INT, CATALYST_LONG, CATALYST_NULL}:
        raise Unsupported(f"unsupported type {name}")
    return name


# Optimized leaf scan relations the extractor may project over. Range,
# OneRowRelation, and UnresolvedRelation are intentionally absent: Range is
# not a table scan this pipeline can load, OneRowRelation is SELECT without
# FROM, and optimizedPlan() never yields UnresolvedRelation. ConvertToLocalRelation
# may replace Project(LocalRelation) with a *result* LocalRelation at the root;
# freeze_plan still requires a Project root, so that collapse fails closed.
LEAF_SCAN_RELATIONS = frozenset(
    {
        "LocalRelation",
        "LogicalRelation",
        "InMemoryRelation",
        "DataSourceV2Relation",
        "DataSourceV2ScanRelation",
        "HiveTableRelation",
        "ExternalRDD",
        "LogicalRDD",
    }
)


def strip_aliases(node: Any) -> Any:
    """Peel SubqueryAlias and View wrappers only.

    Does not skip Filter, Project, Join, Limit, or other operators. A VIEW
    whose body is Project(Filter(...)) is therefore exposed as that inner
    plan, and require_leaf_relation rejects it instead of hiding the Filter.
    """
    while simple_name(node) in {"SubqueryAlias", "View"}:
        node = node.child()
    return node


def peel_subquery_alias(node: Any) -> Any:
    """Peel SubqueryAlias wrappers only. Does not skip View or Project."""
    while simple_name(node) == "SubqueryAlias":
        node = node.child()
    return node


def require_leaf_relation(child: Any) -> Any:
    """Reject Project children that are not optimized leaf scans.

    Filter, Join, Sort, Limit, computed nested Project, Range, and similar
    operators must not be dropped: extracting only the outer projection would
    silently compute over the wrong row set. The allowlist is the same for
    analyzed and optimized trees. Spark VALUES / temp-view analysis inserts
    identity and CAST-attribute Projects under View; those passthrough
    wrappers are peeled so a real LocalRelation (or other allowlisted scan)
    can be recognized without hiding a Filter. Empty Projects (column pruning
    that dropped every attribute) are not passthrough and fail closed.

    Schema is still taken from `child` itself. This function only checks that
    the descendant scan is a leaf.
    """
    node = child
    for _ in range(64):
        node = strip_aliases(node)
        cls = simple_name(node)
        if cls in LEAF_SCAN_RELATIONS:
            _require_zero_plan_children(node, cls)
            return child
        if cls == "Project" and _is_passthrough_project(node):
            node = node.child()
            continue
        raise Unsupported(f"unsupported Project child {cls}")
    raise Unsupported(f"unsupported Project child {simple_name(node)}")


def _require_zero_plan_children(node: Any, cls: str) -> None:
    children = getattr(node, "children", None)
    if not callable(children):
        return
    seq = children()
    size = getattr(seq, "size", None)
    if callable(size) and int(size()) != 0:
        raise Unsupported(f"unsupported Project child {cls}")


def _is_passthrough_project(node: Any) -> bool:
    """True when every projected expression is an attribute, rename, or CAST of one."""
    project_list = getattr(node, "projectList", None)
    if not callable(project_list):
        return False
    exprs = project_list()
    size = getattr(exprs, "size", None)
    if not callable(size) or int(size()) == 0:
        return False
    for index in range(int(size())):
        if not _is_passthrough_expr(exprs.apply(index)):
            return False
    return True


def _is_passthrough_expr(expr: Any) -> bool:
    cls = simple_name(expr)
    if cls in {"Alias", "Cast"}:
        child = getattr(expr, "child", None)
        return callable(child) and _is_passthrough_expr(child())
    return cls == "AttributeReference"


def optimized_plan(frame: Any) -> Any:
    """Return the logical plan live Spark executes (`QueryExecution.optimizedPlan`)."""
    return frame._jdf.queryExecution().optimizedPlan()


def analyzed_plan(frame: Any) -> Any:
    """Return the analyzed logical plan (`QueryExecution.analyzed`)."""
    return frame._jdf.queryExecution().analyzed()


def output_signature(node: Any) -> tuple[tuple[str, int], ...]:
    """Column names paired with Catalyst ExprId ids, in output order."""
    output = node.output()
    signature = []
    for index in range(int(output.size())):
        attr = output.apply(index)
        signature.append((str(attr.name()), int(attr.exprId().id())))
    return tuple(signature)


def _leaf_scan(node: Any) -> Optional[Any]:
    """Return `node` if it is an allowlisted scan with no plan children."""
    node = peel_subquery_alias(node)
    cls = simple_name(node)
    if cls not in LEAF_SCAN_RELATIONS:
        return None
    _require_zero_plan_children(node, cls)
    return node


def _walk_to_leaf(node: Any) -> Any:
    """Walk passthrough Projects and aliases down to the allowlisted scan."""
    current = node
    for _ in range(64):
        current = strip_aliases(current)
        cls = simple_name(current)
        if cls in LEAF_SCAN_RELATIONS:
            _require_zero_plan_children(current, cls)
            return current
        if cls == "Project" and _is_passthrough_project(current):
            current = current.child()
            continue
        raise Unsupported(f"unsupported Project child {cls}")
    raise Unsupported(f"unsupported Project child {simple_name(current)}")


def _catalog_table_name(view: Any) -> str:
    return _desc_table_name(view.desc())


def _desc_table_name(desc: Any) -> str:
    qualified = getattr(desc, "qualifiedName", None)
    if callable(qualified):
        name = str(qualified()).strip()
        if name:
            return name
    ident = desc.identifier()
    unquoted = getattr(ident, "unquotedString", None)
    if callable(unquoted):
        return str(unquoted())
    return str(ident.table())


def _logical_relation_catalog_name(node: Any) -> Optional[str]:
    getter = getattr(node, "catalogTable", None)
    if not callable(getter):
        return None
    try:
        option = getter()
    except Exception:
        return None
    defined = getattr(option, "isDefined", None)
    if not callable(defined) or not bool(defined()):
        return None
    getter = getattr(option, "get", None)
    if not callable(getter):
        return None
    return _desc_table_name(getter())


def _innermost_alias_identifier(node: Any) -> Optional[str]:
    ident = None
    current = node
    while simple_name(current) == "SubqueryAlias":
        raw = current.identifier()
        unquoted = getattr(raw, "unquotedString", None)
        ident = str(unquoted()) if callable(unquoted) else str(raw)
        current = current.child()
    return ident


def require_source_binding(analyzed: Any, optimized: Any, spark: Any) -> str:
    """Fail closed unless analyzed and optimized plans bind to the same leaf.

    Spark 4.0.1 `df.createOrReplaceTempView` / parquet temp views are
    `Project → SubqueryAlias → View → LogicalRDD|LogicalRelation` in
    `analyzed()`, with the View's output ExprIds identical to the leaf.
    Managed catalog tables (`saveAsTable`, `db.table`) have no View wrapper:
    `Project → SubqueryAlias → LogicalRelation` (F-062). Computed, swapped,
    and renamed views wrap a `Project` under `View`. Subqueries keep an inner
    `Project` after `SubqueryAlias`. CTEs are `WithCTE`. Optimizer inlining
    would otherwise extract expressions over the base table while input
    loading still reads the view (F-058 / F-059).

    `optimizedPlan()` is still the tree that is frozen and translated, so
    F-054 `(b + 1) + a` reassociation is preserved. The source table's
    optimized plan must itself be the same leaf scan with identical names
    and ExprIds.
    """
    root = peel_subquery_alias(analyzed)
    cls = simple_name(root)
    if cls == "WithCTE":
        raise UnsupportedPlanError("unsupported Project child WithCTE")
    if cls != "Project":
        raise UnsupportedPlanError(f"plan root is {cls}, not Project")
    raw_child = root.child()
    child = peel_subquery_alias(raw_child)
    child_cls = simple_name(child)
    if child_cls == "View":
        leaf = _leaf_scan(child.child())
        if leaf is None:
            inner = peel_subquery_alias(child.child())
            raise UnsupportedPlanError(f"unsupported Project child {simple_name(inner)}")
        if output_signature(child) != output_signature(leaf):
            raise UnsupportedPlanError("view output does not match the leaf relation")
        source_name = _catalog_table_name(child)
    else:
        leaf = _leaf_scan(child)
        if leaf is None:
            raise UnsupportedPlanError(f"unsupported Project child {child_cls}")
        source_name = _logical_relation_catalog_name(leaf) or _innermost_alias_identifier(
            raw_child
        )
        if not source_name:
            raise UnsupportedPlanError(f"unsupported Project child {child_cls}")

    opt_root = peel_subquery_alias(optimized)
    if simple_name(opt_root) != "Project":
        raise UnsupportedPlanError(f"plan root is {simple_name(opt_root)}, not Project")
    opt_child = peel_subquery_alias(opt_root.child())
    require_leaf_relation(opt_child)
    opt_leaf = _walk_to_leaf(opt_child)

    try:
        table_plan = peel_subquery_alias(optimized_plan(spark.table(source_name)))
    except Unsupported:
        raise
    except Exception as exc:
        raise UnsupportedPlanError(
            f"source table {source_name!r} is not a leaf relation"
        ) from exc
    table_leaf = _leaf_scan(table_plan)
    if table_leaf is None:
        raise UnsupportedPlanError(f"unsupported Project child {simple_name(table_plan)}")
    if output_signature(opt_leaf) != output_signature(table_leaf):
        raise UnsupportedPlanError("optimized leaf does not match the source table")
    return source_name


def freeze_sql(spark: Any, sql: str, overflow: OverflowMode) -> CatalystSnapshot:
    snapshot = freeze_plan(optimized_plan(spark.sql(sql)), overflow)
    return CatalystSnapshot(
        overflow=snapshot.overflow,
        inputs=snapshot.inputs,
        outputs=snapshot.outputs,
        source=sql,
    )


def freeze_plan(plan: Any, overflow: OverflowMode) -> CatalystSnapshot:
    """Walk the optimized Catalyst plan and freeze class names, not IR operators."""
    node = strip_aliases(plan)
    if simple_name(node) != "Project":
        raise Unsupported(f"plan root is {simple_name(node)}, not Project")
    child = strip_aliases(node.child())
    require_leaf_relation(child)
    inputs = _freeze_inputs(child)
    outputs = []
    project_list = node.projectList()
    for i in range(project_list.size()):
        expr = project_list.apply(i)
        name, body = _alias(expr)
        outputs.append((name, freeze_expr(body)))
    if not outputs:
        raise Unsupported("projection is empty")
    return CatalystSnapshot(
        overflow=overflow,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
    )


def freeze_expr(expr: Any) -> CatalystNode:
    cls = simple_name(expr)
    dtype = spark_dtype_name(expr.dataType())
    nullable = bool(expr.nullable())
    if cls == "Alias":
        return freeze_expr(expr.child())
    if cls == "AttributeReference":
        return CatalystNode(
            cls=cls,
            dtype=dtype,
            nullable=nullable,
            attrs=(("name", str(expr.name())),),
        )
    if cls == "Literal":
        return CatalystNode(
            cls=cls,
            dtype=dtype,
            nullable=nullable,
            attrs=(("value", _literal_value(expr, dtype)),),
        )
    if cls == "Cast":
        return CatalystNode(cls=cls, dtype=dtype, nullable=nullable, children=(freeze_expr(expr.child()),))
    if cls in {"IsNull", "IsNotNull", "Not", "UnaryMinus"}:
        return CatalystNode(cls=cls, dtype=dtype, nullable=nullable, children=(freeze_expr(expr.child()),))
    if cls in {"And", "Or", "Add", "Subtract", "Multiply"} | set(_CMP):
        if cls == "EqualNullSafe":
            raise Unsupported(cls)
        return CatalystNode(
            cls=cls,
            dtype=dtype,
            nullable=nullable,
            children=(freeze_expr(expr.left()), freeze_expr(expr.right())),
        )
    if cls == "Coalesce":
        return _freeze_coalesce(expr, dtype, nullable)
    if cls == "If":
        return _freeze_if(expr, dtype, nullable)
    if cls == "CaseWhen":
        children: list[CatalystNode] = []
        raw = expr.branches()
        for i in range(raw.size()):
            pair = raw.apply(i)
            children.append(freeze_expr(pair._1()))
            children.append(freeze_expr(pair._2()))
        else_value = expr.elseValue()
        has_else = bool(else_value.isDefined())
        if has_else:
            children.append(freeze_expr(else_value.get()))
        return CatalystNode(
            cls=cls,
            dtype=dtype,
            nullable=nullable,
            attrs=(("branches", int(raw.size())), ("has_else", has_else)),
            children=tuple(children),
        )
    raise Unsupported(f"unsupported expression {cls}")


def eval_snapshot(snapshot: CatalystSnapshot, row: Union[Sequence[SqlValue], dict[str, SqlValue]]) -> list[SqlValue]:
    env = _env(snapshot, row)
    return [eval_catalyst(expr, env, snapshot.overflow) for _, expr in snapshot.outputs]


def eval_catalyst(node: CatalystNode, env: dict[str, SqlValue], overflow: OverflowMode) -> SqlValue:
    """Independent Spark 4.3 interpreter. Does not consult the IR or extractor maps."""
    cls = node.cls
    if cls == "AttributeReference":
        name = str(node.get("name"))
        if name not in env:
            raise KeyError(f"column {name} is not an input attribute")
        return env[name]
    if cls == "Literal":
        return node.get("value")  # type: ignore[return-value]
    if cls == "Cast":
        child = eval_catalyst(node.children[0], env, overflow)
        return _cast(child, node.children[0].dtype, node.dtype, overflow)
    if cls == "IsNull":
        return eval_catalyst(node.children[0], env, overflow) is None
    if cls == "IsNotNull":
        return eval_catalyst(node.children[0], env, overflow) is not None
    if cls == "Not":
        value = eval_catalyst(node.children[0], env, overflow)
        if value is None:
            return None
        return not bool(value)
    if cls == "And":
        left = eval_catalyst(node.children[0], env, overflow)
        if left is False:
            return False
        right = eval_catalyst(node.children[1], env, overflow)
        if right is False:
            return False
        if left is True and right is True:
            return True
        return None
    if cls == "Or":
        left = eval_catalyst(node.children[0], env, overflow)
        if left is True:
            return True
        right = eval_catalyst(node.children[1], env, overflow)
        if right is True:
            return True
        if left is False and right is False:
            return False
        return None
    if cls in _CMP:
        left = eval_catalyst(node.children[0], env, overflow)
        if left is None:
            return None
        right = eval_catalyst(node.children[1], env, overflow)
        if right is None:
            return None
        return _CMP[cls](left, right)
    if cls in _ARITH:
        left = eval_catalyst(node.children[0], env, overflow)
        if left is None:
            return None
        right = eval_catalyst(node.children[1], env, overflow)
        if right is None:
            return None
        return _arith(_ARITH[cls](int(left), int(right)), node.dtype, overflow)
    if cls == "UnaryMinus":
        child = eval_catalyst(node.children[0], env, overflow)
        if child is None:
            return None
        return _arith(-int(child), node.dtype, overflow)
    if cls == "CaseWhen":
        n_branches = int(node.get("branches", 0))
        for index in range(n_branches):
            taken = eval_catalyst(node.children[index * 2], env, overflow)
            if taken is True:
                return eval_catalyst(node.children[index * 2 + 1], env, overflow)
        if bool(node.get("has_else", False)):
            return eval_catalyst(node.children[n_branches * 2], env, overflow)
        return None
    if cls == "Coalesce":
        if len(node.children) < 2:
            raise Unsupported("COALESCE needs at least two arguments")
        for child in node.children:
            value = eval_catalyst(child, env, overflow)
            if value is not None:
                return value
        return None
    if cls == "If":
        if len(node.children) != 3:
            raise Unsupported("IF needs predicate, trueValue, falseValue")
        taken = eval_catalyst(node.children[0], env, overflow)
        # Spark ANSI: only TRUE takes trueValue. NULL/FALSE take falseValue
        # (NULLIF / IF short-circuit: the unchosen branch is not evaluated).
        if taken is True:
            return eval_catalyst(node.children[1], env, overflow)
        return eval_catalyst(node.children[2], env, overflow)
    raise Unsupported(f"unsupported expression {cls}")


def catalyst_literals(node: CatalystNode) -> list[int]:
    found: list[int] = []
    if node.cls == "Literal" and isinstance(node.get("value"), int):
        found.append(int(node.get("value")))  # type: ignore[arg-type]
    for child in node.children:
        found.extend(catalyst_literals(child))
    return found


def dtype_from_catalyst(name: str) -> DataType:
    if name == CATALYST_BOOL:
        return DataType.BOOL
    if name == CATALYST_INT:
        return DataType.INT32
    if name == CATALYST_LONG:
        return DataType.INT64
    if name == CATALYST_NULL:
        return DataType.NULL
    raise Unsupported(f"unsupported type {name}")


def _freeze_coalesce(expr: Any, dtype: str, nullable: bool) -> CatalystNode:
    """Freeze Spark ``Coalesce`` with ANSI type/nullability checks.

    Spark and ``extract.py`` / ``ir_build.coalesce`` agree: at least two
    arguments, a single result type, and the result is nullable iff every
    argument is nullable. Later children are not evaluated once a non-NULL
    value is found (overflow of a fallback is skipped).
    """
    kids = expr.children()
    children = tuple(freeze_expr(kids.apply(i)) for i in range(int(kids.size())))
    if len(children) < 2:
        raise Unsupported("COALESCE needs at least two arguments")
    for child in children:
        if child.dtype != dtype:
            raise Unsupported(f"COALESCE dtype mismatch {dtype} vs {child.dtype}")
    expected_nullable = all(child.nullable for child in children)
    if bool(nullable) != expected_nullable:
        raise Unsupported(
            "COALESCE nullability must be true iff every argument is nullable"
        )
    return CatalystNode(cls="Coalesce", dtype=dtype, nullable=nullable, children=children)


def if_children(expr: Any) -> tuple[Any, Any, Any]:
    """Return ``(predicate, trueValue, falseValue)`` from a Catalyst ``If``.

    Prefers named accessors (live Spark); falls back to ``children()`` so the
    unit-test ``JNode`` mock and older wrappers still freeze.
    """
    pred_fn = getattr(expr, "predicate", None)
    true_fn = getattr(expr, "trueValue", None)
    false_fn = getattr(expr, "falseValue", None)
    if callable(pred_fn) and callable(true_fn) and callable(false_fn):
        return pred_fn(), true_fn(), false_fn()
    kids_fn = getattr(expr, "children", None)
    if not callable(kids_fn):
        raise Unsupported("IF needs predicate, trueValue, falseValue")
    kids = kids_fn()
    if int(kids.size()) != 3:
        raise Unsupported("IF needs predicate, trueValue, falseValue")
    return kids.apply(0), kids.apply(1), kids.apply(2)


def _freeze_if(expr: Any, dtype: str, nullable: bool) -> CatalystNode:
    """Freeze Spark ``If`` with ANSI type/nullability checks.

    Spark SQL ``IF(cond, t, f)`` and the ``NULLIF(a, b)`` rewrite
    ``If(EqualTo(a, b), Literal(null), a)`` share this node. Predicate must
    be boolean. ``NULL`` predicate takes ``falseValue``. Result nullability
    is ``trueValue.nullable OR falseValue.nullable`` (a NULL cond does not
    by itself make the result NULL). Untaken-branch overflow is skipped.
    """
    pred_j, true_j, false_j = if_children(expr)
    pred = freeze_expr(pred_j)
    true_v = freeze_expr(true_j)
    false_v = freeze_expr(false_j)
    if pred.dtype != CATALYST_BOOL:
        raise Unsupported("IF predicate must be boolean")
    for branch in (true_v, false_v):
        if branch.dtype not in {dtype, CATALYST_NULL} and dtype != CATALYST_NULL:
            raise Unsupported(f"IF dtype mismatch {dtype} vs {branch.dtype}")
    expected_nullable = true_v.nullable or false_v.nullable or dtype == CATALYST_NULL
    if bool(nullable) != expected_nullable:
        raise Unsupported(
            "IF nullability must be true iff either branch is nullable"
        )
    return CatalystNode(
        cls="If",
        dtype=dtype,
        nullable=nullable,
        children=(pred, true_v, false_v),
    )


def _freeze_inputs(child: Any) -> list[CatalystField]:
    output = child.output()
    fields = []
    for i in range(output.size()):
        attr = output.apply(i)
        fields.append(
            CatalystField(
                name=str(attr.name()),
                dtype=spark_dtype_name(attr.dataType()),
                nullable=bool(attr.nullable()),
            )
        )
    if not fields:
        raise Unsupported("input relation has no columns")
    return fields


def _alias(expr: Any) -> tuple[str, Any]:
    if simple_name(expr) == "Alias":
        return str(expr.name()), expr.child()
    return str(expr.toString()), expr


def _literal_value(expr: Any, dtype: str) -> Optional[Union[bool, int]]:
    raw = expr.value()
    if dtype == CATALYST_NULL or raw is None:
        return None
    if dtype == CATALYST_BOOL:
        return bool(raw)
    if dtype in {CATALYST_INT, CATALYST_LONG}:
        return int(raw)
    raise Unsupported(f"unsupported literal type {dtype}")


def _env(snapshot: CatalystSnapshot, row: Union[Sequence[SqlValue], dict[str, SqlValue]]) -> dict[str, SqlValue]:
    if isinstance(row, dict):
        return dict(row)
    if len(row) != len(snapshot.inputs):
        raise ValueError("row width does not match the snapshot schema")
    return {field.name: value for field, value in zip(snapshot.inputs, row)}


def _cast(value: SqlValue, src: str, dst: str, overflow: OverflowMode) -> SqlValue:
    if value is None:
        return None
    if src == CATALYST_BOOL or dst == CATALYST_BOOL:
        raise TypeError("boolean casts are outside Milestone 1")
    number = int(value)
    if src == dst or dst == CATALYST_LONG:
        return number
    target = dtype_from_catalyst(dst)
    if overflow is OverflowMode.LEGACY:
        return wrap_int(number, target)
    if not fits_int(number, target):
        raise OverflowError_(f"{dst} cast overflow")
    return number


def _arith(raw: int, dtype_name: str, overflow: OverflowMode) -> int:
    dtype = dtype_from_catalyst(dtype_name)
    if overflow is OverflowMode.LEGACY:
        return wrap_int(raw, dtype)
    if not fits_int(raw, dtype):
        raise OverflowError_(f"{dtype_name} arithmetic overflow")
    return raw


def _json_attr(value: object) -> object:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return int(value)
    return value
