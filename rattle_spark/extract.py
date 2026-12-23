"""Extract a supported projection from a Spark optimized plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from rattle_spark.catalyst import (
    CatalystSnapshot,
    Unsupported,
    analyzed_plan,
    freeze_plan,
    if_children,
    optimized_plan,
    require_leaf_relation,
    require_source_binding,
    simple_name,
    spark_dtype_name,
    strip_aliases,
)

if TYPE_CHECKING:
    from rattle_spark.check import CheckResult
from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    Cast,
    CastNull,
    Column,
    Compare,
    Expr,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    Or,
    Project,
)
from rattle_spark.types import DataType, Field, OverflowMode


COMPARE_OPS = {
    "EqualTo": "eq",
    "EqualNullSafe": None,
    "LessThan": "lt",
    "LessThanOrEqual": "le",
    "GreaterThan": "gt",
    "GreaterThanOrEqual": "ge",
}


@dataclass
class Extracted:
    project: Project
    source: str
    plan: str
    snapshot: Optional[CatalystSnapshot] = None
    check: Optional[CheckResult] = None
    source_table: Optional[str] = None


def spark_dtype(java_type: Any) -> DataType:
    name = spark_dtype_name(java_type)
    return {
        "BooleanType": DataType.BOOL,
        "IntegerType": DataType.INT32,
        "LongType": DataType.INT64,
        "NullType": DataType.NULL,
    }[name]


def extract_sql(spark: Any, sql: str, overflow: OverflowMode) -> Extracted:
    df = spark.sql(sql)
    analyzed = analyzed_plan(df)
    plan = optimized_plan(df)
    # Fail closed on view/subquery/CTE inlining before freezing the optimized
    # tree. Extraction still uses optimizedPlan() so F-054 reassociation is
    # preserved; input loading is bound to spark.table(source) only when that
    # table's optimized leaf has the same names and ExprIds.
    source_table = require_source_binding(analyzed, plan, spark)
    snapshot = freeze_plan(plan, overflow)
    project = extract_plan(plan, overflow)
    from rattle_spark.check import require_equivalent

    checked = require_equivalent(snapshot, project)
    return Extracted(
        project=project,
        source=sql,
        plan=plan.toString(),
        snapshot=snapshot,
        check=checked,
        source_table=source_table,
    )


def extract_plan(plan: Any, overflow: OverflowMode) -> Project:
    node = strip_aliases(plan)
    if simple_name(node) != "Project":
        raise Unsupported(f"plan root is {simple_name(node)}, not Project")
    child = strip_aliases(node.child())
    require_leaf_relation(child)
    inputs = _input_fields(child, node)
    outputs = []
    project_list = node.projectList()
    for i in range(project_list.size()):
        expr = project_list.apply(i)
        name, body = _alias(expr)
        body_expr = translate(body, inputs, overflow)
        if body_expr.dtype is DataType.NULL:
            raise Unsupported("untyped NULL result")
        outputs.append((name, body_expr))
    if not outputs:
        raise Unsupported("projection is empty")
    return Project(inputs=tuple(inputs), outputs=tuple(outputs), overflow=overflow)


def _input_fields(child: Any, project: Any) -> list[Field]:
    # Prefer the child's output attributes so names match the optimized expression.
    output = child.output()
    fields = []
    for i in range(output.size()):
        attr = output.apply(i)
        fields.append(
            Field(
                name=str(attr.name()),
                dtype=spark_dtype(attr.dataType()),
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


def translate(expr: Any, inputs: list[Field], overflow: OverflowMode) -> Expr:
    cls = simple_name(expr)
    dtype = spark_dtype(expr.dataType())
    nullable = bool(expr.nullable())

    if cls == "Alias":
        return translate(expr.child(), inputs, overflow)
    if cls == "AttributeReference":
        name = str(expr.name())
        for index, field in enumerate(inputs):
            if field.name == name:
                return Column(
                    dtype=field.dtype,
                    nullable=field.nullable,
                    name=field.name,
                    index=index,
                )
        raise Unsupported(f"column {name} is not an input attribute")
    if cls == "Literal":
        return _literal(expr, dtype, nullable)
    if cls == "Cast":
        child = expr.child()
        if simple_name(child) == "Literal" and simple_name(child.dataType()) == "NullType":
            if dtype not in (DataType.BOOL, DataType.INT32, DataType.INT64):
                raise Unsupported(f"unsupported null cast to {dtype}")
            return CastNull(dtype=dtype, nullable=True)
        child_expr = translate(child, inputs, overflow)
        if dtype not in (DataType.INT32, DataType.INT64):
            raise Unsupported(f"unsupported cast to {dtype}")
        if child_expr.dtype not in (DataType.INT32, DataType.INT64):
            raise Unsupported(f"unsupported cast from {child_expr.dtype}")
        if child_expr.dtype is dtype:
            return child_expr
        return Cast(
            dtype=dtype,
            nullable=child_expr.nullable,
            child=child_expr,
            overflow=overflow,
        )
    if cls == "IsNull":
        child = translate(expr.child(), inputs, overflow)
        return IsNull(dtype=DataType.BOOL, nullable=False, child=child)
    if cls == "IsNotNull":
        child = translate(expr.child(), inputs, overflow)
        return IsNotNull(dtype=DataType.BOOL, nullable=False, child=child)
    if cls == "Not":
        child = translate(expr.child(), inputs, overflow)
        return Not(dtype=DataType.BOOL, nullable=child.nullable, child=child)
    if cls == "And":
        left = translate(expr.left(), inputs, overflow)
        right = translate(expr.right(), inputs, overflow)
        return And(dtype=DataType.BOOL, nullable=left.nullable or right.nullable, left=left, right=right)
    if cls == "Or":
        left = translate(expr.left(), inputs, overflow)
        right = translate(expr.right(), inputs, overflow)
        return Or(dtype=DataType.BOOL, nullable=left.nullable or right.nullable, left=left, right=right)
    if cls in COMPARE_OPS:
        op = COMPARE_OPS[cls]
        if op is None:
            raise Unsupported(cls)
        left = translate(expr.left(), inputs, overflow)
        right = translate(expr.right(), inputs, overflow)
        if left.dtype != right.dtype:
            raise Unsupported("comparison operands have different types")
        return Compare(
            dtype=DataType.BOOL,
            nullable=left.nullable or right.nullable,
            op=op,
            left=left,
            right=right,
        )
    if cls in {"Add", "Subtract", "Multiply"}:
        left = translate(expr.left(), inputs, overflow)
        right = translate(expr.right(), inputs, overflow)
        if dtype not in (DataType.INT32, DataType.INT64):
            raise Unsupported(f"arithmetic result type {dtype}")
        op = {"Add": "add", "Subtract": "sub", "Multiply": "mul"}[cls]
        return Arith(
            dtype=dtype,
            nullable=left.nullable or right.nullable,
            op=op,
            left=left,
            right=right,
            overflow=overflow,
        )
    if cls == "UnaryMinus":
        child = translate(expr.child(), inputs, overflow)
        zero = Literal(dtype=child.dtype, nullable=False, value=0)
        return Arith(
            dtype=child.dtype,
            nullable=child.nullable,
            op="sub",
            left=zero,
            right=child,
            overflow=overflow,
        )
    if cls == "Coalesce":
        kids = expr.children()
        args: list[Expr] = []
        for i in range(kids.size()):
            args.append(translate(kids.apply(i), inputs, overflow))
        if len(args) < 2:
            raise Unsupported("COALESCE needs at least two arguments")
        from rattle_core.frontends.ir_build import coalesce

        return coalesce(*args)
    if cls == "If":
        pred_j, true_j, false_j = if_children(expr)
        pred = translate(pred_j, inputs, overflow)
        true_v = translate(true_j, inputs, overflow)
        false_v = translate(false_j, inputs, overflow)
        if pred.dtype is not DataType.BOOL:
            raise Unsupported("IF predicate must be boolean")
        if dtype not in (DataType.BOOL, DataType.INT32, DataType.INT64):
            # Untyped NULL result (NULLIF(NULL, NULL), IF(cond, NULL, NULL)):
            # fail closed so execute_sql falls back to Spark instead of
            # codegen KeyError: DataType.NULL.
            raise Unsupported(f"IF result type {dtype}")
        true_v = _typed_null(true_v, dtype)
        false_v = _typed_null(false_v, dtype)
        if true_v.dtype is not dtype or false_v.dtype is not dtype:
            raise Unsupported("IF branch dtype mismatch")
        return CaseWhen(
            dtype=dtype,
            nullable=nullable,
            branches=((pred, true_v),),
            otherwise=false_v,
        )
    if cls == "CaseWhen":
        branches = []
        raw = expr.branches()
        for i in range(raw.size()):
            pair = raw.apply(i)
            cond = translate(pair._1(), inputs, overflow)
            value = translate(pair._2(), inputs, overflow)
            branches.append((cond, value))
        otherwise = None
        else_value = expr.elseValue()
        if else_value.isDefined():
            otherwise = translate(else_value.get(), inputs, overflow)
        if dtype not in (DataType.BOOL, DataType.INT32, DataType.INT64):
            raise Unsupported(f"CASE result type {dtype}")
        branches = [(cond, _typed_null(value, dtype)) for cond, value in branches]
        if otherwise is not None:
            otherwise = _typed_null(otherwise, dtype)
        return CaseWhen(
            dtype=dtype,
            nullable=nullable,
            branches=tuple(branches),
            otherwise=otherwise,
        )
    raise Unsupported(f"unsupported expression {cls}")


def _typed_null(expr: Expr, dtype: DataType) -> Expr:
    """Lower a ``NullType`` child of a typed ``If``/``NULLIF`` to ``CastNull``.

    Spark keeps some null literals as ``NullType`` even when the parent ``If``
    has merged to INT/BOOL. Codegen has no ``DataType.NULL`` Rattle type, so
    untyped nulls must become typed ``CastNull`` or fail closed.
    """
    if expr.dtype is not DataType.NULL:
        return expr
    if dtype not in (DataType.BOOL, DataType.INT32, DataType.INT64):
        raise Unsupported(f"untyped NULL cannot be lowered to {dtype}")
    return CastNull(dtype=dtype, nullable=True)


def _literal(expr: Any, dtype: DataType, nullable: bool) -> Literal:
    if dtype is DataType.NULL or expr.value() is None:
        return Literal(dtype=DataType.NULL if dtype is DataType.NULL else dtype, nullable=True, value=None)
    raw = expr.value()
    if dtype is DataType.BOOL:
        return Literal(dtype=dtype, nullable=False, value=bool(raw))
    if dtype in (DataType.INT32, DataType.INT64):
        return Literal(dtype=dtype, nullable=False, value=int(raw))
    raise Unsupported(f"unsupported literal type {dtype}")
