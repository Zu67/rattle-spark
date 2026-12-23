"""Fixed-width checked subset of Python → rattle_core IR.

This is **not** arbitrary-precision CPython. ``int`` is lowered to a
configured i32/i64 width with CHECKED overflow (trap, never wrap).

Supported:
  typed ``def`` with ``int``/``bool`` (and optional explicit ``i32``/``i64``
  annotations), ``if``/``else`` return blocks, ternary ``x if c else y``,
  ``a if a is not None else b`` (COALESCE), ``None if a == b else a`` (NULLIF),
  ``is None`` / ``is not None``,
  pure local assignments, ``+ - *`` unary ``-``, comparisons, ``and``/``or``/``not``.

Default width is i64. Overflow is always CHECKED. SQL LEGACY wrapping and
SQL 3-valued NULL are refused. ``Optional[T]`` parameters are allowed only
as COALESCE / NULLIF / ``is not None`` inputs; arithmetic on Optional
values is still F-097. Optional equality is allowed only in the NULLIF
pattern ``None if a == b else a``.
"""

from __future__ import annotations

import ast
from typing import Optional

from rattle_core.errors import SemanticsError, UnsupportedLanguageFeatureError
from rattle_core.frontends.ir_build import (
    arith,
    bool_lit,
    coalesce,
    column,
    compare,
    int_lit,
    land,
    lnot,
    lor,
    nullif,
    project,
    select,
)
from rattle_core.ir import Expr, IsNotNull, IsNull, Project
from rattle_core.semantics import PYTHON_SEMANTICS, FrontendResult, refuse_sql_three_valued_null
from rattle_core.types import DataType, Field, OverflowMode, fits_int

LANG = "python"

_CMP = {
    ast.Eq: "eq",
    ast.NotEq: "neq",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}

_WIDTH = {"i32": DataType.INT32, "i64": DataType.INT64, "int32": DataType.INT32, "int64": DataType.INT64}


def compile_python(
    source: str,
    *,
    func: Optional[str] = None,
    width: str = "i64",
    overflow: OverflowMode = OverflowMode.CHECKED,
    nullable: bool = False,
) -> FrontendResult:
    """Lower a typed function in the fixed-width checked subset of Python.

    This is not CPython's arbitrary-precision ``int``: ``width`` is ``i32``
    or ``i64`` and applies to every ``int`` annotation, and overflow traps.
    ``overflow`` must be ``CHECKED``; ``LEGACY``/``WRAPPING`` are rejected.
    ``nullable=True`` and Optional *returns* are rejected (F-097). Optional
    parameters are allowed when the body uses ``is None`` / ``is not None``
    (COALESCE / NULLIF); arithmetic on Optional values is still F-097.
    Optional equality is allowed only as ``None if a == b else a``.
    """
    if nullable:
        raise refuse_sql_three_valued_null(LANG, "nullable=True")
    if overflow.wraps:
        raise SemanticsError(
            LANG,
            "overflow-wrapping",
            "Python lowering is a fixed-width checked subset (not CPython "
            "arbitrary-precision). Refusing SQL LEGACY / WRAPPING.",
        )
    if overflow is OverflowMode.ANSI:
        # ANSI is SQL's name for the same trap behavior. Frontends must not
        # pretend the source is SQL; rewrite to CHECKED.
        overflow = OverflowMode.CHECKED
    dtype = _parse_width(width)
    tree = _parse_module(source)
    fn = _pick_function(tree, func)
    expr, inputs, ret = _PythonLower(dtype, overflow, source).compile_function(fn)
    if expr.dtype is not ret:
        raise SemanticsError(
            LANG,
            "return-type",
            f"body type {expr.dtype.value} does not match annotation {ret.value}",
        )
    if expr.nullable:
        raise refuse_sql_three_valued_null(
            LANG,
            "return annotation is non-null; refusing to widen the body to SQL 3VL",
        )
    proj = project(inputs, expr, overflow)
    return FrontendResult(
        language=LANG,
        source=source,
        project=proj,
        semantics=PYTHON_SEMANTICS,
        overflow=overflow,
        width=width,
    )


def compile_python_project(source: str, **kwargs) -> Project:
    return compile_python(source, **kwargs).project


def _parse_width(width: str) -> DataType:
    key = width.lower().strip()
    if key not in _WIDTH:
        raise SemanticsError(LANG, "width", f"width must be i32 or i64, got {width!r}")
    return _WIDTH[key]


def _parse_module(source: str) -> ast.Module:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise UnsupportedLanguageFeatureError(LANG, "syntax", str(exc)) from exc
    if not isinstance(tree, ast.Module):
        raise UnsupportedLanguageFeatureError(LANG, "syntax", "expected a module")
    return tree


def _pick_function(tree: ast.Module, name: Optional[str]) -> ast.FunctionDef:
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fns:
        raise UnsupportedLanguageFeatureError(
            LANG, "function", "module must contain a typed function definition"
        )
    # Imports of typing.Optional are allowed; other statements are not.
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(n, ast.FunctionDef):
            continue
        raise _unsup("toplevel", n, "only typed functions (and typing imports) are allowed")
    if name is None:
        if len(fns) != 1:
            raise UnsupportedLanguageFeatureError(
                LANG, "function", "pass func= to choose among multiple functions"
            )
        return fns[0]
    for fn in fns:
        if fn.name == name:
            return fn
    raise UnsupportedLanguageFeatureError(LANG, "function", f"no function named {name!r}")


def _unsup(feature: str, node: ast.AST, reason: str) -> UnsupportedLanguageFeatureError:
    loc = getattr(node, "lineno", None)
    src = f"line {loc}" if loc is not None else None
    return UnsupportedLanguageFeatureError(LANG, feature, reason, source=src)


class _PythonLower:
    def __init__(
        self,
        int_dtype: DataType,
        overflow: OverflowMode,
        source: str,
    ) -> None:
        self.int_dtype = int_dtype
        self.overflow = overflow
        self.source = source
        self.env: dict[str, Expr] = {}
        self.assigned: set[str] = set()
        self.params: set[str] = set()

    def compile_function(self, fn: ast.FunctionDef) -> tuple[Expr, list[Field], DataType]:
        if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or fn.args.posonlyargs:
            raise _unsup("signature", fn, "only plain positional parameters are supported")
        if fn.args.defaults:
            raise _unsup("defaults", fn, "default argument values are unsupported")
        if fn.decorator_list:
            raise _unsup("decorator", fn, "decorators are unsupported")
        if fn.returns is None:
            raise SemanticsError(LANG, "untyped-return", "return annotation is required", f"def {fn.name}")
        ret_dtype, ret_null = self._ann_type(fn.returns, "return")
        if ret_null:
            raise refuse_sql_three_valued_null(LANG, "return annotation")
        inputs: list[Field] = []
        for index, arg in enumerate(fn.args.args):
            if arg.annotation is None:
                raise SemanticsError(
                    LANG,
                    "untyped-param",
                    f"parameter {arg.arg!r} has no annotation; refusing untyped Python",
                    arg.arg,
                )
            dtype, null = self._ann_type(arg.annotation, arg.arg)
            field = Field(name=arg.arg, dtype=dtype, nullable=null)
            inputs.append(field)
            self.env[arg.arg] = column(arg.arg, index, dtype, null)
            self.params.add(arg.arg)
        body_expr = self._compile_stmts(fn.body, dict(self.env), set(self.assigned))
        return body_expr, inputs, ret_dtype

    def _ann_type(self, node: ast.AST, where: str) -> tuple[DataType, bool]:
        nullable = False
        inner = node
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            sides = (node.left, node.right)
            none_side = [s for s in sides if isinstance(s, ast.Constant) and s.value is None]
            other = [s for s in sides if not (isinstance(s, ast.Constant) and s.value is None)]
            if len(none_side) != 1 or len(other) != 1:
                raise _unsup("annotation", node, "only T | None is supported")
            nullable = True
            inner = other[0]
        if isinstance(node, ast.Subscript):
            name = _name_of(node.value)
            if name in {"Optional", "typing.Optional"}:
                nullable = True
                inner = node.slice
            else:
                raise _unsup("annotation", node, f"unsupported annotation at {where}")
        dtype = self._simple_type(inner, where)
        return dtype, nullable

    def _simple_type(self, node: ast.AST, where: str) -> DataType:
        if isinstance(node, ast.Name):
            ident = node.id
            if ident == "int":
                return self.int_dtype
            if ident == "bool":
                return DataType.BOOL
            if ident in _WIDTH:
                return _WIDTH[ident]
            raise SemanticsError(LANG, "annotation", f"unsupported type {ident!r} at {where}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in _WIDTH:
                return _WIDTH[node.value]
        raise _unsup("annotation", node, f"unsupported annotation at {where}")

    def _compile_stmts(self, stmts: list[ast.stmt], env: dict[str, Expr], assigned: set[str]) -> Expr:
        i = 0
        while i < len(stmts):
            stmt = stmts[i]
            if isinstance(stmt, ast.Pass):
                raise _unsup("pass", stmt, "pass is not a value; a return is required")
            if isinstance(stmt, ast.Assign):
                env, assigned = self._assign(stmt, env, assigned)
                i += 1
                continue
            if isinstance(stmt, ast.AnnAssign):
                raise _unsup("ann-assign", stmt, "annotated assignment is unsupported; use a typed signature")
            if isinstance(stmt, ast.AugAssign):
                raise _unsup("mutation", stmt, "augmented assignment is mutation; refused")
            if isinstance(stmt, ast.Return):
                if stmt.value is None:
                    raise _unsup("return", stmt, "bare return is unsupported")
                return self._expr(stmt.value, env)
            if isinstance(stmt, ast.If):
                cond = self._expr(stmt.test, env)
                if cond.dtype is not DataType.BOOL:
                    raise _unsup(
                        "truthy-int",
                        stmt.test,
                        "if-conditions must be boolean; refusing Python truthiness of ints",
                    )
                then_expr = self._compile_stmts(stmt.body, dict(env), set(assigned))
                else_stmts = stmt.orelse if stmt.orelse else stmts[i + 1 :]
                if not else_stmts:
                    raise _unsup("if", stmt, "if without else/fallthrough return is unsupported")
                else_expr = self._compile_stmts(else_stmts, dict(env), set(assigned))
                try:
                    return select(cond, then_expr, else_expr)
                except TypeError as exc:
                    raise SemanticsError(LANG, "if-else", str(exc)) from exc
            if isinstance(stmt, ast.For):
                raise _unsup("loops", stmt, "for-loops are unsupported")
            if isinstance(stmt, ast.While):
                raise _unsup("loops", stmt, "while-loops are unsupported")
            if isinstance(stmt, ast.With):
                raise _unsup("with", stmt, "with-statements are unsupported")
            if isinstance(stmt, ast.Try):
                raise _unsup("try", stmt, "try/except is unsupported")
            if isinstance(stmt, ast.FunctionDef):
                raise _unsup("nested-function", stmt, "nested functions/closures are unsupported")
            if isinstance(stmt, ast.Expr):
                raise _unsup("expr-stmt", stmt, "expression statements are unsupported (no side effects)")
            raise _unsup(type(stmt).__name__, stmt, "statement is outside the supported subset")
        raise UnsupportedLanguageFeatureError(LANG, "return", "function body must return a value")

    def _assign(
        self, stmt: ast.Assign, env: dict[str, Expr], assigned: set[str]
    ) -> tuple[dict[str, Expr], set[str]]:
        if len(stmt.targets) != 1:
            raise _unsup("mutation", stmt, "multiple assignment targets are unsupported")
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            raise _unsup("mutation", stmt, "only simple local names may be assigned")
        name = target.id
        if name in self.params:
            raise _unsup("mutation", stmt, f"assignment to parameter {name!r} is mutation")
        if name in assigned or name in env:
            raise _unsup("mutation", stmt, f"reassignment of {name!r} is mutation")
        value = self._expr(stmt.value, env)
        env = dict(env)
        env[name] = value
        assigned = set(assigned)
        assigned.add(name)
        return env, assigned

    def _expr(self, node: ast.AST, env: dict[str, Expr]) -> Expr:
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise _unsup("name", node, f"unknown name {node.id!r}")
            return env[node.id]
        if isinstance(node, ast.Constant):
            return self._constant(node)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                child = self._expr(node.operand, env)
                if child.nullable:
                    raise refuse_sql_three_valued_null(LANG, "not on Optional")
                try:
                    return lnot(child)
                except TypeError as exc:
                    raise SemanticsError(LANG, "not", str(exc)) from exc
            if isinstance(node.op, ast.USub):
                child = self._expr(node.operand, env)
                if child.nullable:
                    raise refuse_sql_three_valued_null(LANG, "unary minus on Optional")
                zero = int_lit(0, child.dtype)
                return arith("sub", zero, child, self.overflow)
            if isinstance(node.op, ast.UAdd):
                raise _unsup("unary-plus", node, "unary + is unsupported")
            if isinstance(node.op, ast.Invert):
                raise _unsup("bitwise", node, "bitwise invert is unsupported")
            raise _unsup(type(node.op).__name__, node, "unsupported unary operator")
        if isinstance(node, ast.BinOp):
            return self._binop(node, env)
        if isinstance(node, ast.BoolOp):
            return self._boolop(node, env)
        if isinstance(node, ast.Compare):
            return self._compare(node, env)
        if isinstance(node, ast.IfExp):
            if _is_nullif_ifexp(node):
                primary = self._expr(node.orelse, env)
                other = self._expr(node.test.comparators[0], env)
                try:
                    return nullif(primary, other)
                except TypeError as exc:
                    raise SemanticsError(LANG, "nullif", str(exc)) from exc
            if _is_coalesce_ifexp(node):
                primary = self._expr(node.body, env)
                fallback = self._expr(node.orelse, env)
                try:
                    return coalesce(primary, fallback)
                except TypeError as exc:
                    raise SemanticsError(LANG, "coalesce", str(exc)) from exc
            cond = self._expr(node.test, env)
            if cond.dtype is not DataType.BOOL:
                raise _unsup("truthy-int", node.test, "ternary condition must be boolean")
            then = self._expr(node.body, env)
            otherwise = self._expr(node.orelse, env)
            try:
                return select(cond, then, otherwise)
            except TypeError as exc:
                raise SemanticsError(LANG, "if-exp", str(exc)) from exc
        if isinstance(node, ast.Call):
            raise _unsup("calls", node, "function calls are unsupported")
        if isinstance(node, ast.Attribute):
            raise _unsup("attribute", node, "attribute access is unsupported")
        if isinstance(node, ast.Subscript):
            raise _unsup("subscript", node, "subscription is unsupported")
        if isinstance(node, ast.Lambda):
            raise _unsup("lambda", node, "lambdas/closures are unsupported")
        if isinstance(node, ast.List):
            raise _unsup("list", node, "lists are unsupported")
        if isinstance(node, ast.Tuple):
            raise _unsup("tuple", node, "tuples are unsupported")
        if isinstance(node, ast.Dict):
            raise _unsup("dict", node, "dicts are unsupported")
        if isinstance(node, ast.Set):
            raise _unsup("set", node, "sets are unsupported")
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            raise _unsup("comprehension", node, "comprehensions are unsupported")
        if isinstance(node, ast.NamedExpr):
            raise _unsup("walrus", node, "walrus operator is unsupported")
        raise _unsup(type(node).__name__, node, "expression is outside the supported subset")

    def _constant(self, node: ast.Constant) -> Expr:
        value = node.value
        if value is None:
            raise _unsup(
                "dynamic-None",
                node,
                "dynamic None is rejected. CPython `None == None` is True and "
                "`None + 1` raises TypeError; SQL 3VL (`NULL == NULL` is NULL, "
                "`NULL + 1` is NULL) is not a Python model (F-097).",
            )
        if isinstance(value, bool):
            return bool_lit(value)
        if isinstance(value, int):
            if not fits_int(value, self.int_dtype):
                raise SemanticsError(
                    LANG,
                    "literal-width",
                    f"literal {value} does not fit {self.int_dtype.value} under checked overflow",
                )
            return int_lit(value, self.int_dtype)
        if isinstance(value, float):
            raise _unsup("float", node, "floats are unsupported")
        if isinstance(value, str):
            raise _unsup("string", node, "strings are unsupported")
        if isinstance(value, bytes):
            raise _unsup("bytes", node, "bytes are unsupported")
        raise _unsup("literal", node, f"unsupported literal {value!r}")

    def _binop(self, node: ast.BinOp, env: dict[str, Expr]) -> Expr:
        if isinstance(node.op, ast.Div):
            raise _unsup("division", node, "true division / is unsupported (and would be float)")
        if isinstance(node.op, ast.FloorDiv):
            raise _unsup(
                "floor-division",
                node,
                "Python // is floor division and differs from C/SQL truncating division; refused",
            )
        if isinstance(node.op, ast.Mod):
            raise _unsup("modulo", node, "% is unsupported")
        if isinstance(node.op, ast.Pow):
            raise _unsup("power", node, "** is unsupported")
        if isinstance(node.op, (ast.LShift, ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor)):
            raise _unsup("bitwise", node, "bitwise operators are unsupported")
        if isinstance(node.op, ast.MatMult):
            raise _unsup("matmul", node, "@ is unsupported")
        left = self._expr(node.left, env)
        right = self._expr(node.right, env)
        if left.nullable or right.nullable:
            raise refuse_sql_three_valued_null(LANG, "arithmetic on Optional")
        if isinstance(node.op, ast.Add):
            op = "add"
        elif isinstance(node.op, ast.Sub):
            op = "sub"
        elif isinstance(node.op, ast.Mult):
            op = "mul"
        else:
            raise _unsup(type(node.op).__name__, node, "unsupported binary operator")
        try:
            return arith(op, left, right, self.overflow)
        except TypeError as exc:
            raise SemanticsError(LANG, "arith", str(exc)) from exc

    def _boolop(self, node: ast.BoolOp, env: dict[str, Expr]) -> Expr:
        if not node.values:
            raise _unsup("boolop", node, "empty boolean operator")
        acc = self._expr(node.values[0], env)
        if acc.nullable:
            raise refuse_sql_three_valued_null(LANG, "and/or on Optional")
        for item in node.values[1:]:
            nxt = self._expr(item, env)
            if nxt.nullable:
                raise refuse_sql_three_valued_null(LANG, "and/or on Optional")
            try:
                acc = land(acc, nxt) if isinstance(node.op, ast.And) else lor(acc, nxt)
            except TypeError as exc:
                raise SemanticsError(
                    LANG,
                    "bool-op",
                    f"{exc}; refusing Python's value-returning and/or on non-bools",
                ) from exc
        return acc

    def _compare(self, node: ast.Compare, env: dict[str, Expr]) -> Expr:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise _unsup(
                "chained-comparison",
                node,
                "chained comparisons (a < b < c) are unsupported; Python semantics differ from C/SQL",
            )
        op_node = node.ops[0]
        if isinstance(op_node, (ast.Is, ast.IsNot)):
            right = node.comparators[0]
            if not (isinstance(right, ast.Constant) and right.value is None):
                raise _unsup("is", node, "only `is None` / `is not None` are supported")
            child = self._expr(node.left, env)
            if isinstance(op_node, ast.Is):
                return IsNull(dtype=DataType.BOOL, nullable=False, child=child)
            return IsNotNull(dtype=DataType.BOOL, nullable=False, child=child)
        if isinstance(op_node, (ast.In, ast.NotIn)):
            raise _unsup("in", node, "in / not in are unsupported")
        op = _CMP.get(type(op_node))
        if op is None:
            raise _unsup(type(op_node).__name__, node, "unsupported comparison")
        left = self._expr(node.left, env)
        right = self._expr(node.comparators[0], env)
        if left.nullable or right.nullable:
            raise refuse_sql_three_valued_null(LANG, "equality/compare on Optional")
        try:
            return compare(op, left, right)
        except TypeError as exc:
            raise SemanticsError(LANG, "compare", str(exc)) from exc


def _is_nullif_ifexp(node: ast.IfExp) -> bool:
    """True for ``None if a == b else a`` (ELSE matches the comparison left).

    Only ``a == b`` (not ``b == a``) so F-046 left-then-right overflow of
    ``NULLIF(a, b)`` is preserved. Optional equality is allowed solely here.
    """
    if not (isinstance(node.body, ast.Constant) and node.body.value is None):
        return False
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    return ast.dump(test.left) == ast.dump(node.orelse)


def _is_coalesce_ifexp(node: ast.IfExp) -> bool:
    """True for ``a if a is not None else b`` (same primary on test and THEN)."""
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.IsNot):
        return False
    right = test.comparators[0]
    if not (isinstance(right, ast.Constant) and right.value is None):
        return False
    return ast.dump(test.left) == ast.dump(node.body)


def _name_of(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_name_of(node.value)}.{node.attr}"
    return type(node).__name__
