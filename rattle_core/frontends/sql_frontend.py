"""Spark-free SQL expression frontend for the supported Milestone 1 subset.

This is not a replacement for ``rattle_spark.extract`` (Catalyst). It exists so
Python / JS / C-like / SQL can lower the same workloads on a VM without Spark,
through the shared ``rattle_core`` IR.

Default overflow is SQL ANSI. Default columns are NOT NULL when the schema
says so; nullable columns keep SQL 3-valued logic. Never used as a silent
stand-in for Python/JS/C nullability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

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
from rattle_core.ir import Cast, Expr, IsNotNull, IsNull, Project
from rattle_core.semantics import SQL_SEMANTICS, FrontendResult
from rattle_core.types import DataType, Field, OverflowMode, fits_int

LANG = "sql"

SchemaSpec = Union[Sequence[Field], Sequence[tuple[str, str, bool]], dict[str, tuple[str, bool]]]

_TYPES = {
    "int": DataType.INT32,
    "integer": DataType.INT32,
    "int32": DataType.INT32,
    "i32": DataType.INT32,
    "bigint": DataType.INT64,
    "int64": DataType.INT64,
    "i64": DataType.INT64,
    "boolean": DataType.BOOL,
    "bool": DataType.BOOL,
}


@dataclass
class _Tok:
    kind: str
    value: str
    pos: int


def compile_sql(
    source: str,
    schema: SchemaSpec,
    *,
    overflow: OverflowMode = OverflowMode.ANSI,
) -> FrontendResult:
    """Lower ``SELECT <expr>`` or a bare expression against an explicit schema."""
    if overflow not in (OverflowMode.ANSI, OverflowMode.LEGACY, OverflowMode.CHECKED, OverflowMode.WRAPPING):
        raise SemanticsError(LANG, "overflow", f"unknown overflow mode {overflow}")
    fields = _fields(schema)
    tokens = _lex(source)
    parser = _SQLParser(tokens, fields, overflow)
    expr = parser.parse()
    proj = project(fields, expr, overflow)
    width = "i32"
    ints = {f.dtype for f in fields if f.dtype in (DataType.INT32, DataType.INT64)}
    if DataType.INT64 in ints and DataType.INT32 not in ints:
        width = "i64"
    elif expr.dtype is DataType.INT64:
        width = "i64"
    return FrontendResult(
        language=LANG,
        source=source,
        project=proj,
        semantics=SQL_SEMANTICS,
        overflow=overflow,
        width=width,
    )


def compile_sql_project(source: str, schema: SchemaSpec, **kwargs) -> Project:
    return compile_sql(source, schema, **kwargs).project


def _fields(schema: SchemaSpec) -> list[Field]:
    if not schema:
        raise SemanticsError(LANG, "schema", "schema is required (no implicit SQL columns)")
    if isinstance(schema, dict):
        items = [(name, spec[0], spec[1]) for name, spec in schema.items()]
        return [_field(name, ty, null) for name, ty, null in items]
    out: list[Field] = []
    for item in schema:
        if isinstance(item, Field):
            out.append(item)
        else:
            name, ty, null = item
            out.append(_field(name, ty, null))
    return out


def _field(name: str, ty: str, nullable: bool) -> Field:
    key = ty.lower().strip()
    if key not in _TYPES:
        raise SemanticsError(LANG, "schema", f"unsupported SQL type {ty!r}")
    return Field(name=name, dtype=_TYPES[key], nullable=nullable)


def _lex(source: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "-" and i + 1 < n and source[i + 1] == "-":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                i += 1
            i += 2
            continue
        pos = i
        two = source[i : i + 2]
        if two in ("<>", "<=", ">=", "!="):
            tokens.append(_Tok("op", two, pos))
            i += 2
            continue
        if ch in "+-*:;(){},=<>":
            tokens.append(_Tok("op", ch, pos))
            i += 1
            continue
        if ch == "/" or ch == "%":
            raise UnsupportedLanguageFeatureError(
                LANG,
                "division" if ch == "/" else "modulo",
                f"{ch} is outside Milestone 1 SQL",
                f"pos {pos}",
            )
        if ch == "|" and i + 1 < n and source[i + 1] == "|":
            raise UnsupportedLanguageFeatureError(LANG, "concat", "|| concatenation is unsupported")
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
                j += 1
            tokens.append(_Tok("id", source[i:j], pos))
            i = j
            continue
        if ch.isdigit():
            j = i
            while j < n and source[j].isdigit():
                j += 1
            if j < n and source[j] in ".eE":
                raise UnsupportedLanguageFeatureError(LANG, "float", "floats are unsupported", f"pos {pos}")
            tokens.append(_Tok("num", source[i:j], pos))
            i = j
            continue
        if ch in "\"'":
            raise UnsupportedLanguageFeatureError(LANG, "string", "strings are unsupported", f"pos {pos}")
        raise UnsupportedLanguageFeatureError(LANG, "syntax", f"unexpected {ch!r}", f"pos {pos}")
    tokens.append(_Tok("eof", "", n))
    return tokens


class _SQLParser:
    def __init__(self, tokens: list[_Tok], fields: list[Field], overflow: OverflowMode) -> None:
        self.tokens = tokens
        self.i = 0
        self.overflow = overflow
        self.fields = fields
        self.env = {f.name: column(f.name, idx, f.dtype, f.nullable) for idx, f in enumerate(fields)}
        # Spark unquoted names are case-insensitive; keep exact names and a lower map.
        self.env_l = {f.name.lower(): f.name for f in fields}
        self.dtype = DataType.INT32
        ints = [f.dtype for f in fields if f.dtype in (DataType.INT32, DataType.INT64)]
        if ints and all(d is DataType.INT64 for d in ints):
            self.dtype = DataType.INT64

    def parse(self) -> Expr:
        if self._kw("SELECT"):
            self._bump()
        expr = self._or()
        if self._kw("FROM"):
            raise UnsupportedLanguageFeatureError(
                LANG, "from", "FROM is not parsed here; pass schema= explicitly"
            )
        self._eat("eof")
        return expr

    def _or(self) -> Expr:
        left = self._and()
        while self._kw("OR"):
            self._bump()
            right = self._and()
            try:
                left = lor(left, right)
            except TypeError as exc:
                raise SemanticsError(LANG, "or", str(exc)) from exc
        return left

    def _and(self) -> Expr:
        left = self._not()
        while self._kw("AND"):
            self._bump()
            right = self._not()
            try:
                left = land(left, right)
            except TypeError as exc:
                raise SemanticsError(LANG, "and", str(exc)) from exc
        return left

    def _not(self) -> Expr:
        if self._kw("NOT"):
            self._bump()
            child = self._not()
            try:
                return lnot(child)
            except TypeError as exc:
                raise SemanticsError(LANG, "not", str(exc)) from exc
        return self._cmp()

    def _cmp(self) -> Expr:
        left = self._add()
        if self._kw("IS"):
            self._bump()
            neg = False
            if self._kw("NOT"):
                self._bump()
                neg = True
            if not self._kw("NULL"):
                raise self._err("is-null", "expected NULL after IS")
            self._bump()
            node = IsNull(dtype=DataType.BOOL, nullable=False, child=left)
            return IsNotNull(dtype=DataType.BOOL, nullable=False, child=left) if neg else node
        op_tok = self._peek()
        op_map = {"=": "eq", "<>": "neq", "!=": "neq", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
        if op_tok.value in op_map:
            self._bump()
            right = self._add()
            try:
                return compare(op_map[op_tok.value], left, right)
            except TypeError as exc:
                raise SemanticsError(LANG, "compare", str(exc)) from exc
        return left

    def _add(self) -> Expr:
        left = self._mul()
        while self._peek().value in ("+", "-"):
            op = "add" if self._bump().value == "+" else "sub"
            right = self._mul()
            try:
                left = arith(op, left, right, self.overflow)
            except TypeError as exc:
                raise SemanticsError(LANG, "arith", str(exc)) from exc
        return left

    def _mul(self) -> Expr:
        left = self._unary()
        while self._peek().value == "*":
            self._bump()
            right = self._unary()
            try:
                left = arith("mul", left, right, self.overflow)
            except TypeError as exc:
                raise SemanticsError(LANG, "arith", str(exc)) from exc
        return left

    def _unary(self) -> Expr:
        if self._peek().value == "-":
            self._bump()
            child = self._unary()
            return arith("sub", int_lit(0, child.dtype), child, self.overflow)
        if self._peek().value == "+":
            self._bump()
            return self._unary()
        return self._primary()

    def _primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == "num":
            self._bump()
            value = int(tok.value)
            if not fits_int(value, self.dtype):
                raise SemanticsError(LANG, "literal-width", f"literal {value} does not fit")
            return int_lit(value, self.dtype)
        if self._kw("TRUE") or self._kw("FALSE"):
            word = self._bump().value
            return bool_lit(word.upper() == "TRUE")
        if self._kw("NULL"):
            raise UnsupportedLanguageFeatureError(
                LANG,
                "null-literal",
                "bare NULL literals require CAST(NULL AS T) in Spark extraction; "
                "this subset rejects them unless you use IS NULL on a column",
            )
        if self._kw("CASE"):
            return self._case()
        if self._kw("CAST"):
            return self._cast()
        if tok.kind == "id":
            self._bump()
            key = tok.value
            if self._peek().value == "(":
                return self._call(key)
            if key in self.env:
                return self.env[key]
            if key.lower() in self.env_l:
                return self.env[self.env_l[key.lower()]]
            raise self._err("name", f"unknown column {key!r}")
        if tok.value == "(":
            self._bump()
            inner = self._or()
            self._eat_op(")")
            return inner
        raise self._err(tok.kind, f"unexpected token {tok.value!r}")

    def _case(self) -> Expr:
        self._eat_id_kw("CASE")
        branches: list[tuple[Expr, Expr]] = []
        otherwise: Optional[Expr] = None
        while self._kw("WHEN"):
            self._bump()
            cond = self._or()
            if not self._kw("THEN"):
                raise self._err("case", "expected THEN")
            self._bump()
            value = self._or()
            branches.append((cond, value))
        if self._kw("ELSE"):
            self._bump()
            otherwise = self._or()
        if not self._kw("END"):
            raise self._err("case", "expected END")
        self._bump()
        if not branches:
            raise self._err("case", "CASE needs WHEN")
        if otherwise is None:
            raise UnsupportedLanguageFeatureError(
                LANG, "case-no-else", "ELSE is required in this SQL subset (no implicit NULL result)"
            )
        # Multi-WHEN: nest select
        acc = otherwise
        for cond, value in reversed(branches):
            acc = select(cond, value, acc)
        return acc

    def _call(self, name: str) -> Expr:
        fname = name.upper()
        if fname not in {"COALESCE", "NULLIF", "IF"}:
            raise self._err("call", f"unsupported function {name}")
        self._eat_op("(")
        args: list[Expr] = [self._or()]
        while self._peek().value == ",":
            self._bump()
            args.append(self._or())
        self._eat_op(")")
        if fname == "IF":
            if len(args) != 3:
                raise self._err("if", "IF needs exactly three arguments")
            # Spark ANSI: NULL predicate takes falseValue (same as CASE WHEN).
            try:
                return select(args[0], args[1], args[2])
            except TypeError as exc:
                raise SemanticsError(LANG, "if", str(exc)) from exc
        if fname == "NULLIF":
            if len(args) != 2:
                raise self._err("nullif", "NULLIF needs exactly two arguments")
            try:
                return nullif(args[0], args[1])
            except TypeError as exc:
                raise SemanticsError(LANG, "nullif", str(exc)) from exc
        if len(args) < 2:
            raise self._err("coalesce", "COALESCE needs at least two arguments")
        try:
            return coalesce(*args)
        except TypeError as exc:
            raise SemanticsError(LANG, "coalesce", str(exc)) from exc

    def _cast(self) -> Expr:
        self._eat_id_kw("CAST")
        self._eat_op("(")
        inner = self._or()
        if not self._kw("AS"):
            raise self._err("cast", "expected AS")
        self._bump()
        if self._peek().kind != "id":
            raise self._err("cast", "expected type")
        ty = self._bump().value.lower()
        if ty not in _TYPES:
            raise self._err("cast", f"unsupported cast type {ty}")
        self._eat_op(")")
        dtype = _TYPES[ty]
        if inner.dtype is dtype:
            return inner
        if inner.dtype not in (DataType.INT32, DataType.INT64) or dtype not in (
            DataType.INT32,
            DataType.INT64,
        ):
            raise SemanticsError(LANG, "cast", "only INT/BIGINT casts are supported")
        return Cast(dtype=dtype, nullable=inner.nullable, child=inner, overflow=self.overflow)

    def _peek(self) -> _Tok:
        return self.tokens[self.i]

    def _bump(self) -> _Tok:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _kw(self, word: str) -> bool:
        tok = self._peek()
        return tok.kind == "id" and tok.value.upper() == word

    def _eat(self, kind: str) -> _Tok:
        tok = self._peek()
        if tok.kind != kind:
            raise self._err("syntax", f"expected {kind}, got {tok.kind}/{tok.value!r}")
        return self._bump()

    def _eat_op(self, value: str) -> _Tok:
        tok = self._peek()
        if tok.value != value:
            raise self._err("syntax", f"expected {value!r}, got {tok.value!r}")
        return self._bump()

    def _eat_id_kw(self, word: str) -> _Tok:
        if not self._kw(word):
            raise self._err("syntax", f"expected {word}")
        return self._bump()

    def _err(self, feature: str, reason: str) -> UnsupportedLanguageFeatureError:
        tok = self._peek()
        return UnsupportedLanguageFeatureError(LANG, feature, reason, f"pos {tok.pos}")
