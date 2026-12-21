"""JavaScript / TypeScript function subset → rattle_core IR.

Recursive-descent parser. No JS engine is invoked at compile time.

Supported:
  ``function calculate(a: i32, b: i32): i32 { return ...; }``
  ``(a: i32, b: i32): i32 => ...``
  ternary ``?:``, ``if``/``else`` returns, pure local ``let``/``const``
  assignments, ``+ - *`` unary ``-``, ``=== !== < <= > >=``, ``&& || !``.

i32 default overflow is CHECKED (trap). Wrapping is an explicit opt-in
(``overflow="wrapping"`` / ``OverflowMode.WRAPPING``) matching Node
``Math.imul`` / ``x|0``. Loose ``==``/``!=`` are rejected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rattle_core.errors import SemanticsError, UnsupportedLanguageFeatureError
from rattle_core.frontends.ir_build import (
    arith,
    bool_lit,
    column,
    compare,
    int_lit,
    land,
    lnot,
    lor,
    project,
    select,
)
from rattle_core.ir import Expr, Project
from rattle_core.semantics import JS_SEMANTICS, FrontendResult, refuse_sql_three_valued_null
from rattle_core.types import DataType, Field, OverflowMode, fits_int

LANG = "javascript"

_EQ = {"===": "eq", "!==": "neq"}
_REL = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
_TYPES = {"i32": DataType.INT32, "i64": DataType.INT64}


@dataclass
class _Tok:
    kind: str
    value: str
    pos: int


def compile_js(
    source: str,
    *,
    overflow: Optional[OverflowMode | str] = None,
    width: Optional[str] = None,
    nullable: bool = False,
) -> FrontendResult:
    """Lower a typed JS/TS function. ``overflow`` defaults to CHECKED for i32.

    Wrapping requires an explicit opt-in (``overflow="wrapping"`` or
    ``OverflowMode.WRAPPING``). i64 + WRAPPING is rejected.
    ``nullable=True`` is rejected (F-097).
    """
    if nullable:
        raise refuse_sql_three_valued_null(LANG, "nullable=True")
    if overflow is not None and not isinstance(overflow, OverflowMode):
        overflow = OverflowMode(overflow)
    tokens = _lex(source)
    parser = _JSParser(tokens, source, overflow=overflow, force_width=width)
    expr, inputs, ovf, wname = parser.parse_program()
    proj = project(inputs, expr, ovf)
    return FrontendResult(
        language=LANG,
        source=source,
        project=proj,
        semantics=JS_SEMANTICS,
        overflow=ovf,
        width=wname,
    )


def compile_js_project(source: str, **kwargs) -> Project:
    return compile_js(source, **kwargs).project


def _lex(source: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                i += 1
            if i + 1 >= n:
                raise UnsupportedLanguageFeatureError(LANG, "syntax", "unterminated comment")
            i += 2
            continue
        pos = i
        two = source[i : i + 2]
        three = source[i : i + 3]
        if three in ("===", "!=="):
            tokens.append(_Tok("op", three, pos))
            i += 3
            continue
        if two == "==" or two == "!=":
            raise UnsupportedLanguageFeatureError(
                LANG,
                "loose-equality" if two == "==" else "loose-inequality",
                f"{two} is JS loose equality/coercion; require {two}= (=== / !==)",
                source=f"pos {pos}",
            )
        if two in ("&&", "||", "<=", ">=", "=>", "++", "--"):
            if two in ("++", "--"):
                raise UnsupportedLanguageFeatureError(
                    LANG, "increment" if two == "++" else "decrement",
                    f"{two} is a side-effecting mutation; refused",
                    source=f"pos {pos}",
                )
            tokens.append(_Tok("op", two, pos))
            i += 2
            continue
        if ch in "+-*=;(){},?:<>![]":
            tokens.append(_Tok("op", ch, pos))
            i += 1
            continue
        if ch == "/" or ch == "%":
            raise UnsupportedLanguageFeatureError(
                LANG,
                "division" if ch == "/" else "modulo",
                f"{ch} is unsupported (JS / is float; % is not modeled)",
                source=f"pos {pos}",
            )
        if ch.isalpha() or ch == "_" or ch == "$":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] in "_$"):
                j += 1
            word = source[i:j]
            tokens.append(_Tok("id", word, pos))
            i = j
            continue
        if ch.isdigit():
            j = i
            while j < n and source[j].isdigit():
                j += 1
            if j < n and source[j] in ".eE":
                raise UnsupportedLanguageFeatureError(
                    LANG, "float", "floating-point literals are unsupported", f"pos {pos}"
                )
            if j < n and (source[j] == "n" or source[j] == "N"):
                raise UnsupportedLanguageFeatureError(
                    LANG, "bigint", "BigInt literals are rejected in source", f"pos {pos}"
                )
            tokens.append(_Tok("num", source[i:j], pos))
            i = j
            continue
        if ch in "\"'`":
            raise UnsupportedLanguageFeatureError(
                LANG, "string", "strings/template literals are unsupported", f"pos {pos}"
            )
        raise UnsupportedLanguageFeatureError(
            LANG, "syntax", f"unexpected character {ch!r}", f"pos {pos}"
        )
    tokens.append(_Tok("eof", "", n))
    return tokens


class _JSParser:
    def __init__(
        self,
        tokens: list[_Tok],
        source: str,
        overflow: Optional[OverflowMode],
        force_width: Optional[str],
    ) -> None:
        self.tokens = tokens
        self.source = source
        self.i = 0
        self.overflow_opt = overflow
        self.force_width = force_width
        self.overflow = OverflowMode.CHECKED
        self.env: dict[str, Expr] = {}
        self.assigned: set[str] = set()
        self.params: set[str] = set()
        self.dtype = DataType.INT32

    def parse_program(self) -> tuple[Expr, list[Field], OverflowMode, str]:
        if self._check_id("function"):
            expr, inputs = self._function_decl()
        else:
            expr, inputs = self._arrow()
        self._eat("eof")
        width = "i32" if self.dtype is DataType.INT32 else "i64"
        return expr, inputs, self.overflow, width

    def _function_decl(self) -> tuple[Expr, list[Field]]:
        self._eat_id("function")
        if self._peek().kind != "id":
            raise self._err("function", "function name required")
        self._bump()  # name unused
        inputs = self._typed_params()
        self._eat_op(":")
        ret = self._type()
        self._set_modes(inputs, ret)
        body = self._block()
        if body.dtype is not ret:
            raise SemanticsError(LANG, "return-type", "body type does not match annotation")
        return body, inputs

    def _arrow(self) -> tuple[Expr, list[Field]]:
        inputs = self._typed_params()
        self._eat_op(":")
        ret = self._type()
        self._set_modes(inputs, ret)
        self._eat_op("=>")
        if self._peek().value == "{":
            body = self._block()
        else:
            body = self._expr()
        if body.dtype is not ret:
            raise SemanticsError(LANG, "return-type", "body type does not match annotation")
        return body, inputs

    def _set_modes(self, inputs: list[Field], ret: DataType) -> None:
        dtypes = {f.dtype for f in inputs}
        dtypes.add(ret)
        ints = {d for d in dtypes if d in (DataType.INT32, DataType.INT64)}
        if DataType.INT32 in ints and DataType.INT64 in ints:
            raise SemanticsError(
                LANG, "mixed-width", "implicit mixed i32/i64 coercions are rejected"
            )
        if self.force_width:
            forced = _TYPES[self.force_width] if self.force_width in _TYPES else None
            if forced is None:
                raise SemanticsError(LANG, "width", f"width must be i32 or i64, got {self.force_width!r}")
            if ints and forced not in ints:
                raise SemanticsError(LANG, "width", "width= does not match annotated types")
            self.dtype = forced
        elif DataType.INT64 in ints:
            self.dtype = DataType.INT64
        else:
            self.dtype = DataType.INT32
        if self.overflow_opt is None:
            self.overflow = OverflowMode.CHECKED
        else:
            self.overflow = self.overflow_opt
        if self.overflow is OverflowMode.LEGACY:
            raise SemanticsError(
                LANG,
                "sql-legacy",
                "refusing SQL LEGACY wrapping as a silent JS mode; use WRAPPING for "
                "i32 Int32Array/Math.imul or CHECKED for safe-int",
            )
        if self.overflow is OverflowMode.ANSI:
            self.overflow = OverflowMode.CHECKED
        if self.dtype is DataType.INT64 and self.overflow.wraps:
            raise SemanticsError(
                LANG,
                "i64-wrapping",
                "JS has no i64 wrap without BigInt; i64 WRAPPING is rejected",
            )

    def _typed_params(self) -> list[Field]:
        self._eat_op("(")
        inputs: list[Field] = []
        if self._peek().value != ")":
            while True:
                if self._peek().kind != "id":
                    raise self._err("param", "parameter name required")
                name = self._bump().value
                self._eat_op(":")
                dtype = self._type()
                field = Field(name=name, dtype=dtype, nullable=False)
                inputs.append(field)
                self.env[name] = column(name, len(inputs) - 1, dtype, False)
                self.params.add(name)
                if self._peek().value == ",":
                    self._bump()
                    continue
                break
        self._eat_op(")")
        if not inputs:
            raise SemanticsError(LANG, "params", "at least one typed parameter is required")
        return inputs

    def _type(self) -> DataType:
        tok = self._peek()
        if tok.kind != "id" or tok.value not in _TYPES:
            raise self._err(
                "type",
                "types must be i32 or i64 (refusing untyped JS and implicit Number)",
            )
        return _TYPES[self._bump().value]

    def _block(self) -> Expr:
        saved_env = dict(self.env)
        saved_assigned = set(self.assigned)
        self._eat_op("{")
        stmts: list[tuple] = []
        while self._peek().value != "}":
            stmts.append(self._stmt())
        self._eat_op("}")
        try:
            return self._lower_stmts(stmts)
        finally:
            self.env = saved_env
            self.assigned = saved_assigned

    def _stmt(self):
        tok = self._peek()
        if tok.kind == "id" and tok.value == "return":
            self._bump()
            expr = self._expr()
            self._eat_op(";")
            return ("return", expr)
        if tok.kind == "id" and tok.value == "if":
            self._bump()
            self._eat_op("(")
            cond = self._expr()
            self._eat_op(")")
            then = self._block()
            orelse = None
            if self._peek().kind == "id" and self._peek().value == "else":
                self._bump()
                orelse = self._block()
            return ("if", cond, then, orelse)
        if tok.kind == "id" and tok.value in ("let", "const"):
            self._bump()
            if self._peek().kind != "id":
                raise self._err("let", "variable name required")
            name = self._bump().value
            self._eat_op("=")
            value = self._expr()
            self._eat_op(";")
            if name in self.params or name in self.env:
                raise UnsupportedLanguageFeatureError(
                    LANG, "mutation", f"reassignment of {name!r} is refused"
                )
            self.env[name] = value
            self.assigned.add(name)
            return ("let", name, value)
        if tok.kind == "id" and tok.value == "var":
            raise self._err("var", "var is unsupported (function-scope mutation)")
        if tok.kind == "id" and tok.value == "for":
            raise self._err("loops", "for-loops are unsupported")
        if tok.kind == "id" and tok.value == "while":
            raise self._err("loops", "while-loops are unsupported")
        if tok.kind == "id" and tok.value == "function":
            raise self._err("closure", "nested functions/closures are unsupported")
        raise self._err(tok.value or tok.kind, "statement is outside the supported subset")

    def _lower_stmts(self, stmts) -> Expr:
        i = 0
        while i < len(stmts):
            kind = stmts[i][0]
            if kind == "let":
                i += 1
                continue
            if kind == "return":
                return stmts[i][1]
            if kind == "if":
                _, cond, then, orelse = stmts[i]
                if cond.dtype is not DataType.BOOL:
                    raise UnsupportedLanguageFeatureError(
                        LANG, "coercion", "if-conditions must be boolean; refusing JS truthiness"
                    )
                else_expr = orelse
                if else_expr is None:
                    rest = stmts[i + 1 :]
                    if not rest:
                        raise UnsupportedLanguageFeatureError(
                            LANG, "if", "if without else/fallthrough return is unsupported"
                        )
                    else_expr = self._lower_stmts(rest)
                try:
                    return select(cond, then, else_expr)
                except TypeError as exc:
                    raise SemanticsError(LANG, "if-else", str(exc)) from exc
            raise UnsupportedLanguageFeatureError(LANG, kind, "unsupported statement")
        raise UnsupportedLanguageFeatureError(LANG, "return", "function body must return a value")

    def _expr(self) -> Expr:
        return self._ternary()

    def _ternary(self) -> Expr:
        cond = self._or()
        if self._peek().value == "?":
            self._bump()
            then = self._expr()
            self._eat_op(":")
            otherwise = self._expr()
            if cond.dtype is not DataType.BOOL:
                raise UnsupportedLanguageFeatureError(
                    LANG, "coercion", "ternary condition must be boolean"
                )
            try:
                return select(cond, then, otherwise)
            except TypeError as exc:
                raise SemanticsError(LANG, "ternary", str(exc)) from exc
        return cond

    def _or(self) -> Expr:
        left = self._and()
        while self._peek().value == "||":
            self._bump()
            right = self._and()
            try:
                left = lor(left, right)
            except TypeError as exc:
                raise SemanticsError(
                    LANG, "or", f"{exc}; refusing JS || value-returning coercion"
                ) from exc
        return left

    def _and(self) -> Expr:
        left = self._eq()
        while self._peek().value == "&&":
            self._bump()
            right = self._eq()
            try:
                left = land(left, right)
            except TypeError as exc:
                raise SemanticsError(
                    LANG, "and", f"{exc}; refusing JS && value-returning coercion"
                ) from exc
        return left

    def _eq(self) -> Expr:
        left = self._rel()
        while self._peek().value in _EQ:
            op = _EQ[self._bump().value]
            right = self._rel()
            try:
                left = compare(op, left, right)
            except TypeError as exc:
                raise SemanticsError(LANG, "compare", str(exc)) from exc
        return left

    def _rel(self) -> Expr:
        left = self._add()
        while self._peek().value in _REL:
            op = _REL[self._bump().value]
            right = self._add()
            try:
                left = compare(op, left, right)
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
        tok = self._peek()
        if tok.value == "!":
            self._bump()
            child = self._unary()
            try:
                return lnot(child)
            except TypeError as exc:
                raise SemanticsError(LANG, "not", str(exc)) from exc
        if tok.value == "-":
            self._bump()
            child = self._unary()
            return arith("sub", int_lit(0, child.dtype), child, self.overflow)
        if tok.value == "+":
            raise self._err("unary-plus", "unary + is unsupported")
        return self._primary()

    def _primary(self) -> Expr:
        tok = self._peek()
        if tok.kind == "num":
            self._bump()
            value = int(tok.value)
            if not fits_int(value, self.dtype):
                raise SemanticsError(
                    LANG, "literal-width", f"literal {value} does not fit {self.dtype.value}"
                )
            return int_lit(value, self.dtype)
        if tok.kind == "id":
            word = tok.value
            if word in ("null", "undefined"):
                raise UnsupportedLanguageFeatureError(
                    LANG, word, f"{word} coercion is rejected", f"pos {tok.pos}"
                )
            if word in ("true", "false"):
                self._bump()
                return bool_lit(word == "true")
            if word == "this" or word == "new" or word == "typeof" or word == "void":
                raise self._err(word, f"{word} is unsupported")
            if word == "BigInt":
                raise UnsupportedLanguageFeatureError(LANG, "bigint", "BigInt is rejected in source")
            self._bump()
            if word not in self.env:
                raise self._err("name", f"unknown name {word!r}")
            return self.env[word]
        if tok.value == "(":
            self._bump()
            inner = self._expr()
            self._eat_op(")")
            return inner
        if tok.value == "{":
            raise self._err("object", "objects/object literals are unsupported")
        if tok.value == "[":
            raise self._err("array", "arrays are unsupported")
        raise self._err(tok.kind, f"unexpected token {tok.value!r}")

    def _peek(self) -> _Tok:
        return self.tokens[self.i]

    def _bump(self) -> _Tok:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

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

    def _eat_id(self, value: str) -> _Tok:
        tok = self._peek()
        if tok.kind != "id" or tok.value != value:
            raise self._err("syntax", f"expected {value!r}")
        return self._bump()

    def _check_id(self, value: str) -> bool:
        tok = self._peek()
        return tok.kind == "id" and tok.value == value

    def _err(self, feature: str, reason: str) -> UnsupportedLanguageFeatureError:
        tok = self._peek()
        return UnsupportedLanguageFeatureError(LANG, feature, reason, f"pos {tok.pos}")
