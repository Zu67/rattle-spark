"""C-like typed expression language → rattle_core IR.

Recursive-descent parser for a strict subset:

  ``int64_t calculate(int64_t a, int64_t b) { return a > 100 ? a * 3 + b : a - b; }``

Signed overflow is UB in C, so overflow defaults to CHECKED (UB-trapping).
SQL LEGACY wrapping is refused. Pointers, arrays, unsigned, division, shifts,
mixed-width coercions, side effects, loops, and NULL are rejected.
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
from rattle_core.semantics import C_SEMANTICS, FrontendResult, refuse_sql_three_valued_null
from rattle_core.types import DataType, Field, OverflowMode, fits_int

LANG = "c-like"

_EQ = {"==": "eq", "!=": "neq"}
_REL = {"<": "lt", "<=": "le", ">": "gt", ">=": "ge"}
_TYPES = {
    "int32_t": DataType.INT32,
    "int64_t": DataType.INT64,
    "bool": DataType.BOOL,
}


@dataclass
class _Tok:
    kind: str
    value: str
    pos: int


def compile_c(
    source: str,
    *,
    overflow: OverflowMode = OverflowMode.CHECKED,
    nullable: bool = False,
) -> FrontendResult:
    if nullable:
        raise refuse_sql_three_valued_null(LANG, "nullable=True")
    if overflow.wraps:
        raise SemanticsError(
            LANG,
            "overflow-wrapping",
            "C signed overflow is UB; refusing SQL LEGACY / WRAPPING. "
            "Default is CHECKED / UB-trapping.",
        )
    if overflow is OverflowMode.ANSI:
        overflow = OverflowMode.CHECKED
    tokens = _lex(source)
    parser = _CParser(tokens, overflow)
    expr, inputs, dtype = parser.parse_program()
    proj = project(inputs, expr, overflow)
    width = "i32" if dtype is DataType.INT32 else "i64"
    if dtype is DataType.BOOL:
        width = "bool"
    return FrontendResult(
        language=LANG,
        source=source,
        project=proj,
        semantics=C_SEMANTICS,
        overflow=overflow,
        width=width,
    )


def compile_c_project(source: str, **kwargs) -> Project:
    return compile_c(source, **kwargs).project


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
        if two in ("&&", "||", "<=", ">=", "==", "!=", "<<", ">>", "++", "--"):
            if two in ("++", "--"):
                raise UnsupportedLanguageFeatureError(
                    LANG, "side-effects", f"{two} is a side effect; refused", f"pos {pos}"
                )
            if two in ("<<", ">>"):
                raise UnsupportedLanguageFeatureError(
                    LANG, "shifts", "shift operators are unmodeled; refused", f"pos {pos}"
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
                f"{ch} is unsupported",
                f"pos {pos}",
            )
        if ch == "&" or ch == "|":
            raise UnsupportedLanguageFeatureError(
                LANG, "bitwise", "bitwise &/| (and pointers via &) are unsupported", f"pos {pos}"
            )
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] == "_"):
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
            tokens.append(_Tok("num", source[i:j], pos))
            i = j
            continue
        if ch in "\"'":
            raise UnsupportedLanguageFeatureError(LANG, "string", "strings/chars are unsupported", f"pos {pos}")
        raise UnsupportedLanguageFeatureError(LANG, "syntax", f"unexpected character {ch!r}", f"pos {pos}")
    tokens.append(_Tok("eof", "", n))
    return tokens


class _CParser:
    def __init__(self, tokens: list[_Tok], overflow: OverflowMode) -> None:
        self.tokens = tokens
        self.i = 0
        self.overflow = overflow
        self.env: dict[str, Expr] = {}
        self.assigned: set[str] = set()
        self.params: set[str] = set()
        self.dtype = DataType.INT64

    def parse_program(self) -> tuple[Expr, list[Field], DataType]:
        ret = self._type()
        if self._peek().kind != "id":
            raise self._err("function", "function name required")
        self._bump()
        inputs = self._params()
        ints = {f.dtype for f in inputs if f.dtype in (DataType.INT32, DataType.INT64)}
        if ret in (DataType.INT32, DataType.INT64):
            ints.add(ret)
        if DataType.INT32 in ints and DataType.INT64 in ints:
            raise SemanticsError(
                LANG, "mixed-width", "implicit mixed-width coercions are rejected"
            )
        if DataType.INT32 in ints:
            self.dtype = DataType.INT32
        elif DataType.INT64 in ints:
            self.dtype = DataType.INT64
        body = self._block()
        if body.dtype is not ret:
            raise SemanticsError(LANG, "return-type", "body type does not match return type")
        self._eat("eof")
        return body, inputs, ret

    def _params(self) -> list[Field]:
        self._eat_op("(")
        inputs: list[Field] = []
        if self._peek().value != ")":
            while True:
                dtype = self._type()
                if self._peek().value == "*":
                    raise UnsupportedLanguageFeatureError(
                        LANG, "pointers", "pointers are unsupported", f"pos {self._peek().pos}"
                    )
                if self._peek().kind != "id":
                    raise self._err("param", "parameter name required")
                name = self._bump().value
                if self._peek().value == "[":
                    raise UnsupportedLanguageFeatureError(
                        LANG, "arrays", "arrays are unsupported", f"pos {self._peek().pos}"
                    )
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
        if tok.kind != "id":
            raise self._err("type", "type name required")
        word = tok.value
        if word in ("unsigned", "uint32_t", "uint64_t", "size_t"):
            raise UnsupportedLanguageFeatureError(
                LANG, "unsigned", "unsigned types are unmodeled; refused", f"pos {tok.pos}"
            )
        if word in ("int", "long", "short", "char", "float", "double"):
            raise UnsupportedLanguageFeatureError(
                LANG,
                "bare-int" if word == "int" else word,
                f"{word} is unmodeled; use int32_t or int64_t",
                f"pos {tok.pos}",
            )
        if word == "void":
            raise self._err("void", "void is unsupported")
        if word not in _TYPES:
            raise self._err("type", f"unsupported type {word!r}; use int32_t, int64_t, or bool")
        self._bump()
        return _TYPES[word]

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
            cond = self._condition()
            self._eat_op(")")
            then = self._block()
            orelse = None
            if self._peek().kind == "id" and self._peek().value == "else":
                self._bump()
                orelse = self._block()
            return ("if", cond, then, orelse)
        if tok.kind == "id" and tok.value in ("for", "while", "do"):
            raise self._err("loops", "loops are unsupported")
        if tok.kind == "id" and tok.value in _TYPES:
            dtype = self._type()
            if self._peek().value == "*":
                raise UnsupportedLanguageFeatureError(LANG, "pointers", "pointers are unsupported")
            if self._peek().kind != "id":
                raise self._err("decl", "local name required")
            name = self._bump().value
            if self._peek().value == "[":
                raise UnsupportedLanguageFeatureError(LANG, "arrays", "arrays are unsupported")
            self._eat_op("=")
            value = self._expr()
            self._eat_op(";")
            if value.dtype is not dtype:
                raise SemanticsError(LANG, "mixed-width", "local initializer dtype mismatch")
            if name in self.params or name in self.env:
                raise UnsupportedLanguageFeatureError(
                    LANG, "side-effects", f"reassignment of {name!r} is a side effect"
                )
            self.env[name] = value
            self.assigned.add(name)
            return ("let", name, value)
        if tok.kind == "id" and tok.value in self.env:
            # `x = ...` mutation
            raise UnsupportedLanguageFeatureError(
                LANG, "side-effects", "assignment to an existing name is a side effect",
                f"pos {tok.pos}",
            )
        raise self._err(tok.value or tok.kind, "statement is outside the supported subset")

    def _condition(self) -> Expr:
        expr = self._expr()
        if expr.dtype is DataType.BOOL:
            return expr
        if expr.dtype in (DataType.INT32, DataType.INT64):
            # Honest C: nonzero is true.
            return compare("neq", expr, int_lit(0, expr.dtype))
        raise SemanticsError(LANG, "if", "condition must be bool or integer")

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
                cond = compare("neq", cond, int_lit(0, cond.dtype))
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
            left = self._bool_bin(lor, left, right, "or")
        return left

    def _and(self) -> Expr:
        left = self._eq()
        while self._peek().value == "&&":
            self._bump()
            right = self._eq()
            left = self._bool_bin(land, left, right, "and")
        return left

    def _bool_bin(self, ctor, left: Expr, right: Expr, feature: str) -> Expr:
        left = self._as_bool(left)
        right = self._as_bool(right)
        try:
            return ctor(left, right)
        except TypeError as exc:
            raise SemanticsError(LANG, feature, str(exc)) from exc

    def _as_bool(self, expr: Expr) -> Expr:
        if expr.dtype is DataType.BOOL:
            return expr
        if expr.dtype in (DataType.INT32, DataType.INT64):
            return compare("neq", expr, int_lit(0, expr.dtype))
        raise SemanticsError(LANG, "bool", "cannot convert to bool")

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
            return lnot(self._as_bool(self._unary()))
        if tok.value == "-":
            self._bump()
            child = self._unary()
            return arith("sub", int_lit(0, child.dtype), child, self.overflow)
        if tok.value == "*":
            raise UnsupportedLanguageFeatureError(
                LANG, "pointers", "pointer dereference is unsupported", f"pos {tok.pos}"
            )
        if tok.value == "&":
            raise UnsupportedLanguageFeatureError(
                LANG, "pointers", "address-of is unsupported", f"pos {tok.pos}"
            )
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
            if word == "NULL":
                raise UnsupportedLanguageFeatureError(
                    LANG, "NULL", "NULL is rejected (refusing SQL 3-valued NULL)", f"pos {tok.pos}"
                )
            if word in ("true", "false"):
                self._bump()
                return bool_lit(word == "true")
            self._bump()
            if word not in self.env:
                raise self._err("name", f"unknown name {word!r}")
            return self.env[word]
        if tok.value == "(":
            self._bump()
            inner = self._expr()
            self._eat_op(")")
            return inner
        if tok.value == "[":
            raise UnsupportedLanguageFeatureError(LANG, "arrays", "arrays are unsupported")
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

    def _err(self, feature: str, reason: str) -> UnsupportedLanguageFeatureError:
        tok = self._peek()
        return UnsupportedLanguageFeatureError(LANG, feature, reason, f"pos {tok.pos}")
