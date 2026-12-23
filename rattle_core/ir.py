"""Typed computational IR for nullable integer and boolean expressions.

IR version: rattle-spark-ir/1 (frozen; SQL and experimental frontends share it).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

from rattle_core.types import DataType, Field, OverflowMode

IR_VERSION = "rattle-spark-ir/1"


@dataclass(frozen=True)
class Expr:
    dtype: DataType
    nullable: bool

    def children(self) -> tuple["Expr", ...]:
        return ()

    def canonical(self) -> str:
        cached = getattr(self, "_canonical", None)
        if cached is not None:
            return cached
        _materialize_canonical(self)
        return getattr(self, "_canonical")


@dataclass(frozen=True)
class Column(Expr):
    name: str
    index: int


@dataclass(frozen=True)
class Literal(Expr):
    value: Optional[Union[bool, int]]


@dataclass(frozen=True)
class IsNull(Expr):
    child: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)


@dataclass(frozen=True)
class IsNotNull(Expr):
    child: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)


@dataclass(frozen=True)
class Not(Expr):
    child: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)


@dataclass(frozen=True)
class And(Expr):
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class Or(Expr):
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class Compare(Expr):
    op: str
    left: Expr
    right: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class Arith(Expr):
    op: str
    left: Expr
    right: Expr
    overflow: OverflowMode

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class CaseWhen(Expr):
    branches: tuple[tuple[Expr, Expr], ...]
    otherwise: Optional[Expr]

    def children(self) -> tuple[Expr, ...]:
        kids: list[Expr] = []
        for cond, value in self.branches:
            kids.append(cond)
            kids.append(value)
        if self.otherwise is not None:
            kids.append(self.otherwise)
        return tuple(kids)


@dataclass(frozen=True)
class Cast(Expr):
    child: Expr
    overflow: OverflowMode

    def children(self) -> tuple[Expr, ...]:
        return (self.child,)


@dataclass(frozen=True)
class CastNull(Expr):
    """Spark's cast(null as T), kept as its own node so extraction stays faithful."""


def _cached_canonical(expr: Expr) -> str:
    return getattr(expr, "_canonical")


def _format_canonical(expr: Expr) -> str:
    """Build a node's canonical string from already-cached children."""
    if isinstance(expr, Column):
        return f"col:{expr.index}:{expr.name}:{expr.dtype.value}:{int(expr.nullable)}"
    if isinstance(expr, Literal):
        return f"lit:{expr.dtype.value}:{expr.value!r}:{int(expr.nullable)}"
    if isinstance(expr, CastNull):
        return f"castnull:{expr.dtype.value}"
    if isinstance(expr, IsNull):
        return f"isnull({_cached_canonical(expr.child)})"
    if isinstance(expr, IsNotNull):
        return f"isnotnull({_cached_canonical(expr.child)})"
    if isinstance(expr, Not):
        return f"not({_cached_canonical(expr.child)})"
    if isinstance(expr, And):
        return f"and({_cached_canonical(expr.left)},{_cached_canonical(expr.right)})"
    if isinstance(expr, Or):
        return f"or({_cached_canonical(expr.left)},{_cached_canonical(expr.right)})"
    if isinstance(expr, Compare):
        return f"cmp:{expr.op}({_cached_canonical(expr.left)},{_cached_canonical(expr.right)})"
    if isinstance(expr, Arith):
        return (
            f"arith:{expr.op}:{expr.overflow.value}"
            f"({_cached_canonical(expr.left)},{_cached_canonical(expr.right)})"
        )
    if isinstance(expr, CaseWhen):
        parts = [
            f"when({_cached_canonical(cond)}=>{_cached_canonical(value)})"
            for cond, value in expr.branches
        ]
        if expr.otherwise is not None:
            parts.append(f"else({_cached_canonical(expr.otherwise)})")
        return "case:" + expr.dtype.value + ":" + ",".join(parts)
    if isinstance(expr, Cast):
        return (
            f"cast:{expr.dtype.value}:{expr.overflow.value}"
            f"({_cached_canonical(expr.child)})"
        )
    raise TypeError(type(expr))


def _materialize_canonical(root: Expr) -> None:
    """Fill ``_canonical`` on ``root`` and descendants. Iterative; DAG-linear."""
    stack: list[tuple[Expr, bool]] = [(root, False)]
    while stack:
        node, seen = stack.pop()
        if getattr(node, "_canonical", None) is not None:
            continue
        children = node.children()
        if seen or not children:
            object.__setattr__(node, "_canonical", _format_canonical(node))
            continue
        stack.append((node, True))
        for child in reversed(children):
            if getattr(child, "_canonical", None) is None:
                stack.append((child, False))


@dataclass(frozen=True)
class Project:
    inputs: tuple[Field, ...]
    outputs: tuple[tuple[str, Expr], ...]
    overflow: OverflowMode

    def canonical(self) -> str:
        ins = ",".join(
            f"{f.name}:{f.dtype.value}:{int(f.nullable)}" for f in self.inputs
        )
        outs = ",".join(f"{name}={expr.canonical()}" for name, expr in self.outputs)
        return f"{IR_VERSION}|{self.overflow.value}|in[{ins}]|out[{outs}]"


def walk(expr: Expr) -> Iterable[Expr]:
    stack = [expr]
    while stack:
        node = stack.pop()
        yield node
        children = node.children()
        if children:
            stack.extend(reversed(children))


def used_columns(expr: Expr) -> set[int]:
    return {node.index for node in walk(expr) if isinstance(node, Column)}


def can_overflow(expr: Expr) -> bool:
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, Arith) and node.overflow.traps:
            return True
        if (
            isinstance(node, Cast)
            and node.overflow.traps
            and node.child.dtype is DataType.INT64
            and node.dtype is DataType.INT32
        ):
            return True
        stack.extend(node.children())
    return False


def is_literal_true(expr: Expr) -> bool:
    return isinstance(expr, Literal) and expr.value is True


def is_literal_false(expr: Expr) -> bool:
    return isinstance(expr, Literal) and expr.value is False


def bool_lit(value: Optional[bool]) -> Literal:
    return Literal(dtype=DataType.BOOL, nullable=value is None, value=value)


def int_lit(value: Optional[int], dtype: DataType) -> Literal:
    return Literal(dtype=dtype, nullable=value is None, value=value)


def antt_int(value: int) -> str:
    """AnTT encoding of a signed integer: `pos n` or `negsuc (|n|-1)`.

    Spec abbreviations and Variant E proof terms must use this helper so a
    literal never appears as `pos 5` on one side and `negsuc 4` on the other.
    """
    if value < 0:
        return f"negsuc {abs(value) - 1}"
    return f"pos {value}"


def recompute_nullable(expr: Expr) -> bool:
    if isinstance(expr, (Column, Literal)):
        return expr.nullable
    if isinstance(expr, CastNull):
        return True
    if isinstance(expr, Cast):
        return expr.child.nullable
    if isinstance(expr, (IsNull, IsNotNull)):
        return False
    if isinstance(expr, Not):
        return expr.child.nullable
    if isinstance(expr, (And, Or, Compare, Arith)):
        return expr.left.nullable or expr.right.nullable
    if isinstance(expr, CaseWhen):
        values = [value.nullable for _, value in expr.branches]
        if expr.otherwise is None:
            return True
        values.append(expr.otherwise.nullable)
        return any(values)
    return expr.nullable


def is_structurally_non_null(expr: Expr) -> bool:
    """True iff ``expr`` cannot be NULL even when every ``in_i_null`` is free.

    Rattle ``eval_row`` quantifies over unconstrained ``in_i_null : Bool`` for
    every input column, including schema ``nullable=False`` columns. A bare
    ``Column`` is therefore never structurally non-null. Non-null literals,
    ``IS NULL`` / ``IS NOT NULL`` (always a BOOL), COALESCE whose last
    fallback is structurally non-null, and CASE/IF whose every branch value
    is structurally non-null, are.
    """
    memo: dict[int, bool] = {}
    stack: list[tuple[Expr, bool]] = [(expr, False)]
    while stack:
        node, seen = stack.pop()
        nid = id(node)
        if nid in memo:
            continue
        children = node.children()
        if seen or not children:
            memo[nid] = _structurally_non_null_of(node, memo)
            continue
        stack.append((node, True))
        for child in reversed(children):
            if id(child) not in memo:
                stack.append((child, False))
    return memo[id(expr)]


def _structurally_non_null_of(expr: Expr, memo: dict[int, bool]) -> bool:
    if isinstance(expr, Literal):
        return expr.value is not None and not expr.nullable
    if isinstance(expr, (Column, CastNull)):
        return False
    if isinstance(expr, (IsNull, IsNotNull)):
        return True
    if isinstance(expr, Cast):
        return memo[id(expr.child)]
    if isinstance(expr, Not):
        return memo[id(expr.child)]
    if isinstance(expr, (And, Or, Compare, Arith)):
        return memo[id(expr.left)] and memo[id(expr.right)]
    if isinstance(expr, CaseWhen):
        if (
            len(expr.branches) == 1
            and expr.otherwise is not None
            and isinstance(expr.branches[0][0], IsNotNull)
        ):
            primary = expr.branches[0][0].child
            then = expr.branches[0][1]
            if primary.canonical() == then.canonical():
                return memo[id(primary)] or memo[id(expr.otherwise)]
        if expr.otherwise is None or not memo[id(expr.otherwise)]:
            return False
        return all(memo[id(value)] for _, value in expr.branches)
    return False


def origin_of(expr: Expr) -> int | None:
    """Tree-position id stamped before optimization (F-036). Not in `canonical()`."""
    origin = getattr(expr, "_origin", None)
    return origin if isinstance(origin, int) else None


def inherit_origin(dst: Expr, src: Expr) -> Expr:
    """Copy `_origin` onto a newly constructed node. Existing origins win."""
    if origin_of(dst) is None:
        origin = origin_of(src)
        if origin is not None:
            object.__setattr__(dst, "_origin", origin)
    return dst


def stamp_origins(expr: Expr, counter: list[int] | None = None) -> Expr:
    """Assign unique origin ids on first visit. Shared leaves keep one id."""
    counter = counter or [0]
    stack = [expr]
    seen: set[int] = set()
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in seen:
            continue
        seen.add(nid)
        if origin_of(node) is None:
            object.__setattr__(node, "_origin", counter[0])
            counter[0] += 1
        children = node.children()
        if children:
            stack.extend(reversed(children))
    return expr


def replace_children(expr: Expr, children: Sequence[Expr]) -> Expr:
    if isinstance(expr, Column) or isinstance(expr, Literal) or isinstance(expr, CastNull):
        return expr
    if isinstance(expr, IsNull):
        child = children[0]
        return IsNull(dtype=DataType.BOOL, nullable=False, child=child)
    if isinstance(expr, IsNotNull):
        child = children[0]
        return IsNotNull(dtype=DataType.BOOL, nullable=False, child=child)
    if isinstance(expr, Cast):
        child = children[0]
        return Cast(
            dtype=expr.dtype,
            nullable=child.nullable,
            child=child,
            overflow=expr.overflow,
        )
    if isinstance(expr, Not):
        child = children[0]
        return Not(dtype=DataType.BOOL, nullable=child.nullable, child=child)
    if isinstance(expr, And):
        left, right = children
        return And(
            dtype=DataType.BOOL,
            nullable=left.nullable or right.nullable,
            left=left,
            right=right,
        )
    if isinstance(expr, Or):
        left, right = children
        return Or(
            dtype=DataType.BOOL,
            nullable=left.nullable or right.nullable,
            left=left,
            right=right,
        )
    if isinstance(expr, Compare):
        left, right = children
        return Compare(
            dtype=DataType.BOOL,
            nullable=left.nullable or right.nullable,
            op=expr.op,
            left=left,
            right=right,
        )
    if isinstance(expr, Arith):
        left, right = children
        return Arith(
            dtype=expr.dtype,
            nullable=left.nullable or right.nullable,
            op=expr.op,
            left=left,
            right=right,
            overflow=expr.overflow,
        )
    if isinstance(expr, CaseWhen):
        branches = []
        idx = 0
        for _ in expr.branches:
            branches.append((children[idx], children[idx + 1]))
            idx += 2
        otherwise = children[idx] if expr.otherwise is not None else None
        nullable = True if otherwise is None else otherwise.nullable
        nullable = nullable or any(value.nullable for _, value in branches)
        return CaseWhen(
            dtype=expr.dtype,
            nullable=nullable,
            branches=tuple(branches),
            otherwise=otherwise,
        )
    raise TypeError(type(expr))


def _semantic_overflow(mode: OverflowMode) -> OverflowMode:
    return OverflowMode.WRAPPING if mode.wraps else OverflowMode.CHECKED


def _normalize_overflow_expr(expr: Expr) -> Expr:
    """Rewrite overflow-mode fields only; names and literals stay intact."""
    frames: list[tuple[Expr, int, list[Expr]]] = [(expr, 0, [])]
    result: Expr | None = None
    while frames:
        node, index, rebuilt_kids = frames[-1]
        kids = node.children()
        if index < len(kids):
            frames[-1] = (node, index + 1, rebuilt_kids)
            frames.append((kids[index], 0, []))
            continue
        rebuilt = replace_children(node, rebuilt_kids) if kids else node
        if isinstance(rebuilt, Arith):
            rebuilt = Arith(
                dtype=rebuilt.dtype,
                nullable=rebuilt.nullable,
                op=rebuilt.op,
                left=rebuilt.left,
                right=rebuilt.right,
                overflow=_semantic_overflow(node.overflow),
            )
        elif isinstance(rebuilt, Cast):
            rebuilt = Cast(
                dtype=rebuilt.dtype,
                nullable=rebuilt.nullable,
                child=rebuilt.child,
                overflow=_semantic_overflow(node.overflow),
            )
        frames.pop()
        if not frames:
            result = rebuilt
            break
        _parent, _pindex, pkids = frames[-1]
        pkids.append(rebuilt)
    assert result is not None
    return result


def normalize_canonical(text: str) -> str:
    """Rewrite overflow tokens in canonical text, never column names.

    Prefer ``semantic_canonical(project)``, which walks overflow fields on
    the tree. This helper only rewrites the Project header, ``arith:op:``,
    and ``cast:dtype:`` overflow slots so a column named ``ansi`` is not
    rewritten to ``checked``.
    """

    def _mode(match: re.Match[str]) -> str:
        token = match.group("mode")
        mapped = "wrapping" if token == "legacy" else "checked"
        return f"{match.group('prefix')}{mapped}{match.group('suffix')}"

    text = re.sub(
        r"(?P<prefix>rattle-spark-ir/1\|)(?P<mode>ansi|legacy)(?P<suffix>\|)",
        _mode,
        text,
        count=1,
    )
    text = re.sub(
        r"(?P<prefix>arith:[a-z]+:)(?P<mode>ansi|legacy)(?P<suffix>\()",
        _mode,
        text,
    )
    text = re.sub(
        r"(?P<prefix>cast:[a-z0-9]+:)(?P<mode>ansi|legacy)(?P<suffix>\()",
        _mode,
        text,
    )
    return text


def semantic_canonical(project: Project) -> str:
    """Canonical IR with overflow-mode positions normalized to checked/wrapping.

    Only ``Project.overflow``, ``Arith.overflow``, and ``Cast.overflow`` are
    rewritten. Column names, output names, and literals stay intact, so a
    column named ``ansi`` does not collide with ``OverflowMode.CHECKED``.
    """
    normalized = Project(
        inputs=project.inputs,
        outputs=tuple(
            (name, _normalize_overflow_expr(expr)) for name, expr in project.outputs
        ),
        overflow=_semantic_overflow(project.overflow),
    )
    return normalized.canonical()


def ir_equivalent(left: Project, right: Project) -> bool:
    """True when two projects match after overflow-mode alias normalization."""
    return semantic_canonical(left) == semantic_canonical(right)
