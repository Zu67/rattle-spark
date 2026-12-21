"""Per-language integer width, overflow, and nullability contracts.

These records are the policy the experimental frontends enforce. They are not
proved. The frontend/parser is TCB; Rattle/AnTT prove IR → machine code.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_core.ir import Project
from rattle_core.types import OverflowMode


@dataclass(frozen=True)
class LanguageSemantics:
    language: str
    integer_widths: tuple[str, ...]
    overflow: OverflowMode
    nullable: bool
    three_valued_null: bool
    equality: str
    rejected: tuple[str, ...]
    notes: str


PYTHON_SEMANTICS = LanguageSemantics(
    language="python",
    integer_widths=("i64", "i32"),
    overflow=OverflowMode.CHECKED,
    nullable=False,
    three_valued_null=False,
    equality="== / != (same-type only)",
    rejected=(
        "/",
        "//",
        "%",
        "float",
        "str",
        "loops",
        "mutation",
        "calls",
        "untyped-param",
        "dynamic-None",
        "chained-comparison",
        "truthy-int",
        "SQL LEGACY wrapping",
        "SQL 3-valued NULL",
    ),
    notes=(
        "Python ints are arbitrary-precision. This frontend lowers them to a "
        "fixed i32/i64 width with CHECKED overflow (trap, never wrap). "
        "Floor division is rejected because it differs from C/SQL truncating "
        "division. Dynamic None is rejected unless a parameter is explicitly "
        "Optional and nullable=True is passed."
    ),
)

JS_SEMANTICS = LanguageSemantics(
    language="javascript",
    integer_widths=("i32", "i64"),
    overflow=OverflowMode.WRAPPING,
    nullable=False,
    three_valued_null=False,
    equality="=== / !== only",
    rejected=(
        "==",
        "!=",
        "/",
        "%",
        "null",
        "undefined",
        "BigInt-in-source",
        "objects",
        "closures",
        "loops",
        "++",
        "--",
        "float",
        "coercion",
        "i64 wrapping",
        "SQL LEGACY wrapping as a silent default",
        "SQL 3-valued NULL",
    ),
    notes=(
        "Default i32 mode is WRAPPING and matches Node.js Int32Array / "
        "Math.imul / `x|0` two's-complement 32-bit arithmetic. Checked "
        "i32/i64 is an explicit opt-in (`overflow=CHECKED`): the Node "
        "oracle uses BigInt to detect overflow; JS Number cannot represent "
        "all i64 values. Loose `==`/`!=` are rejected. i64 WRAPPING is "
        "rejected (JS has no i64 wrap without BigInt)."
    ),
)

C_SEMANTICS = LanguageSemantics(
    language="c-like",
    integer_widths=("i64", "i32"),
    overflow=OverflowMode.CHECKED,
    nullable=False,
    three_valued_null=False,
    equality="== / != (same-width only)",
    rejected=(
        "pointers",
        "arrays",
        "unsigned",
        "/",
        "%",
        "shifts",
        "mixed-width",
        "side-effects",
        "loops",
        "NULL",
        "bare int",
        "SQL LEGACY wrapping",
        "SQL 3-valued NULL",
    ),
    notes=(
        "Signed overflow is undefined in C. This frontend defaults to "
        "CHECKED / UB-trapping and refuses SQL LEGACY wrapping. Types must "
        "be int32_t or int64_t; implicit mixed-width coercions are rejected."
    ),
)

SQL_SEMANTICS = LanguageSemantics(
    language="sql",
    integer_widths=("i32", "i64"),
    overflow=OverflowMode.ANSI,
    nullable=True,
    three_valued_null=True,
    equality="= / <> (three-valued)",
    rejected=("/", "%", "strings", "floats", "joins", "aggregations"),
    notes=(
        "Milestone 1 Spark SQL: ANSI checked overflow by default, LEGACY "
        "wrap only when requested, Kleene 3-valued NULL. This is the SQL "
        "frontend, not a model to copy into Python/JS/C."
    ),
)


@dataclass(frozen=True)
class FrontendResult:
    language: str
    source: str
    project: Project
    semantics: LanguageSemantics
    overflow: OverflowMode
    width: str
