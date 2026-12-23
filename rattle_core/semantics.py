"""Per-language integer width, overflow, and nullability contracts.

These records are the policy the experimental frontends enforce. They are not
proved. The frontend/parser is TCB; Rattle/AnTT prove IR → machine code.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_core.errors import SemanticsError
from rattle_core.ir import Project
from rattle_core.types import OverflowMode

# F-097: experimental frontends must not map None/null onto SQL 3VL.
F097_FEATURE = "sql-3vl-null"
F097_REASON = (
    "F-097: refusing SQL 3-valued NULL in a non-SQL frontend. In CPython, "
    "`None == None` is True and `None + 1` raises TypeError; rattle_core "
    "nullable columns propagate SQL NULL (`NULL == NULL` is NULL, "
    "`NULL + 1` is NULL). `nullable=True`, Optional returns, and "
    "equality/arithmetic on Optional values are not a Python/JS/C model. "
    "`a if a is not None else b` (SQL COALESCE) and `None if a == b else a` "
    "(SQL NULLIF) are the allowed identity-check lowerings. Use the SQL "
    "frontend for 3VL."
)


def refuse_sql_three_valued_null(language: str, source: str | None = None) -> SemanticsError:
    return SemanticsError(language, F097_FEATURE, F097_REASON, source)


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
        "Optional equality/arith",
        "Optional return",
        "nullable=True",
        "chained-comparison",
        "truthy-int",
        "SQL LEGACY wrapping",
        "SQL 3-valued NULL",
    ),
    notes=(
        "This frontend is a fixed-width checked subset of Python, not "
        "arbitrary-precision CPython. ``int`` is lowered to i32/i64 with "
        "CHECKED overflow (trap, never wrap). Floor division is rejected "
        "because it differs from C/SQL truncating division. Dynamic None, "
        "Optional returns, nullable=True, and equality/arithmetic on "
        "Optional values are rejected (F-097): CPython `None == None` is "
        "True and `None + 1` raises TypeError, which is not SQL 3VL. "
        "`a if a is not None else b` lowers to COALESCE (IS NOT NULL CASE). "
        "`None if a == b else a` lowers to NULLIF (`CASE WHEN a = b THEN NULL ELSE a`)."
    ),
)

JS_SEMANTICS = LanguageSemantics(
    language="javascript",
    integer_widths=("i32", "i64"),
    overflow=OverflowMode.CHECKED,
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
        "nullable=True",
        "SQL LEGACY wrapping as a silent default",
        "SQL 3-valued NULL",
    ),
    notes=(
        "Default i32 mode is CHECKED (trap on overflow). Wrapping is an "
        "explicit opt-in (`overflow=\"wrapping\"` / OverflowMode.WRAPPING) "
        "matching Node.js Int32Array / Math.imul / `x|0`. The default is "
        "differentially tested against plain Node Number (no `|0` wrapper): "
        "non-overflowing inputs match, overflowing inputs trap rather than "
        "silently wrap. Loose `==`/`!=` are rejected. i64 WRAPPING is "
        "rejected (JS has no i64 wrap without BigInt). nullable=True is "
        "rejected (F-097); JS null/undefined are not SQL 3VL."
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
        "nullable=True",
        "SQL LEGACY wrapping",
        "SQL 3-valued NULL",
    ),
    notes=(
        "Signed overflow is undefined in C. This frontend defaults to "
        "CHECKED / UB-trapping and refuses SQL LEGACY wrapping. Types must "
        "be int32_t or int64_t; implicit mixed-width coercions are rejected. "
        "nullable=True and NULL are rejected (F-097); C has no SQL 3VL."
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
