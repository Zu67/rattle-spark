"""Canonical multi-language workloads for Track 2 equivalence tests."""

from __future__ import annotations

from dataclasses import dataclass

from rattle_core.frontends.c_frontend import compile_c
from rattle_core.frontends.js_frontend import compile_js
from rattle_core.frontends.python_frontend import compile_python
from rattle_core.frontends.sql_frontend import compile_sql
from rattle_core.ir import semantic_canonical
from rattle_core.semantics import FrontendResult
from rattle_core.types import OverflowMode

I32_SCHEMA = (("a", "i32", False), ("b", "i32", False))


@dataclass(frozen=True)
class Workload:
    name: str
    python: str
    javascript: str
    c: str
    sql: str
    rows: tuple[tuple[int, int], ...]


CALCULATE = Workload(
    name="calculate",
    python="""
def calculate(a: int, b: int) -> int:
    return a * 3 + b if a > 100 else a - b
""",
    javascript="function calculate(a: i32, b: i32): i32 { return a > 100 ? a * 3 + b : a - b; }",
    c="""
int32_t calculate(int32_t a, int32_t b) {
  return a > 100 ? a * 3 + b : a - b;
}
""",
    sql="CASE WHEN a > 100 THEN a * 3 + b ELSE a - b END",
    rows=((0, 0), (100, 50), (101, 50), (200, 1), (-5, 3), (50, 50)),
)

ADD = Workload(
    name="add",
    python="""
def add(a: int, b: int) -> int:
    return a + b
""",
    javascript="(a: i32, b: i32): i32 => a + b",
    c="int32_t add(int32_t a, int32_t b) { return a + b; }",
    sql="a + b",
    rows=((0, 0), (1, 2), (-3, 7), (100, -50)),
)

ABSDIFF = Workload(
    name="absdiff",
    python="""
def absdiff(a: int, b: int) -> int:
    if a > b:
        return a - b
    else:
        return b - a
""",
    javascript="""
function absdiff(a: i32, b: i32): i32 {
  if (a > b) { return a - b; }
  else { return b - a; }
}
""",
    c="""
int32_t absdiff(int32_t a, int32_t b) {
  if (a > b) { return a - b; }
  else { return b - a; }
}
""",
    sql="CASE WHEN a > b THEN a - b ELSE b - a END",
    rows=((5, 2), (2, 5), (0, 0), (-4, 3)),
)

GATED_MUL = Workload(
    name="gated_mul",
    python="""
def gated_mul(a: int, b: int) -> int:
    return a * b if a != 0 and b != 0 else 0
""",
    javascript="function gated_mul(a: i32, b: i32): i32 { return a !== 0 && b !== 0 ? a * b : 0; }",
    c="int32_t gated_mul(int32_t a, int32_t b) { return (a != 0 && b != 0) ? a * b : 0; }",
    sql="CASE WHEN a <> 0 AND b <> 0 THEN a * b ELSE 0 END",
    rows=((0, 5), (5, 0), (0, 0), (6, 7), (-2, 3)),
)

WORKLOADS: tuple[Workload, ...] = (CALCULATE, ADD, ABSDIFF, GATED_MUL)


def compile_workload(workload: Workload) -> dict[str, FrontendResult]:
    """Lower all four languages with checked i32 (JS in explicit safe-int mode)."""
    return {
        "python": compile_python(workload.python, width="i32", overflow=OverflowMode.CHECKED),
        "javascript": compile_js(workload.javascript, overflow=OverflowMode.CHECKED),
        "c": compile_c(workload.c, overflow=OverflowMode.CHECKED),
        "sql": compile_sql(workload.sql, I32_SCHEMA, overflow=OverflowMode.ANSI),
    }


def projects_equivalent(results: dict[str, FrontendResult]) -> tuple[bool, dict[str, str]]:
    canons = {lang: semantic_canonical(res.project) for lang, res in results.items()}
    langs = list(canons)
    ok = all(canons[langs[0]] == canons[lang] for lang in langs[1:])
    return ok, canons
