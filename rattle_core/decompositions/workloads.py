"""Python, SQL, and cross-language decomposition workloads.

Deep/compound pipelines are sized to sit on or past Rattle's ~10-op SMT
cliff so helper factoring is load-bearing. Cross-language pairs lower
through ``python_frontend`` / ``sql_frontend`` onto the same IR.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from rattle_core.frontends.python_frontend import compile_python
from rattle_core.frontends.sql_frontend import compile_sql
from rattle_core.ir import Project, ir_equivalent
from rattle_core.semantics import FrontendResult
from rattle_core.types import Field, OverflowMode, SqlValue

I32_AB = (("a", "i32", False), ("b", "i32", False))
I32_AB_NULL = (("a", "i32", True), ("b", "i32", True))
I32_PRICE = (("qty", "i32", False), ("unit", "i32", False), ("vip", "i32", False))
I32_PRICE_NULL = (("qty", "i32", True), ("unit", "i32", True), ("vip", "i32", True))
I32_SCORE = (
    ("x", "i32", False),
    ("y", "i32", False),
    ("z", "i32", False),
    ("flag", "i32", False),
)


@dataclass(frozen=True)
class DecompWorkload:
    name: str
    kind: str  # "python" | "sql" | "cross"
    python: Optional[str] = None
    sql: Optional[str] = None
    sql_schema: Sequence[tuple[str, str, bool]] = I32_AB
    python_width: str = "i32"
    overflow: OverflowMode = OverflowMode.CHECKED
    sql_overflow: OverflowMode = OverflowMode.ANSI
    rows: tuple[tuple[SqlValue, ...], ...] = ()
    notes: str = ""


def _py(src: str) -> str:
    return src.strip() + "\n"


ADD = DecompWorkload(
    name="add",
    kind="cross",
    python=_py(
        """
def add(a: int, b: int) -> int:
    return a + b
"""
    ),
    sql="a + b",
    sql_schema=I32_AB,
    rows=((0, 0), (1, 2), (-3, 7), (100, -50)),
    notes="1-op baseline; no helpers.",
)

CALCULATE = DecompWorkload(
    name="calculate",
    kind="cross",
    python=_py(
        """
def calculate(a: int, b: int) -> int:
    return a * 3 + b if a > 100 else a - b
"""
    ),
    sql="CASE WHEN a > 100 THEN a * 3 + b ELSE a - b END",
    sql_schema=I32_AB,
    rows=((0, 0), (100, 50), (101, 50), (200, 1), (-5, 3), (50, 50)),
    notes="Milestone-1-shaped CASE; Python ternary ≡ SQL CASE.",
)

MUL2 = DecompWorkload(
    name="mul2",
    kind="cross",
    python=_py(
        """
def mul2(a: int, b: int) -> int:
    return a * 2 + b
"""
    ),
    sql="a * 2 + b",
    sql_schema=I32_AB,
    rows=((0, 0), (1, 1), (100, -1), (-5, 3)),
    notes="Strength-reduction candidate x*2 → x+x.",
)

ADD0 = DecompWorkload(
    name="add0",
    kind="python",
    python=_py(
        """
def add0(a: int, b: int) -> int:
    s = a + 0
    return s + b
"""
    ),
    rows=((1, 2), (0, 0), (-4, 5)),
    notes="Identity x+0 → x.",
)

PRICING = DecompWorkload(
    name="pricing",
    kind="cross",
    python=_py(
        """
def pricing(qty: int, unit: int, vip: int) -> int:
    base = qty * unit
    bulk = base + qty if qty > 10 else base
    return bulk + 5 if vip > 0 else bulk
"""
    ),
    sql=(
        "CASE WHEN vip > 0 THEN "
        "(CASE WHEN qty > 10 THEN qty * unit + qty ELSE qty * unit END) + 5 "
        "ELSE (CASE WHEN qty > 10 THEN qty * unit + qty ELSE qty * unit END) END"
    ),
    sql_schema=I32_PRICE,
    rows=(
        (1, 10, 0),
        (11, 10, 0),
        (11, 10, 1),
        (0, 5, 1),
        (3, 7, -1),
    ),
    notes="Repeated subexpression (base / bulk) and nested CASE.",
)

DEEP_ARITH = DecompWorkload(
    name="deep_arith",
    kind="cross",
    python=_py(
        """
def deep_arith(a: int, b: int) -> int:
    t = a + b + a + b + a + b + a + b + a + b + a + b + a
    return t
"""
    ),
    sql="a + b + a + b + a + b + a + b + a + b + a + b + a",
    sql_schema=I32_AB,
    rows=((1, 2), (0, 0), (10, -3), (100, 1)),
    notes="12-op add chain: sits on the helper-split / 10-op SMT cliff.",
)

DEEP_CASE = DecompWorkload(
    name="deep_case",
    kind="cross",
    python=_py(
        """
def deep_case(a: int, b: int) -> int:
    if a > 100:
        return a + b + a + b + a + b + a + b
    elif a > 50:
        return a * 2 + b
    elif a > 0:
        return a + b
    else:
        return a - b
"""
    ),
    sql=(
        "CASE WHEN a > 100 THEN a + b + a + b + a + b + a + b "
        "WHEN a > 50 THEN a * 2 + b "
        "WHEN a > 0 THEN a + b "
        "ELSE a - b END"
    ),
    sql_schema=I32_AB,
    rows=(
        (101, 1),
        (100, 1),
        (51, 2),
        (50, 2),
        (1, 3),
        (0, 3),
        (-4, 5),
    ),
    notes="if-elif / nested CASE flatten + deep THEN chain.",
)

SCORE = DecompWorkload(
    name="score",
    kind="python",
    python=_py(
        """
def score(x: int, y: int, z: int, flag: int) -> int:
    s = x * 2 + y * 2
    t = s + z + x + y
    if flag > 0 and x > y:
        return t + z
    elif flag > 0:
        return t
    else:
        return x + y + z
"""
    ),
    rows=((1, 2, 3, 1), (5, 1, 0, 1), (5, 1, 0, 0), (0, 0, 0, 0)),
    notes="Multi-column scoring with compound predicates and *2.",
)

SQL_NULL_PRED = DecompWorkload(
    name="sql_null_pred",
    kind="sql",
    sql=(
        "CASE WHEN a > 100 AND b < 50 THEN a * 3 + b "
        "WHEN a IS NULL THEN 0 "
        "ELSE a - b END"
    ),
    sql_schema=I32_AB_NULL,
    sql_overflow=OverflowMode.ANSI,
    rows=(
        (101, 10),
        (101, 50),
        (100, 10),
        (None, 10),
        (50, None),
        (None, None),
    ),
    notes="SQL 3VL predicates and IS NULL; Python frontends refuse this.",
)

SQL_PRICING_NULL = DecompWorkload(
    name="sql_pricing_null",
    kind="sql",
    sql=(
        "CASE WHEN qty IS NULL OR unit IS NULL THEN 0 "
        "WHEN qty > 10 THEN qty * unit + qty "
        "ELSE qty * unit END"
    ),
    sql_schema=I32_PRICE_NULL,
    sql_overflow=OverflowMode.ANSI,
    rows=(
        (1, 10, 0),
        (11, 10, 0),
        (None, 10, 0),
        (11, None, 1),
        (0, 0, None),
    ),
    notes="NULL-preserving pricing; x*0-style rewrites must not fire.",
)

GATED_MUL = DecompWorkload(
    name="gated_mul",
    kind="cross",
    python=_py(
        """
def gated_mul(a: int, b: int) -> int:
    return a * b if a != 0 and b != 0 else 0
"""
    ),
    sql="CASE WHEN a <> 0 AND b <> 0 THEN a * b ELSE 0 END",
    sql_schema=I32_AB,
    rows=((0, 5), (5, 0), (0, 0), (6, 7), (-2, 3)),
    notes="Compound predicate; dead-mul when a gated to 0.",
)

WORKLOADS: tuple[DecompWorkload, ...] = (
    ADD,
    CALCULATE,
    MUL2,
    ADD0,
    PRICING,
    DEEP_ARITH,
    DEEP_CASE,
    SCORE,
    SQL_NULL_PRED,
    SQL_PRICING_NULL,
    GATED_MUL,
)

PYTHON_WORKLOADS = tuple(w for w in WORKLOADS if w.python)
SQL_WORKLOADS = tuple(w for w in WORKLOADS if w.sql)
CROSS_WORKLOADS = tuple(w for w in WORKLOADS if w.kind == "cross")


def compile_python_workload(workload: DecompWorkload) -> FrontendResult:
    if not workload.python:
        raise ValueError(f"{workload.name} has no Python source")
    overflow = workload.overflow
    if overflow is OverflowMode.ANSI:
        overflow = OverflowMode.CHECKED
    return compile_python(
        workload.python, width=workload.python_width, overflow=overflow
    )


def compile_sql_workload(workload: DecompWorkload) -> FrontendResult:
    if not workload.sql:
        raise ValueError(f"{workload.name} has no SQL source")
    return compile_sql(
        workload.sql, workload.sql_schema, overflow=workload.sql_overflow
    )


def compile_cross(workload: DecompWorkload) -> dict[str, FrontendResult]:
    if workload.kind != "cross" or not workload.python or not workload.sql:
        raise ValueError(f"{workload.name} is not a cross-language pair")
    return {
        "python": compile_python_workload(workload),
        "sql": compile_sql_workload(workload),
    }


def cross_ir_equivalent(workload: DecompWorkload) -> bool:
    pair = compile_cross(workload)
    return ir_equivalent(pair["python"].project, pair["sql"].project)


def project_for(workload: DecompWorkload, language: str) -> Project:
    if language == "python":
        return compile_python_workload(workload).project
    if language == "sql":
        return compile_sql_workload(workload).project
    raise ValueError(language)


def schema_fields(workload: DecompWorkload) -> tuple[Field, ...]:
    return compile_sql_workload(workload).project.inputs if workload.sql else (
        compile_python_workload(workload).project.inputs
    )
