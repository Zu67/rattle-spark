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
I32_TAX = (
    ("income", "i32", False),
    ("dependents", "i32", False),
    ("bonus", "i32", False),
)
I32_KPI = (
    ("qty", "i32", False),
    ("unit", "i32", False),
    ("vip", "i32", False),
    ("cap", "i32", False),
)
I32_FEE = (
    ("amount", "i32", False),
    ("tier", "i32", False),
    ("vip", "i32", False),
)
I32_CREDIT = (
    ("balance", "i32", False),
    ("limit", "i32", False),
    ("flag", "i32", False),
)
I32_COALESCE = (
    ("primary", "i32", True),
    ("fallback", "i32", False),
    ("extra", "i32", False),
)
I32_COMMISSION = (
    ("amount", "i32", False),
    ("tier", "i32", False),
    ("vip", "i32", False),
)
I32_NULLIF = (
    ("amount", "i32", True),
    ("sentinel", "i32", False),
    ("extra", "i32", False),
)
I32_MARGIN = (
    ("qty", "i32", False),
    ("unit", "i32", False),
    ("flag", "i32", False),
)
I32_CLAMP = (
    ("score", "i32", False),
    ("lo", "i32", False),
    ("hi", "i32", False),
)
I32_FEE_CAP = (
    ("amount", "i32", False),
    ("cap", "i32", False),
    ("floor", "i32", False),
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

# Shared adj / w / disc SQL fragments (left-assoc, * tighter than +) so the
# Python local assignments and the SQL expansions lower to the same IR.
# Parentheses are required: concatenating `adj + adj` without them flattens
# into one add-chain of leaves instead of two adj subtrees.
_TAX_ADJ = "(income * 2 + bonus + income + 0 + dependents * 2)"
_RISK_W = "(x * 2 + y * 2 + z)"
_KPI_RAW = "(qty * unit + qty * 2 + 0)"
_KPI_DISC = (
    f"(CASE WHEN vip > 0 THEN {_KPI_RAW} + 5 ELSE {_KPI_RAW} END)"
)

TAX_BRACKET = DecompWorkload(
    name="tax_bracket",
    kind="cross",
    python=_py(
        """
def tax_bracket(income: int, dependents: int, bonus: int) -> int:
    gross = income * 2 + bonus + income + 0
    adj = gross + dependents * 2
    if adj > 800:
        return adj + adj + dependents + 50 + income
    elif adj > 400:
        return adj + dependents + 20 + income
    elif adj > 100:
        return adj + 5
    else:
        return adj - 0
"""
    ),
    sql=(
        f"CASE WHEN {_TAX_ADJ} > 800 THEN {_TAX_ADJ} + {_TAX_ADJ} + dependents + 50 + income "
        f"WHEN {_TAX_ADJ} > 400 THEN {_TAX_ADJ} + dependents + 20 + income "
        f"WHEN {_TAX_ADJ} > 100 THEN {_TAX_ADJ} + 5 "
        f"ELSE {_TAX_ADJ} - 0 END"
    ),
    sql_schema=I32_TAX,
    rows=(
        (0, 0, 0),
        (10, 1, 0),
        (50, 2, 5),
        (100, 0, 10),
        (200, 3, 20),
        (400, 1, 0),
        (1, 0, 0),
        (-5, 1, 2),
    ),
    notes="4-tier progressive CASE with shared base arithmetic, *2, +0, -0; 5-op helpers.",
)

RISK_SCORE = DecompWorkload(
    name="risk_score",
    kind="cross",
    python=_py(
        """
def risk_score(x: int, y: int, z: int, flag: int) -> int:
    w = x * 2 + y * 2 + z
    boost = 1 if x > y and not (x <= y) else 0
    if flag > 0 and not (flag <= 0):
        if not (w <= 100) and w > 100:
            return 100 + 0
        elif not (w >= 0):
            return 0 + 0
        else:
            return w + z + x + boost
    else:
        return x + y + z
"""
    ),
    sql=(
        f"CASE WHEN flag > 0 AND NOT (flag <= 0) THEN "
        f"(CASE WHEN NOT ({_RISK_W} <= 100) AND {_RISK_W} > 100 THEN 100 + 0 "
        f"WHEN NOT ({_RISK_W} >= 0) THEN 0 + 0 "
        f"ELSE {_RISK_W} + z + x + "
        f"(CASE WHEN x > y AND NOT (x <= y) THEN 1 ELSE 0 END) END) "
        f"ELSE x + y + z END"
    ),
    sql_schema=I32_SCORE,
    rows=(
        (1, 2, 3, 1),
        (5, 1, 0, 1),
        (5, 1, 0, 0),
        (0, 0, 0, 0),
        (40, 10, 5, 1),
        (60, 10, 5, 1),
        (-4, 1, 0, 1),
        (8, 8, 1, -1),
    ),
    notes="Weighted scoring, redundant predicates, NOT-compare, clamp, *2, +0.",
)

CLAMPED_KPI = DecompWorkload(
    name="clamped_kpi",
    kind="cross",
    python=_py(
        """
def clamped_kpi(qty: int, unit: int, vip: int, cap: int) -> int:
    raw = qty * unit + qty * 2 + 0
    disc = raw + 5 if vip > 0 else raw
    if disc > cap:
        return cap + 0
    elif not (disc >= 0):
        return 0
    elif False:
        return 0
    else:
        return disc + 0
"""
    ),
    sql=(
        f"CASE WHEN {_KPI_DISC} > cap THEN cap + 0 "
        f"WHEN NOT ({_KPI_DISC} >= 0) THEN 0 "
        f"WHEN FALSE THEN 0 "
        f"ELSE {_KPI_DISC} + 0 END"
    ),
    sql_schema=I32_KPI,
    rows=(
        (1, 10, 0, 100),
        (3, 7, 1, 50),
        (11, 10, 1, 20),
        (0, 5, 0, 10),
        (2, 4, -1, 100),
        (5, 5, 1, 0),
        (-3, 4, 1, 10),
        (8, 2, 0, 8),
    ),
    notes="Bounded KPI with vip CASE, not-compare clamp, dead FALSE, *2/+0; 5-op helper cones.",
)

# Same-branch CASE is on a column (leaf) so the helper spec cone stays tiny.
# Arithmetic *1 / -0 / *2 sits outside that CASE. No outer CASE of a fat
# adj: that duplicated the orig billed CASE into eval_row (~69 names).
_FEE_BILLED = "(CASE WHEN vip > 0 THEN amount ELSE amount END)"
_FEE_BASE = f"({_FEE_BILLED} * 1)"
_FEE_BUMP = "(tier * 2)"
_FEE_ADJ = f"(({_FEE_BASE} + {_FEE_BUMP}) - 0)"
_FEE_EXTRA = f"({_FEE_ADJ} + {_FEE_ADJ} + vip * 1 + 5)"
_CREDIT_USED = "(balance * 1)"
_CREDIT_PICKED = "(CASE WHEN flag >= 0 THEN limit ELSE limit END)"
_CREDIT_CAP = f"({_CREDIT_PICKED} - 0)"
_CREDIT_HEAD = f"({_CREDIT_CAP} - {_CREDIT_USED})"

FEE_SCHEDULE = DecompWorkload(
    name="fee_schedule",
    kind="cross",
    python=_py(
        """
def fee_schedule(amount: int, tier: int, vip: int) -> int:
    billed = amount if vip > 0 else amount
    base = billed * 1
    bump = tier * 2
    adj = base + bump - 0
    extra = adj + adj + vip * 1 + 5
    return extra - 0 + amount * 1
"""
    ),
    sql=f"(({_FEE_EXTRA} - 0) + amount * 1)",
    sql_schema=I32_FEE,
    rows=(
        (1, 1, 0),
        (10, 2, 1),
        (40, 5, 0),
        (40, 5, 1),
        (60, 0, 1),
        (0, 0, 0),
        (8, 3, -1),
        (20, 4, 1),
    ),
    notes="Fee pipeline with *1, -0, *2, same-branch vip CASE; 5-op helper cones.",
)

CREDIT_LIMIT = DecompWorkload(
    name="credit_limit",
    kind="cross",
    python=_py(
        """
def credit_limit(balance: int, limit: int, flag: int) -> int:
    used = balance * 1
    picked = limit if flag >= 0 else limit
    cap = picked - 0
    headroom = cap - used
    if not (headroom >= 0):
        return 0 + 0
    else:
        return headroom + used * 1
"""
    ),
    sql=(
        f"CASE WHEN NOT ({_CREDIT_HEAD} >= 0) THEN 0 + 0 "
        f"ELSE {_CREDIT_HEAD} + {_CREDIT_USED} * 1 END"
    ),
    sql_schema=I32_CREDIT,
    rows=(
        (0, 10, 1),
        (5, 10, 1),
        (10, 10, 1),
        (12, 10, 1),
        (3, 8, 0),
        (3, 8, -1),
        (0, 0, 1),
        (4, 20, 1),
    ),
    notes="Credit headroom with *1, -0, same-branch flag CASE, not-compare clamp.",
)

# COALESCE is a leaf CASE (IS NOT NULL of a column) so the helper spec cone
# stays tiny. Arithmetic *1 / -0 / *2 sits outside that CASE.
_CF_VALUE = "(COALESCE(primary, fallback))"
_CF_BILLED = f"({_CF_VALUE} * 1)"
_CF_BUMP = "(extra * 2)"
_CF_ADJ = f"(({_CF_BILLED} + {_CF_BUMP}) - 0)"
_CF_EXTRA = f"({_CF_ADJ} + {_CF_ADJ} + extra * 1 + 5)"

COALESCE_FALLBACK = DecompWorkload(
    name="coalesce_fallback",
    kind="cross",
    python=_py(
        """
from typing import Optional

def coalesce_fallback(primary: Optional[int], fallback: int, extra: int) -> int:
    value = primary if primary is not None else fallback
    billed = value * 1
    bump = extra * 2
    adj = billed + bump - 0
    extra_term = adj + adj + extra * 1 + 5
    return extra_term - 0 + value * 1
"""
    ),
    sql=f"(({_CF_EXTRA} - 0) + {_CF_VALUE} * 1)",
    sql_schema=I32_COALESCE,
    rows=(
        (None, 4, 1),
        (1, 4, 1),
        (10, 2, 0),
        (None, 0, 2),
        (8, 8, 3),
        (0, 5, 1),
        (None, 7, 0),
        (20, 1, 2),
    ),
    notes="COALESCE / is-not-None fallback with *1, -0, *2; 5-op helper cones.",
)

_CT_BILLED = "(CASE WHEN TRUE THEN amount ELSE amount END)"
_CT_BASE = f"({_CT_BILLED} * 1)"
_CT_BUMP = "(tier * 2)"
_CT_ADJ = f"(({_CT_BASE} + {_CT_BUMP}) - 0)"
_CT_LIVE = "((vip > 0) AND TRUE)"
_CT_GATED = f"({_CT_LIVE} OR FALSE)"

COMMISSION_TIER = DecompWorkload(
    name="commission_tier",
    kind="cross",
    python=_py(
        """
def commission_tier(amount: int, tier: int, vip: int) -> int:
    billed = amount if True else amount
    base = billed * 1
    bump = tier * 2
    adj = base + bump - 0
    live = (vip > 0) and True
    gated = live or False
    if not (not gated):
        return adj + adj + vip * 1 + 5
    else:
        return adj - 0 + amount * 1
"""
    ),
    sql=(
        f"CASE WHEN NOT (NOT {_CT_GATED}) THEN {_CT_ADJ} + {_CT_ADJ} + vip * 1 + 5 "
        f"ELSE {_CT_ADJ} - 0 + amount * 1 END"
    ),
    sql_schema=I32_COMMISSION,
    rows=(
        (1, 1, 0),
        (10, 2, 1),
        (40, 5, 0),
        (40, 5, 1),
        (60, 0, 1),
        (0, 0, 0),
        (8, 3, -1),
        (20, 4, 1),
    ),
    notes="Commission pipeline with CASE TRUE, AND TRUE, OR FALSE, double-NOT, *1/-0.",
)

# NULLIF is a leaf CASE (eq of a column vs column/literal) so the helper
# spec cone stays tiny. COALESCE of that CASE is a second helper root.
# Arithmetic *1 / -0 / *2 sits outside. COALESCE(extra, extra) is idempotent.
_NS_CLEAN = "(COALESCE(NULLIF(amount, sentinel), extra))"
_NS_BILLED = f"({_NS_CLEAN} * 1)"
_NS_BUMP = "(extra * 2)"
_NS_ADJ = f"(({_NS_BILLED} + {_NS_BUMP}) - 0)"
_NS_EXTRA = f"({_NS_ADJ} + {_NS_ADJ} + COALESCE(extra, extra) * 1 + 5)"

NULLIF_SENTINEL = DecompWorkload(
    name="nullif_sentinel",
    kind="cross",
    python=_py(
        """
from typing import Optional

def nullif_sentinel(amount: Optional[int], sentinel: int, extra: int) -> int:
    cleaned = None if amount == sentinel else amount
    value = cleaned if cleaned is not None else extra
    billed = value * 1
    bump = extra * 2
    adj = billed + bump - 0
    same = extra if extra is not None else extra
    extra_term = adj + adj + same * 1 + 5
    return extra_term - 0 + value * 1
"""
    ),
    sql=f"(({_NS_EXTRA} - 0) + {_NS_CLEAN} * 1)",
    sql_schema=I32_NULLIF,
    rows=(
        (None, 4, 1),
        (4, 4, 1),
        (1, 4, 1),
        (10, 2, 0),
        (None, 0, 2),
        (8, 8, 3),
        (0, 5, 1),
        (20, 1, 2),
    ),
    notes="NULLIF / None-if-eq sentinel, COALESCE fallback, COALESCE(x,x), *1/-0/*2.",
)

# Literal-on-left ``10 < qty`` canonicalizes to ``qty > 10``. NULLIF of a
# non-null column plus COALESCE with 1 is a tiny CASE helper pair.
_NM_SENT = "(COALESCE(NULLIF(qty, 0), 1))"
_NM_BASE = f"({_NM_SENT} * 1)"
_NM_BUMP = "(unit * 2)"
_NM_ADJ = f"(({_NM_BASE} + {_NM_BUMP}) - 0)"
_NM_LIVE = "((10 < qty) AND TRUE)"
_NM_GATED = f"({_NM_LIVE} OR FALSE)"

NET_MARGIN_GUARD = DecompWorkload(
    name="net_margin_guard",
    kind="cross",
    python=_py(
        """
def net_margin_guard(qty: int, unit: int, flag: int) -> int:
    cleaned = None if qty == 0 else qty
    sent = cleaned if cleaned is not None else 1
    base = sent * 1
    bump = unit * 2
    adj = base + bump - 0
    live = (10 < qty) and True
    gated = live or False
    if not (not gated):
        return adj + adj + flag * 1 + 5
    else:
        return adj - 0 + qty * 1
"""
    ),
    sql=(
        f"CASE WHEN NOT (NOT {_NM_GATED}) THEN {_NM_ADJ} + {_NM_ADJ} + flag * 1 + 5 "
        f"ELSE {_NM_ADJ} - 0 + qty * 1 END"
    ),
    sql_schema=I32_MARGIN,
    rows=(
        (0, 10, 1),
        (1, 10, 0),
        (11, 10, 1),
        (10, 5, 0),
        (20, 2, 1),
        (5, 3, -1),
        (0, 0, 0),
        (15, 4, 1),
    ),
    notes="Literal-on-left 10<qty, NULLIF zero-guard, COALESCE, AND TRUE / OR FALSE / double-NOT.",
)

# Leaf IF / COALESCE so helper spec cones stay tiny. Arithmetic *1 / -0 / *2
# sits outside. Nested IF/CASE of a fat adj would dump orig copies into
# eval_row and blow the 65-name grind budget (same lesson as fee_schedule).
_CR_PICKED = "(IF(hi > lo, score, score))"
_CR_BASE = f"({_CR_PICKED} * 1)"
_CR_BUMP = "(lo * 2)"
_CR_ADJ = f"(({_CR_BASE} + {_CR_BUMP}) - 0)"
_CR_EXTRA = f"({_CR_ADJ} + {_CR_ADJ} + hi * 1 + 5)"

CLAMP_RISK_SCORE = DecompWorkload(
    name="clamp_risk_score",
    kind="cross",
    python=_py(
        """
def clamp_risk_score(score: int, lo: int, hi: int) -> int:
    picked = score if hi > lo else score
    base = picked * 1
    bump = lo * 2
    adj = base + bump - 0
    extra = adj + adj + hi * 1 + 5
    return extra - 0 + score * 1
"""
    ),
    sql=f"(({_CR_EXTRA} - 0) + score * 1)",
    sql_schema=I32_CLAMP,
    rows=(
        (0, 0, 10),
        (5, 0, 10),
        (10, 0, 10),
        (12, 0, 10),
        (-3, 0, 5),
        (3, 1, 8),
        (0, 0, 0),
        (20, 5, 15),
    ),
    notes="IF / ternary same-branch hi>lo bounds guard, *1/-0/*2; 5-op helpers.",
)

# Structurally non-null COALESCE of a non-null literal (never a ColumnRef).
# Nested COALESCE/IF as the primary duplicated CASE into eval_row past 65 names.
# Leaf IF of integer 0s is a tiny same-branch cone.
_FC_BILLED = "(COALESCE(5, cap))"
_FC_ZERO = "(IF(cap > floor, 0, 0))"
_FC_BASE = f"({_FC_BILLED} * 1)"
_FC_BUMP = "(floor * 2)"
_FC_ADJ = f"(({_FC_BASE} + {_FC_BUMP}) - 0)"
_FC_EXTRA = f"({_FC_ADJ} + {_FC_ADJ} + cap * 1 + 5)"

FEE_CAP_FLOOR = DecompWorkload(
    name="fee_cap_floor",
    kind="cross",
    python=_py(
        """
def fee_cap_floor(amount: int, cap: int, floor: int) -> int:
    sentinel = 5
    billed = sentinel if sentinel is not None else cap
    base = billed * 1
    bump = floor * 2
    adj = base + bump - 0
    extra = adj + adj + cap * 1 + 5
    zero = 0 if cap > floor else 0
    return extra - 0 + amount * 1 + zero
"""
    ),
    sql=f"(({_FC_EXTRA} - 0) + amount * 1 + {_FC_ZERO})",
    sql_schema=I32_FEE_CAP,
    rows=(
        (1, 10, 0),
        (10, 10, 0),
        (12, 10, 0),
        (0, 8, 1),
        (5, 20, 2),
        (3, 3, 0),
        (8, 4, 1),
        (20, 15, 5),
    ),
    notes="COALESCE(5, cap) structural non-null, IF cap>floor same-branch 0, *1/-0/*2; 5-op helpers.",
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
    TAX_BRACKET,
    RISK_SCORE,
    CLAMPED_KPI,
    FEE_SCHEDULE,
    CREDIT_LIMIT,
    COALESCE_FALLBACK,
    COMMISSION_TIER,
    NULLIF_SENTINEL,
    NET_MARGIN_GUARD,
    CLAMP_RISK_SCORE,
    FEE_CAP_FLOOR,
)


def parse_workload_ref(ref: str) -> tuple[DecompWorkload, str]:
    """Parse ``name.python`` / ``name.sql`` into a workload and language."""
    if "." not in ref:
        raise ValueError(f"workload ref {ref!r} must be name.python or name.sql")
    name, language = ref.rsplit(".", 1)
    language = language.lower()
    if language not in ("python", "sql"):
        raise ValueError(f"workload ref {ref!r} language must be python or sql")
    for workload in WORKLOADS:
        if workload.name == name:
            if language == "python" and not workload.python:
                raise ValueError(f"{name} has no Python source")
            if language == "sql" and not workload.sql:
                raise ValueError(f"{name} has no SQL source")
            return workload, language
    raise KeyError(f"unknown workload {name!r}")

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
