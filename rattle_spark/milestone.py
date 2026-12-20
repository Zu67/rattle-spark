"""Frozen Milestone 1 CASE snapshot and matching IR, used by the checker and gate.

The snapshot uses Catalyst class names. The IR is the tree a correct extractor
must produce. Neither object is derived from the other at runtime.
"""

from __future__ import annotations

from rattle_spark.catalyst import (
    CATALYST_BOOL,
    CATALYST_INT,
    CatalystField,
    CatalystNode,
    CatalystSnapshot,
)
from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    Column,
    Compare,
    IsNull,
    Literal,
    Or,
    Project,
)
from rattle_spark.types import DataType, Field, OverflowMode


def case_fields() -> tuple[Field, Field]:
    return (
        Field("a", DataType.INT32, True),
        Field("b", DataType.INT32, True),
    )


def case_columns() -> tuple[Column, Column]:
    a = Column(dtype=DataType.INT32, nullable=True, name="a", index=0)
    b = Column(dtype=DataType.INT32, nullable=True, name="b", index=1)
    return a, b


def int_lit(value: int) -> Literal:
    return Literal(dtype=DataType.INT32, nullable=False, value=value)


def case_ir(overflow: OverflowMode = OverflowMode.ANSI) -> Project:
    a, b = case_columns()
    null_int = Literal(dtype=DataType.INT32, nullable=True, value=None)
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=(
            (
                Or(
                    dtype=DataType.BOOL,
                    nullable=True,
                    left=IsNull(dtype=DataType.BOOL, nullable=False, child=a),
                    right=IsNull(dtype=DataType.BOOL, nullable=False, child=b),
                ),
                null_int,
            ),
            (
                And(
                    dtype=DataType.BOOL,
                    nullable=True,
                    left=Compare(
                        dtype=DataType.BOOL,
                        nullable=True,
                        op="gt",
                        left=a,
                        right=int_lit(100),
                    ),
                    right=Compare(
                        dtype=DataType.BOOL,
                        nullable=True,
                        op="lt",
                        left=b,
                        right=int_lit(50),
                    ),
                ),
                Arith(
                    dtype=DataType.INT32,
                    nullable=True,
                    op="add",
                    left=a,
                    right=b,
                    overflow=overflow,
                ),
            ),
        ),
        otherwise=Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="sub",
            left=a,
            right=b,
            overflow=overflow,
        ),
    )
    return Project(inputs=case_fields(), outputs=(("result", expr),), overflow=overflow)


def _attr(name: str) -> CatalystNode:
    return CatalystNode("AttributeReference", CATALYST_INT, True, attrs=(("name", name),))


def _lit(value: int) -> CatalystNode:
    return CatalystNode("Literal", CATALYST_INT, False, attrs=(("value", value),))


def case_snapshot(overflow: OverflowMode = OverflowMode.ANSI) -> CatalystSnapshot:
    a = _attr("a")
    b = _attr("b")
    is_null_a = CatalystNode("IsNull", CATALYST_BOOL, False, children=(a,))
    is_null_b = CatalystNode("IsNull", CATALYST_BOOL, False, children=(b,))
    null_or = CatalystNode("Or", CATALYST_BOOL, True, children=(is_null_a, is_null_b))
    then_null = CatalystNode("Literal", CATALYST_INT, True, attrs=(("value", None),))
    gt100 = CatalystNode("GreaterThan", CATALYST_BOOL, True, children=(a, _lit(100)))
    lt50 = CatalystNode("LessThan", CATALYST_BOOL, True, children=(b, _lit(50)))
    both = CatalystNode("And", CATALYST_BOOL, True, children=(gt100, lt50))
    add = CatalystNode("Add", CATALYST_INT, True, children=(a, b))
    sub = CatalystNode("Subtract", CATALYST_INT, True, children=(a, b))
    expr = CatalystNode(
        "CaseWhen",
        CATALYST_INT,
        True,
        attrs=(("branches", 2), ("has_else", True)),
        children=(null_or, then_null, both, add, sub),
    )
    return CatalystSnapshot(
        overflow=overflow,
        inputs=(
            CatalystField("a", CATALYST_INT, True),
            CatalystField("b", CATALYST_INT, True),
        ),
        outputs=(("result", expr),),
        source=(
            "SELECT CASE "
            "WHEN a IS NULL OR b IS NULL THEN NULL "
            "WHEN a > 100 AND b < 50 THEN a + b "
            "ELSE a - b END AS result FROM input"
        ),
    )


def case_expected(a: object, b: object, overflow: OverflowMode = OverflowMode.ANSI) -> object:
    """Reference result of the Milestone 1 CASE query for one row."""
    if a is None or b is None:
        return None
    left = int(a)
    right = int(b)
    if left > 100 and right < 50:
        raw = left + right
    else:
        raw = left - right
    from rattle_spark.types import OverflowError_, fits_int, wrap_int

    if overflow is OverflowMode.LEGACY:
        return wrap_int(raw, DataType.INT32)
    if not fits_int(raw, DataType.INT32):
        raise OverflowError_("INT32 CASE overflow")
    return raw
