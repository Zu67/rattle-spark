import unittest

from rattle_spark.evaluate import eval_expr, eval_project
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
    is_literal_true,
)
from rattle_spark.optimize import optimize
from rattle_spark.types import DataType, Field, OverflowError_, OverflowMode


def col(name, index, dtype=DataType.INT32, nullable=True):
    return Column(dtype=dtype, nullable=nullable, name=name, index=index)


def lit(value, dtype=DataType.INT32):
    return Literal(dtype=dtype, nullable=value is None, value=value)


class EvalTests(unittest.TestCase):
    def test_null_arithmetic(self):
        expr = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=col("a", 0),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        self.assertIsNone(eval_expr(expr, (None,)))

    def test_ansi_overflow(self):
        expr = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        with self.assertRaises(OverflowError_):
            eval_expr(expr, ())

    def test_legacy_wrap(self):
        expr = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.LEGACY,
        )
        self.assertEqual(eval_expr(expr, ()), -2147483648)

    def test_and_short_circuit_false(self):
        overflow = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        pred = Compare(
            dtype=DataType.BOOL,
            nullable=False,
            op="gt",
            left=overflow,
            right=lit(0),
        )
        expr = And(
            dtype=DataType.BOOL,
            nullable=False,
            left=lit(False, DataType.BOOL),
            right=pred,
        )
        self.assertIs(eval_expr(expr, ()), False)

    def test_and_null_does_not_skip_overflow(self):
        overflow = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        pred = Compare(
            dtype=DataType.BOOL,
            nullable=False,
            op="gt",
            left=overflow,
            right=lit(0),
        )
        expr = And(
            dtype=DataType.BOOL,
            nullable=True,
            left=lit(None, DataType.BOOL),
            right=pred,
        )
        with self.assertRaises(OverflowError_):
            eval_expr(expr, ())

    def test_case_skips_untaken_overflow(self):
        overflow = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        expr = CaseWhen(
            dtype=DataType.INT32,
            nullable=False,
            branches=((lit(False, DataType.BOOL), overflow),),
            otherwise=lit(7),
        )
        self.assertEqual(eval_expr(expr, ()), 7)

    def test_three_valued_or(self):
        expr = Or(
            dtype=DataType.BOOL,
            nullable=True,
            left=lit(None, DataType.BOOL),
            right=lit(False, DataType.BOOL),
        )
        self.assertIsNone(eval_expr(expr, ()))


class OptimizeTests(unittest.TestCase):
    def test_nullability_and_constant_fold(self):
        five = lit(5)
        expr = And(
            dtype=DataType.BOOL,
            nullable=False,
            left=IsNull(dtype=DataType.BOOL, nullable=False, child=five),
            right=lit(True, DataType.BOOL),
        )
        project = Project(
            inputs=(),
            outputs=(("result", expr),),
            overflow=OverflowMode.ANSI,
        )
        result = optimize(project)
        self.assertTrue(any(note.startswith("nullability-specialization") for note in result.applied))
        folded = result.project.outputs[0][1]
        self.assertIsInstance(folded, Literal)
        self.assertIs(folded.value, False)

    def test_schema_non_nullable_column_isnull_not_specialized(self):
        """eval_row quantifies over free in_i_null; schema NOT NULL is not a proof."""
        a = col("a", 0, nullable=False)
        expr = IsNull(dtype=DataType.BOOL, nullable=False, child=a)
        project = Project(
            inputs=(Field("a", DataType.INT32, False),),
            outputs=(("result", expr),),
            overflow=OverflowMode.ANSI,
        )
        result = optimize(project)
        self.assertFalse(any(note.startswith("nullability-specialization") for note in result.applied))
        self.assertIsInstance(result.project.outputs[0][1], IsNull)

    def test_dead_case_branch_with_overflow_is_dropped(self):
        overflow = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=lit(2147483647),
            right=lit(1),
            overflow=OverflowMode.ANSI,
        )
        expr = CaseWhen(
            dtype=DataType.INT32,
            nullable=False,
            branches=((lit(False, DataType.BOOL), overflow),),
            otherwise=lit(7),
        )
        project = Project(
            inputs=(),
            outputs=(("result", expr),),
            overflow=OverflowMode.ANSI,
        )
        result = optimize(project)
        self.assertTrue(any("conditional-simplification" in note for note in result.applied))
        self.assertEqual(eval_project(result.project, [()]), [[7]])

    def test_case_true_tail_becomes_else(self):
        project = _case_true_tail(extra_when=False)
        result = optimize(project)
        self.assertIn("conditional-simplification:case-true-tail", result.applied)
        folded = result.project.outputs[0][1]
        self.assertIsInstance(folded, CaseWhen)
        self.assertEqual(len(folded.branches), 1)
        self.assertFalse(any(is_literal_true(cond) for cond, _ in folded.branches))
        self.assertIsNotNone(folded.otherwise)
        again = optimize(result.project)
        self.assertEqual(again.project.canonical(), result.project.canonical())
        self.assertEqual(
            eval_project(result.project, [(1, 2), (-1, 4)]),
            eval_project(project, [(1, 2), (-1, 4)]),
        )

    def test_case_true_tail_drops_later_when(self):
        project = _case_true_tail(extra_when=True)
        result = optimize(project)
        self.assertIn("conditional-simplification:case-true-tail", result.applied)
        folded = result.project.outputs[0][1]
        self.assertIsInstance(folded, CaseWhen)
        self.assertEqual(len(folded.branches), 1)
        self.assertFalse(any(is_literal_true(cond) for cond, _ in folded.branches))
        self.assertNotIn("lit:int32:3:0", folded.canonical())
        again = optimize(result.project)
        self.assertEqual(again.project.canonical(), result.project.canonical())
        rows = [(1, 2), (-1, 4), (0, 1)]
        self.assertEqual(eval_project(result.project, rows), eval_project(project, rows))


def _case_true_tail(extra_when: bool) -> Project:
    a = col("a", 0)
    b = col("b", 1)
    add_ab = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=a,
        right=b,
        overflow=OverflowMode.ANSI,
    )
    add_ba = Arith(
        dtype=DataType.INT32,
        nullable=True,
        op="add",
        left=b,
        right=a,
        overflow=OverflowMode.ANSI,
    )
    gt = Compare(
        dtype=DataType.BOOL,
        nullable=True,
        op="gt",
        left=a,
        right=lit(0),
    )
    branches = [
        (gt, add_ab),
        (lit(True, DataType.BOOL), add_ba),
    ]
    if extra_when:
        branches.append(
            (
                Compare(
                    dtype=DataType.BOOL,
                    nullable=True,
                    op="lt",
                    left=b,
                    right=lit(3),
                ),
                add_ab,
            )
        )
    expr = CaseWhen(
        dtype=DataType.INT32,
        nullable=True,
        branches=tuple(branches),
        otherwise=add_ba,
    )
    return Project(
        inputs=(Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
        outputs=(("result", expr),),
        overflow=OverflowMode.ANSI,
    )


if __name__ == "__main__":
    unittest.main()
