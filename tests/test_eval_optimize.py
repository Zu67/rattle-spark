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
        a = col("a", 0, nullable=False)
        expr = And(
            dtype=DataType.BOOL,
            nullable=False,
            left=IsNull(dtype=DataType.BOOL, nullable=False, child=a),
            right=lit(True, DataType.BOOL),
        )
        project = Project(
            inputs=(Field("a", DataType.INT32, False),),
            outputs=(("result", expr),),
            overflow=OverflowMode.ANSI,
        )
        result = optimize(project)
        self.assertTrue(any(note.startswith("nullability-specialization") for note in result.applied))
        folded = result.project.outputs[0][1]
        self.assertIsInstance(folded, Literal)
        self.assertIs(folded.value, False)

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


if __name__ == "__main__":
    unittest.main()
