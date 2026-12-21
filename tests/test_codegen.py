import unittest

from rattle_spark.codegen import generate_program
from rattle_spark.ir import (
    Arith,
    CaseWhen,
    Column,
    Compare,
    Literal,
    Project,
)
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_specs
from rattle_spark.types import DataType, Field, OverflowMode


def col(name, index):
    return Column(dtype=DataType.INT32, nullable=True, name=name, index=index)


class CodegenTests(unittest.TestCase):
    def test_different_expressions_generate_different_kernels(self):
        a = col("a", 0)
        b = col("b", 1)
        add = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=a,
            right=b,
            overflow=OverflowMode.ANSI,
        )
        sub = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="sub",
            left=a,
            right=b,
            overflow=OverflowMode.ANSI,
        )
        inputs = (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True))
        src_add = generate_program(Project(inputs, (("result", add),), OverflowMode.ANSI))
        src_sub = generate_program(Project(inputs, (("result", sub),), OverflowMode.ANSI))
        self.assertIn("checked_add", src_add)
        self.assertIn("checked_sub", src_sub)
        self.assertNotEqual(src_add, src_sub)
        self.assertNotIn("checked_sub", src_add)

    def test_case_does_not_evaluate_later_branch_unconditionally(self):
        a = col("a", 0)
        overflow = Arith(
            dtype=DataType.INT32,
            nullable=False,
            op="add",
            left=Literal(dtype=DataType.INT32, nullable=False, value=2147483647),
            right=Literal(dtype=DataType.INT32, nullable=False, value=1),
            overflow=OverflowMode.ANSI,
        )
        expr = CaseWhen(
            dtype=DataType.INT32,
            nullable=True,
            branches=(
                (
                    Compare(
                        dtype=DataType.BOOL,
                        nullable=True,
                        op="gt",
                        left=a,
                        right=Literal(dtype=DataType.INT32, nullable=False, value=0),
                    ),
                    a,
                ),
            ),
            otherwise=overflow,
        )
        src = generate_program(
            Project((Field("a", DataType.INT32, True),), (("result", expr),), OverflowMode.ANSI)
        )
        # The overflowing ELSE must sit under the not-taken guard.
        else_at = src.index("checked_add")
        guard_at = max(src.rfind("if !t", 0, else_at), src.rfind("_taken", 0, else_at))
        self.assertGreater(guard_at, 0)

    def test_optimizer_changes_generated_source(self):
        expr = CaseWhen(
            dtype=DataType.INT32,
            nullable=False,
            branches=(
                (
                    Literal(dtype=DataType.BOOL, nullable=False, value=False),
                    Literal(dtype=DataType.INT32, nullable=False, value=1),
                ),
            ),
            otherwise=Literal(dtype=DataType.INT32, nullable=False, value=7),
        )
        project = Project((), (("result", expr),), OverflowMode.ANSI)
        before = generate_program(project)
        after = generate_program(optimize(project).project)
        self.assertNotEqual(before, after)
        self.assertIn("7i32", after)

    def test_generated_contract_is_biconditional(self):
        a = col("a", 0)
        b = col("b", 1)
        expr = Arith(
            dtype=DataType.INT32,
            nullable=True,
            op="add",
            left=a,
            right=b,
            overflow=OverflowMode.ANSI,
        )
        project = Project(
            (Field("a", DataType.INT32, True), Field("b", DataType.INT32, True)),
            (("result", expr),),
            OverflowMode.ANSI,
        )
        source = generate_program(project)
        specs = generate_specs(project)
        self.assertIn("ensures { specs.agrees result in_0_null in_0_val in_1_null in_1_val }", source)
        self.assertIn("ensures { specs.batch_agrees result bytes.now }", source)
        self.assertIn("fn run_batch(bytes: &[u8])", source)
        self.assertIn("#[inline(never)]\nfn run_batch", source)
        self.assertIn("#[inline(always)]\nfn load_i32", source)
        self.assertIn('"--worker"', source)
        self.assertIn("artifact: static-pie", source)
        self.assertNotIn("rattle_run_buffers", source)
        self.assertIn("unfoldable pub e0_null", specs)
        self.assertIn("unfoldable pub e0_over", specs)
        self.assertIn("(e0_over in_0_null in_0_val in_1_null in_1_val) → (result ≡ Err 1)", specs)
        self.assertIn("¬ e0_over in_0_null in_0_val in_1_null in_1_val", specs)
        self.assertIn("result ≡ Ok (e0_null in_0_null in_0_val in_1_null in_1_val, e0_val in_0_null in_0_val in_1_null in_1_val)", specs)
        self.assertIn("batch_agrees result bytes =", specs)
        self.assertIn("(well_formed bytes ≡ false) → (result ≡ Err 4)", specs)
        self.assertNotIn("result ≤", specs)
        self.assertIn("vec![0u8; 13 + vlen + nrows * 4]", source)
        self.assertIn("store_i32(encoded.as_mut_slice(), 13 + vlen + row * 4, out_val)", source)
        self.assertIn("split_at_unchecked", source)
        self.assertIn("get_unchecked", source)
        self.assertNotIn("RefSlice::split_at(", source)
        self.assertNotIn("MutSlice::split_at_mut(", source)
        self.assertIn("<[u8; 4]>::try_from(window)", source)

    def test_boolean_and_contract_matches_spark_nulls(self):
        from rattle_spark.ir import And, Column

        left = Column(dtype=DataType.BOOL, nullable=True, name="a", index=0)
        right = Column(dtype=DataType.BOOL, nullable=True, name="b", index=1)
        project = Project(
            (Field("a", DataType.BOOL, True), Field("b", DataType.BOOL, True)),
            (("result", And(DataType.BOOL, True, left, right)),),
            OverflowMode.ANSI,
        )
        specs = generate_specs(project)
        source = generate_program(project)
        self.assertIn("store_bool(encoded.as_mut_slice(), 13 + vlen + row, out_val)", source)
        self.assertIn("vec![0u8; 13 + vlen + nrows * 1]", source)
        self.assertIn("get_unchecked_mut", source)
        # NULL AND NULL is NULL, and NULL AND FALSE is FALSE.
        self.assertIn(
            "cond (e2_null in_0_null in_0_val in_1_null in_1_val) true (cond (e2_val in_0_null in_0_val in_1_null in_1_val) (cond (e1_null in_0_null in_0_val in_1_null in_1_val) true false) false)",
            specs,
        )


if __name__ == "__main__":
    unittest.main()
