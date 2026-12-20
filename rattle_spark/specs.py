"""Generate full functional AnTT contracts for a Milestone 1 expression.

The contract is a biconditional. On ANSI overflow, `eval_row` must return
`Err 1`. Otherwise it must return exactly the specified null flag and value,
including the zero placeholder stored for a NULL result. A body that returns
a constant does not satisfy the contract.
"""

from __future__ import annotations

from rattle_spark.ir import (
    And,
    Arith,
    CaseWhen,
    Cast,
    CastNull,
    Column,
    Compare,
    Expr,
    IsNotNull,
    IsNull,
    Literal,
    Not,
    Or,
    Project,
)
from rattle_spark.types import DataType, OverflowMode

PROOFS = "pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic\n"


def generate_specs(project: Project) -> str:
    if len(project.outputs) != 1:
        raise ValueError("Milestone 1 contracts cover one output expression")
    _, expr = project.outputs[0]
    params = _params(project)
    lines = [
        "from Prim.Native.Nat use ℕ",
        "from RattleIntegers.Integer use eqb_ℤ, leb_ℤ, ltb_ℤ, negsuc",
        "from RattleGenerated.Prelude use Bool, Err, Ok, Result, false, true, not, pos, ℤ, ◌+ℤ◌, ◌-ℤ◌, ◌*ℤ◌, ◌≡◌, ◌⊎◌",
        "from Rattle.core.specs.Numbers.Int use Fits, wrapped",
        "from std.Bool use cond",
        "",
    ]
    emitter = _Spec(params)
    null_name, val_name, over_name = emitter.emit(expr)
    lines.extend(emitter.lines)
    result_ty = _result_type(expr.dtype)
    lines.append("")
    lines.append(f"abbrev pub agrees : Result (Bool × {result_ty}) ℕ → {params.types} → Type 0")
    lines.append(f"agrees result {params.names} =")
    lines.append(f"    (({over_name} {params.names}) → (result ≡ Err 1))")
    lines.append(
        f"    × ((¬ {over_name} {params.names}) → (result ≡ Ok ({null_name} {params.names}, {val_name} {params.names})))"
    )
    lines.append("")
    return "\n".join(lines)


class _Params:
    def __init__(self, project: Project):
        self.fields = project.inputs
        names = []
        types = []
        for field in project.inputs:
            names.append(f"{field.name}_null")
            names.append(f"{field.name}_val")
            types.append("Bool")
            types.append("Bool" if field.dtype is DataType.BOOL else "ℤ")
        self.names = " ".join(names)
        self.types = " → ".join(types) if types else "⊤"


class _Spec:
    def __init__(self, params: _Params):
        self.params = params
        self.lines: list[str] = []
        self.next_id = 0

    def fresh(self) -> str:
        name = f"e{self.next_id}"
        self.next_id += 1
        return name

    def emit(self, expr: Expr) -> tuple[str, str, str]:
        ident = self.fresh()
        binders = self.params.names
        tys = self.params.types
        val_ty = "Bool" if expr.dtype is DataType.BOOL else "ℤ"

        if isinstance(expr, Column):
            field = self.params.fields[expr.index]
            self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{field.name}_null")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, f"{field.name}_val")
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, Literal):
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "true" if expr.value is None else "false")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, _lit(expr))
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, CastNull):
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "true")
            self._abbrev(f"{ident}_val", tys, val_ty, binders, _zero(expr.dtype))
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, "⊥")
        elif isinstance(expr, IsNull):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "false")
            self._abbrev(f"{ident}_val", tys, "Bool", binders, f"{child[0]} {binders}")
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, IsNotNull):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, "false")
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({child[0]} {binders}) false true",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, Not):
            child = self.emit(expr.child)
            self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{child[0]} {binders}")
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({child[0]} {binders}) false (cond ({child[1]} {binders}) false true)",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")
        elif isinstance(expr, And):
            self._logic(ident, expr, binders, tys, is_and=True)
        elif isinstance(expr, Or):
            self._logic(ident, expr, binders, tys, is_and=False)
        elif isinstance(expr, Compare):
            left = self.emit(expr.left)
            right = self.emit(expr.right)
            self._abbrev(
                f"{ident}_null",
                tys,
                "Bool",
                binders,
                f"cond ({left[0]} {binders}) true ({right[0]} {binders})",
            )
            self._abbrev(
                f"{ident}_val",
                tys,
                "Bool",
                binders,
                f"cond ({left[0]} {binders}) false (cond ({right[0]} {binders}) false ({_cmp(expr, left[1], right[1], binders)}))",
            )
            self._abbrev(
                f"{ident}_over",
                tys,
                "Type 0",
                binders,
                f"({left[2]} {binders}) ⊎ ({right[2]} {binders})",
            )
        elif isinstance(expr, Arith):
            self._arith(ident, expr, binders, tys)
        elif isinstance(expr, Cast):
            self._cast(ident, expr, binders, tys)
        elif isinstance(expr, CaseWhen):
            self._case(ident, expr, binders, tys, val_ty)
        else:
            raise TypeError(type(expr))
        return f"{ident}_null", f"{ident}_val", f"{ident}_over"

    def _logic(self, ident: str, expr: And | Or, binders: str, tys: str, is_and: bool) -> None:
        left = self.emit(expr.left)
        right = self.emit(expr.right)
        # FALSE AND and TRUE OR skip the right operand, matching Spark and the kernel.
        skip = (
            f"cond ({left[0]} {binders}) false (cond ({left[1]} {binders}) false true)"
            if is_and
            else f"cond ({left[0]} {binders}) false ({left[1]} {binders})"
        )
        self._abbrev(f"{ident}_skip", tys, "Bool", binders, skip)
        if is_and:
            null_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) true "
                f"(cond ({right[1]} {binders}) false "
                f"(cond ({left[0]} {binders}) true false)))"
            )
            val_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) false ({right[1]} {binders}))"
            )
        else:
            null_body = (
                f"cond ({ident}_skip {binders}) false "
                f"(cond ({right[0]} {binders}) true "
                f"(cond ({right[1]} {binders}) false "
                f"(cond ({left[0]} {binders}) true false)))"
            )
            val_body = (
                f"cond ({ident}_skip {binders}) true "
                f"(cond ({right[0]} {binders}) false ({right[1]} {binders}))"
            )
        self._abbrev(f"{ident}_null", tys, "Bool", binders, null_body)
        self._abbrev(f"{ident}_val", tys, "Bool", binders, val_body)
        self._abbrev(
            f"{ident}_over",
            tys,
            "Type 0",
            binders,
            f"({left[2]} {binders}) ⊎ (({ident}_skip {binders} ≡ false) × ({right[2]} {binders}))",
        )

    def _arith(self, ident: str, expr: Arith, binders: str, tys: str) -> None:
        left = self.emit(expr.left)
        right = self.emit(expr.right)
        op = {"add": "+ℤ", "sub": "-ℤ", "mul": "*ℤ"}[expr.op]
        bits = 32 if expr.dtype is DataType.INT32 else 64
        raw = f"(({left[1]} {binders}) {op} ({right[1]} {binders}))"
        null_body = f"cond ({left[0]} {binders}) true ({right[0]} {binders})"
        if expr.overflow is OverflowMode.LEGACY:
            val_body = f"cond ({null_body}) (pos 0) (wrapped {bits} {raw})"
            over_extra = "⊥"
        else:
            val_body = f"cond ({null_body}) (pos 0) {raw}"
            over_extra = f"¬ Fits {bits} {raw}"
        self._abbrev(f"{ident}_null", tys, "Bool", binders, null_body)
        self._abbrev(f"{ident}_val", tys, "ℤ", binders, val_body)
        self._abbrev(
            f"{ident}_over",
            tys,
            "Type 0",
            binders,
            f"({left[2]} {binders}) ⊎ ({right[2]} {binders}) ⊎ "
            f"((({left[0]} {binders}) ≡ false) × (({right[0]} {binders}) ≡ false) × ({over_extra}))",
        )

    def _cast(self, ident: str, expr: Cast, binders: str, tys: str) -> None:
        child = self.emit(expr.child)
        self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{child[0]} {binders}")
        if expr.dtype is DataType.INT32 and expr.child.dtype is DataType.INT64:
            if expr.overflow is OverflowMode.LEGACY:
                val = f"cond ({child[0]} {binders}) (pos 0) (wrapped 32 ({child[1]} {binders}))"
                extra = "⊥"
            else:
                val = f"cond ({child[0]} {binders}) (pos 0) ({child[1]} {binders})"
                extra = f"¬ Fits 32 ({child[1]} {binders})"
            self._abbrev(f"{ident}_val", tys, "ℤ", binders, val)
            self._abbrev(
                f"{ident}_over",
                tys,
                "Type 0",
                binders,
                f"({child[2]} {binders}) ⊎ ((({child[0]} {binders}) ≡ false) × ({extra}))",
            )
        else:
            self._abbrev(
                f"{ident}_val",
                tys,
                "ℤ",
                binders,
                f"cond ({child[0]} {binders}) (pos 0) ({child[1]} {binders})",
            )
            self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{child[2]} {binders}")

    def _case(self, ident: str, expr: CaseWhen, binders: str, tys: str, val_ty: str) -> None:
        # Fold branches from the end so each abbreviation names the remaining CASE.
        rest_null = f"{ident}_else_null"
        rest_val = f"{ident}_else_val"
        rest_over = f"{ident}_else_over"
        if expr.otherwise is None:
            self._abbrev(rest_null, tys, "Bool", binders, "true")
            self._abbrev(rest_val, tys, val_ty, binders, _zero(expr.dtype))
            self._abbrev(rest_over, tys, "Type 0", binders, "⊥")
        else:
            otherwise = self.emit(expr.otherwise)
            self._abbrev(rest_null, tys, "Bool", binders, f"{otherwise[0]} {binders}")
            self._abbrev(rest_val, tys, val_ty, binders, f"{otherwise[1]} {binders}")
            self._abbrev(rest_over, tys, "Type 0", binders, f"{otherwise[2]} {binders}")

        for index, (cond, value) in reversed(list(enumerate(expr.branches))):
            c = self.emit(cond)
            v = self.emit(value)
            taken = f"cond ({c[0]} {binders}) false ({c[1]} {binders})"
            prefix = f"{ident}_b{index}"
            self._abbrev(f"{prefix}_taken", tys, "Bool", binders, taken)
            self._abbrev(
                f"{prefix}_null",
                tys,
                "Bool",
                binders,
                f"cond ({prefix}_taken {binders}) ({v[0]} {binders}) ({rest_null} {binders})",
            )
            self._abbrev(
                f"{prefix}_val",
                tys,
                val_ty,
                binders,
                f"cond ({prefix}_taken {binders}) ({v[1]} {binders}) ({rest_val} {binders})",
            )
            self._abbrev(
                f"{prefix}_over",
                tys,
                "Type 0",
                binders,
                f"({c[2]} {binders}) ⊎ "
                f"((({prefix}_taken {binders}) ≡ true) × ({v[2]} {binders})) ⊎ "
                f"((({prefix}_taken {binders}) ≡ false) × ({rest_over} {binders}))",
            )
            rest_null, rest_val, rest_over = f"{prefix}_null", f"{prefix}_val", f"{prefix}_over"

        self._abbrev(f"{ident}_null", tys, "Bool", binders, f"{rest_null} {binders}")
        self._abbrev(f"{ident}_val", tys, val_ty, binders, f"{rest_val} {binders}")
        self._abbrev(f"{ident}_over", tys, "Type 0", binders, f"{rest_over} {binders}")

    def _abbrev(self, name: str, tys: str, result: str, binders: str, body: str) -> None:
        self.lines.append(f"abbrev pub {name} : {tys} → {result}")
        self.lines.append(f"{name} {binders} = {body}")
        self.lines.append("")


def _params(project: Project) -> _Params:
    return _Params(project)


def _result_type(dtype: DataType) -> str:
    return "Bool" if dtype is DataType.BOOL else "ℤ"


def _zero(dtype: DataType) -> str:
    return "false" if dtype is DataType.BOOL else "pos 0"


def _lit(expr: Literal) -> str:
    if expr.value is None:
        return _zero(expr.dtype)
    if expr.dtype is DataType.BOOL:
        return "true" if expr.value else "false"
    value = int(expr.value)
    if value < 0:
        return f"negsuc {abs(value) - 1}"
    return f"pos {value}"


def _cmp(expr: Compare, left: str, right: str, binders: str) -> str:
    lv = f"({left} {binders})"
    rv = f"({right} {binders})"
    op = expr.op
    if expr.left.dtype is DataType.BOOL:
        same = f"cond ({lv}) ({rv}) (cond ({rv}) false true)"
        less = f"cond ({lv}) false ({rv})"
        greater = f"cond ({rv}) false ({lv})"
        if op == "eq":
            return same
        if op == "neq":
            return f"not ({same})"
        if op == "lt":
            return less
        if op == "gt":
            return greater
        if op == "le":
            return f"cond ({same}) true ({less})"
        if op == "ge":
            return f"cond ({same}) true ({greater})"
        raise ValueError(op)
    if op == "eq":
        return f"eqb_ℤ {lv} {rv}"
    if op == "neq":
        return f"not (eqb_ℤ {lv} {rv})"
    if op == "lt":
        return f"ltb_ℤ {lv} {rv}"
    if op == "le":
        return f"leb_ℤ {lv} {rv}"
    if op == "gt":
        return f"ltb_ℤ {rv} {lv}"
    if op == "ge":
        return f"leb_ℤ {rv} {lv}"
    raise ValueError(op)
