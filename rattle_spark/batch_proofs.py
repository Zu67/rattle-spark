"""Parametric N-column and 8-row-chunked `run_batch` proofs.

The frozen pre-opt `agrees` / `batch_agrees` root spec is unchanged. These
lemmas only name the generated loads, stores, and loop identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_spark.idents import col_ident
from rattle_spark.ir import Project
from rattle_spark.simd_lowering import _e0_val_of_null_lemma
from rattle_spark.types import DataType
from rattle_spark.variants import KernelVariant


LOAD_FOR = {
    DataType.BOOL: "load_bool",
    DataType.INT32: "load_i32",
    DataType.INT64: "load_i64",
}

STORE_FOR = {
    DataType.BOOL: "store_bool",
    DataType.INT32: "store_i32",
    DataType.INT64: "store_i64",
}

PUT_FOR = {
    DataType.BOOL: "put_bool",
    DataType.INT32: "put_i32",
    DataType.INT64: "put_i64",
}

WIDTH_FOR = {
    DataType.BOOL: 1,
    DataType.INT32: 4,
    DataType.INT64: 8,
}

TYPE_CODE_FOR = {
    DataType.INT32: 1,
    DataType.INT64: 2,
    DataType.BOOL: 3,
}

SPARSE_INNER = "loop-i-else-all_valid"


@dataclass(frozen=True)
class _Out:
    width: int
    store: str
    put: str
    bits: int | None


@dataclass(frozen=True)
class _Loop:
    """How Rattle names one row-processing loop and its current row index."""

    name: str
    row: str
    encoded: str
    test: str
    ranges: str
    invariant: str
    dense: bool = False
    quiet_idx: int = 6
    in_ok: str = "known.in-Ok"
    eval_row: str = "known.eval_row"
    if_not: str = "known.if-not-is_null"
    if_not_way: str = "way.if-not-is_null"
    load_suffix: str = ""
    bit_kind: str = "flat"
    store_id: str | None = None
    at_store_requires: str | None = None
    as_mut_in_ok: str = "known.as_mut_slice-in-Ok"
    borrow_as_mut_in_ok: str = "known.borrow-as_mut_slice-in-Ok"
    as_mut_then: str = "way.as_mut_slice-then-not-is_null"
    borrow_as_mut_then: str = "way.borrow-as_mut_slice-then-not-is_null"
    set_bit: str = "way.set_bit"
    way_borrow_2: str = "way.borrow-2"
    way_end_value_2: str = "way.end-value-2"
    known_borrow_2: str = "known.borrow-2"
    known_end_value_2: str = "known.end-value-2"
    chunk: str = "known.loop-chunk.chunk"
    i: str = "known.loop-i.i"
    processed: str | None = None
    next_processed: str | None = None
    bounds: str = ""
    bit_start: int = 0
    null_suffix: str = ""


def _out(project: Project) -> _Out:
    dtype = project.outputs[0][1].dtype
    return _Out(
        width=WIDTH_FOR[dtype],
        store=STORE_FOR[dtype],
        put=PUT_FOR[dtype],
        bits=None if dtype is DataType.BOOL else (32 if dtype is DataType.INT32 else 64),
    )


def _call(base: str, index: int) -> str:
    return base if index == 0 else f"{base}-{index + 1}"


def column_spec_imports(project: Project) -> str:
    parts = ["header_ok"]
    for index in range(len(project.inputs)):
        parts.append(f"c{index}_valid")
        parts.append(f"c{index}_vals")
        parts.append(f"c{index}_end")
        parts.append(f"c{index}_ok")
        parts.append(f"c{index}_null")
        parts.append(f"c{index}_val")
    return ", ".join(parts)


def _reject_goal_names(project: Project) -> list[str]:
    """Early-return goals of run_batch (each returns Err(4) on malformed input)."""
    n = len(project.inputs)
    names = ["blen-lt12", "magic_3-ne49", f"ncols-ne{n}", "not-blen"]
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        names.append(f"{ident}_tag-ne{TYPE_CODE_FOR[field.dtype]}")
        names.append(f"{ident}_end-blen")
        if index < n - 1:
            names.append(f"not-{ident}_end-blen")
    return [f"run_batch-returns-then-{name}" for name in names]


_REJECT_TRIPLE = """  let notformed : well_formed known.args.bytes.now ≡ false =
    grind only (bad) in
  ( (λ _. refl)
  , (λ wf _. absurd (grind only (notformed, wf)))
  , (λ wf _. absurd (grind only (notformed, wf)))
  )
"""

_REJECT_COUNTED = """  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
"""


def _reject_head(goal: str) -> str:
    return (
        f"pub {goal} {{𝓁}} : {goal}-goal {{𝓁}}\n"
        "unfolding batch_agrees well_formed\n"
        f"{goal} known =\n"
    )


def _reject_header(goal: str, hyps: str) -> str:
    return (
        _reject_head(goal)
        + "  let bad : header_ok known.args.bytes.now ≡ false =\n"
        + "    unfold header_ok in\n"
        + f"    grind only ({hyps}) in\n"
        + _REJECT_TRIPLE
    )


def _reject_column(
    project: Project, goal: str, index: int, hyps: list[str], bound_upto: int
) -> str:
    """bound_upto is the last column whose offset lets are in scope."""
    offsets: list[str] = []
    for j in range(bound_upto + 1):
        pj = col_ident(j)
        offsets.extend(
            [f"known.{pj}_valid.is", f"known.{pj}_vals.is", f"known.{pj}_end.is"]
        )
    all_hyps = ", ".join(
        [*hyps, *offsets, "known.vlen.is", "counted", "known.len-blen.ensures.value"]
    )
    return (
        _reject_head(goal)
        + _REJECT_COUNTED
        + f"  let bad : c{index}_ok known.args.bytes.now ≡ false =\n"
        + f"    unfold c{index}_ok byte_at in\n"
        + f"    grind only ({all_hyps}) in\n"
        + _REJECT_TRIPLE
    )


def _reject_magic() -> str:
    def leaf(indent: str, fact: str, i: int) -> str:
        return (
            f"{indent}let bad : header_ok known.args.bytes.now ≡ false =\n"
            f"{indent}  unfold header_ok in\n"
            f"{indent}  grind only ({fact}, known.read_byte-magic_{i}.ensures.value) in\n"
            + "".join(indent + line[2:] + "\n" for line in _REJECT_TRIPLE.splitlines())
        )

    goal = "run_batch-returns-then-magic_3-ne49"
    return (
        _reject_head(goal)
        + "  elim known.after-if-magic_0-ne82-2.branch [\n"
        + "    inl w2 ↦ elim w2.after-if-magic_0-ne82-3.branch [\n"
        + "      inl w3 ↦ elim w3.after-if-magic_0-ne82-4.branch [\n"
        + "      inl w4 ↦\n"
        + leaf("      ", "w4.if-magic_0-ne82.is", 0)
        + "    | inr w4 ↦\n"
        + leaf("      ", "w4.if-magic_1-ne83.is", 1)
        + "    ]\n"
        + "  | inr w3 ↦\n"
        + leaf("    ", "w3.if-magic_2-ne75.is", 2)
        + "  ]\n"
        + "  | inr w2 ↦\n"
        + leaf("    ", "w2.if-magic_3-ne49.is", 3)
        + "  ]\n"
    )


def _reject_proofs(project: Project) -> str:
    """Prove every early return Err(4) of run_batch shows well_formed false."""
    n = len(project.inputs)
    out = [
        _reject_header(
            "run_batch-returns-then-blen-lt12",
            "known.if-blen-lt12.is, known.len-blen.ensures.value",
        ),
        _reject_magic(),
        _reject_header(
            f"run_batch-returns-then-ncols-ne{n}",
            f"known.if-ncols-ne{n}.is, known.ncols.is, known.read_u32-2.ensures.value",
        ),
        _reject_column(
            project,
            "run_batch-returns-then-not-blen",
            0,
            ["known.if-not-blen.is"],
            -1,
        ),
    ]
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        code = TYPE_CODE_FOR[field.dtype]
        out.append(
            _reject_column(
                project,
                f"run_batch-returns-then-{ident}_tag-ne{code}",
                index,
                [
                    f"known.if-{ident}_tag-ne{code}.is",
                    f"known.read_byte-{ident}_tag.ensures.value",
                ],
                index - 1,
            )
        )
        out.append(
            _reject_column(
                project,
                f"run_batch-returns-then-{ident}_end-blen",
                index,
                [f"known.if-{ident}_end-blen.is"],
                index,
            )
        )
        if index < n - 1:
            out.append(
                _reject_column(
                    project,
                    f"run_batch-returns-then-not-{ident}_end-blen",
                    index + 1,
                    [f"known.if-not-{ident}_end-blen.is"],
                    index,
                )
            )
    return "\n".join(out)


def loop_goal_imports(
    variant: KernelVariant, project: Project | None = None
) -> str:
    names = [
        "run_batch-loop-row-init-goal",
        "run_batch-loop-row-preserved-goal",
        "run_batch-returns-goal",
        "run_batch-returns-in-Err-goal",
    ]
    if not variant.chunked and not variant.unroll and project is not None:
        names.extend(f"{goal}-goal" for goal in _reject_goal_names(project))
    if variant.chunked:
        names[0:0] = [
            "run_batch-loop-chunk-init-goal",
            "run_batch-loop-chunk-preserved-goal",
        ]
        if variant.simd:
            names.extend(
                [
                    "run_batch-returns-then-out_ovf-ne0-goal",
                ]
            )
            if project is not None:
                names.extend(f"{goal}-goal" for goal in _reject_goal_names(project))
        else:
            names.extend(
                [
                    "run_batch-returns-in-Err-2-goal",
                    "run_batch-returns-in-Err-3-goal",
                ]
            )
            if not variant.unroll:
                names[2:2] = [
                    "run_batch-loop-i-init-goal",
                    "run_batch-loop-i-preserved-goal",
                    f"run_batch-{SPARSE_INNER}-init-goal",
                    f"run_batch-{SPARSE_INNER}-preserved-goal",
                ]
            if project is not None:
                names.extend(f"{goal}-goal" for goal in _reject_goal_names(project))
    return ", ".join(names)


def generate_invariants_record(project: Project, variant: KernelVariant) -> str:
    """`run_batch-given` loop fields. Chunked loops count processed rows as `8 * bi`."""
    width = WIDTH_FOR[project.outputs[0][1].dtype] if project.outputs else 4

    def buf(processed: str) -> str:
        return f"""    × (length now.encoded ≡ 13 + vlen now.nrows + now.nrows * {width})
    × (take 13 now.encoded ≡ header_bytes now.nrows)
    × (take (vlen now.nrows) (drop 13 now.encoded) ≡ validity_upto now.bytes.now ({processed}))
    × (drop (13 + vlen now.nrows) now.encoded ≡ values_upto now.bytes.now ({processed}) ++ replicate ((now.nrows - ({processed})) * {width}) 0)
    × (well_formed now.bytes.now ≡ true)
    × no_overflow_before now.bytes.now ({processed})"""

    fields = [
        f"""  loop-row = λ now.
    (now.row ≤ now.nrows)
{buf("now.row")}"""
    ]
    if variant.chunked:
        fields.insert(
            0,
            f"""  loop-chunk = λ now.
    (8 * now.chunk ≤ now.nrows)
{buf("8 * now.chunk")}""",
        )
        if variant.unroll:
            raise NotImplementedError(
                "KernelVariant.D_HYBRID (unrolled) batch proofs are not generated"
            )
        if not variant.simd:
            inner = f"""  loop-i = λ now.
    (8 * now.chunk + now.i ≤ now.nrows)
{buf("8 * now.chunk + now.i")}"""
            fields.insert(1, inner)
            sparse = inner.replace("loop-i =", f"{SPARSE_INNER} =")
            fields.insert(2, sparse)
    joined = ";\n".join(fields) + ";"
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where

from Rattle.kernel.crate.given use run_batch-given
from Rattle.kernel.specs use header_bytes, no_overflow_before, validity_upto, values_upto, vlen, well_formed
from Prim.Native.Nat use ◌*◌, ◌-◌, ◌≤◌
from native.List use drop, length, replicate, take
from Prim.Native.Nat use ◌+◌
from RattleGenerated.Prelude use true, ◌++◌
from std.Path use ◌≡◌

abbrev pub run_batch {{𝓁}} : run_batch-given {{𝓁, _}}
run_batch = record {{
{joined}
}}
"""


def generate_loop_proofs(project: Project, variant: KernelVariant) -> str:
    out = _out(project)
    row_loop = _Loop(
        name="loop-row",
        row="known.loop-row.row",
        encoded="known.loop-row.encoded",
        test="known.loop-row-test.is",
        ranges="known.ranges-loop-row.row",
        invariant="known.loop-row.invariant",
        dense=False,
        quiet_idx=6,
    )
    parts: list[str] = [_generic_overflow_glue(), _row_no_over_lemma(project)]
    dense: _Loop | None = None
    sparse: _Loop | None = None
    if variant.simd:
        parts.append(_chunk_lemmas())
        parts.append(_bool_pack_lemmas(project))
        parts.append(_chunk_init(project, out.width))
        row_loop = _Loop(
            name="loop-row",
            row="known.loop-row.row",
            encoded="known.loop-row.encoded",
            test="known.loop-row-test.is",
            ranges="known.ranges-loop-row.row",
            invariant="known.loop-row.invariant",
            dense=False,
            quiet_idx=6,
            in_ok="known.in-Ok",
            eval_row="known.eval_row",
            if_not="known.if-not-is_null",
            if_not_way="way.if-not-is_null",
            load_suffix="",
            bit_kind="flat",
            store_id=f"known.{out.store}-in-Ok",
            at_store_requires=f"known.at-{out.store}-in-Ok-requires",
            as_mut_in_ok="known.as_mut_slice-in-Ok",
            borrow_as_mut_in_ok="known.borrow-as_mut_slice-in-Ok",
            as_mut_then="way.as_mut_slice-then-not-is_null",
            borrow_as_mut_then="way.borrow-as_mut_slice-then-not-is_null",
            set_bit="way.set_bit",
            bit_start=0,
        )
        parts.append(_simd_chunk_preserved(project, out))
        parts.append(_tail_init())
        parts.append(_row_preserved(project, out, row_loop, opaque_e0=True))
        parts.append(_simd_overflow_return(project))
        parts.append(
            _overflow_return(
                project,
                row_loop,
                "run_batch-returns-in-Err",
                "known.overflow_bytes-in-Err",
                "known.in-Err",
            )
        )
        parts.append(_returns(row_loop, out.width, chunked=True))
        parts.append(_reject_proofs(project))
        return "\n".join(parts)
    if variant.chunked:
        parts.append(_chunk_lemmas())
        parts.append(_chunk_init(project, out.width))
        if variant.unroll:
            raise NotImplementedError(
                "KernelVariant.D_HYBRID (unrolled) batch proofs are not generated"
            )
        dense = _Loop(
            name="loop-i",
            row="known.row.result",
            encoded="known.loop-i.encoded",
            test="known.loop-i-test.is",
            ranges="known.ranges-loop-i.i",
            invariant="known.loop-i.invariant",
            dense=True,
            quiet_idx=6,
            chunk="known.loop-chunk.chunk",
            i="known.loop-i.i",
            processed="8 * known.loop-chunk.chunk + known.loop-i.i",
            next_processed="8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target)",
            bounds="row_lt, chunk_lt, nchunks_is, row_from_i",
        )
        sparse = _Loop(
            name=SPARSE_INNER,
            row="known.row.result",
            encoded=f"known.{SPARSE_INNER}.encoded",
            test=f"known.{SPARSE_INNER}-test.is",
            ranges=f"known.ranges-{SPARSE_INNER}.i",
            invariant=f"known.{SPARSE_INNER}.invariant",
            dense=False,
            quiet_idx=6,
            in_ok="known.in-Ok-eval_row",
            eval_row="known.eval_row-else-all_valid",
            if_not="known.if-not-is_null-in-Ok",
            if_not_way="way.if-not-is_null-in-Ok",
            load_suffix="-else-all_valid",
            bit_kind="sparse",
            store_id=f"known.{out.store}-in-Ok",
            at_store_requires=f"known.at-{out.store}-in-Ok-requires",
            as_mut_in_ok="known.as_mut_slice-in-Ok-2",
            borrow_as_mut_in_ok="known.borrow-as_mut_slice-in-Ok-2",
            as_mut_then="way.as_mut_slice-then-not-is_null-2",
            borrow_as_mut_then="way.borrow-as_mut_slice-then-not-is_null-2",
            set_bit="way.set_bit-then-not-is_null",
            chunk="known.loop-chunk.chunk",
            i=f"known.{SPARSE_INNER}.i",
            processed=f"8 * known.loop-chunk.chunk + known.{SPARSE_INNER}.i",
            next_processed=f"8 * known.loop-chunk.chunk + ((known.{SPARSE_INNER}.i + 1) % address_space known.target)",
            bounds="row_lt, chunk_lt, nchunks_is, row_from_i",
        )
        row_loop = _Loop(
            name="loop-row",
            row="known.loop-row.row",
            encoded="known.loop-row.encoded",
            test="known.loop-row-test.is",
            ranges="known.ranges-loop-row.row",
            invariant="known.loop-row.invariant",
            dense=False,
            quiet_idx=6,
            in_ok="known.in-Ok-eval_row-2",
            eval_row="known.eval_row-2",
            if_not="known.if-not-is_null-in-Ok-2",
            if_not_way="way.if-not-is_null-in-Ok-2",
            load_suffix="-2",
            bit_kind="tail",
            store_id=f"known.{out.store}-in-Ok-2",
            at_store_requires=f"known.at-{out.store}-in-Ok-2-requires",
            as_mut_in_ok="known.as_mut_slice-in-Ok-3",
            borrow_as_mut_in_ok="known.borrow-as_mut_slice-in-Ok-3",
            as_mut_then="way.as_mut_slice-then-not-is_null-3",
            borrow_as_mut_then="way.borrow-as_mut_slice-then-not-is_null-3",
            set_bit="way.set_bit-then-not-is_null-2",
        )
        parts.append(_inner_init("run_batch-loop-i-init", "run_batch-loop-i-init-goal"))
        parts.append(_row_preserved(project, out, dense))
        parts.append(
            _inner_init(
                f"run_batch-{SPARSE_INNER}-init",
                f"run_batch-{SPARSE_INNER}-init-goal",
            )
        )
        parts.append(_row_preserved(project, out, sparse))
        parts.append(_chunk_preserved(variant))
        parts.append(_tail_init())
    else:
        parts.append(_row_init(project, out.width))
    parts.append(_row_preserved(project, out, row_loop))
    parts.append(_returns_in_err(project, variant, dense, sparse, row_loop))
    parts.append(_returns(row_loop, out.width, chunked=variant.chunked))
    if not variant.unroll:
        parts.append(_reject_proofs(project))
    return "\n".join(parts)


def _chunk_lemmas() -> str:
    return """pub mul8-le : (n : ℕ) → 8 * (n / 8) ≤ n
mul8-le n = grind

pub chunk-quot : (chunk i : ℕ) → i < 8 → (8 * chunk + i) / 8 ≡ chunk
chunk-quot chunk i bound = grind

pub chunk-rem : (chunk i : ℕ) → i < 8 → (8 * chunk + i) % 8 ≡ i
chunk-rem chunk i bound = grind

pub mul8-lt : (chunk i n : ℕ) → chunk < n / 8 → i < 8 → 8 * chunk + i < n
mul8-lt chunk i n cbound ibound = grind

pub chunk-inside : (row n : ℕ) → row < n → row / 8 < (n + 7) / 8
chunk-inside row n bound = grind

pub suc-add : (n m : ℕ) → suc (n + m) ≡ n + suc m
suc-add n m = grind

pub add8-mul : (n : ℕ) → 8 * n + 8 ≡ 8 * suc n
add8-mul n = grind

pub suc-row : (chunk k : ℕ) → 8 * chunk + (k + 1) ≡ suc (8 * chunk + k)
suc-row chunk k = grind

pub ones-bit : (k : ℕ) → k < 8 → not (eqb (bit_and 255 (2 ^ k)) 0) ≡ true
ones-bit zero bound = refl
ones-bit (suc zero) bound = refl
ones-bit (suc (suc zero)) bound = refl
ones-bit (suc (suc (suc zero))) bound = refl
ones-bit (suc (suc (suc (suc zero)))) bound = refl
ones-bit (suc (suc (suc (suc (suc zero))))) bound = refl
ones-bit (suc (suc (suc (suc (suc (suc zero)))))) bound = refl
ones-bit (suc (suc (suc (suc (suc (suc (suc zero))))))) bound = refl
ones-bit (suc (suc (suc (suc (suc (suc (suc (suc k)))))))) bound = grind

"""


def _bool_pack_lemmas(project: Project) -> str:
    """F-078: bit k of a BOOL column's packed tile byte is that lane's value.

    in_N_bits is the bit_or of (if in_N_bj { 2^j } else { 0 }); each
    bit-digit-j reads one such digit and bit-pack8 reads digit k < 8.
    """
    if not any(field.dtype is DataType.BOOL for field in project.inputs):
        return ""
    out = [
        "\npub bit-digit-0 : (b : Bool) (i : ℕ) → test_bit (cond b 1 0) i ≡ (b && eqb i 0)",
        "bit-digit-0 true i = one-test_bit i",
        "bit-digit-0 false i = zero-test_bit i",
        "",
    ]
    for p in range(1, 8):
        out += [
            f"pub bit-digit-{p} : (b : Bool) (i : ℕ) → test_bit (cond b {2 ** p} 0) i ≡ (b && eqb i {p})",
            f"bit-digit-{p} true i = test_bit-two-pow {p} i",
            f"bit-digit-{p} false i = zero-test_bit i",
            "",
        ]
    out += [
        "pub bit-pack8 :",
        "    (d0 d1 d2 d3 d4 d5 d6 d7 : ℕ) (b0 b1 b2 b3 b4 b5 b6 b7 : Bool)",
        "    → d0 ≡ cond b0 1 0 → d1 ≡ cond b1 2 0 → d2 ≡ cond b2 4 0 → d3 ≡ cond b3 8 0",
        "    → d4 ≡ cond b4 16 0 → d5 ≡ cond b5 32 0 → d6 ≡ cond b6 64 0 → d7 ≡ cond b7 128 0",
        "    → (k : ℕ) → k < 8",
        "    → test_bit (bit_or (bit_or (bit_or (bit_or (bit_or (bit_or (bit_or d0 d1) d2) d3) d4) d5) d6) d7) k",
        "      ≡ cond (eqb k 0) b0 (cond (eqb k 1) b1 (cond (eqb k 2) b2 (cond (eqb k 3) b3",
        "        (cond (eqb k 4) b4 (cond (eqb k 5) b5 (cond (eqb k 6) b6 b7))))))",
    ]
    args = "d0 d1 d2 d3 d4 d5 d6 d7 b0 b1 b2 b3 b4 b5 b6 b7 e0 e1 e2 e3 e4 e5 e6 e7"
    tactic = "simp (" + ", ".join(["test_bit-bit_or"] + [f"bit-digit-{p}" for p in range(8)]) + ") grind"
    rewrite = "rw (e0, e1, e2, e3, e4, e5, e6, e7)"
    out.append(f"bit-pack8 {args} zero hk = {rewrite} ({tactic})")
    for i in range(1, 8):
        pat = "suc (" * (i - 1) + "suc zero" + ")" * (i - 1)
        out.append(f"bit-pack8 {args} ({pat}) hk = {rewrite} ({tactic})")
    out.append(
        f"bit-pack8 {args} (suc (suc (suc (suc (suc (suc (suc (suc k)))))))) hk ="
        " absurd (grind only (hk))"
    )
    return "\n".join(out) + "\n"


_BOOL_POW = (1, 2, 4, 8, 16, 32, 64, 128)


def _bool_digit_lets(project: Project, indent: str) -> str:
    """Each packed BOOL digit is cond loaded (2^j) 0 (F-078)."""
    lines: list[str] = []
    for index, field in enumerate(project.inputs):
        if field.dtype is not DataType.BOOL:
            continue
        name = col_ident(index)
        for j, power in enumerate(_BOOL_POW):
            lines.append(
                f"{indent}let {name}_d{j} : known.if-{name}_b{j}.value ≡"
                f" cond known.load_bool-{name}_b{j}.result {power} 0 =\n"
                f"{indent}  elim known.if-{name}_b{j}.branch [\n"
                f"{indent}    inl hb ↦ grind only (hb.value-is, hb.if-{name}_b{j}.is) |\n"
                f"{indent}    inr hb ↦ grind only (hb.value-is, hb.if-{name}_b{j}.is)\n"
                f"{indent}  ] in"
            )
    return "\n".join(lines) + ("\n" if lines else "")


def _bool_pack_app(name: str, k: str, hk: str) -> str:
    digits = " ".join(f"known.if-{name}_b{j}.value" for j in range(8))
    loads = " ".join(f"known.load_bool-{name}_b{j}.result" for j in range(8))
    facts = " ".join(f"{name}_d{j}" for j in range(8))
    return f"bit-pack8 {digits} {loads} {facts} {k} {hk}"


def _bool_val_const(
    project: Project, index: int, lane: int, tag: str, hk: str, indent: str
) -> str:
    """tile_bit in_N_bits lane = cN_val row_lane at a constant lane."""
    name = col_ident(index)
    lhs = f"tile_bit known.{name}_bits.result {lane}"
    rhs = f"c{index}_val known.args.bytes.now row_{tag}"
    load = f"known.load_bool-{name}_b{lane}.ensures.value"
    tail = f"{name}_place, counted, quot_{tag}, rem_{tag}, chunk_lt, nchunks_is, {hk}"
    return (
        f"{indent}let {name}_val_{tag} : {lhs} ≡ {rhs} =\n"
        f"{indent}  rw (known.{name}_bits.is) (\n"
        f"{indent}  {_bool_pack_app(name, str(lane), hk)}\n"
        f"{indent}  ∙ grind only ({load}, {tail})) in"
    )


def _bool_val_var(
    project: Project, index: int, k: str, hk: str, indent: str
) -> str:
    """Same at a variable lane k < 8, by by_lane8 over the eight lanes."""
    name = col_ident(index)
    inner = indent + "    "
    lines = [
        f"{indent}let {name}_val_k : tile_bit known.{name}_bits.result {k} ≡"
        f" c{index}_val known.args.bytes.now row_k =",
    ]
    cases = []
    for lane in range(8):
        lhk = f"lane{lane}_lt"
        load = f"known.load_bool-{name}_b{lane}.ensures.value"
        lines += [
            f"{inner}let {name}_q{lane} : (8 * known.loop-chunk.chunk + {lane}) / 8"
            f" ≡ known.loop-chunk.chunk = chunk-quot known.loop-chunk.chunk {lane} {lhk} in",
            f"{inner}let {name}_r{lane} : (8 * known.loop-chunk.chunk + {lane}) % 8"
            f" ≡ {lane} = chunk-rem known.loop-chunk.chunk {lane} {lhk} in",
            f"{inner}let {name}_p{lane} : tile_bit known.{name}_bits.result {lane} ≡"
            f" c{index}_val known.args.bytes.now (8 * known.loop-chunk.chunk + {lane}) =",
            f"{inner}  rw (known.{name}_bits.is) (",
            f"{inner}  {_bool_pack_app(name, str(lane), lhk)}",
            f"{inner}  ∙ grind only ({load}, {name}_place, counted, {name}_q{lane},"
            f" {name}_r{lane}, chunk_lt, nchunks_is, {lhk})) in",
        ]
        cases.append(f"{name}_p{lane}")
    pred = (
        f"λ n. tile_bit known.{name}_bits.result n ≡"
        f" c{index}_val known.args.bytes.now (8 * known.loop-chunk.chunk + n)"
    )
    lines.append(
        f"{inner}by_lane8 {{P = {pred}}} {' '.join(cases)} {k} {hk}"
    )
    lines[-1] += " in"
    return "\n".join(lines)


def _place_lemmas(project: Project) -> str:
    fields = list(project.inputs)
    if not fields:
        return ""
    lines = []
    for index, field in enumerate(fields):
        name = col_ident(index)
        if index == 0:
            lines.append(
                f"  let {name}_place : known.{name}_vals.result ≡ c{index}_vals known.args.bytes.now =\n"
                f"    grind only (counted, known.{name}_valid.is, known.{name}_vals.is, known.vlen.is) in\n"
                f"  let {name}_bits : known.{name}_valid.result ≡ c{index}_valid known.args.bytes.now =\n"
                f"    grind only (known.{name}_valid.is) in"
            )
        else:
            prev = col_ident(index - 1)
            lines.append(
                f"  let {name}_place : known.{name}_vals.result ≡ c{index}_vals known.args.bytes.now =\n"
                f"    grind only (counted, known.{prev}_end.is, known.{prev}_vals.is, known.{name}_valid.is, known.{name}_vals.is, known.vlen.is, {prev}_place) in\n"
                f"  let {name}_bits : known.{name}_valid.result ≡ c{index}_valid known.args.bytes.now =\n"
                f"    grind only (known.{name}_valid.is, known.{prev}_end.is, known.{prev}_vals.is, known.vlen.is, {prev}_place, counted) in"
            )
    return "\n".join(lines) + "\n"


def _tile_load_ensures(field, ident: str, lane: int) -> str:
    load = LOAD_FOR[field.dtype]
    if field.dtype is DataType.BOOL:
        return f"known.{load}-{ident}_b{lane}.ensures.value"
    if lane == 0:
        return f"known.{load}-{ident}.ensures.value"
    return f"known.{load}-{ident}-{lane + 1}.ensures.value"


def _tile_load_result(field, ident: str, lane: int) -> str:
    load = LOAD_FOR[field.dtype]
    if field.dtype is DataType.BOOL:
        return f"known.{load}-{ident}_b{lane}.result"
    if lane == 0:
        return f"known.{load}-{ident}.result"
    return f"known.{load}-{ident}-{lane + 1}.result"


def _simd_load_hyps(project: Project) -> str:
    names: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        names.extend(_tile_load_ensures(field, ident, i) for i in range(8))
        names.extend(_tile_load_result(field, ident, i) for i in range(8))
        names.append(f"known.read_byte-{ident}_vmask.ensures.value")
    return ", ".join(names)


def _simd_built_tile(field, ident: str) -> str:
    loads = " ".join(_tile_load_result(field, ident, lane) for lane in range(8))
    return f"set8 (replicate 8 (pos 0)) {loads}"


def _simd_load_eqs(project: Project, indent: str = "      ") -> str:
    """Each loaded lane equals `cN_val`, and `set8` of those loads is the tile."""
    lines: list[str] = []
    pad = indent
    for index, field in enumerate(project.inputs):
        if field.dtype is DataType.BOOL:
            continue
        name = col_ident(index)
        loads = [_tile_load_result(field, name, lane) for lane in range(8)]
        load_args = " ".join(loads)
        built = _simd_built_tile(field, name)
        lines.append(
            f"{pad}let {name}_len8 : length (replicate 8 (pos 0)) ≡ 8 ="
            f" length-replicate 8 (pos 0) in"
        )
        for lane in range(8):
            load_e = _tile_load_ensures(field, name, lane)
            load_r = loads[lane]
            lines.append(
                f"{pad}let {name}_v{lane} : {load_r} ≡"
                f" c{index}_val known.args.bytes.now (8 * known.loop-chunk.chunk + {lane}) =\n"
                f"{pad}  grind only ({load_e}, {load_r},"
                f" {name}_place, {name}_bits, counted, chunk_lt, nchunks_is) in"
            )
            lines.append(
                f"{pad}let {name}_set{lane} : get_or ({built}) {lane} (pos 0) ≡ {load_r} ="
                f" set8_{lane} (replicate 8 (pos 0)) {load_args} (pos 0) {name}_len8 in"
            )
    return "\n".join(lines) + ("\n" if lines else "")


def _simd_null_at(
    project: Project, k: str, hk: str, tag: str, indent: str = "  "
) -> str:
    """Null (and BOOL value) of each column at lane `k`."""
    pad = indent
    lines = [
        f"{pad}let row_{tag} : ℕ = 8 * known.loop-chunk.chunk + {k} in",
        f"{pad}let quot_{tag} : row_{tag} / 8 ≡ known.loop-chunk.chunk ="
        f" chunk-quot known.loop-chunk.chunk {k} {hk} in",
        f"{pad}let rem_{tag} : row_{tag} % 8 ≡ {k} ="
        f" chunk-rem known.loop-chunk.chunk {k} {hk} in",
    ]
    for index, field in enumerate(project.inputs):
        name = col_ident(index)
        vmask = f"known.read_byte-{name}_vmask.result"
        read = f"known.read_byte-{name}_vmask.ensures.value"
        lines.append(
            f"{pad}let {name}_mask_{tag} : {vmask} ≡ byte_at known.args.bytes.now"
            f" (c{index}_valid known.args.bytes.now + known.loop-chunk.chunk) =\n"
            f"{pad}  grind only ({read}, {name}_bits, {name}_place, counted, quot_{tag}) in"
        )
        lines.append(
            f"{pad}let {name}_bit_{tag} : bit_set known.args.bytes.now"
            f" (c{index}_valid known.args.bytes.now) row_{tag} ≡ test_bit {vmask} {k} =\n"
            f"{pad}  grind only ({name}_mask_{tag}, quot_{tag}, rem_{tag}, bit_set_test {vmask} {k},"
            f" bit_and-two-pow {k} {vmask}) in"
        )
        lines.append(
            f"{pad}let {name}_null_{tag} : not (tile_bit {vmask} {k}) ≡"
            f" c{index}_null known.args.bytes.now row_{tag} =\n"
            f"{pad}  grind only ({name}_bit_{tag}) in"
        )
        if field.dtype is DataType.BOOL:
            lines.append(_bool_val_const(project, index, int(k), tag, hk, pad))
    return "\n".join(lines) + "\n"


def _simd_lane_glue(
    project: Project, k: str = "k", hk: str = "hk", include_loads: bool = True
) -> str:
    """Relate tile lane `k` to `cN_null` / `cN_val` at row `8 * chunk + k`."""
    lines = [
        f"      let row_k : ℕ = 8 * known.loop-chunk.chunk + {k} in",
        f"      let quot_k : row_k / 8 ≡ known.loop-chunk.chunk ="
        f" chunk-quot known.loop-chunk.chunk {k} {hk} in",
        f"      let rem_k : row_k % 8 ≡ {k} ="
        f" chunk-rem known.loop-chunk.chunk {k} {hk} in",
    ]
    if include_loads:
        lines.append(_simd_load_eqs(project).rstrip("\n"))
    for index, field in enumerate(project.inputs):
        name = col_ident(index)
        vmask = f"known.read_byte-{name}_vmask.result"
        read = f"known.read_byte-{name}_vmask.ensures.value"
        lines.append(
            f"      let {name}_mask : {vmask} ≡ byte_at known.args.bytes.now"
            f" (c{index}_valid known.args.bytes.now + known.loop-chunk.chunk) =\n"
            f"        grind only ({read}, {name}_bits, {name}_place, counted, quot_k) in"
        )
        lines.append(
            f"      let {name}_bit : bit_set known.args.bytes.now"
            f" (c{index}_valid known.args.bytes.now) row_k ≡ test_bit {vmask} {k} =\n"
            f"        grind only ({name}_mask, quot_k, rem_k, bit_set_test {vmask} {k},"
            f" bit_and-two-pow {k} {vmask}) in"
        )
        lines.append(
            f"      let {name}_null_k : not (tile_bit {vmask} {k}) ≡"
            f" c{index}_null known.args.bytes.now row_k =\n"
            f"        grind only ({name}_bit) in"
        )
        if field.dtype is DataType.BOOL:
            lines.append(_bool_val_var(project, index, k, hk, "      "))
        else:
            built = _simd_built_tile(field, name)
            comps = " ".join(
                f"({name}_set{lane} ∙ {name}_v{lane})" for lane in range(8)
            )
            p_ty = (
                f"λ n. get_or ({built}) n (pos 0) ≡ "
                f"c{index}_val known.args.bytes.now (8 * known.loop-chunk.chunk + n)"
            )
            lines.append(
                f"      let {name}_pick : get_or ({built}) {k} (pos 0) ≡"
                f" c{index}_val known.args.bytes.now row_k =\n"
                f"        by_lane8 {{P = {p_ty}}} {comps} {k} {hk} in"
            )
    return "\n".join(line for line in lines if line) + "\n"


def _simd_snap_hyps(project: Project) -> str:
    names: list[str] = []
    for index, field in enumerate(project.inputs):
        if field.dtype is DataType.BOOL:
            continue
        ident = col_ident(index)
        names.extend(f"known.{ident}_l{lane}.result" for lane in range(8))
    return ", ".join(names)


def _simd_k_glue_eqs(project: Project) -> list[str]:
    """Equalities from `_simd_lane_glue` at variable `k`."""
    glue: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        glue.append(f"{ident}_null_k")
        if field.dtype is DataType.BOOL:
            glue.append(f"{ident}_val_k")
        else:
            glue.append(f"{ident}_pick")
    return glue


def _simd_glue_hyps(project: Project) -> str:
    names: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        names.append(f"{ident}_null_k")
        if field.dtype is DataType.BOOL:
            names.append(f"{ident}_val_k")
        else:
            names.append(f"{ident}_pick")
            names.extend(f"{ident}_v{lane}" for lane in range(8))
            names.extend(f"{ident}_set{lane}" for lane in range(8))
    names.append(_simd_load_hyps(project))
    return ", ".join(names)


def _e0_cN_args(project: Project, row: str) -> str:
    parts: list[str] = []
    for index in range(len(project.inputs)):
        parts.append(f"(c{index}_null known.args.bytes.now {row})")
        parts.append(f"(c{index}_val known.args.bytes.now {row})")
    return " ".join(parts)


def _simd_ovf_result(out: _Out) -> str:
    """BOOL `eval_tile8` returns `(valid, bits, ovf)`; INT returns `(valid, ovf)`."""
    return (
        "known.eval_tile8-out_valid.result.2"
        if out.bits is None
        else "known.eval_tile8-out_valid.result.1"
    )


def _simd_ovf_range(out: _Out) -> str:
    return (
        "known.eval_tile8-out_valid.range-field-2"
        if out.bits is None
        else "known.eval_tile8-out_valid.range-field-1"
    )


def _payload_zero_lemmas(out: _Out) -> str:
    """Closed encodings of a NULL payload. Independent of `e0_*`."""
    if out.bits is None:
        return """abbrev pub nat1 : ℕ
nat1 = 1
abbrev pub nat0 : ℕ
nat0 = 0

bool_payload_zero : cond false (nat1 ∷ []) (nat0 ∷ []) ≡ nat0 ∷ []
bool_payload_zero = refl

"""
    if out.bits == 64:
        return """le64_of_zero : little_endian 8 (unsigned 64 (pos 0)) ≡ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ 0 ∷ []
le64_of_zero = grind

"""
    return """le32_of_zero : little_endian 4 (unsigned 32 (pos 0)) ≡ 0 ∷ 0 ∷ 0 ∷ 0 ∷ []
le32_of_zero = grind

"""


def _simd_row_bytes_lemma(project: Project, out: _Out) -> str:
    """`stored ≡ e0_val` to `row_bytes`, isolated from the 8-lane context."""
    cN = _e0_cN_args_free(project)
    zero = "false" if out.bits is None else "pos 0"
    zero_lem = "bool_payload_zero" if out.bits is None else f"le{out.bits}_of_zero"
    if out.bits is None:
        stored_ty = "Bool"
        encoded = "cond stored (nat1 ∷ []) (nat0 ∷ [])"
    else:
        stored_ty = "ℤ"
        encoded = f"little_endian {out.width} (unsigned {out.bits} stored)"
    return f"""pub simd_row_bytes_from_val :
  (bytes : List ℕ) (row : ℕ) (stored : {stored_ty}) →
  (stored ≡ e0_val {cN}) →
  row_bytes bytes row ≡ {encoded}
unfolding row_bytes row_null row_val
simd_row_bytes_from_val bytes row stored hval =
  elim (bool_dec (row_null bytes row)) [
    inl hn ↦
      let z : e0_val {cN} ≡ {zero} = e0_val_of_null {cN} hn in
      grind only (hn, hval, z, {zero_lem})
  | inr hv ↦ grind only (hv, hval)
  ]

"""


def _e0_cN_args_free(project: Project, bytes_tm: str = "bytes", row_tm: str = "row") -> str:
    parts: list[str] = []
    for index in range(len(project.inputs)):
        parts.append(f"(c{index}_null {bytes_tm} {row_tm})")
        parts.append(f"(c{index}_val {bytes_tm} {row_tm})")
    return " ".join(parts)


def _e0_cong_lemma(project: Project, fn: str) -> str:
    """Congruence for opaque `e0_{null,val,over}`. Isolated from the 8-lane context."""
    n = len(project.inputs)
    ty: list[str] = []
    names: list[str] = []
    eqs: list[str] = []
    lhs: list[str] = []
    rhs: list[str] = []
    for i, field in enumerate(project.inputs):
        vty = "Bool" if field.dtype is DataType.BOOL else "ℤ"
        ty += [
            f"(n{i} : Bool)",
            f"(n{i}' : Bool)",
            f"(v{i} : {vty})",
            f"(v{i}' : {vty})",
        ]
        names += [f"n{i}", f"n{i}'", f"v{i}", f"v{i}'"]
        eqs += [f"(hn{i} : n{i} ≡ n{i}')", f"(hv{i} : v{i} ≡ v{i}')"]
        lhs += [f"n{i}", f"v{i}"]
        rhs += [f"n{i}'", f"v{i}'"]
    eq_names = " ".join(f"hn{i} hv{i}" for i in range(n))
    steps: list[str] = []
    cur = list(lhs)
    for i in range(n):
        before = " ".join(cur)
        body_n = list(cur)
        body_n[2 * i] = "x"
        cur[2 * i] = f"n{i}'"
        after_n = " ".join(cur)
        steps.append(
            f"  let s{i}n : {fn} {before} ≡ {fn} {after_n} =\n"
            f"    ap (λ x. {fn} {' '.join(body_n)}) hn{i} in"
        )
        body_v = list(cur)
        body_v[2 * i + 1] = "x"
        cur[2 * i + 1] = f"v{i}'"
        after_v = " ".join(cur)
        steps.append(
            f"  let s{i}v : {fn} {after_n} ≡ {fn} {after_v} =\n"
            f"    ap (λ x. {fn} {' '.join(body_v)}) hv{i} in"
        )
    chain = " ∙ ".join(f"s{i}n ∙ s{i}v" for i in range(n)) if n else "refl"
    return f"""pub {fn}_cong :
  {" ".join(ty)} →
  {" → ".join(eqs)} →
  {fn} {" ".join(lhs)} ≡ {fn} {" ".join(rhs)}
{fn}_cong {" ".join(names)} {eq_names} =
{chr(10).join(steps)}
  {chain}

"""


def _e0_val_cong_lemma(project: Project) -> str:
    return _e0_cong_lemma(project, "e0_val")


def _e0_nv_binders(project: Project) -> tuple[list[str], list[str], list[str], list[str], str]:
    """`(ty, names, eqs, eq_names, tile_args)` for one `e0_*` of the tile lanes."""
    ty: list[str] = []
    names: list[str] = []
    eqs: list[str] = []
    eq_names: list[str] = []
    tile: list[str] = []
    for i, field in enumerate(project.inputs):
        vty = "Bool" if field.dtype is DataType.BOOL else "ℤ"
        ty += [f"(n{i} : Bool)", f"(v{i} : {vty})"]
        names += [f"n{i}", f"v{i}"]
        tile += [f"n{i}", f"v{i}"]
        eqs += [
            f"(hn{i} : n{i} ≡ c{i}_null bytes row)",
            f"(hv{i} : v{i} ≡ c{i}_val bytes row)",
        ]
        eq_names += [f"hn{i}", f"hv{i}"]
    return ty, names, eqs, eq_names, " ".join(tile)


def _e0_cong_app(project: Project, fn: str) -> tuple[str, str]:
    n = len(project.inputs)
    cong_args = " ".join(
        x
        for i in range(n)
        for x in (f"n{i}", f"(c{i}_null bytes row)", f"v{i}", f"(c{i}_val bytes row)")
    )
    cong_eqs = " ".join(f"hn{i} hv{i}" for i in range(n))
    return cong_args, cong_eqs


def _simd_valid_bit_lemma(project: Project) -> str:
    """`eval_tile8_post` valid-bit onto `row_null`, outside the 8-lane context."""
    cN = _e0_cN_args_free(project)
    ty, names, eqs, eq_names, tile = _e0_nv_binders(project)
    cong_args, cong_eqs = _e0_cong_app(project, "e0_null")
    return f"""pub simd_valid_bit :
  (bytes : List ℕ) (row k mask : ℕ) →
  {" ".join(ty)} →
  (hbit : test_bit mask k ≡ cond (e0_null {tile}) false true) →
  {" → ".join(eqs)} →
  test_bit mask k ≡ cond (row_null bytes row) false true
unfolding row_null
simd_valid_bit bytes row k mask {" ".join(names)} hbit {" ".join(eq_names)} =
  let cong : e0_null {tile} ≡ e0_null {cN} =
    e0_null_cong {cong_args} {cong_eqs} in
  grind only (hbit, cong)

"""


def _simd_no_over_lemma(project: Project) -> str:
    """`¬ e0_over` of tile lanes onto `¬ row_over`, outside the 8-lane context."""
    cN = _e0_cN_args_free(project)
    ty, names, eqs, eq_names, tile = _e0_nv_binders(project)
    cong_args, cong_eqs = _e0_cong_app(project, "e0_over")
    return f"""pub simd_no_over :
  (bytes : List ℕ) (row : ℕ) →
  {" ".join(ty)} →
  (hno : ¬ e0_over {tile}) →
  {" → ".join(eqs)} →
  ¬ row_over bytes row
unfolding row_over
simd_no_over bytes row {" ".join(names)} hno {" ".join(eq_names)} =
  let cong : e0_over {tile} ≡ e0_over {cN} =
    e0_over_cong {cong_args} {cong_eqs} in
  grind only (hno, cong)

"""


def _simd_row_over_lemma(project: Project) -> str:
    """`e0_over` of tile lanes onto `row_over`, outside the 8-lane context."""
    cN = _e0_cN_args_free(project)
    ty, names, eqs, eq_names, tile = _e0_nv_binders(project)
    cong_args, cong_eqs = _e0_cong_app(project, "e0_over")
    return f"""pub simd_row_over :
  (bytes : List ℕ) (row : ℕ) →
  {" ".join(ty)} →
  (hov : e0_over {tile}) →
  {" → ".join(eqs)} →
  row_over bytes row
unfolding row_over
simd_row_over bytes row {" ".join(names)} hov {" ".join(eq_names)} =
  let cong : e0_over {tile} ≡ e0_over {cN} =
    e0_over_cong {cong_args} {cong_eqs} in
  grind only (hov, cong)

"""


def _generic_overflow_glue() -> str:
    """Open/close opaque `no_overflow_before` outside giant loop contexts."""
    return """pub no_overflow_shift : (bytes : List ℕ) (n m : ℕ) →
  (n ≡ m) → no_overflow_before bytes n → no_overflow_before bytes m
unfolding no_overflow_before
no_overflow_shift bytes n m e h j hj over =
  h j (rw (ap (λ x. ltb j x ≡ true) e) hj) over

pub no_overflow_before_app : (bytes : List ℕ) (n j : ℕ) →
  no_overflow_before bytes n → (ltb j n ≡ true) → ¬ row_over bytes j
unfolding no_overflow_before
no_overflow_before_app bytes n j h hj = h j hj

pub no_overflow_before_of : (bytes : List ℕ) (n : ℕ) →
  ((j : ℕ) → (ltb j n ≡ true) → ¬ row_over bytes j) → no_overflow_before bytes n
unfolding no_overflow_before
no_overflow_before_of bytes n h = h

pub and_true : (a b : Bool) → (a ≡ true) → (b ≡ true) → (a && b) ≡ true
and_true a b ha hb = grind_qf only (ha, hb)

"""


def _row_no_over_lemma(project: Project) -> str:
    """`¬ e0_over` of `cN_*` onto `¬ row_over`, without opening the 8-lane context."""
    cN = _e0_cN_args_free(project)
    return f"""pub row_no_over :
  (bytes : List ℕ) (row : ℕ) →
  (¬ e0_over {cN}) →
  ¬ row_over bytes row
unfolding row_over
row_no_over bytes row h = h

"""


def _simd_tile_to_row_lemma(project: Project, out: _Out) -> str:
    """Rewrite `eval_tile8_post`'s `e0_val` onto `cN_*` outside the 8-lane context."""
    n = len(project.inputs)
    cN = _e0_cN_args_free(project)
    is_bool = out.bits is None
    stored_ty = "Bool" if is_bool else "ℤ"
    encoded = (
        "cond stored (nat1 ∷ []) (nat0 ∷ [])"
        if is_bool
        else f"little_endian {out.width} (unsigned {out.bits} stored)"
    )
    src_ty = "ℕ" if is_bool else "List ℤ"
    src_nm = "bits" if is_bool else "out"
    peek = "tile_bit" if is_bool else "tile_lane"
    ty: list[str] = [f"({src_nm} : {src_ty})", "(k : ℕ)", "(bytes : List ℕ)", "(row : ℕ)", f"(stored : {stored_ty})"]
    names: list[str] = [src_nm, "k", "bytes", "row", "stored"]
    tile_args: list[str] = []
    eqs: list[str] = []
    eq_names: list[str] = []
    for i, field in enumerate(project.inputs):
        vty = "Bool" if field.dtype is DataType.BOOL else "ℤ"
        ty += [f"(n{i} : Bool)", f"(v{i} : {vty})"]
        names += [f"n{i}", f"v{i}"]
        tile_args += [f"n{i}", f"v{i}"]
        eqs += [
            f"(hn{i} : n{i} ≡ c{i}_null bytes row)",
            f"(hv{i} : v{i} ≡ c{i}_val bytes row)",
        ]
        eq_names += [f"hn{i}", f"hv{i}"]
    cong_args = " ".join(
        x
        for i in range(n)
        for x in (f"n{i}", f"(c{i}_null bytes row)", f"v{i}", f"(c{i}_val bytes row)")
    )
    cong_eqs = " ".join(eq_names)
    return f"""pub simd_tile_to_row :
  {" ".join(ty)} →
  (hvn : {peek} {src_nm} k ≡ e0_val {" ".join(tile_args)}) →
  (hget : {peek} {src_nm} k ≡ stored) →
  {" → ".join(eqs)} →
  row_bytes bytes row ≡ {encoded}
simd_tile_to_row {" ".join(names)} hvn hget {" ".join(eq_names)} =
  let cong : e0_val {" ".join(tile_args)} ≡ e0_val {cN} =
    e0_val_cong {cong_args} {cong_eqs} in
  let vn : {peek} {src_nm} k ≡ e0_val {cN} = hvn ∙ cong in
  let stored_is : stored ≡ e0_val {cN} = sym hget ∙ vn in
  simd_row_bytes_from_val bytes row stored stored_is

"""


def _simd_lane_tile_args(project: Project, lane: int | str) -> list[str]:
    args: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        vmask = f"known.read_byte-{ident}_vmask.result"
        args.append(f"(not (tile_bit {vmask} {lane}))")
        if field.dtype is DataType.BOOL:
            args.append(f"(tile_bit known.{ident}_bits.result {lane})")
        else:
            args.append(f"(tile_lane ({_simd_built_tile(field, ident)}) {lane})")
    return args


def _simd_lane_glue_eqs(project: Project, lane: int | str) -> list[str]:
    glue: list[str] = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        glue.append(f"{ident}_null_{lane}")
        if field.dtype is DataType.BOOL:
            glue.append(f"{ident}_val_{lane}")
        else:
            glue.append(f"({ident}_set{lane} ∙ {ident}_v{lane})")
    return glue


def _payload_elim(
    project: Project, out: _Out, lane: int, stored_arg: str, payload_part: str
) -> str:
    """Bridge `eval_tile8_post` to `row_bytes` without unfolding `e0_*`."""
    row = f"(8 * known.loop-chunk.chunk + {lane})"
    cN = _e0_cN_args(project, row)
    tile_args = _simd_lane_tile_args(project, lane)
    glue_s = " ".join(_simd_lane_glue_eqs(project, lane))
    src = (
        "known.eval_tile8-out_valid.result.1"
        if out.bits is None
        else "known.borrow-eval_tile8.new"
    )
    return (
        f"      inl hit ↦ absurd (grind only (hit.0, ovf0, zero-test_bit {lane}))\n"
        f"    | inr miss ↦\n"
        f"        simd_tile_to_row {src} {lane} known.args.bytes.now {row} {stored_arg}\n"
        f"          {' '.join(tile_args)} miss.3 out_get{lane} {glue_s}"
    )



def _out_lane_value(out: _Out, lane: int) -> str:
    if out.bits is None:
        return f"known.out{lane}_bit.result"
    if lane == 0:
        return "known.element-out_vals.value"
    return f"known.element-out_vals-{lane + 1}.value"


def _out_lane_elem_is(lane: int) -> str:
    if lane == 0:
        return "known.element-out_vals.is"
    return f"known.element-out_vals-{lane + 1}.is"


def _bit_facts(project: Project, loop: _Loop) -> list[str]:
    n = len(project.inputs)
    if loop.dense or n == 0:
        return []
    if loop.bit_kind == "sparse":
        # Else-branch calls are `bit_is_set-else-all_valid` then
        # `bit_is_set-else-all_valid-2` …; the last column reuses the
        # un-suffixed `bit_is_set` name from the shared `run_batch` crate.
        # N = 1 has only that un-suffixed `bit_is_set` (no else-all_valid call).
        names = [
            f"{_call('known.bit_is_set-else-all_valid', index)}.ensures.value"
            for index in range(n - 1)
        ]
        names.append("known.bit_is_set.ensures.value")
        return names
    if loop.bit_kind == "tail":
        # Tail calls continue the crate-wide `bit_is_set` numbering at -2.
        return [f"{_call('known.bit_is_set', 1 + index)}.ensures.value" for index in range(n)]
    if loop.bit_kind == "simd_tail":
        return [
            f"{_call('known.bit_is_set', loop.bit_start + index)}.ensures.value"
            for index in range(n)
        ]
    return [f"{_call('known.bit_is_set', loop.bit_start + index)}.ensures.value" for index in range(n)]


def _eval_facts(project: Project, loop: _Loop, extra: list[str], ok: bool = True) -> str:
    names: list[str] = [
        f"{loop.eval_row}.ensures.value",
    ]
    if ok:
        names.append(f"{loop.in_ok}.is")
    if loop.dense:
        for index in range(len(project.inputs)):
            names.append(f"{col_ident(index)}_live")
    else:
        for index in range(len(project.inputs)):
            names.append(f"known.{col_ident(index)}_null{loop.null_suffix}.is")
    names.extend(_bit_facts(project, loop))
    for index, field in enumerate(project.inputs):
        names.append(
            f"known.{LOAD_FOR[field.dtype]}-{col_ident(index)}_val{loop.load_suffix}.ensures.value"
        )
    names.extend(extra)
    for index in range(len(project.inputs)):
        ident = col_ident(index)
        names.append(f"{ident}_place")
        names.append(f"{ident}_bits")
    names.append("counted")
    return ",\n      ".join(names)


def _row_payload(out: _Out, loop: _Loop) -> str:
    val = f"{loop.in_ok}.field-0.1"
    if out.bits is None:
        return (
            f"row_bytes known.args.bytes.now {loop.row} ≡ "
            f"cond {val} (1 ∷ []) (0 ∷ [])"
        )
    return (
        f"row_bytes known.args.bytes.now {loop.row} ≡ "
        f"little_endian {out.width} (unsigned {out.bits} {val})"
    )


def _store_at(out: _Out, row: str) -> str:
    if out.width == 1:
        return f"13 + known.vlen.result + {row}"
    return f"13 + known.vlen.result + {row} * {out.width}"


def _and_tree_terms(terms: list[str]) -> str:
    """Match `specs._bool_and_tree` so `and_true` rebuilds `well_formed`."""
    if not terms:
        return "true"
    if len(terms) == 1:
        return terms[0]
    mid = (len(terms) + 1) // 2
    left = _and_tree_terms(terms[:mid])
    right = _and_tree_terms(terms[mid:])
    if len(terms) == 2:
        return f"{left} && {right}"
    return f"({left}) && ({right})"


def _and_true_lets(parts: list[tuple[str, str]], name: str, indent: str = "  ") -> str:
    """Binary-tree `and_true` of `(term, hyp)` facts. Each step is O(1) nesting."""
    if not parts:
        return f"{indent}let {name} : true ≡ true = refl in\n"
    if len(parts) == 1:
        term, hyp = parts[0]
        if name == hyp:
            return ""
        return f"{indent}let {name} : {term} ≡ true = {hyp} in\n"
    mid = (len(parts) + 1) // 2
    left_name, right_name = f"{name}_l", f"{name}_r"
    left_lets = _and_true_lets(parts[:mid], left_name, indent)
    right_lets = _and_true_lets(parts[mid:], right_name, indent)
    left_term = _and_tree_terms([p[0] for p in parts[:mid]])
    right_term = _and_tree_terms([p[0] for p in parts[mid:]])
    combo = (
        f"{left_term} && {right_term}"
        if len(parts) == 2
        else f"({left_term}) && ({right_term})"
    )
    return (
        f"{left_lets}{right_lets}"
        f"{indent}let {name} : {combo} ≡ true =\n"
        f"{indent}  and_true ({left_term}) ({right_term}) {left_name} {right_name} in\n"
    )


def _type_code_if_hyp(fields, index: int) -> str:
    code = TYPE_CODE_FOR[fields[index].dtype]
    # Crate drops the `u8` suffix and the hyphen after `ne`: `if-read_byte-ne1`.
    base = f"known.if-{col_ident(index)}_tag-ne{code}"
    return base


def _col_ok_hyps(project: Project, index: int) -> str:
    ident = col_ident(index)
    rb = f"known.read_byte-{ident}_tag"
    hyps = [
        f"known.{ident}_valid.is",
        f"known.{ident}_vals.is",
        f"known.{ident}_end.is",
        "known.vlen.is",
        "counted",
        f"{rb}.ensures.value",
        f"known.if-{ident}_end-blen.is",
        f"{_type_code_if_hyp(project.inputs, index)}.is",
    ]
    hyps.append("known.len-blen.ensures.value")
    hyps.append("known.nrows.is")
    hyps.append("known.read_u32.ensures.value")
    if index == 0:
        hyps.append("known.if-not-blen.is")
    else:
        prev = col_ident(index - 1)
        hyps.append(f"known.if-not-{prev}_end-blen.is")
        for j in range(index):
            pj = col_ident(j)
            hyps.append(f"known.{pj}_valid.is")
            hyps.append(f"known.{pj}_vals.is")
            hyps.append(f"known.{pj}_end.is")
    return ", ".join(hyps)


def _formed_init_lets(project: Project, indent: str = "  ") -> str:
    """Prove `well_formed` as header_ok ∧ per-column cN_ok, O(1) nesting each."""
    n = len(project.inputs)
    hdr_hyps = ", ".join(
        [
            "known.if-blen-lt12.is",
            "known.read_byte.ensures.value",
            "known.read_byte-2.ensures.value",
            "known.read_byte-3.ensures.value",
            "known.read_byte-4.ensures.value",
            "known.if-read_byte-ne82.is",
            "known.if-read_byte-ne83.is",
            "known.if-read_byte-ne75.is",
            "known.if-read_byte-ne49.is",
            "known.nrows.is",
            "known.read_u32.ensures.value",
            "known.ncols.is",
            "known.read_u32-2.ensures.value",
            f"known.if-ncols-ne{n}.is",
        ]
    )
    lines = [
        f"{indent}let hdr_ok : header_ok known.args.bytes.now ≡ true =",
        f"{indent}  unfold header_ok in",
        f"{indent}  grind only (known.if-magic_0-ne82.is, known.if-magic_1-ne83.is, known.if-magic_2-ne75.is, known.if-magic_3-ne49.is, known.read_byte-magic_0.ensures.value, known.read_byte-magic_1.ensures.value, known.read_byte-magic_2.ensures.value, known.read_byte-magic_3.ensures.value, known.if-blen-lt12.is, known.len-blen.ensures.value, known.ncols.is, known.read_u32-2.ensures.value, known.if-ncols-ne{n}.is) in",
    ]
    parts: list[tuple[str, str]] = [("header_ok known.args.bytes.now", "hdr_ok")]
    for index in range(n):
        hyp = f"c{index}_ok_prf"
        lines.append(
            f"{indent}let {hyp} : c{index}_ok known.args.bytes.now ≡ true ="
        )
        lines.append(f"{indent}  unfold c{index}_ok byte_at in\n{indent}  grind only ({_col_ok_hyps(project, index)}, known.len-blen.ensures.value) in")
        parts.append((f"c{index}_ok known.args.bytes.now", hyp))
    lines.append(_and_true_lets(parts, "formed", indent).rstrip("\n"))
    return "\n".join(lines) + "\n"


def _row_init(project: Project, width: int) -> str:
    return _init_lemma(
        project,
        "run_batch-loop-row-init",
        "run_batch-loop-row-init-goal",
        width,
        processed="0",
    )


def _chunk_init(project: Project, width: int) -> str:
    return _init_lemma(
        project,
        "run_batch-loop-chunk-init",
        "run_batch-loop-chunk-init-goal",
        width,
        processed="8 * 0",
    )


def _init_lemma(
    project: Project, name: str, goal: str, width: int, processed: str
) -> str:
    # Header write. `processed` is 0 for the flat row loop and `8 * 0` for
    # the chunked loop so the bound matches `8 * now.chunk ≤ now.nrows`.
    formed = _formed_init_lets(project)
    return f"""pub {name} {{𝓁}} : {goal} {{𝓁}}
unfolding validity_upto values_upto stamp_header no_overflow_before well_formed
{name} known =
  let zero : ℕ = 0 in
  let bound : {processed} ≤ known.nrows.result = omega in
  let zeros : known.vec!from_zero-encoded.result ≡ replicate (13 + known.vlen.result + known.nrows.result * {width}) 0 =
    known.vec!from_zero-encoded.ensures.elements in
  let slice_old : known.as_mut_slice.result.old ≡ known.vec!from_zero-encoded.result =
    known.as_mut_slice.ensures.before in
  let stamped : known.borrow.new ≡ stamp_header known.as_mut_slice.result.old (known.nrows.result % 2 ^ 32) =
    grind only (known.write_header.ensures.value) in
  let count_fits : known.nrows.result % 2 ^ 32 ≡ known.nrows.result =
    grind only (known.nrows.is, known.read_u32.range) in
  let written : known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result ++ drop 13 known.vec!from_zero-encoded.result =
    grind only (known.as_mut_slice.ensures.after, known.end-value, stamped, slice_old, count_fits) in
  let wide : 13 ≤ 13 + known.vlen.result + known.nrows.result * {width} = grind in
  let tail : drop 13 known.vec!from_zero-encoded.result ≡ replicate (known.vlen.result + known.nrows.result * {width}) 0 =
    ap (drop 13) zeros ∙ drop-replicate 13 (13 + known.vlen.result + known.nrows.result * {width}) zero
      ∙ ap (λ n. replicate n zero) (grind only (wide)) in
  let shaped : known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result ++ replicate (known.vlen.result + known.nrows.result * {width}) 0 =
    written ∙ ap (λ rest. header_bytes known.nrows.result ++ rest) tail in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
  let header_len : length (header_bytes known.nrows.result) ≡ 13 = header-length known.nrows.result in
  let buf_len : length known.borrow-as_mut_slice.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {width} =
    grind only (shaped, header_len, vlen_is, length-append (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * {width}) 0),
      length-replicate (known.vlen.result + known.nrows.result * {width}) zero) in
  let header : take 13 known.borrow-as_mut_slice.new ≡ header_bytes known.nrows.result =
    grind only (shaped, header_len, take_left (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * {width}) 0)) in
  let rest : drop 13 known.borrow-as_mut_slice.new ≡ replicate (known.vlen.result + known.nrows.result * {width}) 0 =
    grind only (shaped, header_len, drop_left (header_bytes known.nrows.result) (replicate (known.vlen.result + known.nrows.result * {width}) 0)) in
  let bits : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice.new) ≡ validity_upto known.args.bytes.now ({processed}) =
    grind only (rest, vlen_is, counted, take-replicate known.vlen.result (known.vlen.result + known.nrows.result * {width}) zero) in
  let values : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice.new
      ≡ values_upto known.args.bytes.now ({processed}) ++ replicate ((known.nrows.result - ({processed})) * {width}) 0 =
    grind only (rest, vlen_is, drop-drop known.vlen.result 13 known.borrow-as_mut_slice.new,
      drop-replicate known.vlen.result (known.vlen.result + known.nrows.result * {width}) zero) in
{formed}  let quiet : no_overflow_before known.args.bytes.now ({processed}) =
    no_overflow_before_of known.args.bytes.now ({processed}) (
      λ j hj over. absurd (grind_qf only (hj))) in
  (bound, buf_len, header, bits, values, formed, quiet)

"""


def _simd_store_room_lemma(out: _Out) -> str:
    """Lane store bound: tiny context, independent of IR depth."""
    w = out.width
    at = "13 + vln + row" if out.bits is None else f"13 + vln + row * {w}"
    return f"""pub simd_store_room :
  (encoded : List ℕ) (nrows row vln : ℕ) →
  (vln ≡ vlen nrows) →
  (length encoded ≡ 13 + vlen nrows + nrows * {w}) →
  (row < nrows) →
  {at} + {w} ≤ length encoded
simd_store_room encoded nrows row vln hvln hlen hrow =
  grind only (hvln, hlen, hrow)

"""


def _simd_put_step_lemma(out: _Out) -> str:
    """One-lane store: header/validity stay, values_upto steps by one row."""
    w = out.width
    nbits = out.bits or 32
    if out.bits is None:
        val_ty = "Bool"
        stored = "cond val (nat1 ∷ []) (nat0 ∷ [])"
        at = "13 + vln + row"
        drop_off = "vlen nrows + row"
        put_call = f"{out.put} encoded ({at}) val"
    else:
        val_ty = "ℤ"
        stored = f"little_endian {w} (unsigned {nbits} val)"
        at = f"13 + vln + row * {w}"
        drop_off = f"vlen nrows + row * {w}"
        put_call = f"{out.put} encoded ({at}) val"
    return f"""pub simd_put_step :
  (encoded bytes : List ℕ) (nrows row vln : ℕ) (val : {val_ty}) →
  (vln ≡ vlen nrows) →
  (length encoded ≡ 13 + vlen nrows + nrows * {w}) →
  (take 13 encoded ≡ header_bytes nrows) →
  (drop (13 + vlen nrows) encoded ≡ values_upto bytes row ++ replicate ((nrows - row) * {w}) 0) →
  (row < nrows) →
  (row_bytes bytes row ≡ {stored}) →
  ({at} + {w} ≤ length encoded) →
  (length ({put_call}) ≡ 13 + vlen nrows + nrows * {w})
  × (take 13 ({put_call}) ≡ header_bytes nrows)
  × (take (vlen nrows) (drop 13 ({put_call})) ≡ take (vlen nrows) (drop 13 encoded))
  × (drop (13 + vlen nrows) ({put_call}) ≡ values_upto bytes (suc row) ++ replicate ((nrows - suc row) * {w}) 0)
unfolding {out.put} put_bytes row_bytes values_upto
simd_put_step encoded bytes nrows row vln val hvln hlen hhdr hvals hrow hpay hroom =
  let at : ℕ = {at} in
  let written : List ℕ = {put_call} in
  let stored_len : length {{A = ℕ}} ({stored}) ≡ {w} = grind in
  let room_put : at + length ({stored}) ≤ length encoded = grind only (hroom, stored_len) in
  let prefix : length (values_upto bytes row) ≡ row * {w} = values-length bytes row in
  let wide : length (row_bytes bytes row) ≡ {w} = row-width bytes row in
  let room_fill : (nrows - row) * {w} ≡ ((nrows - row - 1) * {w}) + {w} = grind only (hrow) in
  let filled : drop (13 + vlen nrows) encoded ≡ values_upto bytes row ++ replicate (((nrows - row - 1) * {w}) + {w}) 0 =
    grind only (hvals, room_fill) in
  let stepped : put_bytes (drop (13 + vlen nrows) encoded) (row * {w}) (row_bytes bytes row)
      ≡ values_upto bytes row ++ row_bytes bytes row ++ replicate ((nrows - row - 1) * {w}) 0 =
    grind only (fill-step-w (drop (13 + vlen nrows) encoded) (values_upto bytes row) (row_bytes bytes row) ((nrows - row - 1) * {w}) {w} filled wide, prefix) in
  let blen : length written ≡ 13 + vlen nrows + nrows * {w} =
    grind only (hlen, stored_len, room_put, hvln, put-length encoded ({stored}) at room_put) in
  let header : take 13 written ≡ header_bytes nrows =
    grind only (hhdr, stored_len, hvln, take-put-after encoded ({stored}) 13 at (grind) (grind only (hlen, hrow, hvln))) in
  let drop_room : 13 + ({drop_off}) + length ({stored}) ≤ length encoded =
    grind only (room_put, hvln) in
  let bits : take (vlen nrows) (drop 13 written) ≡ take (vlen nrows) (drop 13 encoded) =
    grind only (
      stored_len, blen, hlen, hrow, hvln,
      drop-put-after encoded ({stored}) 13 ({drop_off}) drop_room,
      take-put-after (drop 13 encoded) ({stored}) (vlen nrows) ({drop_off})
        (grind) (grind only (hlen, hrow, stored_len, hvln))
    ) in
  let values : drop (13 + vlen nrows) written
      ≡ values_upto bytes (suc row) ++ replicate ((nrows - suc row) * {w}) 0 =
    grind only (
      stepped, hpay, stored_len, hlen, hrow, wide, prefix, hvln,
      drop-drop (vlen nrows) 13 written,
      drop-drop (vlen nrows) 13 encoded,
      drop-put-after encoded (row_bytes bytes row) 13 ({drop_off})
        (grind only (hlen, hrow, wide, hpay, hvln)),
      drop-put-after (drop 13 encoded) (row_bytes bytes row) (vlen nrows) (row * {w})
        (grind only (hlen, hrow, wide, hpay, hvln))
    ) in
  (blen, header, bits, values)

"""


def _simd_hoisted_lane_facts(project: Project) -> str:
    """Per-lane null glue plus `simd_valid_bit` / `simd_no_over` applications.

    Proved at constant indices so `valid_bits` / `quiet` stay a `by_lane8`
    of eight small lemma apps instead of a 5-column grind in a λ-context.
    """
    parts: list[str] = []
    for lane in range(8):
        row = f"(8 * known.loop-chunk.chunk + {lane})"
        tile = " ".join(_simd_lane_tile_args(project, lane))
        glue = " ".join(_simd_lane_glue_eqs(project, lane))
        parts.append(
            _simd_null_at(project, k=str(lane), hk=f"lane{lane}_lt", tag=str(lane))
        )
        parts.append(
            f"""  let post{lane} = known.eval_tile8-out_valid.ensures.value {lane} lane{lane}_lt in
  let vb{lane} : test_bit known.eval_tile8-out_valid.result.0 {lane}
        ≡ cond (row_null known.args.bytes.now {row}) false true =
    elim post{lane} [
      inl hit ↦ absurd (grind only (hit.0, ovf0, zero-test_bit {lane}))
    | inr miss ↦ simd_valid_bit known.args.bytes.now {row} {lane} known.eval_tile8-out_valid.result.0
        {tile} miss.2 {glue}
    ] in
  let qo{lane} : ¬ row_over known.args.bytes.now {row} =
    elim post{lane} [
      inl hit ↦ absurd (grind only (hit.0, ovf0, zero-test_bit {lane}))
    | inr miss ↦ simd_no_over known.args.bytes.now {row}
        {tile} miss.1 {glue}
    ] in
"""
        )
    return "".join(parts)


def _simd_unrolled_stores(project: Project, out: _Out) -> str:
    """Eight constant-index lane stores after the chunk validity byte."""
    w = out.width
    nbits = out.bits or 32
    blocks: list[str] = []
    prev_enc = "known.borrow-as_mut_slice-2.new"
    prev_bits, prev_header, prev_buf, prev_vals = "bits", "header", "buf_len", "values"
    for lane in range(8):
        slice_n = 3 + lane
        store_id = out.store if lane == 0 else f"{out.store}-{lane + 1}"
        at_req = (
            f"known.at-{out.store}-requires"
            if lane == 0
            else f"known.at-{out.store}-{lane + 1}-requires"
        )
        stored_arg = _out_lane_value(out, lane)
        if out.bits is None:
            stored_term = f"cond {stored_arg} (nat1 ∷ []) (nat0 ∷ [])"
            out_get = (
                f"  let out_get{lane} : tile_bit known.eval_tile8-out_valid.result.1 {lane} ≡ {stored_arg} =\n"
                f"    grind only (known.out{lane}_bit.is, lane{lane}_lt,\n"
                f"      test_bit-two-pow, bit_and-two-pow, tile_bit) in\n"
            )
        else:
            stored_term = f"little_endian {w} (unsigned {nbits} {stored_arg})"
            out_get = (
                f"  let out_get{lane} : tile_lane known.borrow-eval_tile8.new {lane} ≡ {stored_arg} =\n"
                f"    get_or_of_some known.borrow-eval_tile8.new {lane} {stored_arg} (pos 0) {_out_lane_elem_is(lane)} in\n"
            )
        row = f"(8 * known.loop-chunk.chunk + {lane})"
        payload_hyps = [f"out_get{lane}"] if out.bits is not None else [stored_arg]
        for index, field in enumerate(project.inputs):
            ident = col_ident(index)
            payload_hyps.append(f"{ident}_null_{lane}")
            if field.dtype is DataType.BOOL:
                payload_hyps.append(f"{ident}_val_{lane}")
            else:
                payload_hyps.append(f"{ident}_set{lane}")
                payload_hyps.append(f"{ident}_v{lane}")
        payload_part = ", ".join(payload_hyps)
        at = (
            f"13 + known.vlen.result + {row}"
            if out.bits is None
            else f"13 + known.vlen.result + {row} * {w}"
        )
        blocks.append(
            f"""{out_get}  let store_old{lane} : known.as_mut_slice-{slice_n}.result.old ≡ {prev_enc} =
    known.as_mut_slice-{slice_n}.ensures.before in
  let stored{lane} : known.borrow-{slice_n}.new ≡ {out.put} known.as_mut_slice-{slice_n}.result.old ({at}) {stored_arg} =
    grind only (known.{store_id}.ensures.value) in
  let slice_new{lane} : known.as_mut_slice-{slice_n}.result.new ≡ known.borrow-{slice_n}.new =
    grind only (known.end-value-{slice_n}) in
  let vec_new{lane} : known.borrow-as_mut_slice-{slice_n}.new ≡ known.as_mut_slice-{slice_n}.result.new =
    known.as_mut_slice-{slice_n}.ensures.after in
  let final{lane} : known.borrow-as_mut_slice-{slice_n}.new ≡ {out.put} {prev_enc} ({at}) {stored_arg} =
    grind only (vec_new{lane}, slice_new{lane}, stored{lane}, store_old{lane}) in
  let old_len{lane} : length {prev_enc} ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
    grind only ({prev_buf}, vlen_is) in
  let row_lt{lane} : {row} < known.nrows.result =
    grind only (chunk_lt, nchunks_is, mul8-lt known.loop-chunk.chunk {lane} known.nrows.result) in
  let room{lane} : {at} + {w} ≤ length {prev_enc} =
    simd_store_room {prev_enc} known.nrows.result {row} known.vlen.result vlen_is old_len{lane} row_lt{lane} in
  let payload{lane} : row_bytes known.args.bytes.now {row} ≡ {stored_term} =
    elim post{lane} [
{_payload_elim(project, out, lane, stored_arg, payload_part)}
    ] in
  let step{lane} = simd_put_step {prev_enc} known.args.bytes.now known.nrows.result {row} known.vlen.result {stored_arg}
    vlen_is old_len{lane} {prev_header} {prev_vals} row_lt{lane} payload{lane} room{lane} in
  let next_idx{lane} : 8 * known.loop-chunk.chunk + {lane + 1} ≡ suc {row} =
    suc-row known.loop-chunk.chunk {lane} in
  let buf_len{lane} : length known.borrow-as_mut_slice-{slice_n}.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
    ap (λ xs. length xs) final{lane} ∙ step{lane}.0 in
  let header{lane} : take 13 known.borrow-as_mut_slice-{slice_n}.new ≡ header_bytes known.nrows.result =
    ap (λ xs. take 13 xs) final{lane} ∙ step{lane}.1 in
  let bits{lane} : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-{slice_n}.new)
      ≡ validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk + 8) =
    ap (λ xs. take (vlen known.nrows.result) (drop 13 xs)) final{lane} ∙ step{lane}.2 ∙ {prev_bits} in
  let values{lane} : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-{slice_n}.new
      ≡ values_upto known.args.bytes.now (8 * known.loop-chunk.chunk + {lane + 1})
        ++ replicate ((known.nrows.result - (8 * known.loop-chunk.chunk + {lane + 1})) * {w}) 0 =
    ap (λ xs. drop (13 + vlen known.nrows.result) xs) final{lane} ∙ step{lane}.3 ∙
      sym (ap (λ m. values_upto known.args.bytes.now m ++ replicate ((known.nrows.result - m) * {w}) 0) next_idx{lane}) in
"""
        )
        prev_enc = f"known.borrow-as_mut_slice-{slice_n}.new"
        prev_bits, prev_header, prev_buf, prev_vals = (
            f"bits{lane}",
            f"header{lane}",
            f"buf_len{lane}",
            f"values{lane}",
        )
    return "".join(blocks) + """  let buf_len8 = buf_len7 in
  let header8 = header7 in
  let bits8 = bits7 in
  let values8 = values7 in
"""


def _simd_chunk_preserved(project: Project, out: _Out) -> str:
    """One SIMD chunk: `put_byte` validity plus eight constant-index lane stores."""
    place = _place_lemmas(project)
    load_eqs = _simd_load_eqs(project, indent="  ")
    width = out.width
    store_steps = _simd_unrolled_stores(project, out)
    put_step = _simd_put_step_lemma(out)
    store_room = _simd_store_room_lemma(out)
    zeros = _payload_zero_lemmas(out)
    val_of_null = _e0_val_of_null_lemma(project)
    row_bytes_lem = _simd_row_bytes_lemma(project, out)
    cong_null = _e0_cong_lemma(project, "e0_null")
    cong_val = _e0_cong_lemma(project, "e0_val")
    cong_over = _e0_cong_lemma(project, "e0_over")
    tile_row_lem = _simd_tile_to_row_lemma(project, out)
    valid_bit_lem = _simd_valid_bit_lemma(project)
    no_over_lem = _simd_no_over_lemma(project)
    row_over_lem = _simd_row_over_lemma(project)
    lane_facts = _simd_hoisted_lane_facts(project)
    return f"""bool_dec : (b : Bool) → (b ≡ true) ⊎ (b ≡ false)
bool_dec true = inl refl
bool_dec false = inr refl

{val_of_null}{zeros}{row_bytes_lem}{cong_null}{cong_val}{cong_over}{valid_bit_lem}{no_over_lem}{row_over_lem}{tile_row_lem}pub fill-step-w :
    (out prefix chunk : List ℕ) (rest w : ℕ) →
    (out ≡ prefix ++ replicate (rest + w) 0) →
    (length chunk ≡ w) →
    put_bytes out (length prefix) chunk ≡ prefix ++ chunk ++ replicate rest 0
unfolding put_bytes
fill-step-w out prefix chunk rest w filled wide =
  let front : take (length prefix) out ≡ prefix =
    grind only (filled, take_left prefix (replicate (rest + w) 0)) in
  let tail : drop (length prefix) out ≡ replicate (rest + w) 0 =
    grind only (filled, drop_left prefix (replicate (rest + w) 0)) in
  let zero : ℕ = 0 in
  let after : drop (length prefix + w) out ≡ replicate rest zero =
    grind only (tail, drop-drop w (length prefix) out, drop-replicate w (rest + w) zero) in
  grind only (front, after, wide)

{store_room}{put_step}lane0_lt : 0 < 8
lane0_lt = grind
lane1_lt : 1 < 8
lane1_lt = grind
lane2_lt : 2 < 8
lane2_lt = grind
lane3_lt : 3 < 8
lane3_lt = grind
lane4_lt : 4 < 8
lane4_lt = grind
lane5_lt : 5 < 8
lane5_lt = grind
lane6_lt : 6 < 8
lane6_lt = grind
lane7_lt : 7 < 8
lane7_lt = grind

split_lt : (a b : ℕ) → (a < b) ⊎ (b ≤ a)
split_lt a b = omega

by_lane8 : {{P : ℕ → Type 0}}
    → P 0 → P 1 → P 2 → P 3 → P 4 → P 5 → P 6 → P 7
    → (k : ℕ) → k < 8 → P k
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 zero _ = p0
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc zero) _ = p1
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc zero)) _ = p2
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc (suc zero))) _ = p3
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc (suc (suc zero)))) _ = p4
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc (suc (suc (suc zero))))) _ = p5
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc (suc (suc (suc (suc zero)))))) _ = p6
by_lane8 p0 p1 p2 p3 p4 p5 p6 p7 (suc (suc (suc (suc (suc (suc (suc zero))))))) _ = p7
by_lane8 _ _ _ _ _ _ _ _ (suc (suc (suc (suc (suc (suc (suc (suc _)))))))) hk = grind_qf only (hk)

pub simd_no_overflow_step : (bytes : List ℕ) (chunk : ℕ) →
  no_overflow_before bytes (8 * chunk) →
  (¬ row_over bytes (8 * chunk + 0)) →
  (¬ row_over bytes (8 * chunk + 1)) →
  (¬ row_over bytes (8 * chunk + 2)) →
  (¬ row_over bytes (8 * chunk + 3)) →
  (¬ row_over bytes (8 * chunk + 4)) →
  (¬ row_over bytes (8 * chunk + 5)) →
  (¬ row_over bytes (8 * chunk + 6)) →
  (¬ row_over bytes (8 * chunk + 7)) →
  no_overflow_before bytes (8 * chunk + 8)
unfolding no_overflow_before
simd_no_overflow_step bytes chunk prev q0 q1 q2 q3 q4 q5 q6 q7 =
  λ j hj over.
    let early : (j < 8 * chunk) ⊎ (8 * chunk ≤ j) = split_lt j (8 * chunk) in
    elim early [
      inl before ↦ prev j (grind only (before, hj)) over
    | inr later ↦
        let k : ℕ = j % 8 in
        let hk : k < 8 = grind only (later, hj) in
        let j_is : j ≡ 8 * chunk + k =
          grind only (later, hj, chunk-quot, chunk-rem) in
        let no : ¬ row_over bytes (8 * chunk + k) =
          by_lane8 {{P = λ n. ¬ row_over bytes (8 * chunk + n)}}
            q0 q1 q2 q3 q4 q5 q6 q7 k hk in
        no (grind only (over, j_is))
    ]

get_or_of_some : (l : List ℤ) → (i : ℕ) → (x d : ℤ)
    → (get_elem? l i ≡ some x) → get_or l i d ≡ x
get_or_of_some [] i x d h = grind only (h)
get_or_of_some (a ∷ xs) zero x d h = grind only (h)
get_or_of_some (a ∷ xs) (suc i) x d h = get_or_of_some xs i x d h

abbrev set8 : List ℤ → ℤ → ℤ → ℤ → ℤ → ℤ → ℤ → ℤ → ℤ → List ℤ
set8 l v0 v1 v2 v3 v4 v5 v6 v7 =
    set (set (set (set (set (set (set (set l 0 v0) 1 v1) 2 v2) 3 v3) 4 v4) 5 v5) 6 v6) 7 v7

set8_0 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 0 d ≡ v0
set8_0 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_1 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 1 d ≡ v1
set8_1 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_2 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 2 d ≡ v2
set8_2 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_3 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 3 d ≡ v3
set8_3 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_4 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 4 d ≡ v4
set8_4 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_5 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 5 d ≡ v5
set8_5 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_6 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 6 d ≡ v6
set8_6 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)
set8_7 : (l : List ℤ) → (v0 v1 v2 v3 v4 v5 v6 v7 d : ℤ) → (length l ≡ 8)
    → get_or (set8 l v0 v1 v2 v3 v4 v5 v6 v7) 7 d ≡ v7
set8_7 l v0 v1 v2 v3 v4 v5 v6 v7 d hl = grind only (get_or-set-ne, get_or-set_same, length-set, hl)

pub bit_set_test : (x k : ℕ) → not (eqb (bit_and x (2 ^ k)) 0) ≡ test_bit x k
bit_set_test x k = grind only (bit_and-two-pow k x)

pub get_or-with_bit-ne : (xs : List ℕ) (row i : ℕ) → i ≢ row / 8 →
  get_or (with_bit xs row) i 0 ≡ get_or xs i 0
unfolding with_bit
get_or-with_bit-ne xs row i h =
  get_or-set-ne xs (row / 8) i (bit_or (get_or xs (row / 8) 0) (2 ^ (row % 8))) 0 (λ e. h (sym e))

pub get_or-replicate-zero : (n i : ℕ) → get_or (replicate n zero) i zero ≡ zero
unfolding replicate
get_or-replicate-zero zero i = refl
get_or-replicate-zero (suc n) zero = refl
get_or-replicate-zero (suc n) (suc i) = get_or-replicate-zero n i

pub validity_fresh : (bytes : List ℕ) (n i : ℕ) → n ≤ 8 * i → get_or (validity_upto bytes n) i 0 ≡ 0
unfolding validity_upto with_bit
validity_fresh bytes zero i h =
  get_or-replicate-zero (vlen (nrows_of bytes)) i
validity_fresh bytes (suc n) i h =
  let prev : get_or (validity_upto bytes n) i 0 ≡ 0 =
    validity_fresh bytes n i (grind only (h)) in
  grind only (prev, h, get_or-set-ne, get_or-with_bit-ne)

pub take_drop_set13 : (xs : List ℕ) (chunk m vlen : ℕ) →
  chunk < vlen → take vlen (drop 13 (set xs (13 + chunk) m)) ≡ set (take vlen (drop 13 xs)) chunk m
take_drop_set13 xs chunk m vlen inside = grind only (drop-set-add, take-set)

pub with_bit-chunk-get : (xs : List ℕ) (chunk k : ℕ) → k < 8 → chunk < length xs →
  get_or (with_bit xs (8 * chunk + k)) chunk 0 ≡ bit_or (get_or xs chunk 0) (2 ^ k)
unfolding with_bit
with_bit-chunk-get xs chunk k hk inside =
  grind only (chunk-quot chunk k hk, chunk-rem chunk k hk, get_or-set_same xs chunk (bit_or (get_or xs chunk 0) (2 ^ k)) 0 inside)

pub with_bit-chunk-other : (xs : List ℕ) (chunk k i : ℕ) → k < 8 → i ≢ chunk →
  get_or (with_bit xs (8 * chunk + k)) i 0 ≡ get_or xs i 0
unfolding with_bit
with_bit-chunk-other xs chunk k i hk diff =
  grind only (chunk-quot chunk k hk, chunk-rem chunk k hk, get_or-set-ne, get_or-with_bit-ne, diff)

pub validity_succ_chunk : (bytes : List ℕ) (chunk k : ℕ) → k < 8 →
  chunk < vlen (nrows_of bytes) →
  get_or (validity_upto bytes (suc (8 * chunk + k))) chunk 0
    ≡ cond (row_null bytes (8 * chunk + k))
        (get_or (validity_upto bytes (8 * chunk + k)) chunk 0)
        (bit_or (get_or (validity_upto bytes (8 * chunk + k)) chunk 0) (2 ^ k))
unfolding validity_upto
validity_succ_chunk bytes chunk k hk inside =
  let kept : length (validity_upto bytes (8 * chunk + k)) ≡ vlen (nrows_of bytes) =
    bits-length bytes (8 * chunk + k) in
  grind only (with_bit-chunk-get (validity_upto bytes (8 * chunk + k)) chunk k hk (grind only (inside, kept)), chunk-quot, chunk-rem)

pub validity_succ_other : (bytes : List ℕ) (chunk k i : ℕ) → k < 8 → i ≢ chunk →
  get_or (validity_upto bytes (suc (8 * chunk + k))) i 0
    ≡ get_or (validity_upto bytes (8 * chunk + k)) i 0
unfolding validity_upto
validity_succ_other bytes chunk k i hk diff =
  grind only (with_bit-chunk-other (validity_upto bytes (8 * chunk + k)) chunk k i hk diff, chunk-quot, chunk-rem)

pub validity_tile_other : (bytes : List ℕ) (chunk i : ℕ) → i ≢ chunk →
  get_or (validity_upto bytes (8 * chunk + 8)) i 0 ≡ get_or (validity_upto bytes (8 * chunk)) i 0
validity_tile_other bytes chunk i off =
  let n : ℕ = 8 * chunk in
  let s0 : get_or (validity_upto bytes (suc (n + 0))) i 0 ≡ get_or (validity_upto bytes (n + 0)) i 0 =
    validity_succ_other bytes chunk 0 i (grind) off in
  let u0 : suc (n + 0) ≡ n + 1 = grind in
  let t0 : get_or (validity_upto bytes (n + 1)) i 0 ≡ get_or (validity_upto bytes (n + 0)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u0) ∙ s0 in
  let s1 : get_or (validity_upto bytes (suc (n + 1))) i 0 ≡ get_or (validity_upto bytes (n + 1)) i 0 =
    validity_succ_other bytes chunk 1 i (grind) off in
  let u1 : suc (n + 1) ≡ n + 2 = grind in
  let t1 : get_or (validity_upto bytes (n + 2)) i 0 ≡ get_or (validity_upto bytes (n + 1)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u1) ∙ s1 in
  let s2 : get_or (validity_upto bytes (suc (n + 2))) i 0 ≡ get_or (validity_upto bytes (n + 2)) i 0 =
    validity_succ_other bytes chunk 2 i (grind) off in
  let u2 : suc (n + 2) ≡ n + 3 = grind in
  let t2 : get_or (validity_upto bytes (n + 3)) i 0 ≡ get_or (validity_upto bytes (n + 2)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u2) ∙ s2 in
  let s3 : get_or (validity_upto bytes (suc (n + 3))) i 0 ≡ get_or (validity_upto bytes (n + 3)) i 0 =
    validity_succ_other bytes chunk 3 i (grind) off in
  let u3 : suc (n + 3) ≡ n + 4 = grind in
  let t3 : get_or (validity_upto bytes (n + 4)) i 0 ≡ get_or (validity_upto bytes (n + 3)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u3) ∙ s3 in
  let s4 : get_or (validity_upto bytes (suc (n + 4))) i 0 ≡ get_or (validity_upto bytes (n + 4)) i 0 =
    validity_succ_other bytes chunk 4 i (grind) off in
  let u4 : suc (n + 4) ≡ n + 5 = grind in
  let t4 : get_or (validity_upto bytes (n + 5)) i 0 ≡ get_or (validity_upto bytes (n + 4)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u4) ∙ s4 in
  let s5 : get_or (validity_upto bytes (suc (n + 5))) i 0 ≡ get_or (validity_upto bytes (n + 5)) i 0 =
    validity_succ_other bytes chunk 5 i (grind) off in
  let u5 : suc (n + 5) ≡ n + 6 = grind in
  let t5 : get_or (validity_upto bytes (n + 6)) i 0 ≡ get_or (validity_upto bytes (n + 5)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u5) ∙ s5 in
  let s6 : get_or (validity_upto bytes (suc (n + 6))) i 0 ≡ get_or (validity_upto bytes (n + 6)) i 0 =
    validity_succ_other bytes chunk 6 i (grind) off in
  let u6 : suc (n + 6) ≡ n + 7 = grind in
  let t6 : get_or (validity_upto bytes (n + 7)) i 0 ≡ get_or (validity_upto bytes (n + 6)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u6) ∙ s6 in
  let s7 : get_or (validity_upto bytes (suc (n + 7))) i 0 ≡ get_or (validity_upto bytes (n + 7)) i 0 =
    validity_succ_other bytes chunk 7 i (grind) off in
  let u7 : suc (n + 7) ≡ n + 8 = grind in
  let t7 : get_or (validity_upto bytes (n + 8)) i 0 ≡ get_or (validity_upto bytes (n + 7)) i 0 =
    sym (ap (λ m. get_or (validity_upto bytes m) i 0) u7) ∙ s7 in
  let n0 : n + 0 ≡ n = grind in
  t7 ∙ t6 ∙ t5 ∙ t4 ∙ t3 ∙ t2 ∙ t1 ∙ t0 ∙ ap (λ m. get_or (validity_upto bytes m) i 0) n0

pub pow_lt_256 : (k : ℕ) → k < 8 → 2 ^ k < 256
pow_lt_256 k hk = grind

pub get_or-oob : (xs : List ℕ) (i : ℕ) → ¬ (i < length xs) → get_or xs i 0 ≡ 0
get_or-oob [] i h = refl
get_or-oob (x ∷ xs) zero h = absurd (h grind)
get_or-oob (x ∷ xs) (suc i) h =
  get_or-oob xs i (λ lt. h grind)

pub get_or-set-oob : (xs : List ℕ) (j i v : ℕ) → ¬ (i < length xs) → get_or (set xs j v) i 0 ≡ 0
unfolding set
get_or-set-oob [] j i v h = refl
get_or-set-oob (x ∷ xs) j zero v h = absurd (h grind)
get_or-set-oob (x ∷ xs) zero (suc i) v h =
  get_or-oob xs i (λ lt. h grind)
get_or-set-oob (x ∷ xs) (suc j) (suc i) v h =
  get_or-set-oob xs j i v (λ lt. h grind)

pub get_or-with_bit-same : (xs : List ℕ) (row : ℕ) →
  row / 8 < length xs →
  get_or (with_bit xs row) (row / 8) 0 ≡ bit_or (get_or xs (row / 8) 0) (2 ^ (row % 8))
unfolding with_bit
get_or-with_bit-same xs row inside =
  get_or-set_same xs (row / 8) (bit_or (get_or xs (row / 8) 0) (2 ^ (row % 8))) 0 inside

pub validity_byte_lt : (bytes : List ℕ) (m i : ℕ) → get_or (validity_upto bytes m) i 0 < 256
unfolding validity_upto with_bit
validity_byte_lt bytes zero i =
  grind only (get_or-replicate-zero (vlen (nrows_of bytes)) i)
validity_byte_lt bytes (suc m) i =
  let prev : get_or (validity_upto bytes m) i 0 < 256 =
    validity_byte_lt bytes m i in
  let kept : length (validity_upto bytes m) ≡ vlen (nrows_of bytes) =
    bits-length bytes m in
  let at_byte : (i ≡ m / 8) ⊎ (i ≢ m / 8) = grind in
  let is_null : (row_null bytes m ≡ true) ⊎ (row_null bytes m ≡ false) = grind in
  elim at_byte [
    inl same ↦
      elim is_null [
        inl n ↦ grind only (prev, n)
      | inr v ↦
          let inside : (i < length (validity_upto bytes m)) ⊎ ¬ (i < length (validity_upto bytes m)) = grind in
          elim inside [
            inl fits ↦
              let k8 : m % 8 < 8 = grind in
              let grew : bit_or (get_or (validity_upto bytes m) i 0) (2 ^ (m % 8)) < 256 =
                bit_or-lt-two-pow 8 (get_or (validity_upto bytes m) i 0) (2 ^ (m % 8)) prev (pow_lt_256 (m % 8) k8) in
              grind only (prev, v, same, grew, get_or-with_bit-same, kept, fits, k8)
            | inr miss ↦ grind only (prev, v, same, miss, kept, get_or-set-oob, get_or-oob)
          ]
      ]
    | inr off ↦ grind only (prev, off, get_or-with_bit-ne)
  ]

pub validity_bit_upto :
  (bytes : List ℕ) (chunk k j : ℕ) →
  j < 8 → k ≤ 8 → chunk < vlen (nrows_of bytes) →
  test_bit (get_or (validity_upto bytes (8 * chunk + k)) chunk 0) j ≡
    cond (ltb j k) (cond (row_null bytes (8 * chunk + j)) false true) false
unfolding validity_upto with_bit
validity_bit_upto bytes chunk zero j hj hk inside =
  let n0 : 8 * chunk + 0 ≡ 8 * chunk = grind in
  let fresh : get_or (validity_upto bytes (8 * chunk)) chunk 0 ≡ 0 =
    validity_fresh bytes (8 * chunk) chunk (grind) in
  grind only (fresh, n0, zero-test_bit j, hj)
validity_bit_upto bytes chunk (suc k) j hj hk inside =
  let k8 : k < 8 = grind only (hk) in
  let prev : test_bit (get_or (validity_upto bytes (8 * chunk + k)) chunk 0) j ≡
      cond (ltb j k) (cond (row_null bytes (8 * chunk + j)) false true) false =
    validity_bit_upto bytes chunk k j hj (grind only (hk)) inside in
  let step : get_or (validity_upto bytes (suc (8 * chunk + k))) chunk 0
      ≡ cond (row_null bytes (8 * chunk + k))
          (get_or (validity_upto bytes (8 * chunk + k)) chunk 0)
          (bit_or (get_or (validity_upto bytes (8 * chunk + k)) chunk 0) (2 ^ k)) =
    validity_succ_chunk bytes chunk k k8 inside in
  let lifted : suc (8 * chunk + k) ≡ 8 * chunk + suc k = suc-add (8 * chunk) k in
  grind only (prev, step, lifted, hj, k8, test_bit-bit_or, test_bit-two-pow, zero-test_bit)

pub validity_tile_get : (bytes : List ℕ) (chunk mask : ℕ) →
  mask < 256 →
  chunk < vlen (nrows_of bytes) →
  ((k : ℕ) → k < 8 → test_bit mask k ≡ cond (row_null bytes (8 * chunk + k)) false true) →
  get_or (validity_upto bytes (8 * chunk + 8)) chunk 0 ≡ mask
validity_tile_get bytes chunk mask hmask inside bits =
  let acc_lt : get_or (validity_upto bytes (8 * chunk + 8)) chunk 0 < 256 =
    validity_byte_lt bytes (8 * chunk + 8) chunk in
  let digits : (k : ℕ) → k < 8 →
      test_bit (get_or (validity_upto bytes (8 * chunk + 8)) chunk 0) k ≡ test_bit mask k =
    λ k hk.
      let up : test_bit (get_or (validity_upto bytes (8 * chunk + 8)) chunk 0) k ≡
          cond (ltb k 8) (cond (row_null bytes (8 * chunk + k)) false true) false =
        validity_bit_upto bytes chunk 8 k hk (grind) inside in
      grind only (up, bits k hk, hk) in
  eq_of_test_bit-eq_of_lt 8 (get_or (validity_upto bytes (8 * chunk + 8)) chunk 0) mask acc_lt hmask digits

pub run_batch-loop-chunk-preserved {{𝓁}} : run_batch-loop-chunk-preserved-goal {{𝓁}}
unfolding put_byte tile_bit tile_lane with_bit bit_set byte_at
run_batch-loop-chunk-preserved known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
{place}  let bound : 8 * known.loop-chunk.chunk + 0 ≤ known.nrows.result =
    grind only (known.loop-chunk.invariant) in
  let nchunks_is : known.nchunks.result ≡ known.nrows.result / 8 =
    grind only (known.nchunks.is) in
  let chunk_lt : known.loop-chunk.chunk < known.nchunks.result =
    grind only (known.loop-chunk-test.is) in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result =
    grind only (known.vlen.is) in
{load_eqs}
  let slice_old : known.as_mut_slice-2.result.old ≡ known.loop-chunk.encoded =
    known.as_mut_slice-2.ensures.before in
  let written : known.borrow-2.new ≡ put_byte known.as_mut_slice-2.result.old (13 + known.loop-chunk.chunk) known.eval_tile8-out_valid.result.0 =
    grind only (known.put_byte.ensures.value) in
  let vec_new : known.borrow-as_mut_slice-2.new ≡ known.as_mut_slice-2.result.new =
    known.as_mut_slice-2.ensures.after in
  let slice_new : known.as_mut_slice-2.result.new ≡ known.borrow-2.new =
    grind only (known.end-value-2) in
  let final : known.borrow-as_mut_slice-2.new ≡ put_byte known.loop-chunk.encoded (13 + known.loop-chunk.chunk) known.eval_tile8-out_valid.result.0 =
    grind only (vec_new, slice_new, written, slice_old) in
  let old_len : length known.loop-chunk.encoded ≡ 13 + vlen known.nrows.result + known.nrows.result * {width} =
    grind only (known.loop-chunk.invariant) in
  let buf_len : length known.borrow-as_mut_slice-2.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {width} =
    grind only (final, old_len, length-set) in
  let header : take 13 known.borrow-as_mut_slice-2.new ≡ header_bytes known.nrows.result =
    grind only (final, known.loop-chunk.invariant, take-set_of_le, chunk_lt, nchunks_is, vlen_is) in
  let values : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-2.new
      ≡ values_upto known.args.bytes.now (8 * known.loop-chunk.chunk + 0)
        ++ replicate ((known.nrows.result - (8 * known.loop-chunk.chunk + 0)) * {width}) 0 =
    grind only (final, known.loop-chunk.invariant, vlen_is, drop-set_of_lt, chunk_lt, nchunks_is) in
  let formed : well_formed known.args.bytes.now ≡ true =
    grind_qf only (known.loop-chunk.invariant) in
  let ovf0 : {_simd_ovf_result(out)} ≡ 0 =
    grind only (known.if-out_ovf-ne0.is) in
  let chunk_vlen : known.loop-chunk.chunk < vlen known.nrows.result =
    grind only (chunk_lt, nchunks_is, vlen_is) in
  let moved : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-2.new)
      ≡ set (take (vlen known.nrows.result) (drop 13 known.loop-chunk.encoded)) known.loop-chunk.chunk known.eval_tile8-out_valid.result.0 =
    grind only (final, take_drop_set13, chunk_vlen, vlen_is) in
  let prev : take (vlen known.nrows.result) (drop 13 known.loop-chunk.encoded)
      ≡ validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk) =
    grind only (known.loop-chunk.invariant) in
  let written_bits : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-2.new)
      ≡ set (validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk)) known.loop-chunk.chunk known.eval_tile8-out_valid.result.0 =
    grind only (moved, prev) in
{_bool_digit_lets(project, '  ')}{lane_facts}  let valid_bits : (k : ℕ) → k < 8 →
      test_bit known.eval_tile8-out_valid.result.0 k
        ≡ cond (row_null known.args.bytes.now (8 * known.loop-chunk.chunk + k)) false true =
    by_lane8 {{P = λ n. test_bit known.eval_tile8-out_valid.result.0 n
        ≡ cond (row_null known.args.bytes.now (8 * known.loop-chunk.chunk + n)) false true}}
      vb0 vb1 vb2 vb3 vb4 vb5 vb6 vb7 in
  let mask_lt : known.eval_tile8-out_valid.result.0 < 256 =
    grind only (known.eval_tile8-out_valid.range-field-0) in
  let lhs : List ℕ = set (validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk)) known.loop-chunk.chunk known.eval_tile8-out_valid.result.0 in
  let rhs : List ℕ = validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk + 8) in
  let lhs_len : length lhs ≡ vlen (nrows_of known.args.bytes.now) =
    grind only (bits-length known.args.bytes.now (8 * known.loop-chunk.chunk), length-set, counted) in
  let rhs_len : length rhs ≡ vlen (nrows_of known.args.bytes.now) =
    grind only (bits-length known.args.bytes.now (8 * known.loop-chunk.chunk + 8), counted) in
  let same_get : (i : ℕ) → i < length lhs → get_or lhs i 0 ≡ get_or rhs i 0 =
    λ i hi.
      let cases : (i ≡ known.loop-chunk.chunk) ⊎ (i ≢ known.loop-chunk.chunk) = grind only (i, known.loop-chunk.chunk) in
      elim cases [
        inl at ↦
          let left : get_or lhs i 0 ≡ known.eval_tile8-out_valid.result.0 =
            grind only (at, get_or-set_same, lhs_len, chunk_vlen, counted, bits-length, hi) in
          let right : get_or rhs i 0 ≡ known.eval_tile8-out_valid.result.0 =
            grind only (
              at,
              validity_tile_get known.args.bytes.now known.loop-chunk.chunk known.eval_tile8-out_valid.result.0
                mask_lt (grind only (chunk_vlen, counted, vlen_is)) valid_bits
            ) in
          left ∙ sym right
      | inr off ↦
          let left : get_or lhs i 0 ≡ get_or (validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk)) i 0 =
            get_or-set-ne (validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk)) known.loop-chunk.chunk i known.eval_tile8-out_valid.result.0 0 (λ e. off (sym e)) in
          let right : get_or rhs i 0 ≡ get_or (validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk)) i 0 =
            validity_tile_other known.args.bytes.now known.loop-chunk.chunk i off in
          left ∙ sym right
      ] in
  let tile_bits : lhs ≡ rhs =
    ext_get_or 0 lhs rhs (lhs_len ∙ sym rhs_len) same_get in
  let bits : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-2.new)
      ≡ validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk + 8) =
    written_bits ∙ tile_bits in
  let quiet : no_overflow_before known.args.bytes.now (8 * known.loop-chunk.chunk + 8) =
    simd_no_overflow_step known.args.bytes.now known.loop-chunk.chunk
      known.loop-chunk.invariant.6 qo0 qo1 qo2 qo3 qo4 qo5 qo6 qo7 in
{store_steps}  let next_chunk : (known.loop-chunk.chunk + 1) % address_space known.target ≡ suc known.loop-chunk.chunk =
    grind only (known.wide_words.address_space, known.loop-chunk-test.is, known.nchunks.is, known.nrows.range) in
  let eight : 8 * known.loop-chunk.chunk + 8 ≡ 8 * suc known.loop-chunk.chunk =
    add8-mul known.loop-chunk.chunk in
  let eight_mod : 8 * known.loop-chunk.chunk + 8 ≡ 8 * ((known.loop-chunk.chunk + 1) % address_space known.target) =
    eight ∙ ap (λ n. 8 * n) (sym next_chunk) in
  let next_bound : 8 * ((known.loop-chunk.chunk + 1) % address_space known.target) ≤ known.nrows.result =
    grind only (eight_mod, chunk_lt, nchunks_is, mul8-le, known.loop-chunk.invariant) in
  let bits_next : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-10.new)
      ≡ validity_upto known.args.bytes.now (8 * ((known.loop-chunk.chunk + 1) % address_space known.target)) =
    bits8 ∙ ap (λ m. validity_upto known.args.bytes.now m) eight_mod in
  let values_next : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-10.new
      ≡ values_upto known.args.bytes.now (8 * ((known.loop-chunk.chunk + 1) % address_space known.target))
        ++ replicate ((known.nrows.result - (8 * ((known.loop-chunk.chunk + 1) % address_space known.target))) * {width}) 0 =
    values8 ∙ ap (λ m. values_upto known.args.bytes.now m ++ replicate ((known.nrows.result - m) * {width}) 0) eight_mod in
  let quiet_next : no_overflow_before known.args.bytes.now (8 * ((known.loop-chunk.chunk + 1) % address_space known.target)) =
    no_overflow_shift known.args.bytes.now (8 * known.loop-chunk.chunk + 8)
      (8 * ((known.loop-chunk.chunk + 1) % address_space known.target)) eight_mod quiet in
  (next_bound, buf_len8, header8, bits_next, values_next, formed, quiet_next)

"""


def _simd_picked_lane() -> str:
    """Nested `if i == k` crate, constant-index `out0`..`out7`."""
    inner = "known.out7.result"
    for lane in range(6, -1, -1):
        ident = "known.if-i-eq0" if lane == 0 else f"w{lane}.if-i-eq{lane}"
        inner = f"""elim {ident}.branch [
        inl _ ↦ known.out{lane}.result
      | inr w{lane + 1} ↦ {inner}
      ]"""
    return f"  let lane : ℤ =\n      {inner} in\n"


def _simd_store_preserved(project: Project, out: _Out) -> str:
    """One SIMD lane store: values_upto steps; validity already written for the chunk."""
    glue = _simd_lane_glue(project, k="known.loop-i.i", hk="i_lt")
    payload_hyps = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        payload_hyps.append(f"{ident}_null_k")
        if field.dtype is DataType.BOOL:
            payload_hyps.append(f"{ident}_val_k")
        else:
            payload_hyps.extend(f"{ident}_v{lane}" for lane in range(8))
    payload_part = ", ".join(payload_hyps) if payload_hyps else "refl"
    place = _place_lemmas(project)
    w = out.width
    bits = out.bits or 32
    if out.bits is None:
        stored_term = "cond known.out_val.result (1 ∷ []) (0 ∷ [])"
        out_snaps = "known.out_val.result"
        picked = "  let lane = known.out_val.result in\n"
        stored_arg = "known.out_val.result"
        store_hyps = f"known.{out.store}.ensures.value"
    else:
        stored_term = f"little_endian {w} (unsigned {bits} lane)"
        out_snaps = (
            "known.out0.result, known.out1.result, known.out2.result, "
            "known.out3.result, known.out4.result, known.out5.result, "
            "known.out6.result, known.out7.result, known.if-i-eq0"
        )
        picked = _simd_picked_lane()
        stored_arg = "lane"
        store_hyps = f"known.{out.store}.ensures.value, known.if-i-eq0, lane"
    col_unfold = " ".join(
        f"c{i}_null c{i}_val" for i in range(len(project.inputs))
    )
    return f"""pub run_batch-loop-i-preserved {{𝓁}} : run_batch-loop-i-preserved-goal {{𝓁}}
unfolding {out.put} row_bytes values_upto eval_tile8_post tile_bit tile_lane e0_null e0_val e0_over put_bytes {col_unfold} i32_at i64_at
run_batch-loop-i-preserved known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
{place}  let nchunks_is : known.nchunks.result ≡ known.nrows.result / 8 =
    grind only (known.nchunks.is) in
  let chunk_lt : known.loop-chunk.chunk < known.nchunks.result =
    grind only (known.loop-chunk-test.is) in
  let i_lt : known.loop-i.i < 8 =
    grind only (known.loop-i-test.is) in
  let row_from_i : known.row.result ≡ 8 * known.loop-chunk.chunk + known.loop-i.i =
    grind only (known.row.is) in
  let row_lt : known.row.result < known.nrows.result =
    grind only (row_from_i, chunk_lt, nchunks_is, known.loop-i-test.is, mul8-lt known.loop-chunk.chunk known.loop-i.i known.nrows.result) in
  let i_succ : (known.loop-i.i + 1) % address_space known.target ≡ suc known.loop-i.i =
    grind only (known.wide_words.address_space, known.nrows.range, known.loop-i-test.is, known.ranges-loop-i.i) in
  let add_suc : suc (8 * known.loop-chunk.chunk + known.loop-i.i) ≡ 8 * known.loop-chunk.chunk + suc known.loop-i.i =
    suc-add (8 * known.loop-chunk.chunk) known.loop-i.i in
  let next_row : 8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target) ≡ suc (8 * known.loop-chunk.chunk + known.loop-i.i) =
    grind only (i_succ, add_suc) in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result =
    grind only (known.vlen.is) in
  let store_old : known.as_mut_slice-3.result.old ≡ known.loop-i.encoded =
    known.as_mut_slice-3.ensures.before in
{picked}  let stored : known.borrow-3.new ≡ {out.put} known.as_mut_slice-3.result.old (13 + known.vlen.result + known.row.result * {w}) {stored_arg} =
    grind only ({store_hyps}) in
  let slice_new : known.as_mut_slice-3.result.new ≡ known.borrow-3.new =
    grind only (known.end-value-3) in
  let vec_new : known.borrow-as_mut_slice-3.new ≡ known.as_mut_slice-3.result.new =
    known.as_mut_slice-3.ensures.after in
  let final : known.borrow-as_mut_slice-3.new ≡ {out.put} known.loop-i.encoded (13 + known.vlen.result + known.row.result * {w}) {stored_arg} =
    grind only (vec_new, slice_new, stored, store_old) in
  let old_len : length known.loop-i.encoded ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
    grind only (known.loop-i.invariant) in
  let stored_len : length {{A = ℕ}} ({stored_term}) ≡ {w} =
    grind in
  let room : 13 + known.vlen.result + known.row.result * {w} + {w} ≤ length known.loop-i.encoded =
    grind only (old_len, vlen_is, row_lt, known.loop-i.invariant, known.at-{out.store}-requires) in
  let room_put : 13 + known.vlen.result + known.row.result * {w} + length ({stored_term}) ≤ length known.loop-i.encoded =
    grind only (room, stored_len) in
  let buf_len : length known.borrow-as_mut_slice-3.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
    grind only (final, old_len, stored_len, room_put, put-length known.loop-i.encoded ({stored_term}) (13 + known.vlen.result + known.row.result * {w}) room_put) in
  let header : take 13 known.borrow-as_mut_slice-3.new ≡ header_bytes known.nrows.result =
    grind only (final, known.loop-i.invariant, stored_len, take-put-after known.loop-i.encoded ({stored_term}) 13 (13 + known.vlen.result + known.row.result * {w}) (grind) (grind only (old_len, vlen_is, row_lt))) in
  let drop_room : 13 + (known.vlen.result + known.row.result * {w}) + length ({stored_term}) ≤ length known.loop-i.encoded =
    grind only (room_put) in
  let bits : take (vlen known.nrows.result) (drop 13 known.borrow-as_mut_slice-3.new)
      ≡ validity_upto known.args.bytes.now (8 * known.loop-chunk.chunk + 8) =
    grind only (
      final, known.loop-i.invariant, stored_len, vlen_is, buf_len, old_len, row_lt,
      drop-put-after known.loop-i.encoded ({stored_term}) 13 (known.vlen.result + known.row.result * {w}) drop_room,
      take-put-after (drop 13 known.loop-i.encoded) ({stored_term}) (vlen known.nrows.result) (known.vlen.result + known.row.result * {w})
        (grind only (vlen_is)) (grind only (old_len, vlen_is, row_lt, stored_len))
    ) in
  let ovf0 : {_simd_ovf_result(out)} ≡ 0 =
    grind only (known.if-out_ovf-ne0.is) in
  let post = known.eval_tile8-out_valid.ensures.value known.loop-i.i i_lt in
{_bool_digit_lets(project, '      ')}{glue}  let payload : row_bytes known.args.bytes.now known.row.result ≡ {stored_term} =
    elim post [
      inl hit ↦ absurd (grind only (hit.0, ovf0, zero-test_bit known.loop-i.i))
    | inr miss ↦ grind only (
        miss.2, miss.3, {payload_part}, row_from_i, i_lt,
        {out_snaps}, known.borrow-eval_tile8.new,
        known.ranges-out_val, known.ranges-returned-out_vals
      )
    ] in
  let prefix : length (values_upto known.args.bytes.now known.row.result) ≡ known.row.result * {w} =
    values-length known.args.bytes.now known.row.result in
  let wide : length (row_bytes known.args.bytes.now known.row.result) ≡ {w} =
    row-width known.args.bytes.now known.row.result in
  let kept_vals : drop (13 + vlen known.nrows.result) known.loop-i.encoded
      ≡ values_upto known.args.bytes.now known.row.result ++ replicate ((known.nrows.result - known.row.result) * {w}) 0 =
    grind only (known.loop-i.invariant, vlen_is, row_from_i) in
  let room_fill : (known.nrows.result - known.row.result) * {w} ≡ ((known.nrows.result - known.row.result - 1) * {w}) + {w} =
    grind only (row_lt, known.loop-i.invariant) in
  let filled_rest : drop (13 + vlen known.nrows.result) known.loop-i.encoded
      ≡ values_upto known.args.bytes.now known.row.result ++ replicate (((known.nrows.result - known.row.result - 1) * {w}) + {w}) 0 =
    grind only (kept_vals, room_fill) in
  let stepped : put_bytes (drop (13 + vlen known.nrows.result) known.loop-i.encoded) (known.row.result * {w}) (row_bytes known.args.bytes.now known.row.result)
      ≡ values_upto known.args.bytes.now known.row.result ++ row_bytes known.args.bytes.now known.row.result ++ replicate ((known.nrows.result - known.row.result - 1) * {w}) 0 =
    grind only (
      fill-step (drop (13 + vlen known.nrows.result) known.loop-i.encoded) (values_upto known.args.bytes.now known.row.result) (row_bytes known.args.bytes.now known.row.result) ((known.nrows.result - known.row.result - 1) * {w}) filled_rest wide
    ) in
  let vals_stored : drop (13 + vlen known.nrows.result) known.borrow-as_mut_slice-3.new
      ≡ values_upto known.args.bytes.now (8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target))
        ++ replicate ((known.nrows.result - (8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target))) * {w}) 0 =
    grind only (
      final, stepped, payload, vlen_is, next_row, row_from_i, stored_len, old_len, row_lt, wide,
      drop-drop (vlen known.nrows.result) 13 known.borrow-as_mut_slice-3.new,
      drop-drop (vlen known.nrows.result) 13 known.loop-i.encoded,
      drop-put-after known.loop-i.encoded (row_bytes known.args.bytes.now known.row.result) 13 (known.vlen.result + known.row.result * {w})
        (grind only (old_len, vlen_is, row_lt, wide, payload)),
      drop-put-after (drop 13 known.loop-i.encoded) (row_bytes known.args.bytes.now known.row.result) (vlen known.nrows.result) (known.row.result * {w})
        (grind only (old_len, vlen_is, row_lt, wide, payload))
    ) in
  let next_bound : 8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target) ≤ known.nrows.result =
    grind only (next_row, row_lt, i_lt, chunk_lt, nchunks_is, known.loop-i.invariant) in
  let formed_next : well_formed known.args.bytes.now ≡ true =
    grind_qf only (known.loop-i.invariant) in
  let quiet_next : no_overflow_before known.args.bytes.now (8 * known.loop-chunk.chunk + 8) =
    known.loop-i.invariant.6 in
  (next_bound, buf_len, header, bits, vals_stored, formed_next, quiet_next)

"""


def _simd_overflow_return(project: Project) -> str:
    """`out_ovf != 0` means some lane overflows; return `overflow_encoding`."""
    out = _out(project)
    ovf = _simd_ovf_result(out)
    ovf_range = _simd_ovf_range(out)
    place = _place_lemmas(project)
    glue = _simd_lane_glue(project, include_loads=True)
    glue_hyps = _simd_glue_hyps(project)
    place_hyps = ", ".join(f"{col_ident(i)}_place" for i in range(len(project.inputs)))
    col_unfold = " ".join(
        f"c{i}_null c{i}_val" for i in range(len(project.inputs))
    )
    return f"""ne0_bit : (x : ℕ) → x < 256 → ¬ (x ≡ 0) → (k : ℕ) × (k < 8) × (test_bit x k ≡ true)
unfolding test_bit
ne0_bit x hx h0 =
  let b0 : (test_bit x 0 ≡ true) ⊎ (test_bit x 0 ≡ false) = grind in
  elim b0 [
    inl t ↦ (zero, grind, t)
  | inr f0 ↦
    let b1 : (test_bit x 1 ≡ true) ⊎ (test_bit x 1 ≡ false) = grind in
    elim b1 [
      inl t ↦ (suc zero, grind, t)
    | inr f1 ↦
      let b2 : (test_bit x 2 ≡ true) ⊎ (test_bit x 2 ≡ false) = grind in
      elim b2 [
        inl t ↦ (suc (suc zero), grind, t)
      | inr f2 ↦
        let b3 : (test_bit x 3 ≡ true) ⊎ (test_bit x 3 ≡ false) = grind in
        elim b3 [
          inl t ↦ (suc (suc (suc zero)), grind, t)
        | inr f3 ↦
          let b4 : (test_bit x 4 ≡ true) ⊎ (test_bit x 4 ≡ false) = grind in
          elim b4 [
            inl t ↦ (suc (suc (suc (suc zero))), grind, t)
          | inr f4 ↦
            let b5 : (test_bit x 5 ≡ true) ⊎ (test_bit x 5 ≡ false) = grind in
            elim b5 [
              inl t ↦ (suc (suc (suc (suc (suc zero)))), grind, t)
            | inr f5 ↦
              let b6 : (test_bit x 6 ≡ true) ⊎ (test_bit x 6 ≡ false) = grind in
              elim b6 [
                inl t ↦ (suc (suc (suc (suc (suc (suc zero))))), grind, t)
              | inr f6 ↦
                let b7 : (test_bit x 7 ≡ true) ⊎ (test_bit x 7 ≡ false) = grind in
                elim b7 [
                  inl t ↦ (suc (suc (suc (suc (suc (suc (suc zero)))))), grind, t)
                | inr f7 ↦
                  let z : x ≡ 0 =
                    grind only (hx, h0, f0, f1, f2, f3, f4, f5, f6, f7) in
                  absurd (h0 z)
                ]
              ]
            ]
          ]
        ]
      ]
    ]
  ]

pub run_batch-returns-then-out_ovf-ne0 {{𝓁}} : run_batch-returns-then-out_ovf-ne0-goal {{𝓁}}
unfolding batch_agrees overflow_encoding well_formed some_overflow row_over eval_tile8_post tile_bit tile_lane {col_unfold} i32_at i64_at byte_at bit_set
run_batch-returns-then-out_ovf-ne0 known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
{place}  let formed : well_formed known.args.bytes.now ≡ true =
    grind_qf only (known.loop-chunk.invariant) in
  let payload : known.overflow_bytes.result ≡ overflow_encoding =
    grind only (known.overflow_bytes.ensures.value) in
  let ovf_ne : ¬ ({ovf} ≡ 0) =
    grind only (known.if-out_ovf-ne0.is) in
  let ovf_lt : {ovf} < 256 =
    grind only ({ovf_range}) in
  let wit : (k : ℕ) × (k < 8) × (test_bit {ovf} k ≡ true) =
    ne0_bit {ovf} ovf_lt ovf_ne in
  ( (λ malformed. absurd (grind only (formed, malformed)))
  , (λ _ _. grind only (payload))
  , (λ _ quiet.
      let k : ℕ = wit.0 in
      let hk : k < 8 = wit.1 in
      let bit : test_bit {ovf} k ≡ true = wit.2 in
      let post = known.eval_tile8-out_valid.ensures.value k hk in
      let row : ℕ = 8 * known.loop-chunk.chunk + k in
      let nchunks_is : known.nchunks.result ≡ known.nrows.result / 8 =
        grind only (known.nchunks.is) in
      let chunk_lt : known.loop-chunk.chunk < known.nchunks.result =
        grind only (known.loop-chunk-test.is) in
      let below : ltb row (nrows_of known.args.bytes.now) ≡ true =
        grind only (counted, chunk_lt, nchunks_is, hk, mul8-lt known.loop-chunk.chunk k known.nrows.result) in
      let not_row : ¬ row_over known.args.bytes.now row =
        quiet row below in
{_bool_digit_lets(project, '      ')}{glue}      elim post [
        inl hit ↦ absurd (not_row (
          simd_row_over known.args.bytes.now row
            {" ".join(_simd_lane_tile_args(project, "k"))} hit.1 {" ".join(_simd_k_glue_eqs(project))}))
      | inr miss ↦ absurd (grind only (miss.0, bit))
      ])
  )

"""


def _inner_init(name: str, goal: str) -> str:
    # i = 0, so 8 * chunk + i matches the outer chunk invariant.
    return f"""pub {name} {{𝓁}} : {goal} {{𝓁}}
{name} known = grind only (known.loop-chunk.invariant)

"""


def _chunk_preserved(variant: KernelVariant) -> str:
    # SIMD has a sequential inner `loop-i` (no `if all_valid`). Variant C
    # sits under that branch; unbounded grind hits the step limit once N grows.
    if variant.simd:
        return """pub run_batch-loop-chunk-preserved {𝓁} : run_batch-loop-chunk-preserved-goal {𝓁}
run_batch-loop-chunk-preserved known =
  let next_chunk : (known.loop-chunk.chunk + 1) % address_space known.target ≡ suc known.loop-chunk.chunk =
    grind only (known.wide_words.address_space, known.loop-chunk-test.is, known.nchunks.is, known.nrows.range) in
  let eight : 8 * known.loop-chunk.chunk + 8 ≡ 8 * suc known.loop-chunk.chunk = grind in
  let done : known.loop-i.i ≡ 8 =
    grind only (known.loop-i.is-between, known.loop-i-test.is) in
  let proc : 8 * known.loop-chunk.chunk + known.loop-i.i ≡ 8 * suc known.loop-chunk.chunk =
    grind only (done, eight) in
  grind only (known.loop-i.invariant, proc, next_chunk, known.loop-i.encoded, known.loop-chunk-test.is, known.nchunks.is, mul8-le)

"""
    return """pub run_batch-loop-chunk-preserved {𝓁} : run_batch-loop-chunk-preserved-goal {𝓁}
run_batch-loop-chunk-preserved known =
  let next_chunk : (known.loop-chunk.chunk + 1) % address_space known.target ≡ suc known.loop-chunk.chunk =
    grind only (known.wide_words.address_space, known.loop-chunk-test.is, known.nchunks.is, known.nrows.range) in
  let eight : 8 * known.loop-chunk.chunk + 8 ≡ 8 * suc known.loop-chunk.chunk = grind in
  elim known.if-all_valid.branch [
    inl way ↦
      let done : way.loop-i.i ≡ 8 =
        grind only (way.loop-i.is-between, way.loop-i-test.is) in
      let proc : 8 * known.loop-chunk.chunk + way.loop-i.i ≡ 8 * suc known.loop-chunk.chunk =
        grind only (done, eight) in
      grind only (way.loop-i.invariant, proc, next_chunk, way.encoded-is, known.loop-chunk-test.is, known.nchunks.is, mul8-le)
  | inr way ↦
      let done : way.loop-i-else-all_valid.i ≡ 8 =
        grind only (way.loop-i-else-all_valid.is-between, way.loop-i-else-all_valid-test.is) in
      let proc : 8 * known.loop-chunk.chunk + way.loop-i-else-all_valid.i ≡ 8 * suc known.loop-chunk.chunk =
        grind only (done, eight) in
      grind only (way.loop-i-else-all_valid.invariant, proc, next_chunk, way.encoded-is, known.loop-chunk-test.is, known.nchunks.is, mul8-le)
  ]

"""


def _tail_init() -> str:
    # After loop-chunk, chunk has reached nchunks, so processed = 8 * nchunks.
    return """pub run_batch-loop-row-init {𝓁} : run_batch-loop-row-init-goal {𝓁}
run_batch-loop-row-init known =
  let done : known.loop-chunk.chunk ≡ known.nchunks.result =
    grind only (known.loop-chunk.is-between, known.loop-chunk-test.is, known.nchunks.is) in
  grind only (known.loop-chunk.invariant, done, known.nchunks.is)

"""


def _row_preserved(
    project: Project, out: _Out, loop: _Loop, opaque_e0: bool = False
) -> str:
    w = out.width
    store = out.store
    put = out.put
    row = loop.row
    enc = loop.encoded
    test = loop.test
    ranges = loop.ranges
    inv = loop.invariant
    payload = _row_payload(out, loop)
    at = _store_at(out, row)
    place = _place_lemmas(project)
    extra_next = [inv, test]
    if loop.processed is not None:
        extra_next.append("row_from_i")
    facts = _eval_facts(project, loop, extra_next)
    e0_open = "" if opaque_e0 else " e0_null e0_val e0_over"
    unfold_put = f"unfolding {put} row_bytes values_upto{e0_open} row_null row_val"
    row_id = loop.name
    proc = loop.processed or row
    nxt = loop.next_processed or f"({row} + 1) % 256 ^ word_bytes known.target"
    dense_bridge = ""
    bound_lets = ""
    live_lets = ""
    if loop.processed is not None:
        dense_bridge = _row_from_i(project, loop)
        bound_lets = _inner_bound_lemmas(loop)
        live_lets = _dense_live(project, loop)
    elif loop.dense:
        dense_bridge = _dense_bridge(project, loop)
    if loop.processed is not None:
        # Inner i < 8, so i+1 does not wrap the address space. suc (8*chunk+i)
        # is 8*chunk + suc i, not (suc 8)*chunk + i.
        next_row = f"""  let i_succ : ({loop.i} + 1) % address_space known.target ≡ suc {loop.i} =
    grind only (
      known.wide_words.address_space, known.nrows.range, {test},
      {ranges}
    ) in
  let add_suc : suc (8 * {loop.chunk} + {loop.i}) ≡ 8 * {loop.chunk} + suc {loop.i} =
    suc-add (8 * {loop.chunk}) {loop.i} in
  let next_row : {nxt} ≡ suc ({proc}) =
    grind only (i_succ, add_suc) in"""
    else:
        next_row = f"""  let next_row : {nxt} ≡ suc ({proc}) =
    grind only (
      known.wide_words.address_space, known.nrows.range, {test},
      {ranges}
    ) in"""
    then_close = (
        f"grind only (same_null, same_val, {loop.if_not_way}.is)"
    )
    if opaque_e0:
        cN = _e0_cN_args(project, row)
        zero = "false" if out.bits is None else "pos 0"
        zero_lem = (
            "bool_payload_zero" if out.bits is None else f"le{out.bits}_of_zero"
        )
        else_close = (
            f"let hn : row_null known.args.bytes.now {row} ≡ true =\n"
            f"          grind only (same_null, {loop.if_not_way}.is) in\n"
            f"        let znull : e0_val {cN} ≡ {zero} =\n"
            f"          e0_val_of_null {cN} hn in\n"
            f"        grind only (same_null, same_val, {loop.if_not_way}.is, znull, {zero_lem})"
        )
    else:
        else_close = then_close
    return f"""pub run_batch-{row_id}-preserved {{𝓁}} : run_batch-{row_id}-preserved-goal {{𝓁}}
{unfold_put}
run_batch-{row_id}-preserved known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
{place}{dense_bridge}{bound_lets}{live_lets}  let same_null : {loop.in_ok}.field-0.0 ≡ row_null known.args.bytes.now {row} =
    grind only (
      {facts}
    ) in
  let same_val : {loop.in_ok}.field-0.1 ≡ row_val known.args.bytes.now {row} =
    grind only (
      {facts},
      same_null
    ) in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
{next_row}
  let wide : length (row_bytes known.args.bytes.now {row}) ≡ {w} =
    row-width known.args.bytes.now {row} in
  let prefix : length (values_upto known.args.bytes.now {row}) ≡ {row} * {w} =
    values-length known.args.bytes.now {row} in
  elim {loop.if_not}.branch [
    inl way ↦
{_then_branch(out, loop, payload, at, w, store, put, facts, then_close)}
  | inr way ↦
{_else_branch(out, loop, payload, at, w, store, put, facts, else_close)}
  ]

"""


def _row_from_i(project: Project, loop: _Loop) -> str:
    return (
        "  let row_from_i : "
        f"{loop.row} ≡ 8 * {loop.chunk} + {loop.i} =\n"
        "    grind only (known.row.is) in\n"
    )


def _dense_live(project: Project, loop: _Loop) -> str:
    if not loop.dense:
        return ""
    lines = []
    read_facts = ", ".join(
        f"known.read_byte-{col_ident(i)}_bits.ensures.value"
        for i in range(len(project.inputs))
    )
    if len(project.inputs) == 1:
        valid_hyps = "known.all_valid.is, known.if-all_valid.is"
    else:
        first = col_ident(0)
        valid_hyps = f"known.if-all_valid.is, known.after-if-{first}_bits-eq255"
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        lines.append(
            f"  let {ident}_live : c{index}_null known.args.bytes.now {loop.row} ≡ false =\n"
            f"    grind only ({valid_hyps},\n"
            f"      {read_facts},\n"
            f"      {ident}_bits, {ident}_place, counted, row_from_i, ones-bit, chunk-quot, chunk-rem,\n"
            f"      {loop.test}, {loop.invariant}, nchunks_is, chunk_lt, row_lt) in"
        )
    return ("\n".join(lines) + "\n") if lines else ""


def _inner_bound_lemmas(loop: _Loop) -> str:
    if loop.processed is None:
        return ""
    return f"""  let nchunks_is : known.nchunks.result ≡ known.nrows.result / 8 =
    grind only (known.nchunks.is) in
  let chunk_lt : {loop.chunk} < known.nchunks.result =
    grind only (known.loop-chunk-test.is) in
  let row_lt : {loop.row} < known.nrows.result =
    grind only (row_from_i, chunk_lt, nchunks_is, {loop.test}, mul8-lt {loop.chunk} {loop.i} known.nrows.result) in
"""


def _dense_bridge(project: Project, loop: _Loop) -> str:
    return _row_from_i(project, loop)


def _then_branch(
    out: _Out,
    loop: _Loop,
    payload: str,
    at: str,
    w: int,
    store: str,
    put: str,
    facts: str,
    payload_close: str,
) -> str:
    row = loop.row
    enc = loop.encoded
    test = loop.test
    inv = loop.invariant
    ifn = loop.if_not
    ifn_way = loop.if_not_way
    in_ok = loop.in_ok
    as_then = loop.as_mut_then
    borrow_then = loop.borrow_as_mut_then
    as_ok = loop.as_mut_in_ok
    borrow_ok = loop.borrow_as_mut_in_ok
    store_id = loop.store_id or f"known.{store}"
    at_req = loop.at_store_requires or f"known.at-{store}-requires"
    nxt = loop.next_processed or f"({row} + 1) % 256 ^ word_bytes known.target"
    extra = f", {loop.bounds}" if loop.bounds else ""
    if loop.processed is not None:
        inside_grind = (
            f"grind only (row_lt, known.vlen.is, chunk-inside {row} known.nrows.result)"
        )
        room_grind = f"grind only (row_lt, {inv})"
        quiet_same = "grind only (below, later, next_row, row_from_i)"
        quiet_here_cast = "grind only (same_j, over, row_from_i)"
        proc = loop.processed
    else:
        inside_grind = f"grind only ({test}, known.vlen.is)"
        room_grind = f"grind only ({test}, {inv})"
        quiet_same = "grind only (below, later, next_row)"
        quiet_here_cast = "grind only (same_j, over)"
        proc = row
    return f"""      let bit_old : {as_then}.result.old ≡ {enc} =
        {as_then}.ensures.before in
      let bit_written : {loop.way_borrow_2}.new ≡ with_bit {as_then}.result.old (104 + {row}) =
        grind only ({loop.set_bit}.ensures.value) in
      let bit_vec : {borrow_then}.new ≡ {as_then}.result.new =
        {as_then}.ensures.after in
      let updated : {ifn}.encoded ≡ with_bit {enc} (104 + {row}) =
        grind only (way.encoded-is, bit_vec, {loop.way_end_value_2}, bit_written, bit_old) in
      let kept_len : length {ifn}.encoded ≡ length {enc} =
        grind only (updated, length-set) in
      let next_bits : validity_upto known.args.bytes.now (suc {row}) ≡ with_bit (validity_upto known.args.bytes.now {row}) {row} =
        grind only (same_null, {ifn_way}.is) in
      let inside : {row} / 8 < vlen known.nrows.result =
        {inside_grind} in
      let past : 13 ≤ (104 + {row}) / 8 = grind only (bit-byte {row}) in
      let header_kept : take 13 {ifn}.encoded ≡ header_bytes known.nrows.result =
        grind only (updated, {inv}, take-header-bit {enc} {row} past) in
      let bits_now : take (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ validity_upto known.args.bytes.now ({nxt}) =
        grind only (updated, next_bits, next_row, {inv}, counted{extra},
          drop-header-bit {enc} {row},
          take-bit (drop 13 {enc}) (vlen known.nrows.result) {row} inside,
          bits-length known.args.bytes.now {row}) in
      let vals_kept : drop (13 + vlen known.nrows.result) {ifn}.encoded ≡ drop (13 + vlen known.nrows.result) {enc} =
        grind only (updated, inside, vlen_is,
          drop-drop (vlen known.nrows.result) 13 {ifn}.encoded,
          drop-drop (vlen known.nrows.result) 13 {enc},
          drop-header-bit {enc} {row},
          drop-bit (drop 13 {enc}) (vlen known.nrows.result) {row} inside) in
      let store_old : {as_ok}.result.old ≡ {ifn}.encoded =
        {as_ok}.ensures.before in
      let stored : {loop.known_borrow_2}.new ≡ {put} {as_ok}.result.old ({at}) {in_ok}.field-0.1 =
        grind only ({store_id}.ensures.value) in
      let row_bytes_now : {payload} =
        {payload_close} in
      let final : {borrow_ok}.new ≡ {put} {ifn}.encoded ({at}) {in_ok}.field-0.1 =
        grind only ({as_ok}.ensures.after, {loop.known_end_value_2}, stored, store_old) in
      let header_len : length (header_bytes known.nrows.result) ≡ 13 = header-length known.nrows.result in
      let room_at : 13 ≤ {at} = grind in
      let wide_buf : {at} ≤ length {ifn}.encoded =
        grind only (kept_len, {inv}, vlen_is, {test}{extra}) in
      let header_stored : take 13 {borrow_ok}.new ≡ header_bytes known.nrows.result =
        grind only (final, header_kept, row_bytes_now,
          take-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 ({at}) room_at wide_buf) in
      let bits_stored : take (vlen known.nrows.result) (drop 13 {borrow_ok}.new)
          ≡ validity_upto known.args.bytes.now ({nxt}) =
        grind only (final, bits_now, vlen_is, {inv}, {test}, wide, row_bytes_now, kept_len{extra},
          drop-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 (known.vlen.result + {row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra})),
          take-put-after (drop 13 {ifn}.encoded) (row_bytes known.args.bytes.now {row}) (vlen known.nrows.result) (known.vlen.result + {row} * {w})
            (grind only (vlen_is)) (grind only (kept_len, {inv}, vlen_is, {test}{extra}))) in
      let filled : drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ values_upto known.args.bytes.now {row} ++ replicate ((known.nrows.result - {row}) * {w}) 0 =
        grind only (vals_kept, {inv}, vlen_is, drop-drop (vlen known.nrows.result) 13 {ifn}.encoded{extra}) in
      let room : (known.nrows.result - {row}) * {w} ≡ ((known.nrows.result - {row} - 1) * {w}) + {w} =
        {room_grind} in
      let filled_rest : drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ values_upto known.args.bytes.now {row} ++ replicate (((known.nrows.result - {row} - 1) * {w}) + {w}) 0 =
        grind only (filled, room) in
      let stepped : put_bytes (drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)) ({row} * {w}) (row_bytes known.args.bytes.now {row})
          ≡ values_upto known.args.bytes.now {row} ++ row_bytes known.args.bytes.now {row} ++ replicate ((known.nrows.result - {row} - 1) * {w}) 0 =
        grind only (
          fill-step (drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)) (values_upto known.args.bytes.now {row}) (row_bytes known.args.bytes.now {row}) ((known.nrows.result - {row} - 1) * {w}) filled_rest wide,
          prefix, {test}, {inv}
        ) in
      let vals_stored : drop (13 + vlen known.nrows.result) {borrow_ok}.new
          ≡ values_upto known.args.bytes.now ({nxt})
            ++ replicate ((known.nrows.result - ({nxt})) * {w}) 0 =
        grind only (final, stepped, vlen_is, row_bytes_now, next_row, {inv}, {test}, kept_len{extra},
          drop-drop (vlen known.nrows.result) 13 {borrow_ok}.new,
          drop-drop (vlen known.nrows.result) 13 {ifn}.encoded,
          drop-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 (known.vlen.result + {row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra})),
          drop-put-after (drop 13 {ifn}.encoded) (row_bytes known.args.bytes.now {row}) (vlen known.nrows.result) ({row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra}))) in
      let buf_len : length {borrow_ok}.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
        grind only (final, kept_len, {inv}, wide, row_bytes_now, vlen_is,
          put-length {ifn}.encoded (row_bytes known.args.bytes.now {row}) ({at})
            (grind only ({at_req}, wide, row_bytes_now))) in
      let quiet_here : ¬ row_over known.args.bytes.now {row} =
        row_no_over known.args.bytes.now {row} (grind only (
          {facts}
        )) in
      let quiet_next : no_overflow_before known.args.bytes.now ({nxt}) =
        no_overflow_before_of known.args.bytes.now ({nxt}) (
        λ j below over.
          let earlier : (j < ({proc})) ⊎ (({proc}) ≤ j) = omega in
          elim earlier [
            inl before ↦ no_overflow_before_app known.args.bytes.now ({proc}) j {inv}.{loop.quiet_idx} (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ {proc} = {quiet_same} in
              quiet_here ({quiet_here_cast})
          ]) in
      let next_bound : {nxt} ≤ known.nrows.result =
        grind only (next_row, {test}, {inv}{extra}) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind_qf only ({inv}) in
      (next_bound, buf_len, header_stored, bits_stored, vals_stored, formed_next, quiet_next)"""


def _else_branch(
    out: _Out,
    loop: _Loop,
    payload: str,
    at: str,
    w: int,
    store: str,
    put: str,
    facts: str,
    payload_close: str,
) -> str:
    row = loop.row
    enc = loop.encoded
    test = loop.test
    inv = loop.invariant
    ifn = loop.if_not
    ifn_way = loop.if_not_way
    in_ok = loop.in_ok
    extra = f", {loop.bounds}" if loop.bounds else ""
    if loop.processed is not None:
        room_grind = f"grind only (row_lt, {inv})"
        quiet_same = "grind only (below, later, next_row, row_from_i)"
        quiet_here_cast = "grind only (same_j, over, row_from_i)"
        proc = loop.processed
    else:
        room_grind = f"grind only ({test}, {inv})"
        quiet_same = "grind only (below, later, next_row)"
        quiet_here_cast = "grind only (same_j, over)"
        proc = row
    as_ok = loop.as_mut_in_ok
    borrow_ok = loop.borrow_as_mut_in_ok
    store_id = loop.store_id or f"known.{store}"
    at_req = loop.at_store_requires or f"known.at-{store}-requires"
    nxt = loop.next_processed or f"({row} + 1) % 256 ^ word_bytes known.target"
    return f"""      let kept : {ifn}.encoded ≡ {enc} =
        grind only (way.encoded-is) in
      let kept_len : length {ifn}.encoded ≡ length {enc} =
        grind only (kept) in
      let next_bits : validity_upto known.args.bytes.now (suc {row}) ≡ validity_upto known.args.bytes.now {row} =
        grind only (same_null, {ifn_way}.is) in
      let header_kept : take 13 {ifn}.encoded ≡ header_bytes known.nrows.result =
        grind only (kept, {inv}) in
      let bits_now : take (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ validity_upto known.args.bytes.now ({nxt}) =
        grind only (kept, next_bits, next_row, {inv}{extra}) in
      let store_old : {as_ok}.result.old ≡ {ifn}.encoded =
        {as_ok}.ensures.before in
      let stored : {loop.known_borrow_2}.new ≡ {put} {as_ok}.result.old ({at}) {in_ok}.field-0.1 =
        grind only ({store_id}.ensures.value) in
      let row_bytes_now : {payload} =
        {payload_close} in
      let final : {borrow_ok}.new ≡ {put} {ifn}.encoded ({at}) {in_ok}.field-0.1 =
        grind only ({as_ok}.ensures.after, {loop.known_end_value_2}, stored, store_old) in
      let room_at : 13 ≤ {at} = grind in
      let wide_buf : {at} ≤ length {ifn}.encoded =
        grind only (kept_len, {inv}, vlen_is, {test}{extra}) in
      let header_stored : take 13 {borrow_ok}.new ≡ header_bytes known.nrows.result =
        grind only (final, header_kept, row_bytes_now,
          take-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 ({at}) room_at wide_buf) in
      let bits_stored : take (vlen known.nrows.result) (drop 13 {borrow_ok}.new)
          ≡ validity_upto known.args.bytes.now ({nxt}) =
        grind only (final, bits_now, vlen_is, {inv}, {test}, wide, row_bytes_now, kept_len{extra},
          drop-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 (known.vlen.result + {row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra})),
          take-put-after (drop 13 {ifn}.encoded) (row_bytes known.args.bytes.now {row}) (vlen known.nrows.result) (known.vlen.result + {row} * {w})
            (grind only (vlen_is)) (grind only (kept_len, {inv}, vlen_is{extra}))) in
      let filled : drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ values_upto known.args.bytes.now {row} ++ replicate ((known.nrows.result - {row}) * {w}) 0 =
        grind only (kept, {inv}, vlen_is, drop-drop (vlen known.nrows.result) 13 {ifn}.encoded{extra}) in
      let room : (known.nrows.result - {row}) * {w} ≡ ((known.nrows.result - {row} - 1) * {w}) + {w} =
        {room_grind} in
      let filled_rest : drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)
          ≡ values_upto known.args.bytes.now {row} ++ replicate (((known.nrows.result - {row} - 1) * {w}) + {w}) 0 =
        grind only (filled, room) in
      let stepped : put_bytes (drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)) ({row} * {w}) (row_bytes known.args.bytes.now {row})
          ≡ values_upto known.args.bytes.now {row} ++ row_bytes known.args.bytes.now {row} ++ replicate ((known.nrows.result - {row} - 1) * {w}) 0 =
        grind only (
          fill-step (drop (vlen known.nrows.result) (drop 13 {ifn}.encoded)) (values_upto known.args.bytes.now {row}) (row_bytes known.args.bytes.now {row}) ((known.nrows.result - {row} - 1) * {w}) filled_rest wide,
          prefix, {test}, {inv}
        ) in
      let vals_stored : drop (13 + vlen known.nrows.result) {borrow_ok}.new
          ≡ values_upto known.args.bytes.now ({nxt})
            ++ replicate ((known.nrows.result - ({nxt})) * {w}) 0 =
        grind only (final, stepped, vlen_is, row_bytes_now, next_row, {inv}, {test}, kept_len{extra},
          drop-drop (vlen known.nrows.result) 13 {borrow_ok}.new,
          drop-drop (vlen known.nrows.result) 13 {ifn}.encoded,
          drop-put-after {ifn}.encoded (row_bytes known.args.bytes.now {row}) 13 (known.vlen.result + {row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra})),
          drop-put-after (drop 13 {ifn}.encoded) (row_bytes known.args.bytes.now {row}) (vlen known.nrows.result) ({row} * {w})
            (grind only (kept_len, {inv}, vlen_is, {test}, wide, row_bytes_now{extra}))) in
      let buf_len : length {borrow_ok}.new ≡ 13 + vlen known.nrows.result + known.nrows.result * {w} =
        grind only (final, kept_len, {inv}, wide, row_bytes_now, vlen_is,
          put-length {ifn}.encoded (row_bytes known.args.bytes.now {row}) ({at})
            (grind only ({at_req}, wide, row_bytes_now))) in
      let quiet_here : ¬ row_over known.args.bytes.now {row} =
        row_no_over known.args.bytes.now {row} (grind only (
          {facts}
        )) in
      let quiet_next : no_overflow_before known.args.bytes.now ({nxt}) =
        no_overflow_before_of known.args.bytes.now ({nxt}) (
        λ j below over.
          let earlier : (j < ({proc})) ⊎ (({proc}) ≤ j) = omega in
          elim earlier [
            inl before ↦ no_overflow_before_app known.args.bytes.now ({proc}) j {inv}.{loop.quiet_idx} (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ {proc} = {quiet_same} in
              quiet_here ({quiet_here_cast})
          ]) in
      let next_bound : {nxt} ≤ known.nrows.result =
        grind only (next_row, {test}, {inv}{extra}) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind_qf only ({inv}) in
      (next_bound, buf_len, header_stored, bits_stored, vals_stored, formed_next, quiet_next)"""


def _overflow_return(
    project: Project,
    loop: _Loop,
    lemma: str,
    overflow: str,
    in_err: str,
) -> str:
    place = _place_lemmas(project)
    bridge = _row_from_i(project, loop) if loop.processed is not None else ""
    bounds = _inner_bound_lemmas(loop)
    live = _dense_live(project, loop)
    over_rewrite = []
    over_args = []
    for index, field in enumerate(project.inputs):
        ident = col_ident(index)
        if loop.dense:
            over_args.append("false")
            over_rewrite.append(f"{ident}_live")
        else:
            over_args.append(f"known.{ident}_null{loop.null_suffix}.result")
            over_rewrite.append(f"known.{ident}_null{loop.null_suffix}.is")
        over_args.append(
            f"known.{LOAD_FOR[field.dtype]}-{ident}_val{loop.load_suffix}.result"
        )
        over_rewrite.append(
            f"known.{LOAD_FOR[field.dtype]}-{ident}_val{loop.load_suffix}.ensures.value"
        )
        over_rewrite.append(f"{ident}_place")
        over_rewrite.append(f"{ident}_bits")
    over_rewrite.extend(_bit_facts(project, loop))
    args = " ".join(over_args)
    rewrite = ",\n      ".join(over_rewrite)
    col_unfold = " ".join(
        f"c{index}_null c{index}_val" for index in range(len(project.inputs))
    )
    below_src = "row_lt, counted" if loop.processed is not None else f"{loop.test}, counted"
    return f"""pub {lemma} {{𝓁}} : {lemma}-goal {{𝓁}}
unfolding batch_agrees overflow_encoding well_formed some_overflow row_over agrees {col_unfold} i32_at i64_at byte_at
{lemma} known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
{place}{bridge}{bounds}{live}  let formed : well_formed known.args.bytes.now ≡ true =
    grind_qf only ({loop.invariant}) in
  let below : ltb {loop.row} (nrows_of known.args.bytes.now) ≡ true =
    grind only ({below_src}) in
  let payload : {overflow}.result ≡ overflow_encoding =
    grind only ({overflow}.ensures.value) in
  ( (λ malformed. absurd (grind only (formed, malformed)))
  , (λ _ _. grind only (payload))
  , (λ _ quiet.
      let not_row : ¬ row_over known.args.bytes.now {loop.row} =
        quiet {loop.row} below in
      let not_over : ¬ e0_over {args} =
        grind only (not_row, {rewrite}) in
      let would_ok : {loop.eval_row}.result ≡ Ok (e0_null {args}, e0_val {args}) =
        {loop.eval_row}.ensures.value.1 not_over in
      absurd (grind only (would_ok, {in_err}.is)))
  )

"""


def _returns_in_err(
    project: Project,
    variant: KernelVariant,
    dense: _Loop | None,
    sparse: _Loop | None,
    row_loop: _Loop,
) -> str:
    if not variant.chunked:
        return _overflow_return(
            project,
            row_loop,
            "run_batch-returns-in-Err",
            "known.overflow_bytes",
            "known.in-Err",
        )
    parts = [
        _overflow_return(
            project,
            dense or row_loop,
            "run_batch-returns-in-Err",
            "known.overflow_bytes",
            "known.in-Err",
        ),
        _overflow_return(
            project,
            sparse or row_loop,
            "run_batch-returns-in-Err-2",
            "known.overflow_bytes-in-Err",
            "known.in-Err-eval_row",
        ),
        _overflow_return(
            project,
            row_loop,
            "run_batch-returns-in-Err-3",
            "known.overflow_bytes-in-Err-2",
            "known.in-Err-eval_row-2",
        ),
    ]
    return "".join(parts)



def _returns(loop: _Loop, width: int, chunked: bool = False) -> str:
    row = loop.row
    enc = loop.encoded
    inv = loop.invariant
    test = loop.test
    q = loop.quiet_idx
    same = (
        "grind only (known.loop-row.is-between, known.loop-row-test.is, known.nchunks.is, mul8-le known.nrows.result)"
        if chunked
        else f"grind only (known.{loop.name}.is-between, {test})"
    )
    return f"""pub run_batch-returns {{𝓁}} : run_batch-returns-goal {{𝓁}}
unfolding success_encoding header_bytes replicate
run_batch-returns known =
  let formed : well_formed known.args.bytes.now ≡ true =
    grind_qf only ({inv}) in
  let same_row : {row} ≡ known.nrows.result =
    {same} in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind_qf only (known.nrows.is, known.read_u32.ensures.value) in
  let quiet : no_overflow known.args.bytes.now =
    λ row below over.
      no_overflow_before_app known.args.bytes.now {row} row {inv}.{q} (grind only (below, same_row, counted)) over in
  let vlen_is : known.vlen.result ≡ vlen known.nrows.result = grind only (known.vlen.is) in
  let header : take 13 {enc} ≡ header_bytes known.nrows.result =
    grind only ({inv}) in
  let bits : take (vlen known.nrows.result) (drop 13 {enc})
      ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only ({inv}, same_row, counted) in
  let filled : drop (13 + vlen known.nrows.result) {enc}
      ≡ values_upto known.args.bytes.now {row} ++ replicate ((known.nrows.result - {row}) * {width}) 0 =
    grind only ({inv}) in
  let zero : ℕ = 0 in
  let empty_tail : replicate ((known.nrows.result - {row}) * {width}) zero ≡ [] =
    grind only (same_row) in
  let values : drop (13 + vlen known.nrows.result) {enc}
      ≡ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    grind only (filled, empty_tail, same_row, counted, append-nil (values_upto known.args.bytes.now {row})) in
  let rest_now : drop 13 {enc}
      ≡ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now)
        ++ values_upto known.args.bytes.now (nrows_of known.args.bytes.now) =
    sym (take-append-drop (vlen known.nrows.result) (drop 13 {enc}))
      ∙ ap (λ front. front ++ drop (vlen known.nrows.result) (drop 13 {enc})) bits
      ∙ ap (λ back. validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) ++ back)
          (drop-drop (vlen known.nrows.result) 13 {enc} ∙ values) in
  let encoded : {enc} ≡ success_encoding known.args.bytes.now =
    sym (take-append-drop 13 {enc})
      ∙ ap (λ front. front ++ drop 13 {enc}) header
      ∙ ap (λ back. header_bytes known.nrows.result ++ back) rest_now
      ∙ ap (λ n. header_bytes n ++ validity_upto known.args.bytes.now (nrows_of known.args.bytes.now) ++ values_upto known.args.bytes.now (nrows_of known.args.bytes.now)) counted in
  ( (λ malformed. absurd (grind only (formed, malformed)))
  , (λ _ overflow. absurd (quiet overflow.0 overflow.1 overflow.2))
  , (λ _ _. grind only (encoded, counted))
  )

"""
