"""Parametric N-column and 8-row-chunked `run_batch` proofs.

The frozen pre-opt `agrees` / `batch_agrees` root spec is unchanged. These
lemmas only name the generated loads, stores, and loop identifiers.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_spark.ir import Project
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
    parts = []
    for index in range(len(project.inputs)):
        parts.append(f"c{index}_valid")
        parts.append(f"c{index}_vals")
        parts.append(f"c{index}_null")
        parts.append(f"c{index}_val")
    return ", ".join(parts)


def loop_goal_imports(variant: KernelVariant) -> str:
    names = [
        "run_batch-loop-row-init-goal",
        "run_batch-loop-row-preserved-goal",
        "run_batch-returns-goal",
        "run_batch-returns-in-Err-goal",
    ]
    if variant.chunked:
        names[0:0] = [
            "run_batch-loop-chunk-init-goal",
            "run_batch-loop-chunk-preserved-goal",
        ]
        if variant.simd:
            names[2:2] = [
                "run_batch-loop-i-init-goal",
                "run_batch-loop-i-preserved-goal",
            ]
            names.extend(
                [
                    "run_batch-returns-in-Err-2-goal",
                ]
            )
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
        inner = f"""  loop-i = λ now.
    (8 * now.chunk + now.i ≤ now.nrows)
{buf("8 * now.chunk + now.i")}"""
        fields.insert(1, inner)
        if not variant.simd:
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
    parts: list[str] = []
    dense: _Loop | None = None
    sparse: _Loop | None = None
    if variant.simd:
        parts.append(_chunk_lemmas())
        parts.append(_chunk_init(out.width))
        inner = _Loop(
            name="loop-i",
            row="known.row.result",
            encoded="known.loop-i.encoded",
            test="known.loop-i-test.is",
            ranges="known.ranges-loop-i.i",
            invariant="known.loop-i.invariant",
            dense=False,
            quiet_idx=6,
            in_ok="known.in-Ok",
            eval_row="known.eval_row",
            if_not="known.if-not-is_null",
            if_not_way="way.if-not-is_null",
            store_id=f"known.{out.store}",
            at_store_requires=f"known.at-{out.store}-requires",
            as_mut_in_ok="known.as_mut_slice-in-Ok",
            borrow_as_mut_in_ok="known.borrow-as_mut_slice-in-Ok",
            as_mut_then="way.as_mut_slice-then-not-is_null",
            borrow_as_mut_then="way.borrow-as_mut_slice-then-not-is_null",
            set_bit="way.set_bit",
            chunk="known.loop-chunk.chunk",
            i="known.loop-i.i",
            processed="8 * known.loop-chunk.chunk + known.loop-i.i",
            next_processed="8 * known.loop-chunk.chunk + ((known.loop-i.i + 1) % address_space known.target)",
            bounds="row_lt, chunk_lt, nchunks_is, row_from_i",
        )
        n_cols = len(project.inputs)
        row_loop = _Loop(
            name="loop-row",
            row="known.loop-row.row",
            encoded="known.loop-row.encoded",
            test="known.loop-row-test.is",
            ranges="known.ranges-loop-row.row",
            invariant="known.loop-row.invariant",
            dense=False,
            quiet_idx=6,
            in_ok="known.in-Ok-eval_row",
            eval_row="known.eval_row-2",
            if_not="known.if-not-is_null-in-Ok",
            if_not_way="way.if-not-is_null-in-Ok",
            load_suffix="-2",
            bit_kind="simd_tail",
            store_id=f"known.{out.store}-in-Ok",
            at_store_requires=f"known.at-{out.store}-in-Ok-requires",
            as_mut_in_ok="known.as_mut_slice-in-Ok-2",
            borrow_as_mut_in_ok="known.borrow-as_mut_slice-in-Ok-2",
            as_mut_then="way.as_mut_slice-then-not-is_null-2",
            borrow_as_mut_then="way.borrow-as_mut_slice-then-not-is_null-2",
            set_bit="way.set_bit-then-not-is_null",
            bit_start=n_cols,
        )
        parts.append(_inner_init("run_batch-loop-i-init", "run_batch-loop-i-init-goal"))
        parts.append(_row_preserved(project, out, inner))
        parts.append(_chunk_preserved(variant))
        parts.append(_tail_init())
        parts.append(_row_preserved(project, out, row_loop))
        parts.append(
            _overflow_return(
                project,
                inner,
                "run_batch-returns-in-Err",
                "known.overflow_bytes",
                "known.in-Err",
            )
        )
        parts.append(
            _overflow_return(
                project,
                row_loop,
                "run_batch-returns-in-Err-2",
                "known.overflow_bytes-in-Err",
                "known.in-Err-eval_row",
            )
        )
        parts.append(_returns(row_loop, out.width, chunked=True))
        return "\n".join(parts)
    if variant.chunked:
        parts.append(_chunk_lemmas())
        parts.append(_chunk_init(out.width))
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
        parts.append(_row_init(out.width))
    parts.append(_row_preserved(project, out, row_loop))
    parts.append(_returns_in_err(project, variant, dense, sparse, row_loop))
    parts.append(_returns(row_loop, out.width, chunked=variant.chunked))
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


def _place_lemmas(project: Project) -> str:
    fields = list(project.inputs)
    if not fields:
        return ""
    lines = []
    for index, field in enumerate(fields):
        name = field.name
        if index == 0:
            lines.append(
                f"  let {name}_place : known.{name}_vals.result ≡ c{index}_vals known.args.bytes.now =\n"
                f"    grind only (counted, known.{name}_valid.is, known.{name}_vals.is, known.vlen.is) in\n"
                f"  let {name}_bits : known.{name}_valid.result ≡ c{index}_valid known.args.bytes.now =\n"
                f"    grind only (known.{name}_valid.is) in"
            )
        else:
            prev = fields[index - 1].name
            lines.append(
                f"  let {name}_place : known.{name}_vals.result ≡ c{index}_vals known.args.bytes.now =\n"
                f"    grind only (counted, known.{prev}_end.is, known.{prev}_vals.is, known.{name}_valid.is, known.{name}_vals.is, known.vlen.is, {prev}_place) in\n"
                f"  let {name}_bits : known.{name}_valid.result ≡ c{index}_valid known.args.bytes.now =\n"
                f"    grind only (known.{name}_valid.is, known.{prev}_end.is, known.{prev}_vals.is, known.vlen.is, {prev}_place, counted) in"
            )
    return "\n".join(lines) + "\n"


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
        for field in project.inputs:
            names.append(f"{field.name}_live")
    else:
        for field in project.inputs:
            names.append(f"known.{field.name}_null{loop.null_suffix}.is")
    names.extend(_bit_facts(project, loop))
    for field in project.inputs:
        names.append(
            f"known.{LOAD_FOR[field.dtype]}-{field.name}_val{loop.load_suffix}.ensures.value"
        )
    names.extend(extra)
    for field in project.inputs:
        names.append(f"{field.name}_place")
        names.append(f"{field.name}_bits")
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


def _row_init(width: int) -> str:
    return _init_lemma(
        "run_batch-loop-row-init",
        "run_batch-loop-row-init-goal",
        width,
        processed="0",
    )


def _chunk_init(width: int) -> str:
    return _init_lemma(
        "run_batch-loop-chunk-init",
        "run_batch-loop-chunk-init-goal",
        width,
        processed="8 * 0",
    )


def _init_lemma(name: str, goal: str, width: int, processed: str) -> str:
    # Header write. `processed` is 0 for the flat row loop and `8 * 0` for
    # the chunked loop so the bound matches `8 * now.chunk ≤ now.nrows`.
    return f"""pub {name} {{𝓁}} : {goal} {{𝓁}}
unfolding validity_upto values_upto stamp_header
{name} known =
  let zero : ℕ = 0 in
  let bound : {processed} ≤ known.nrows.result = grind in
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
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now = grind in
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
  let formed : well_formed known.args.bytes.now ≡ true = grind in
  let quiet : no_overflow_before known.args.bytes.now ({processed}) = grind in
  (bound, buf_len, header, bits, values, formed, quiet)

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


def _row_preserved(project: Project, out: _Out, loop: _Loop) -> str:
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
    unfold_put = f"unfolding {put} row_bytes values_upto"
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
    return f"""pub run_batch-{row_id}-preserved {{𝓁}} : run_batch-{row_id}-preserved-goal {{𝓁}}
{unfold_put}
run_batch-{row_id}-preserved known =
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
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
{_then_branch(out, loop, payload, at, w, store, put, facts)}
  | inr way ↦
{_else_branch(out, loop, payload, at, w, store, put, facts)}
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
        f"known.read_byte-{field.name}_bits.ensures.value" for field in project.inputs
    )
    if len(project.inputs) == 1:
        valid_hyps = "known.all_valid.is, known.if-all_valid.is"
    else:
        first = project.inputs[0].name
        valid_hyps = f"known.if-all_valid.is, known.after-if-{first}_bits-eq255"
    for index, field in enumerate(project.inputs):
        lines.append(
            f"  let {field.name}_live : c{index}_null known.args.bytes.now {loop.row} ≡ false =\n"
            f"    grind only ({valid_hyps},\n"
            f"      {read_facts},\n"
            f"      {field.name}_bits, {field.name}_place, counted, row_from_i, ones-bit, chunk-quot, chunk-rem,\n"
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


def _then_branch(out: _Out, loop: _Loop, payload: str, at: str, w: int, store: str, put: str, facts: str) -> str:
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
        grind only (same_null, same_val, {ifn_way}.is) in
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
        grind only (
          {facts}
        ) in
      let quiet_next : (j : ℕ) → ltb j ({nxt}) ≡ true → ¬ row_over known.args.bytes.now j =
        λ j below over.
          let earlier : (j < ({proc})) ⊎ (({proc}) ≤ j) = omega in
          elim earlier [
            inl before ↦ {inv}.{loop.quiet_idx} j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ {proc} = {quiet_same} in
              quiet_here ({quiet_here_cast})
          ] in
      let next_bound : {nxt} ≤ known.nrows.result =
        grind only (next_row, {test}, {inv}{extra}) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind only ({inv}) in
      (next_bound, buf_len, header_stored, bits_stored, vals_stored, formed_next, quiet_next)"""


def _else_branch(out: _Out, loop: _Loop, payload: str, at: str, w: int, store: str, put: str, facts: str) -> str:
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
        grind only (same_null, same_val, {ifn_way}.is) in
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
        grind only (
          {facts}
        ) in
      let quiet_next : (j : ℕ) → ltb j ({nxt}) ≡ true → ¬ row_over known.args.bytes.now j =
        λ j below over.
          let earlier : (j < ({proc})) ⊎ (({proc}) ≤ j) = omega in
          elim earlier [
            inl before ↦ {inv}.{loop.quiet_idx} j (grind only (before)) over
          | inr later ↦
              let same_j : j ≡ {proc} = {quiet_same} in
              quiet_here ({quiet_here_cast})
          ] in
      let next_bound : {nxt} ≤ known.nrows.result =
        grind only (next_row, {test}, {inv}{extra}) in
      let formed_next : well_formed known.args.bytes.now ≡ true =
        grind only ({inv}) in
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
    for field in project.inputs:
        if loop.dense:
            over_args.append("false")
            over_rewrite.append(f"{field.name}_live")
        else:
            over_args.append(f"known.{field.name}_null{loop.null_suffix}.result")
            over_rewrite.append(f"known.{field.name}_null{loop.null_suffix}.is")
        over_args.append(
            f"known.{LOAD_FOR[field.dtype]}-{field.name}_val{loop.load_suffix}.result"
        )
        over_rewrite.append(
            f"known.{LOAD_FOR[field.dtype]}-{field.name}_val{loop.load_suffix}.ensures.value"
        )
        over_rewrite.append(f"{field.name}_place")
        over_rewrite.append(f"{field.name}_bits")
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
    grind only (known.nrows.is, known.read_u32.ensures.value) in
{place}{bridge}{bounds}{live}  let formed : well_formed known.args.bytes.now ≡ true =
    grind only ({loop.invariant}) in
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
        return """pub run_batch-returns-in-Err {𝓁} : run_batch-returns-in-Err-goal {𝓁}
run_batch-returns-in-Err known = grind

"""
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
    grind only ({inv}) in
  let same_row : {row} ≡ known.nrows.result =
    {same} in
  let counted : known.nrows.result ≡ nrows_of known.args.bytes.now =
    grind only (known.nrows.is, known.read_u32.ensures.value) in
  let quiet : no_overflow known.args.bytes.now =
    λ row below over.
      {inv}.{q} row (grind only (below, same_row, counted)) over in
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
