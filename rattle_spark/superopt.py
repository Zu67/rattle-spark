"""Offline verified variant search for Milestone 1 CASE and INT32 ANSI add.

Each candidate is a different Rattle body for the same expression. Root AnTT
contracts (`agrees` / `batch_agrees`) are generated once from the frozen
pre-optimization IR and reused for every variant. A candidate is selectable
only after `rattle verdict -O3` (or `rattle-run --proved --release`) succeeds
with zero axioms. Speculative proof attempts are capped (Velocity Policy).
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rattle_spark.codec import decode_output, encode_input
from rattle_spark.compile import compile_project, contract_bundle, run_theorem
from rattle_spark.evaluate import eval_project
from rattle_spark.optimize import optimize
from rattle_spark.specs import generate_specs
from rattle_spark.types import OverflowError_
from rattle_spark.variants import VARIANTS, KernelVariant

HERE = Path(__file__).resolve().parent.parent
SEED = 12345
TRIALS = 5
REPEATS = 9
PROOF_ATTEMPTS = 3
PROOF_BUDGET_SECONDS = 20 * 60
WARMUP = 1


@dataclass
class VariantResult:
    variant: str
    title: str
    kernel: str
    source_changed: bool
    spec_unchanged: bool
    proved: bool
    rejected: bool
    reason: str = ""
    theorem_seconds: float = 0.0
    verdict_seconds: float = 0.0
    binary: str = ""
    attempts: int = 0
    mutation_rejected: bool | None = None
    mutation_seconds: float = 0.0
    mutation_log_tail: str = ""


@dataclass
class BenchSample:
    engine: str
    batch: str
    trial: int
    repeat: int
    seconds: float
    split: dict[str, float] = field(default_factory=dict)


def target_projects() -> dict[str, object]:
    from tests.kernels import int32_ansi_add, milestone_case

    return {
        "milestone_case": milestone_case(),
        "int32_ansi_add": int32_ansi_add(),
    }


def frozen_root_spec(pre) -> str:
    optimized = optimize(pre).project
    return generate_specs(pre, impl_project=optimized)


def generate_variant_bundle(pre, variant: KernelVariant):
    optimized = optimize(pre).project
    source, specs, proofs, invariants = contract_bundle(
        optimized, spec_project=pre, variant=variant
    )
    return optimized, source, specs, proofs, invariants


def specs_are_fixed(pre, variants: tuple[KernelVariant, ...] = VARIANTS) -> tuple[bool, str]:
    expected = frozen_root_spec(pre)
    for variant in variants:
        _opt, _src, specs, _proofs, _inv = generate_variant_bundle(pre, variant)
        if specs != expected:
            return False, f"variant {variant.value} changed the pre-opt root spec"
    return True, expected


def mutate_skip_null_check(source: str) -> str:
    """Corrupt a winning body: skip an input NULL test against the same spec."""
    original = "let a_null = !bit_is_set(bytes, a_valid, row);"
    if original in source:
        return source.replace(original, "let a_null = false;", 1)
    dense = "let a_null = false;"
    if dense in source:
        return source.replace(dense, "let a_null = true;", 1)
    if "if overflow { return Err(1); }" in source:
        return source.replace("if overflow { return Err(1); }", "if false { return Err(1); }", 1)
    raise ValueError("no null-check or overflow site to mutate")


def prove_variant(
    name: str,
    pre,
    variant: KernelVariant,
    work: Path,
    proved: bool = True,
) -> VariantResult:
    optimized, source, specs, proofs, invariants = generate_variant_bundle(pre, variant)
    baseline_source = generate_variant_bundle(pre, KernelVariant.A_BASELINE)[1]
    root_spec = frozen_root_spec(pre)
    result = VariantResult(
        variant=variant.value,
        title=variant.title,
        kernel=name,
        source_changed=source != baseline_source,
        spec_unchanged=specs == root_spec,
        proved=False,
        rejected=False,
    )
    if not result.spec_unchanged:
        result.rejected = True
        result.reason = "root spec drifted from the frozen pre-optimization AnTT"
        return result
    if "axiom" in source or "admit" in source or "sorry" in source:
        result.rejected = True
        result.reason = "generated body contains axiom/admit/sorry"
        return result
    if not proved:
        result.reason = "proof skipped"
        return result

    crate = work / f"{name}-{variant.value}"
    if crate.exists():
        shutil.rmtree(crate)
    (crate / "src").mkdir(parents=True)
    (crate / "specs").mkdir()
    (crate / "proofs").mkdir()
    (crate / "src" / "main.rt").write_text(source)
    (crate / "specs" / "Lib.antt").write_text(specs)
    (crate / "proofs" / "Lib.antt").write_text(proofs)
    (crate / "proofs" / "Invariants.antt").write_text(invariants)

    last_error = ""
    for attempt in range(1, PROOF_ATTEMPTS + 1):
        result.attempts = attempt
        started = time.perf_counter()
        try:
            compiled = compile_project(
                optimized,
                proved=True,
                spec_project=pre,
                variant=variant,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - started
            last_error = str(exc)[-4000:]
            result.verdict_seconds = elapsed
            if elapsed > PROOF_BUDGET_SECONDS:
                result.rejected = True
                result.reason = (
                    f"proof budget exceeded ({elapsed:.1f}s > {PROOF_BUDGET_SECONDS}s)"
                )
                return result
            # Identical source will fail the same way; only retry transient tool errors.
            if "tactic doesn't prove" in last_error or "missing field" in last_error:
                result.rejected = True
                result.reason = last_error
                return result
            continue
        elapsed = time.perf_counter() - started
        result.verdict_seconds = elapsed
        marker = compiled.binary.parent / "kernel.verdict"
        theorem_seconds = 0.0
        if marker.is_file():
            for line in marker.read_text().splitlines():
                if line.startswith("theorem_seconds="):
                    theorem_seconds = float(line.split("=", 1)[1])
                if line.startswith("verdict_seconds="):
                    result.verdict_seconds = float(line.split("=", 1)[1])
        result.theorem_seconds = theorem_seconds
        if not compiled.proved or not compiled.binary.is_file():
            last_error = compiled.log[-4000:] if compiled.log else compiled.verdict
            continue
        kind = _elf_kind(compiled.binary)
        if "static-pie" not in kind and "static pie" not in kind.lower():
            result.rejected = True
            result.reason = f"verdict binary is not static-PIE: {kind}"
            return result
        result.proved = True
        result.binary = str(compiled.binary)
        result.reason = compiled.verdict
        return result

    result.rejected = True
    result.reason = last_error or "rattle verdict failed"
    return result


def _elf_kind(binary: Path) -> str:
    proc = subprocess.run(["file", str(binary)], capture_output=True, text=True)
    return proc.stdout.strip()


def run_negative_mutation(pre, variant: KernelVariant, source: str, work: Path) -> tuple[bool, float, str]:
    mutated = mutate_skip_null_check(source)
    if mutated == source:
        return False, 0.0, "mutation was a no-op"
    optimized = optimize(pre).project
    ok, log, seconds = run_theorem(
        optimized,
        source_text=mutated,
        work=work,
        spec_project=pre,
        variant=variant,
    )
    return (not ok), seconds, log[-4000:]


def edge_rows() -> list[tuple]:
    return [
        (None, 1),
        (1, None),
        (None, None),
        (0, 0),
        (100, 50),
        (101, 49),
        (101, 50),
        (100, 49),
        (-1, 1),
        (1, -1),
        (-100, -4),
        (2147483647, 0),
        (-2147483648, 0),
        (200, -10),
        (50, 80),
    ]


def overflow_rows() -> list[tuple]:
    return [(2000000000, 2000000000), (2147483647, 1)]


def periodic_columns(nrows: int) -> tuple[list, list]:
    a = []
    b = []
    for i in range(nrows):
        a.append(None if i % 17 == 0 else i % 250)
        b.append(None if i % 19 == 0 else i % 80)
    return a, b


def signed_random_columns(nrows: int, seed: int = SEED) -> tuple[list, list]:
    rng = random.Random(seed)
    a = []
    b = []
    for _ in range(nrows):
        av = None if rng.random() < 0.11 else rng.randint(-1_000_000, 1_000_000)
        bv = None if rng.random() < 0.09 else rng.randint(-500_000, 500_000)
        if av is not None and bv is not None:
            if av > 100 and bv < 50:
                total = av + bv
            else:
                total = av - bv
            if total < -2147483648 or total > 2147483647:
                bv = 0
        a.append(av)
        b.append(bv)
    return a, b


def batches_for(pre, sizes: tuple[int, ...] = (200_000, 1_000_000)) -> dict[str, bytes]:
    fields = list(pre.inputs)
    out = {}
    for n in sizes:
        a, b = periodic_columns(n)
        out[f"periodic_{n}"] = encode_input(fields, [a, b])
        a, b = signed_random_columns(n)
        out[f"signed_random_null_{n}"] = encode_input(fields, [a, b])
    return out


def reference_output(pre, payload: bytes) -> bytes:
    status, _dtype, values = _decode_or_eval(pre, payload)
    if status == 1:
        return _overflow_encoding()
    return _encode_rso1(values)


def _decode_or_eval(pre, payload: bytes):
    nrows = struct.unpack_from("<I", payload, 4)[0]
    columns = _decode_rsk1(pre, payload)
    rows = list(zip(*columns)) if columns else []
    try:
        got = eval_project(pre, rows)
    except OverflowError_:
        return 1, None, []
    values = [row[0] for row in got]
    if len(values) != nrows:
        raise RuntimeError("reference row count drifted")
    return 0, pre.outputs[0][1].dtype, values


def _decode_rsk1(pre, payload: bytes) -> list[list]:
    from rattle_spark.codec import CODE_TYPE
    from rattle_spark.types import DataType

    nrows, ncols = struct.unpack_from("<II", payload, 4)
    at = 12
    vlen = (nrows + 7) // 8
    columns = []
    for _ in range(ncols):
        dtype = CODE_TYPE[payload[at]]
        at += 1
        valid = payload[at : at + vlen]
        at += vlen
        width = {DataType.BOOL: 1, DataType.INT32: 4, DataType.INT64: 8}[dtype]
        values = []
        for i in range(nrows):
            bit = (valid[i // 8] >> (i % 8)) & 1
            off = at + i * width
            if dtype is DataType.BOOL:
                raw = payload[off]
                value = bool(raw)
            elif dtype is DataType.INT32:
                value = struct.unpack_from("<i", payload, off)[0]
            else:
                value = struct.unpack_from("<q", payload, off)[0]
            values.append(value if bit else None)
        at += nrows * width
        columns.append(values)
    return columns


def _overflow_encoding() -> bytes:
    return b"RSO1" + (1).to_bytes(4, "little") + (0).to_bytes(4, "little")


def _encode_rso1(values) -> bytes:
    nrows = len(values)
    vlen = (nrows + 7) // 8
    valid = bytearray(vlen)
    raw = bytearray()
    for i, value in enumerate(values):
        if value is None:
            raw.extend((0).to_bytes(4, "little", signed=True))
        else:
            valid[i // 8] |= 1 << (i % 8)
            raw.extend(int(value).to_bytes(4, "little", signed=True))
    return b"RSO1" + (0).to_bytes(4, "little") + nrows.to_bytes(4, "little") + bytes([1]) + bytes(valid) + bytes(raw)


def run_kernel_bytes(binary: Path, payload: bytes, tmp: Path) -> bytes:
    src = tmp / "in.bin"
    dst = tmp / "out.bin"
    src.write_bytes(payload)
    proc = subprocess.run([str(binary), str(src), str(dst)], capture_output=True)
    if not dst.is_file():
        raise RuntimeError(f"{binary} produced no output (exit {proc.returncode})")
    return dst.read_bytes()


def compile_fused_c(source: Path, compiler: str, output: Path) -> Path:
    cmd = [compiler, "-O3", "-march=native", "-o", str(output), str(source)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not output.is_file():
        raise RuntimeError(f"{compiler} failed:\n{proc.stdout}{proc.stderr}")
    output.chmod(0o755)
    return output


def fused_c_sources(kernel: str) -> Path:
    if kernel == "int32_ansi_add":
        return HERE / "benchmarks" / "native_add.c"
    return HERE / "benchmarks" / "native_case.c"


def available_c_compilers() -> list[str]:
    found = []
    for name in ("gcc", "clang"):
        if shutil.which(name):
            found.append(name)
    return found


def copy_seconds(payload: bytes, tmp: Path) -> float:
    src = tmp / "copy-in.bin"
    dst = tmp / "copy-out.bin"
    src.write_bytes(payload)
    started = time.perf_counter()
    dst.write_bytes(src.read_bytes())
    return time.perf_counter() - started


def time_file_to_file(binary: Path, payload: Path, output: Path, timed: bool) -> tuple[float, dict]:
    cmd = [str(binary), str(payload), str(output)]
    if timed:
        cmd.append("--time")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    split = {}
    if timed and proc.stderr:
        for part in proc.stderr.strip().split():
            if "=" in part:
                key, value = part.split("=", 1)
                try:
                    split[key] = float(value)
                except ValueError:
                    continue
    if proc.returncode not in (0, 10):
        raise RuntimeError(f"{binary} exit {proc.returncode}: {proc.stderr[-500:]}")
    return elapsed, split


def median(xs: list[float]) -> float:
    if not xs:
        return math.nan
    return float(statistics.median(xs))


def check_equality(pre, binaries: dict[str, Path], payloads: dict[str, bytes], tmp: Path) -> dict:
    report = {"ok": True, "mismatches": []}
    edge_payload = encode_input(list(pre.inputs), list(zip(*edge_rows())) if edge_rows() else [])
    payloads = {**payloads, "edge_null_overflow_thresholds": edge_payload}
    overflow_payload = encode_input(list(pre.inputs), list(zip(*overflow_rows())))
    payloads = {**payloads, "overflow_rows": overflow_payload}
    for batch, payload in payloads.items():
        expect = None
        if batch == "overflow_rows":
            try:
                eval_project(pre, overflow_rows())
                expect = None
            except OverflowError_:
                expect = _overflow_encoding()
        else:
            if batch == "edge_null_overflow_thresholds":
                expect_rows = eval_project(pre, edge_rows())
                expect = _encode_rso1([row[0] for row in expect_rows])
            else:
                expect = reference_output(pre, payload)
        for engine, binary in binaries.items():
            got = run_kernel_bytes(binary, payload, tmp)
            if expect is not None and got != expect:
                report["ok"] = False
                report["mismatches"].append(
                    {"batch": batch, "engine": engine, "expect_len": len(expect), "got_len": len(got)}
                )
            decoded = decode_output(got)
            if engine != next(iter(binaries)):
                continue
            _ = decoded
    # Cross-engine equality on the large batches.
    for batch, payload in payloads.items():
        outputs = {engine: run_kernel_bytes(binary, payload, tmp) for engine, binary in binaries.items()}
        uniq = {bytes(val) for val in outputs.values()}
        if len(uniq) != 1:
            report["ok"] = False
            report["mismatches"].append({"batch": batch, "engines": sorted(outputs), "distinct": len(uniq)})
    return report


def bench_engines(
    engines: dict[str, Path],
    payloads: dict[str, Path],
    tmp: Path,
    trials: int = TRIALS,
    repeats: int = REPEATS,
) -> list[BenchSample]:
    names = list(engines)
    samples: list[BenchSample] = []
    for batch, payload in payloads.items():
        for name, binary in engines.items():
            out = tmp / f"warm-{name}.bin"
            time_file_to_file(binary, payload, out, timed=False)
        for trial in range(trials):
            order = names[trial % len(names) :] + names[: trial % len(names)]
            for name in order:
                binary = engines[name]
                out = tmp / f"{name}-{batch}.bin"
                for repeat in range(repeats):
                    elapsed, split = time_file_to_file(
                        binary, payload, out, timed=(repeat == 0 and name.startswith("fused_c"))
                    )
                    samples.append(
                        BenchSample(
                            engine=name,
                            batch=batch,
                            trial=trial,
                            repeat=repeat,
                            seconds=elapsed,
                            split=split,
                        )
                    )
    return samples


def summarize(samples: list[BenchSample]) -> dict:
    grouped: dict[tuple[str, str], list[float]] = {}
    splits: dict[tuple[str, str], dict[str, list[float]]] = {}
    for sample in samples:
        key = (sample.engine, sample.batch)
        grouped.setdefault(key, []).append(sample.seconds)
        if sample.split:
            bucket = splits.setdefault(key, {})
            for name, value in sample.split.items():
                bucket.setdefault(name, []).append(value)
    table = {}
    for (engine, batch), xs in grouped.items():
        rec = {
            "n": len(xs),
            "median": round(median(xs), 8),
            "min": round(min(xs), 8),
            "max": round(max(xs), 8),
        }
        if (engine, batch) in splits:
            rec["split_median"] = {
                name: round(median(values), 8) for name, values in splits[(engine, batch)].items()
            }
        table.setdefault(batch, {})[engine] = rec
    return table


def search(
    kernels: dict | None = None,
    sizes: tuple[int, ...] = (200_000, 1_000_000),
    prove: bool = True,
    work: Path | None = None,
) -> dict:
    kernels = kernels or target_projects()
    work = work or Path(tempfile.mkdtemp(prefix="rattle-spark-superopt-"))
    work.mkdir(parents=True, exist_ok=True)
    shm = Path("/dev/shm") if Path("/dev/shm").is_dir() else work
    report = {
        "seed": SEED,
        "trials": TRIALS,
        "repeats": REPEATS,
        "kernels": {},
        "raw_samples": [],
    }
    for name, pre in kernels.items():
        spec_ok, spec_or_err = specs_are_fixed(pre)
        rec = {
            "spec_fixed": spec_ok,
            "variants": {},
            "winner": None,
            "equality": {},
            "bench": {},
        }
        if not spec_ok:
            rec["error"] = spec_or_err
            report["kernels"][name] = rec
            continue
        rec["root_spec_sha256"] = _sha256_text(spec_or_err)
        proved_binaries: dict[str, Path] = {}
        for variant in VARIANTS:
            vr = prove_variant(name, pre, variant, work, proved=prove)
            rec["variants"][variant.value] = asdict(vr)
            if vr.proved and vr.binary:
                proved_binaries[f"rattle_{variant.value}"] = Path(vr.binary)
        fused = {}
        src = fused_c_sources(name)
        if src.is_file():
            for compiler in available_c_compilers():
                out = work / f"{name}-{compiler}"
                fused[f"fused_c_{compiler}"] = compile_fused_c(src, compiler, out)
        engines = {**fused, **proved_binaries}
        payloads_bytes = batches_for(pre, sizes=sizes)
        if engines:
            with tempfile.TemporaryDirectory(dir=shm if shm != work else None) as tmp:
                tmp_path = Path(tmp)
                rec["equality"] = check_equality(pre, engines, payloads_bytes, tmp_path)
                payload_files = {}
                for batch, blob in payloads_bytes.items():
                    path = shm / f"rattle-superopt-{name}-{batch}.bin"
                    path.write_bytes(blob)
                    payload_files[batch] = path
                samples = bench_engines(engines, payload_files, tmp_path)
                rec["bench"] = summarize(samples)
                rec["copy_median"] = {}
                for batch, blob in payloads_bytes.items():
                    copies = [copy_seconds(blob, tmp_path) for _ in range(REPEATS)]
                    rec["copy_median"][batch] = round(median(copies), 8)
                report["raw_samples"].extend(asdict(sample) for sample in samples)
                for path in payload_files.values():
                    try:
                        path.unlink()
                    except OSError:
                        pass
            rec["winner"] = _pick_winner(rec)
            if prove and rec.get("winner"):
                winner_var = KernelVariant(rec["winner"]["variant"])
                source = generate_variant_bundle(pre, winner_var)[1]
                rejected, seconds, log = run_negative_mutation(
                    pre, winner_var, source, work / f"mutation-{name}"
                )
                rec["variants"][winner_var.value]["mutation_rejected"] = rejected
                rec["variants"][winner_var.value]["mutation_seconds"] = round(seconds, 3)
                rec["variants"][winner_var.value]["mutation_log_tail"] = log[-500:]
                rec["mutation"] = {
                    "variant": winner_var.value,
                    "rejected": rejected,
                    "seconds": round(seconds, 3),
                }
        report["kernels"][name] = rec
    return report


def _pick_winner(rec: dict) -> dict | None:
    proved = [
        (name, info)
        for name, info in rec["variants"].items()
        if info.get("proved")
    ]
    if not proved:
        return None
    bench = rec.get("bench") or {}
    scores = {}
    for variant, _info in proved:
        engine = f"rattle_{variant}"
        total = 0.0
        n = 0
        for _batch, engines in bench.items():
            if engine in engines:
                total += engines[engine]["median"]
                n += 1
        scores[variant] = total / n if n else math.inf
    best = min(scores, key=scores.get)
    gcc = {}
    for batch, engines in bench.items():
        if "fused_c_gcc" in engines and f"rattle_{best}" in engines:
            cmed = engines["fused_c_gcc"]["median"]
            rmed = engines[f"rattle_{best}"]["median"]
            gcc[batch] = {
                "rattle": rmed,
                "fused_c_gcc": cmed,
                "delta_vs_c": None if not cmed else round((rmed - cmed) / cmed, 4),
            }
    return {"variant": best, "mean_median": scores[best], "vs_gcc": gcc}


def _sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode()).hexdigest()


def write_outputs(report: dict, dest: Path | None = None) -> tuple[Path, Path]:
    dest = dest or HERE / "experiments" / "superopt"
    dest.mkdir(parents=True, exist_ok=True)
    raw = dest / "raw_samples.json"
    raw.write_text(json.dumps({"seed": SEED, "samples": report.get("raw_samples", [])}, indent=2) + "\n")
    summary = dest / "summary.json"
    slim = dict(report)
    slim.pop("raw_samples", None)
    summary.write_text(json.dumps(slim, indent=2) + "\n")
    return raw, summary


def rattle_ready() -> bool:
    env = os.environ.get("RATTLE_HOME")
    if env and (Path(env) / "bin" / "rattle-run").is_file():
        return True
    return (Path.home() / ".rattle" / "bin" / "rattle-run").is_file()
