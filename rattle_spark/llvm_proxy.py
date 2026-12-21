"""LLVM -O3 proxy for generated Rattle kernels.

This is **not** a ``rattle verdict``. It lowers the generated dialect enough
for ``rustc -C opt-level=3 -C target-cpu=native`` so we can ``objdump``
``run_batch`` / ``eval_tile8`` on this VM and compare with
``clang -O3 -march=native``. Numbers are labeled ``llvm-o3-proxy``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

_REQUIRES = re.compile(r"\n[ \t]+requires \{[^{}]*\}")
_ENSURES = re.compile(r"\n[ \t]+ensures \{[^{}]*\}")
_PROVE = re.compile(r"[ \t]*prove! \{[^{}]*\};?\n?")
_DIALECT = re.compile(r"#!\[dialect\([^\]]*\)\]\n?")
_TARGETS = re.compile(r"#!\[targets\([^\]]*\)\]\n?")
_TOTAL = re.compile(r"#\[total\]\n?")
_NEVER_PANICS = re.compile(r"#\[never_panics\]\n?")


SIMD_STUB_NEVER = "never"
SIMD_STUB_ALWAYS = "always"


def _simd_stub(inline: str) -> str:
    attr = "#[inline(never)]" if inline == SIMD_STUB_NEVER else "#[inline(always)]"
    return f'''
#[allow(dead_code, unused_variables, unused_mut, clippy::all)]
mod rattle_simd_lib {{
    {attr}
    pub fn v_add_i32_checked(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8 {{
        _checked_i32(out, a, b, valid_mask, i32::overflowing_add)
    }}
    {attr}
    pub fn v_sub_i32_checked(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8 {{
        _checked_i32(out, a, b, valid_mask, i32::overflowing_sub)
    }}
    {attr}
    pub fn v_mul_i32_checked(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8], valid_mask: u8) -> u8 {{
        _checked_i32(out, a, b, valid_mask, i32::overflowing_mul)
    }}
    {attr}
    pub fn v_add_i64_checked(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8 {{
        _checked_i64(out, a, b, valid_mask, i64::overflowing_add)
    }}
    {attr}
    pub fn v_sub_i64_checked(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8 {{
        _checked_i64(out, a, b, valid_mask, i64::overflowing_sub)
    }}
    {attr}
    pub fn v_mul_i64_checked(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8], valid_mask: u8) -> u8 {{
        _checked_i64(out, a, b, valid_mask, i64::overflowing_mul)
    }}
    {attr}
    pub fn v_add_i32_wrapping(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_add(b[i]); }}
    }}
    {attr}
    pub fn v_sub_i32_wrapping(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_sub(b[i]); }}
    }}
    {attr}
    pub fn v_mul_i32_wrapping(out: &mut [i32; 8], a: &[i32; 8], b: &[i32; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_mul(b[i]); }}
    }}
    {attr}
    pub fn v_add_i64_wrapping(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_add(b[i]); }}
    }}
    {attr}
    pub fn v_sub_i64_wrapping(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_sub(b[i]); }}
    }}
    {attr}
    pub fn v_mul_i64_wrapping(out: &mut [i64; 8], a: &[i64; 8], b: &[i64; 8]) {{
        for i in 0..8 {{ out[i] = a[i].wrapping_mul(b[i]); }}
    }}
    {attr}
    pub fn v_select_i32(out: &mut [i32; 8], cond_mask: u8, t: &[i32; 8], f: &[i32; 8]) {{
        for i in 0..8 {{
            out[i] = if (cond_mask >> i) & 1 == 1 {{ t[i] }} else {{ f[i] }};
        }}
    }}
    {attr}
    pub fn v_select_i64(out: &mut [i64; 8], cond_mask: u8, t: &[i64; 8], f: &[i64; 8]) {{
        for i in 0..8 {{
            out[i] = if (cond_mask >> i) & 1 == 1 {{ t[i] }} else {{ f[i] }};
        }}
    }}
    {attr}
    pub fn v_select_overflow(cond_mask: u8, t_over: u8, f_over: u8) -> u8 {{
        (cond_mask & t_over) | ((!cond_mask) & f_over)
    }}
    {attr}
    pub fn tile_effective_overflow(overflow_mask: u8, valid_mask: u8) -> u8 {{
        overflow_mask & valid_mask
    }}
    {attr}
    pub fn v_cmp_lt_i32(a: &[i32; 8], b: &[i32; 8]) -> u8 {{ _cmp_i32(a, b, |x, y| x < y) }}
    {attr}
    pub fn v_cmp_gt_i32(a: &[i32; 8], b: &[i32; 8]) -> u8 {{ _cmp_i32(a, b, |x, y| x > y) }}
    {attr}
    pub fn v_cmp_eq_i32(a: &[i32; 8], b: &[i32; 8]) -> u8 {{ _cmp_i32(a, b, |x, y| x == y) }}
    {attr}
    pub fn v_cmp_lt_i64(a: &[i64; 8], b: &[i64; 8]) -> u8 {{ _cmp_i64(a, b, |x, y| x < y) }}
    {attr}
    pub fn v_cmp_gt_i64(a: &[i64; 8], b: &[i64; 8]) -> u8 {{ _cmp_i64(a, b, |x, y| x > y) }}
    {attr}
    pub fn v_cmp_eq_i64(a: &[i64; 8], b: &[i64; 8]) -> u8 {{ _cmp_i64(a, b, |x, y| x == y) }}
    {attr}
    pub fn v_kleene_and(a_bits: u8, a_valid: u8, b_bits: u8, b_valid: u8) -> (u8, u8) {{
        let false_m = (!a_bits & a_valid) | (!b_bits & b_valid);
        let true_m = a_bits & a_valid & b_bits & b_valid;
        (true_m, true_m | false_m)
    }}
    {attr}
    pub fn v_kleene_or(a_bits: u8, a_valid: u8, b_bits: u8, b_valid: u8) -> (u8, u8) {{
        let true_m = (a_bits & a_valid) | (b_bits & b_valid);
        let false_m = (!a_bits & a_valid) & (!b_bits & b_valid);
        (true_m, true_m | false_m)
    }}
    {attr}
    pub fn v_kleene_not(a_bits: u8, a_valid: u8) -> (u8, u8) {{
        ((!a_bits) & a_valid, a_valid)
    }}

    fn _checked_i32(
        out: &mut [i32; 8],
        a: &[i32; 8],
        b: &[i32; 8],
        valid_mask: u8,
        op: fn(i32, i32) -> (i32, bool),
    ) -> u8 {{
        let mut ovf = 0u8;
        for i in 0..8 {{
            let (v, overflowed) = op(a[i], b[i]);
            out[i] = v;
            if overflowed {{ ovf |= 1u8 << i; }}
        }}
        ovf & valid_mask
    }}
    fn _checked_i64(
        out: &mut [i64; 8],
        a: &[i64; 8],
        b: &[i64; 8],
        valid_mask: u8,
        op: fn(i64, i64) -> (i64, bool),
    ) -> u8 {{
        let mut ovf = 0u8;
        for i in 0..8 {{
            let (v, overflowed) = op(a[i], b[i]);
            out[i] = v;
            if overflowed {{ ovf |= 1u8 << i; }}
        }}
        ovf & valid_mask
    }}
    fn _cmp_i32(a: &[i32; 8], b: &[i32; 8], pred: fn(i32, i32) -> bool) -> u8 {{
        let mut bits = 0u8;
        for i in 0..8 {{
            if pred(a[i], b[i]) {{ bits |= 1u8 << i; }}
        }}
        bits
    }}
    fn _cmp_i64(a: &[i64; 8], b: &[i64; 8], pred: fn(i64, i64) -> bool) -> u8 {{
        let mut bits = 0u8;
        for i in 0..8 {{
            if pred(a[i], b[i]) {{ bits |= 1u8 << i; }}
        }}
        bits
    }}
}}
'''


def rattle_source_to_rustc(source: str, *, simd_inline: str = SIMD_STUB_NEVER) -> str:
    """Strip Rattle dialect so ``rustc`` can parse the kernel as ordinary Rust."""
    text = source
    text = _DIALECT.sub("", text)
    text = _TARGETS.sub("", text)
    text = _TOTAL.sub("", text)
    text = _NEVER_PANICS.sub("", text)
    text = _REQUIRES.sub("", text)
    text = _ENSURES.sub("", text)
    text = _PROVE.sub("", text)
    # Rattle slice ops -> ordinary Rust slice methods (unsafe, already proved).
    ident = r"&?[A-Za-z0-9_]+"
    text = re.sub(
        r"\*unsafe \{ core::slice::RefSlice::get_unchecked\((" + ident + r"), ([^)]+)\) \}",
        r"*unsafe { (\1).get_unchecked(\2) }",
        text,
    )
    text = re.sub(
        r"unsafe \{ core::slice::RefSlice::split_at_unchecked\((" + ident + r"), ([^)]+)\) \}",
        r"unsafe { \1.split_at_unchecked(\2) }",
        text,
    )
    text = re.sub(
        r"unsafe \{ core::slice::MutSlice::split_at_mut_unchecked\((" + ident + r"), ([^)]+)\) \}",
        r"unsafe { \1.split_at_mut_unchecked(\2) }",
        text,
    )
    text = re.sub(
        r"unsafe \{ core::slice::MutSlice::get_unchecked_mut\((" + ident + r"), ([^)]+)\) \}",
        r"unsafe { \1.get_unchecked_mut(\2) }",
        text,
    )
    if "RefSlice" in text or "MutSlice" in text:
        raise RuntimeError(
            "untranslated Rattle slice op remains in rustc proxy source:\n"
            + "\n".join(line for line in text.splitlines() if "RefSlice" in line or "MutSlice" in line)[:2000]
        )
    # Rattle `main() -> u8` is not a Rust Termination. Keep the body, wrap it.
    text = text.replace("fn main() -> u8 {", "fn rattle_main() -> u8 {")
    wrapper = """
fn main() {
    std::process::exit(rattle_main() as i32);
}
"""
    header = """#![allow(dead_code, unused_variables, unused_mut, unused_assignments, unused_imports)]
#![allow(clippy::all)]
"""
    stub = _simd_stub(simd_inline) if "rattle_simd_lib::" in source else ""
    return header + stub + "\n" + text + wrapper


@dataclass
class DisasmCounts:
    calls: list[str] = field(default_factory=list)
    simd_mnemonics: list[str] = field(default_factory=list)
    scalar_loads: int = 0
    scalar_stores: int = 0
    vector_moves: int = 0
    instruction_count: int = 0
    bytes: int = 0
    has_run_batch: bool = False
    has_eval_tile8: bool = False
    primitive_calls: list[str] = field(default_factory=list)
    helpers_called: list[str] = field(default_factory=list)


SIMD_MNEMONICS = (
    "vpaddd",
    "vpsubd",
    "vpmulld",
    "vpaddq",
    "vpsubq",
    "vpcmpltd",
    "vpcmpgtd",
    "vpcmpeqd",
    "vpcmpeqq",
    "vpblendmd",
    "vpblendmq",
    "vpadd",
    "vpsub",
    "vmovdqu",
    "vmovdqa",
    "movdqu",
    "movaps",
    "movups",
    "paddd",
    "psubd",
)

HELPER_NAMES = (
    "load_i32",
    "load_i64",
    "store_i32",
    "store_i64",
    "read_byte",
    "window4",
    "window8",
    "bit_is_set",
    "set_bit",
    "put_byte",
    "eval_tile8",
    "eval_row",
    "v_add",
    "v_sub",
    "v_mul",
    "v_cmp",
    "v_select",
    "v_kleene",
)

_CALL = re.compile(
    r"callq?\s+(?:[0-9a-f]+\s+)?<?([^>\s]+)>?",
    re.IGNORECASE,
)
_INSN = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]{2}", re.IGNORECASE)


def parse_objdump(text: str) -> DisasmCounts:
    counts = DisasmCounts()
    counts.has_run_batch = "run_batch" in text
    counts.has_eval_tile8 = "eval_tile8" in text
    counts.bytes = len(text.encode())
    for line in text.splitlines():
        if _INSN.match(line):
            counts.instruction_count += 1
        match = _CALL.search(line)
        if match:
            target = match.group(1)
            counts.calls.append(target)
            low = target.lower()
            if any(name in low for name in ("v_add", "v_sub", "v_mul", "v_cmp", "v_select", "v_kleene")):
                counts.primitive_calls.append(target)
            for helper in HELPER_NAMES:
                if helper in low:
                    counts.helpers_called.append(helper)
                    break
        low = line.lower()
        for mnem in SIMD_MNEMONICS:
            if re.search(rf"\b{mnem}\b", low):
                counts.simd_mnemonics.append(mnem)
                break
        if re.search(r"\b(movdqu|movaps|movups|vmovdqu|vmovdqa|vmovdqu32|vmovdqu64)\b", low):
            counts.vector_moves += 1
        if re.search(r"\b(movl|movq|mov)\b", low) and "(" in low:
            if "," in low:
                dest = low.split(",")[-1]
                if "(" in dest:
                    counts.scalar_stores += 1
                else:
                    counts.scalar_loads += 1
            else:
                counts.scalar_loads += 1
    return counts


def _objdump_filtered(binary: Path, symbols: tuple[str, ...]) -> str:
    proc = subprocess.run(
        ["objdump", "-dC", "--no-show-raw-insn", str(binary)],
        capture_output=True,
        text=True,
        check=False,
    )
    text = proc.stdout or ""
    if not symbols:
        return text
    # Keep a function body if its demangled name contains any requested symbol.
    chunks: list[str] = []
    current: list[str] = []
    keep = False
    header = re.compile(r"^[0-9a-f]+ <([^>]+)>:", re.IGNORECASE)
    for line in text.splitlines(True):
        match = header.match(line.strip("\n") if line.endswith("\n") else line)
        if match:
            if keep and current:
                chunks.append("".join(current))
            current = [line]
            name = match.group(1)
            keep = any(sym in name for sym in symbols)
        else:
            current.append(line)
    if keep and current:
        chunks.append("".join(current))
    return "".join(chunks) if chunks else text


@dataclass
class ProxyCompile:
    rust_source: Path
    binary: Path
    compile_seconds: float
    log: str
    simd_inline: str
    labeled: str = "llvm-o3-proxy"
    not_a_verdict: str = (
        "rustc -C opt-level=3 proxy of generated Rattle source. "
        "Not a rattle verdict. Do not report these timings as verified-executable."
    )


def compile_rustc_proxy(
    rattle_source: str,
    work: Path,
    *,
    name: str = "kernel",
    simd_inline: str = SIMD_STUB_NEVER,
) -> ProxyCompile:
    rustc = shutil.which("rustc")
    if rustc is None:
        raise RuntimeError("rustc is required for the LLVM -O3 proxy disassembly")
    work.mkdir(parents=True, exist_ok=True)
    rs = work / f"{name}.rs"
    bin_path = work / name
    lowered = rattle_source_to_rustc(rattle_source, simd_inline=simd_inline)
    rs.write_text(lowered)
    import time

    started = time.perf_counter()
    proc = subprocess.run(
        [
            rustc,
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            "-C",
            "lto=fat",
            "-C",
            "codegen-units=1",
            "--edition",
            "2021",
            "-o",
            str(bin_path),
            str(rs),
        ],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"rustc proxy failed ({proc.returncode}):\n{log[-4000:]}")
    return ProxyCompile(
        rust_source=rs,
        binary=bin_path,
        compile_seconds=elapsed,
        log=log,
        simd_inline=simd_inline,
    )


def disassemble_proxy(compiled: ProxyCompile, symbols: tuple[str, ...] = ("run_batch", "eval_tile8", "eval_row", "v_add", "v_select", "load_i32", "store_i32")) -> tuple[str, DisasmCounts]:
    text = _objdump_filtered(compiled.binary, symbols)
    return text, parse_objdump(text)


def compile_c_object(c_source: str, work: Path, *, name: str = "c_kernel") -> tuple[Path, str, float]:
    cc = shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        raise RuntimeError("clang or gcc is required for the C baseline disassembly")
    work.mkdir(parents=True, exist_ok=True)
    src = work / f"{name}.c"
    obj = work / f"{name}.o"
    src.write_text(c_source)
    import time

    started = time.perf_counter()
    proc = subprocess.run(
        [cc, "-O3", "-march=native", "-c", "-o", str(obj), str(src)],
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - started
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise RuntimeError(f"C -O3 compile failed:\n{log}")
    return obj, log, elapsed


def disassemble_c(obj: Path, symbols: tuple[str, ...] = ("rattle_run_buffers",)) -> tuple[str, DisasmCounts]:
    text = _objdump_filtered(obj, symbols)
    return text, parse_objdump(text)


def with_temp_work(fn):
    def wrapped(*args, **kwargs):
        with tempfile.TemporaryDirectory(prefix="rattle-llvm-proxy-") as tmp:
            return fn(Path(tmp), *args, **kwargs)

    return wrapped
