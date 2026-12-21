"""Native oracles for differential tests. Honest about which tools ran."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from rattle_core.evaluate import eval_project
from rattle_core.ir import Project
from rattle_core.types import INT32_MAX, INT32_MIN, INT64_MAX, INT64_MIN, DataType, OverflowError_, OverflowMode, fits_int

OVERFLOW = object()


def tool_status() -> dict[str, object]:
    rattle_bin = None
    rattle_ready = False
    rattle_error = None
    try:
        from rattle_core.toolchain import libraries_ready, rattle_bin as _rattle_bin

        try:
            rattle_bin = str(_rattle_bin())
        except FileNotFoundError as exc:
            rattle_error = str(exc)
        rattle_ready = libraries_ready()
    except Exception as exc:  # pragma: no cover
        rattle_error = str(exc)
    pyspark = False
    try:
        import pyspark  # noqa: F401

        pyspark = True
    except Exception:
        pyspark = False
    gcc = shutil.which("gcc") or shutil.which("clang")
    return {
        "python3": True,
        "node": shutil.which("node"),
        "gcc": gcc,
        "rattle_bin": rattle_bin,
        "rattle_libraries_ready": rattle_ready,
        "rattle_error": rattle_error,
        "pyspark": pyspark,
    }


def python_checked(op: str, left: int, right: int, dtype: DataType) -> object:
    """Fixed-width checked arithmetic. Not arbitrary-precision CPython."""
    if op == "add":
        raw = left + right
    elif op == "sub":
        raw = left - right
    elif op == "mul":
        raw = left * right
    else:
        raise ValueError(op)
    if not fits_int(raw, dtype):
        return OVERFLOW
    return raw


def python_wrapping(op: str, left: int, right: int, dtype: DataType) -> int:
    from rattle_core.types import wrap_int

    if op == "add":
        raw = left + right
    elif op == "sub":
        raw = left - right
    elif op == "mul":
        raw = left * right
    else:
        raise ValueError(op)
    return wrap_int(raw, dtype)


def eval_or_overflow(project: Project, row: tuple) -> object:
    try:
        out = eval_project(project, [row])
        return out[0][0]
    except OverflowError_:
        return OVERFLOW


def node_plain_number(expr_js: str, a: int, b: int) -> Optional[int]:
    """Evaluate a JS expression with real Node ``Number`` (no ``|0`` wrap).

    Used as the oracle for the JS/TS CHECKED default: non-overflowing i32
    results match IEEE Number, overflowing results must trap in the frontend
    rather than silently wrap.
    """
    node = shutil.which("node")
    if node is None:
        return None
    script = f"""
const a = {a};
const b = {b};
const r = ({expr_js});
process.stdout.write(String(r));
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return int(float(proc.stdout)) if "." in proc.stdout else int(proc.stdout)


def node_i32_wrapping(expr_js: str, a: int, b: int) -> Optional[int]:
    """Evaluate an i32 wrapping JS expression with Node ``|0`` / Math.imul semantics.

    ``expr_js`` should be an expression in ``a`` and ``b``. Returns None if node
    is not installed.
    """
    node = shutil.which("node")
    if node is None:
        return None
    script = f"""
function wrap(x) {{ return x | 0; }}
const a = {a} | 0;
const b = {b} | 0;
const r = wrap(({expr_js}));
process.stdout.write(String(r));
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return int(proc.stdout)


def node_checked(expr_bigint: str, a: int, b: int, bits: int) -> Optional[object]:
    """Checked i32/i64 via Node BigInt. Returns OVERFLOW sentinel or int, or None if no node."""
    node = shutil.which("node")
    if node is None:
        return None
    lo = INT32_MIN if bits == 32 else INT64_MIN
    hi = INT32_MAX if bits == 32 else INT64_MAX
    script = f"""
const a = {a}n;
const b = {b}n;
try {{
  const r = {expr_bigint};
  const lo = {lo}n;
  const hi = {hi}n;
  if (r < lo || r > hi) {{ process.stdout.write("OVERFLOW"); }}
  else {{ process.stdout.write(String(r)); }}
}} catch (e) {{
  process.stdout.write("OVERFLOW");
}}
"""
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    if proc.stdout == "OVERFLOW":
        return OVERFLOW
    return int(proc.stdout)


def gcc_checked_i32(expr_c: str, a: int, b: int) -> Optional[object]:
    """Compile a tiny C oracle with gcc/clang. None if neither compiler exists."""
    cc = shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    src = f"""
#include <stdint.h>
#include <stdio.h>
int main(void) {{
  int32_t a = {a};
  int32_t b = {b};
  int64_t r = (int64_t)({expr_c});
  if (r > 2147483647LL || r < -2147483648LL) {{
    fputs("OVERFLOW", stdout);
    return 0;
  }}
  printf("%d", (int)r);
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        cpath = Path(tmp) / "oracle.c"
        binpath = Path(tmp) / "oracle"
        cpath.write_text(src)
        compiled = subprocess.run(
            [cc, "-O0", "-o", str(binpath), str(cpath)],
            capture_output=True,
            text=True,
        )
        if compiled.returncode != 0:
            raise RuntimeError(compiled.stderr)
        ran = subprocess.run([str(binpath)], capture_output=True, text=True)
        if ran.returncode != 0:
            raise RuntimeError(ran.stderr)
        if ran.stdout == "OVERFLOW":
            return OVERFLOW
        return int(ran.stdout)


def calculate_python_ref(a: int, b: int, dtype: DataType = DataType.INT32) -> object:
    """Fixed-width checked reference model for the ``calculate`` workload.

    This is **not** arbitrary-precision CPython. Arithmetic uses
    ``python_checked`` (Fits against ``dtype``) and returns the OVERFLOW
    sentinel when the result does not fit the configured width.
    """
    if a > 100:
        t = python_checked("mul", a, 3, dtype)
        if t is OVERFLOW:
            return OVERFLOW
        return python_checked("add", t, b, dtype)
    return python_checked("sub", a, b, dtype)
