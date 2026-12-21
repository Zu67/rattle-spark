"""Stable Rattle/AnTT identifiers for SQL input columns.

SQL names such as `chunk`, `bytes`, `k`, `row`, `len`, `out`, and `res`
collide with generated Rattle parameters and AnTT binders (F-070). Every
input column is `in_{idx}` in kernels, specs, proofs, SIMD tiles, and the
C ABI struct. `Field.name` stays the external SQL/Arrow name.
"""

from __future__ import annotations


def col_ident(index: int) -> str:
    if index < 0:
        raise ValueError(f"column index must be >= 0, got {index}")
    return f"in_{index}"
