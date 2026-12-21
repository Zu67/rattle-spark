"""Backwards-compatible re-export of `rattle_core.simd_lowering`.

Implementation lives in the language-independent compiler core. This module
keeps every historical `rattle_spark.simd_lowering` import path working.
"""

from __future__ import annotations

import rattle_core.simd_lowering as _impl

globals().update(
    {name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")}
)
__doc__ = _impl.__doc__
