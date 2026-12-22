"""Backwards-compatible re-export of ``rattle_core.decompositions``."""

from __future__ import annotations

import rattle_core.decompositions as _impl

globals().update(
    {name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("_")}
)
__doc__ = _impl.__doc__
