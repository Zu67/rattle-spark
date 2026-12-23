"""Backwards-compatible re-export of `rattle_core.planner`.

Implementation lives in the language-independent compiler core. This module
keeps a stable `rattle_spark.planner` import path.
"""

from __future__ import annotations

import rattle_core.planner as _impl

globals().update(
    {name: getattr(_impl, name) for name in dir(_impl) if not name.startswith("__")}
)
__doc__ = _impl.__doc__
