#!/usr/bin/env python3
"""Emit orig==decomp Rattle packages and reject unsound rewrites."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_core.decompositions.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
