#!/usr/bin/env python3
"""100k/1M-row verified-PIE batch benchmark for Python/SQL decompositions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rattle_core.decompositions.bench import main

if __name__ == "__main__":
    raise SystemExit(main())
