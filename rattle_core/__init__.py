"""Language-independent verified compiler core.

Frontends (Spark/SQL, Python, JS/TS, C-like) lower into this IR. Rattle
codegen, AnTT proofs, and SIMD lowering live here. The frontend/parser is
TCB; Rattle/AnTT prove IR → machine code, not source → IR.
"""

from rattle_core.errors import SemanticsError, UnsupportedLanguageFeatureError
from rattle_core.ir import Project, ir_equivalent, semantic_canonical
from rattle_core.types import DataType, Field, OverflowMode

__all__ = [
    "DataType",
    "Field",
    "OverflowMode",
    "Project",
    "SemanticsError",
    "UnsupportedLanguageFeatureError",
    "ir_equivalent",
    "semantic_canonical",
]
__version__ = "0.2.0"
