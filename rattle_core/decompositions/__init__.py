"""Verified Python and SQL decompositions with orig==decomp Rattle proofs."""

from rattle_core.decompositions.domain import (
    DomainResult,
    Witness,
    check_equivalent,
    require_equivalent,
    require_rejected,
    union_rows,
)
from rattle_core.decompositions.engine import (
    SOUND_RULES,
    Decomposition,
    Stage,
    catalog_rules,
    decompose,
    decompose_pair,
)
from rattle_core.decompositions.negative import NEGATIVE_CASES, mutate_first_helper_source
from rattle_core.decompositions.packages import (
    ProofPackage,
    emit_package,
    prove_package,
    rattle_available,
    write_package,
)
from rattle_core.decompositions.workloads import (
    CROSS_WORKLOADS,
    PYTHON_WORKLOADS,
    SQL_WORKLOADS,
    WORKLOADS,
)

__all__ = [
    "CROSS_WORKLOADS",
    "DomainResult",
    "Decomposition",
    "NEGATIVE_CASES",
    "PYTHON_WORKLOADS",
    "ProofPackage",
    "SOUND_RULES",
    "SQL_WORKLOADS",
    "Stage",
    "WORKLOADS",
    "Witness",
    "catalog_rules",
    "check_equivalent",
    "decompose",
    "decompose_pair",
    "emit_package",
    "mutate_first_helper_source",
    "prove_package",
    "rattle_available",
    "require_equivalent",
    "require_rejected",
    "union_rows",
    "write_package",
]
