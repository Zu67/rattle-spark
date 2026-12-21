"""Proof-boundary labels for the two Milestone execution artifacts.

The labels exist so callers, logs, and docs cannot mix up:

- a static-PIE produced by ``rattle verdict -O3``, which *is* an end-to-end
  Rattle verdict (with ``main`` using unconfined file I/O), and
- a shared library produced by ``rattle link --unproved --image``, which is
  *not* an end-to-end verdict. ``rattle verdict`` and ``rattle verdict --image``
  refuse exported C functions because foreign callers are not held to
  ``requires``.

Never report a ``.so`` as ``rattle verdict`` unless Rattle actually accepted
that binary under ``rattle verdict``.
"""

from __future__ import annotations

# Process-isolated proved path.
VERDICT_PROVED_PIE = "proved-batch-contract"
PROOF_BOUNDARY_PIE = "rattle verdict -O3 static-PIE"
ARTIFACT_STATIC_PIE = "static-pie"

# In-process callable path. Always unproved.
VERDICT_UNPROVED_SO = "unproved-so"
PROOF_BOUNDARY_SO = "rattle link --unproved --image"
ARTIFACT_SHARED_LIBRARY = "unproved-shared-library"

# Status codes shared by the file kernel and the C ABI.
STATUS_OK = 0
STATUS_OVERFLOW = 1
STATUS_IO = 3
STATUS_MALFORMED = 4

# Integer returned by rattle_proof_boundary() in the generated .so.
PROOF_MODE_UNPROVED_SO = 0

ABI_VERSION = 1
ABI_SYMBOL_RUN = "rattle_run_buffers"
ABI_SYMBOL_PROOF_BOUNDARY = "rattle_proof_boundary"
ABI_SYMBOL_ABI_VERSION = "rattle_abi_version"


def so_is_not_a_verdict() -> str:
    return (
        "This shared library is produced by `rattle link --unproved --image`. "
        "It is not an end-to-end `rattle verdict` artifact. `rattle verdict` "
        "and `rattle verdict --image` refuse exported C functions because "
        "foreign callers are not held to `requires`. Use `compile_project(..., "
        "proved=True)` for a static-PIE that `rattle verdict -O3` actually "
        "accepted."
    )


def reject_proved_shared_library() -> None:
    raise ValueError(so_is_not_a_verdict())


def describe_artifact(*, proved: bool, kind: str, verdict: str) -> str:
    if kind == ARTIFACT_SHARED_LIBRARY or verdict == VERDICT_UNPROVED_SO:
        return (
            f"artifact={ARTIFACT_SHARED_LIBRARY} proved=false "
            f"verdict={VERDICT_UNPROVED_SO} boundary={PROOF_BOUNDARY_SO}"
        )
    if proved:
        return (
            f"artifact={ARTIFACT_STATIC_PIE} proved=true "
            f"verdict={verdict} boundary={PROOF_BOUNDARY_PIE}"
        )
    return (
        f"artifact={ARTIFACT_STATIC_PIE} proved=false "
        f"verdict={verdict} boundary=rattle build --unproved"
    )
