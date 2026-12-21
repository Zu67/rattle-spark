"""Named kernel implementation styles for verified superoptimization search.

Every style emits a different `eval_row` / `run_batch` body. The AnTT root
contracts (`agrees` / `batch_agrees`) are generated from the frozen
pre-optimization IR and must be byte-identical across styles.
"""

from __future__ import annotations

from enum import Enum


class KernelVariant(str, Enum):
    """Implementation styles searched by `rattle_spark.superopt`."""

    A_BASELINE = "A"
    B_BRANCHLESS = "B"
    C_CHUNKED = "C"
    D_HYBRID = "D"
    E_SIMD = "E"

    @property
    def title(self) -> str:
        return {
            KernelVariant.A_BASELINE: "baseline unchecked RSO1 row loop",
            KernelVariant.B_BRANCHLESS: "branchless / cmov-friendly CASE",
            KernelVariant.C_CHUNKED: "8-row all-valid validity fast path",
            KernelVariant.D_HYBRID: "unrolled branchless + chunked fast path",
            KernelVariant.E_SIMD: "IR-to-SIMD-tile 8-lane lowering via rattle_simd_lib",
        }[self]

    @property
    def branchless(self) -> bool:
        return self in (KernelVariant.B_BRANCHLESS, KernelVariant.D_HYBRID)

    @property
    def chunked(self) -> bool:
        return self in (
            KernelVariant.C_CHUNKED,
            KernelVariant.D_HYBRID,
            KernelVariant.E_SIMD,
        )

    @property
    def unroll(self) -> bool:
        return self is KernelVariant.D_HYBRID

    @property
    def simd(self) -> bool:
        return self is KernelVariant.E_SIMD


# Superopt search set stays A–D. SIMD is an extra candidate, not a default search axis.
VARIANTS: tuple[KernelVariant, ...] = (
    KernelVariant.A_BASELINE,
    KernelVariant.B_BRANCHLESS,
    KernelVariant.C_CHUNKED,
    KernelVariant.D_HYBRID,
)
SIMD_VARIANT = KernelVariant.E_SIMD
DEFAULT_VARIANT = KernelVariant.A_BASELINE
