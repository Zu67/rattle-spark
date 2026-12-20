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

    @property
    def title(self) -> str:
        return {
            KernelVariant.A_BASELINE: "baseline unchecked RSO1 row loop",
            KernelVariant.B_BRANCHLESS: "branchless / cmov-friendly CASE",
            KernelVariant.C_CHUNKED: "8-row masked chunk helper (mixed-NULL, one-byte validity)",
            KernelVariant.D_HYBRID: "unrolled branchless + masked 8-row chunk helper",
        }[self]

    @property
    def branchless(self) -> bool:
        return self in (KernelVariant.B_BRANCHLESS, KernelVariant.D_HYBRID)

    @property
    def chunked(self) -> bool:
        return self in (KernelVariant.C_CHUNKED, KernelVariant.D_HYBRID)

    @property
    def unroll(self) -> bool:
        return self is KernelVariant.D_HYBRID


VARIANTS: tuple[KernelVariant, ...] = tuple(KernelVariant)
DEFAULT_VARIANT = KernelVariant.A_BASELINE


def coerce_variant(variant: KernelVariant | str | None = None) -> KernelVariant:
    if variant is None:
        return DEFAULT_VARIANT
    if isinstance(variant, KernelVariant):
        return variant
    return KernelVariant(variant)
