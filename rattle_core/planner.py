"""Toggleable proof-decomposition strategies for scalar and Variant E SIMD.

Variant E currently emits one monolithic ``eval_tile8`` proof for the whole
expression tree. Deep or wide SIMD kernels (~80+ operators) hit the
proof-checker step budget. This module plans *coarse* helper boundaries
(default 8–16 operators per helper) and optional canonical-DAG lemma reuse
without changing the reference specification.

Strategies A–F are the empirical baselines used for head-to-head scaling
measurements. The default is the hybrid ``F`` (spec-aware coarse chunks plus
canonical DAG sub-lemma reuse). Small trees stay monolithic so existing
kernels do not grow extra helpers.

Scalar 5-op helpers (``helpers.plan_helpers``) are unchanged unless
``apply_to_scalar=True`` on the config. Selecting A–F always affects
Variant E SIMD lowering; scalar lowering is documented below.

Environment overrides (read once per ``resolve_decomposition`` call):

* ``RATTLE_DECOMP_STRATEGY`` — ``A``/``monolithic`` … ``F``/``reusable_dag``
* ``RATTLE_DECOMP_CHUNK`` — integer chunk size ``K`` (clamped to 8–16)

Thread an explicit ``DecompositionConfig`` through codegen/proofs, or use
``using_decomposition`` for tests and benchmarks.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from typing import Iterator, Sequence

from rattle_core.helpers import TNode, is_leaf, number_nodes, op_count
from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    Cast,
    Compare,
    Expr,
    IsNotNull,
    IsNull,
    Not,
    Or,
)
from rattle_core.types import DataType

# Coarse floor: tiny 1–2 op helpers add ``-O3`` call-boundary cost without
# helping the checker. Keep SIMD chunks in this band.
MIN_CHUNK_OPS = 8
MAX_CHUNK_OPS = 16
DEFAULT_CHUNK_OPS = 12
# Stay on the historical single ``eval_tile8`` body at or below this size
# unless strategy F sees repeated DAG subtrees worth extracting.
SMALL_EXPR_OPS = 16
# Shared subtrees smaller than the coarse floor stay inlined.
MIN_REUSE_OPS = 8

_ENV_STRATEGY = "RATTLE_DECOMP_STRATEGY"
_ENV_CHUNK = "RATTLE_DECOMP_CHUNK"


def _clamp(value: int, lo: int, hi: int) -> int:
    if lo > hi:
        lo, hi = hi, lo
    return max(lo, min(hi, int(value)))


class DecompositionStrategy(str, Enum):
    """Empirical SIMD (and optional scalar) proof-decomposition baselines."""

    A_MONOLITHIC = "A"
    B_FIXED_BUDGET = "B"
    C_SIMPLE_ADAPTIVE = "C"
    D_SPEC_AWARE = "D"
    E_COST_BASED = "E"
    F_REUSABLE_DAG = "F"

    @property
    def title(self) -> str:
        return {
            DecompositionStrategy.A_MONOLITHIC: "single proof, no compositional splitting",
            DecompositionStrategy.B_FIXED_BUDGET: "fixed operator-count chunking",
            DecompositionStrategy.C_SIMPLE_ADAPTIVE: "depth/size-adaptive chunking",
            DecompositionStrategy.D_SPEC_AWARE: "split at CASE/COALESCE/boolean boundaries",
            DecompositionStrategy.E_COST_BASED: "proof-cost budget with a coarse floor",
            DecompositionStrategy.F_REUSABLE_DAG: (
                "spec-aware coarse chunks plus canonical DAG sub-lemma reuse"
            ),
        }[self]

    @property
    def slug(self) -> str:
        return {
            DecompositionStrategy.A_MONOLITHIC: "monolithic",
            DecompositionStrategy.B_FIXED_BUDGET: "fixed_budget",
            DecompositionStrategy.C_SIMPLE_ADAPTIVE: "simple_adaptive",
            DecompositionStrategy.D_SPEC_AWARE: "spec_aware",
            DecompositionStrategy.E_COST_BASED: "cost_based",
            DecompositionStrategy.F_REUSABLE_DAG: "reusable_dag",
        }[self]

    @property
    def applies_to_simd(self) -> bool:
        return True

    @property
    def applies_to_scalar(self) -> bool:
        """Scalar 5-op helpers change only when the config opts in."""
        return False


_SLUGS = {item.slug: item for item in DecompositionStrategy}
_ALIASES = {
    "a": DecompositionStrategy.A_MONOLITHIC,
    "b": DecompositionStrategy.B_FIXED_BUDGET,
    "c": DecompositionStrategy.C_SIMPLE_ADAPTIVE,
    "d": DecompositionStrategy.D_SPEC_AWARE,
    "e": DecompositionStrategy.E_COST_BASED,
    "f": DecompositionStrategy.F_REUSABLE_DAG,
    **{item.value.lower(): item for item in DecompositionStrategy},
    **{slug: item for slug, item in _SLUGS.items()},
}


def coerce_strategy(value: DecompositionStrategy | str | None) -> DecompositionStrategy:
    if value is None:
        return DecompositionStrategy.F_REUSABLE_DAG
    if isinstance(value, DecompositionStrategy):
        return value
    key = str(value).strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"unknown decomposition strategy {value!r}; expected A–F or "
        f"{', '.join(item.slug for item in DecompositionStrategy)}"
    )


@dataclass(frozen=True)
class DecompositionConfig:
    """Resolved decomposition options. Defaults are the recommended hybrid."""

    strategy: DecompositionStrategy = DecompositionStrategy.F_REUSABLE_DAG
    chunk_size: int = DEFAULT_CHUNK_OPS
    min_chunk: int = MIN_CHUNK_OPS
    max_chunk: int = MAX_CHUNK_OPS
    small_expr_ops: int = SMALL_EXPR_OPS
    min_reuse_ops: int = MIN_REUSE_OPS
    apply_to_scalar: bool = False
    apply_to_simd: bool = True

    def __post_init__(self) -> None:
        chunk = _clamp(self.chunk_size, self.min_chunk, self.max_chunk)
        if chunk != self.chunk_size:
            object.__setattr__(self, "chunk_size", chunk)

    @property
    def fingerprint(self) -> str:
        return (
            f"{self.strategy.value}:{self.strategy.slug}:k={self.chunk_size}"
            f":scalar={int(self.apply_to_scalar)}:simd={int(self.apply_to_simd)}"
        )


DEFAULT_DECOMPOSITION = DecompositionConfig()

_tls = threading.local()


def _env_strategy() -> DecompositionStrategy | None:
    raw = os.environ.get(_ENV_STRATEGY)
    if not raw:
        return None
    return coerce_strategy(raw)


def _env_chunk() -> int | None:
    raw = os.environ.get(_ENV_CHUNK)
    if not raw:
        return None
    return int(raw)


def resolve_decomposition(
    explicit: DecompositionConfig | DecompositionStrategy | str | None = None,
    *,
    chunk_size: int | None = None,
    apply_to_scalar: bool | None = None,
    apply_to_simd: bool | None = None,
) -> DecompositionConfig:
    """Merge an explicit request, a thread-local override, env, then defaults."""
    if isinstance(explicit, DecompositionConfig):
        cfg = explicit
    else:
        base: DecompositionConfig = getattr(_tls, "config", None) or DEFAULT_DECOMPOSITION
        strategy = coerce_strategy(explicit) if explicit is not None else (
            _env_strategy() or base.strategy
        )
        k = chunk_size if chunk_size is not None else _env_chunk()
        if k is None:
            k = base.chunk_size
        cfg = DecompositionConfig(
            strategy=strategy,
            chunk_size=k,
            min_chunk=base.min_chunk,
            max_chunk=base.max_chunk,
            small_expr_ops=base.small_expr_ops,
            min_reuse_ops=base.min_reuse_ops,
            apply_to_scalar=base.apply_to_scalar,
            apply_to_simd=base.apply_to_simd,
        )
    if apply_to_scalar is not None or apply_to_simd is not None:
        cfg = DecompositionConfig(
            strategy=cfg.strategy,
            chunk_size=cfg.chunk_size,
            min_chunk=cfg.min_chunk,
            max_chunk=cfg.max_chunk,
            small_expr_ops=cfg.small_expr_ops,
            min_reuse_ops=cfg.min_reuse_ops,
            apply_to_scalar=cfg.apply_to_scalar if apply_to_scalar is None else apply_to_scalar,
            apply_to_simd=cfg.apply_to_simd if apply_to_simd is None else apply_to_simd,
        )
    return cfg


def current_decomposition() -> DecompositionConfig:
    return resolve_decomposition(None)


@contextmanager
def using_decomposition(
    strategy: DecompositionConfig | DecompositionStrategy | str | None = None,
    *,
    chunk_size: int | None = None,
    apply_to_scalar: bool | None = None,
    apply_to_simd: bool | None = None,
) -> Iterator[DecompositionConfig]:
    """Temporarily select a strategy for codegen / AnTT (tests and benches)."""
    previous = getattr(_tls, "config", None)
    cfg = resolve_decomposition(
        strategy,
        chunk_size=chunk_size,
        apply_to_scalar=apply_to_scalar,
        apply_to_simd=apply_to_simd,
    )
    _tls.config = cfg
    try:
        yield cfg
    finally:
        if previous is None:
            if hasattr(_tls, "config"):
                delattr(_tls, "config")
        else:
            _tls.config = previous


@dataclass(frozen=True)
class SimdChunk:
    """One coarse SIMD helper: a subtree with its own pre/post spec."""

    index: int
    ident: str
    site_ident: str
    fn_name: str
    ops: int
    canonical: str
    repr_index: int
    reused: bool


@dataclass(frozen=True)
class SimdDecompPlan:
    """Result of planning Variant E SIMD helper boundaries."""

    config: DecompositionConfig
    nodes: tuple[TNode, ...]
    helper_indices: frozenset[int]
    chunks: tuple[SimdChunk, ...]
    reuse_of: tuple[tuple[int, int], ...]
    monolithic: bool
    ident_of: tuple[tuple[int, str], ...] = ()

    def node_ident(self, index: int) -> str:
        for idx, name in self.ident_of:
            if idx == index:
                return name
        return f"e{index}"

    def fn_name_of(self, index: int) -> str | None:
        for chunk in self.chunks:
            if chunk.index == index or (
                chunk.repr_index == index and not chunk.reused
            ):
                return chunk.fn_name
        for chunk in self.chunks:
            if chunk.repr_index == self.repr_index_of(index):
                return chunk.fn_name
        return None

    def repr_index_of(self, index: int) -> int:
        for src, dst in self.reuse_of:
            if src == index:
                return dst
        return index

    def unique_helpers(self) -> tuple[SimdChunk, ...]:
        return tuple(chunk for chunk in self.chunks if not chunk.reused)

    @property
    def helper_count(self) -> int:
        return len(self.unique_helpers())


def _node_can_overflow(expr: Expr) -> bool:
    """Overflow of this node alone (no subtree walk)."""
    if isinstance(expr, Arith) and expr.overflow.traps:
        return True
    return (
        isinstance(expr, Cast)
        and expr.overflow.traps
        and expr.child.dtype is DataType.INT64
        and expr.dtype is DataType.INT32
    )


def proof_cost(expr: Expr, *, overflows: bool | None = None) -> int:
    """Relative AnTT cost: CASE / overflow / nullable predicates outweigh arith.

    Pass ``overflows`` from a bottom-up ``can_ovf_map`` so linear-chain
    planning stays O(N). The default uses only this node's overflow, not
    ``ir.can_overflow``'s quadratic subtree walk.
    """
    if is_leaf(expr):
        return 0
    if isinstance(expr, CaseWhen):
        return 8 + 4 * len(expr.branches)
    if isinstance(expr, (And, Or)):
        return 4
    if isinstance(expr, Compare):
        return 3
    if isinstance(expr, Arith):
        ovf = _node_can_overflow(expr) if overflows is None else overflows
        return 3 if ovf else 1
    return 2


def subtree_proof_cost(expr: Expr) -> int:
    total = 0
    stack = [expr]
    while stack:
        node = stack.pop()
        if is_leaf(node):
            continue
        total += proof_cost(node)
        stack.extend(node.children())
    return total


def is_spec_boundary(expr: Expr) -> bool:
    """Clean semantic cut points: CASE/COALESCE, boolean joins, predicates."""
    if isinstance(expr, CaseWhen):
        return True
    if isinstance(expr, (And, Or)):
        return True
    if isinstance(expr, Compare):
        return True
    return False


def _depth_map(nodes: Sequence[TNode]) -> dict[int, int]:
    depth = {0: 0}
    for node in nodes:
        d = depth.get(node.index, 0)
        for child in node.children:
            depth[child.index] = d + 1
    return depth


def _shape_key(expr: Expr, child_ids: tuple[int, ...]) -> tuple:
    """Interned structural key; equal keys match ``Expr.canonical()`` equality."""
    if isinstance(expr, And):
        return ("and", child_ids)
    if isinstance(expr, Or):
        return ("or", child_ids)
    if isinstance(expr, Compare):
        return ("cmp", expr.op, child_ids)
    if isinstance(expr, Arith):
        return ("arith", expr.op, expr.overflow.value, child_ids)
    if isinstance(expr, CaseWhen):
        return ("case", expr.dtype.value, expr.otherwise is not None, child_ids)
    if isinstance(expr, Cast):
        return ("cast", expr.dtype.value, expr.overflow.value, child_ids)
    if isinstance(expr, IsNull):
        return ("isnull", child_ids)
    if isinstance(expr, IsNotNull):
        return ("isnotnull", child_ids)
    if isinstance(expr, Not):
        return ("not", child_ids)
    return ("node", type(expr).__name__, child_ids)


def _interned_keys(root: TNode) -> dict[int, int]:
    """O(N) interned ids for every TNode; DAG copies share an id."""
    intern: dict[tuple, int] = {}
    ids: dict[int, int] = {}

    def nid(key: tuple) -> int:
        found = intern.get(key)
        if found is not None:
            return found
        assigned = len(intern)
        intern[key] = assigned
        return assigned

    def leaf_id(node: TNode) -> int:
        if node.index in ids:
            return ids[node.index]
        assigned = nid(("leaf", node.expr.canonical()))
        ids[node.index] = assigned
        return assigned

    for node in _post_order(root):
        child_ids = tuple(
            ids[child.index] if child.index in ids else leaf_id(child)
            for child in node.children
        )
        ids[node.index] = nid(_shape_key(node.expr, child_ids))
    if root.index not in ids:
        ids[root.index] = leaf_id(root)
    return ids


def _key_counts(nodes: Sequence[TNode], keys: dict[int, int]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for node in nodes:
        if is_leaf(node.expr):
            continue
        key = keys[node.index]
        counts[key] = counts.get(key, 0) + 1
    return counts


def _subtree_metrics(root: TNode) -> tuple[dict[int, int], dict[int, int]]:
    """Ops and proof-cost of every subtree in one post-order pass.

    ``can_overflow`` is accumulated bottom-up (``can_ovf_map``) so each
    ``proof_cost`` is O(1) instead of walking the subtree again.
    """
    ops: dict[int, int] = {}
    cost: dict[int, int] = {}
    can_ovf_map: dict[int, bool] = {}
    for node in _post_order(root):
        ovf = _node_can_overflow(node.expr)
        n_ops = 1
        n_cost = 0
        for child in node.children:
            child_ovf = can_ovf_map.get(child.index)
            if child_ovf is None:
                child_ovf = _node_can_overflow(child.expr)
                can_ovf_map[child.index] = child_ovf
            ovf = ovf or child_ovf
            if is_leaf(child.expr):
                continue
            n_ops += ops.get(child.index, 1)
            n_cost += cost.get(child.index, 0)
        can_ovf_map[node.index] = ovf
        n_cost += proof_cost(node.expr, overflows=ovf)
        ops[node.index] = n_ops
        cost[node.index] = n_cost
    if is_leaf(root.expr):
        ops[root.index] = 0
        cost[root.index] = 0
    elif root.index not in ops:
        ovf = _node_can_overflow(root.expr)
        ops[root.index] = 1
        cost[root.index] = proof_cost(root.expr, overflows=ovf)
    return ops, cost


def _adaptive_budget(config: DecompositionConfig, depth: int) -> int:
    # Deeper cones back off toward the coarse floor, never below it.
    return max(config.min_chunk, config.chunk_size - depth // 4)


def _child_candidates(node: TNode, helper_indices: set[int]) -> list[TNode]:
    found: list[TNode] = []
    for child in node.children:
        if is_leaf(child.expr) or child.index in helper_indices:
            continue
        found.append(child)
    return found


def _prefer_spec_child(
    node: TNode,
    helper_indices: set[int],
    config: DecompositionConfig,
    *,
    cost: bool,
    inlined_ops: dict[int, int],
    inlined_cost: dict[int, int],
) -> TNode | None:
    candidates = _child_candidates(node, helper_indices)
    if not candidates:
        return None
    bounded = [
        child
        for child in candidates
        if inlined_ops.get(child.index, 0) >= config.min_chunk
    ]
    pool = bounded or candidates
    spec = [child for child in pool if is_spec_boundary(child.expr)]
    ranked = spec or pool

    def key(child: TNode) -> tuple[int, int, int]:
        ops = inlined_ops.get(child.index, 0)
        fan = len(child.children)
        metric = (inlined_cost if cost else inlined_ops).get(child.index, 0)
        return (metric, fan, ops)

    return max(ranked, key=key)


def _largest_child(
    node: TNode,
    helper_indices: set[int],
    *,
    cost: bool,
    inlined_ops: dict[int, int],
    inlined_cost: dict[int, int],
) -> TNode | None:
    candidates = _child_candidates(node, helper_indices)
    if not candidates:
        return None
    table = inlined_cost if cost else inlined_ops
    return max(candidates, key=lambda child: table.get(child.index, 0))


def _post_order(root: TNode) -> list[TNode]:
    post: list[TNode] = []
    stack: list[tuple[TNode, bool]] = [(root, False)]
    while stack:
        node, seen = stack.pop()
        if is_leaf(node.expr):
            continue
        if seen:
            post.append(node)
            continue
        stack.append((node, True))
        for child in reversed(node.children):
            stack.append((child, False))
    return post


def _parent_map(root: TNode) -> dict[int, int]:
    parent: dict[int, int] = {}
    stack = [root]
    while stack:
        node = stack.pop()
        for child in node.children:
            parent[child.index] = node.index
            stack.append(child)
    return parent


def _under_reused_copy(index: int, parent: dict[int, int], reuse: dict[int, int]) -> bool:
    """True when ``index`` sits in a duplicated DAG copy, not the representative."""
    if not reuse:
        return False
    cur: int | None = index
    while cur is not None:
        if cur in reuse:
            return True
        cur = parent.get(cur)
    return False


def _split_helpers(
    root: TNode,
    config: DecompositionConfig,
    depths: dict[int, int],
    reuse: dict[int, int] | None = None,
    existing: set[int] | None = None,
) -> set[int]:
    strategy = config.strategy
    if strategy is DecompositionStrategy.A_MONOLITHIC:
        return set()
    helper_indices: set[int] = set(existing or ())
    parent = _parent_map(root)
    skip = reuse or {}
    use_cost = strategy is DecompositionStrategy.E_COST_BASED
    inlined_ops: dict[int, int] = {}
    inlined_cost: dict[int, int] = {}
    can_ovf_map: dict[int, bool] = {}
    for node in _post_order(root):
        ovf = _node_can_overflow(node.expr)
        n_ops = 1
        n_cost = 0
        for child in node.children:
            child_ovf = can_ovf_map.get(child.index)
            if child_ovf is None:
                child_ovf = _node_can_overflow(child.expr)
                can_ovf_map[child.index] = child_ovf
            ovf = ovf or child_ovf
            if is_leaf(child.expr) or child.index in helper_indices:
                continue
            n_ops += inlined_ops.get(child.index, 1)
            n_cost += inlined_cost.get(child.index, 0)
        can_ovf_map[node.index] = ovf
        n_cost += proof_cost(node.expr, overflows=ovf)
        inlined_ops[node.index] = n_ops
        inlined_cost[node.index] = n_cost
        if _under_reused_copy(node.index, parent, skip):
            continue
        if strategy is DecompositionStrategy.C_SIMPLE_ADAPTIVE:
            budget = _adaptive_budget(config, depths.get(node.index, 0))
        else:
            budget = config.chunk_size
        if use_cost:
            # Cost budget is scaled so a typical arith op still maps near K.
            over = n_cost > budget * 2
        else:
            over = n_ops > budget
        if not over:
            continue
        while True:
            if use_cost:
                still = inlined_cost[node.index] > budget * 2
            else:
                still = inlined_ops[node.index] > budget
            if not still:
                break
            if strategy in (
                DecompositionStrategy.D_SPEC_AWARE,
                DecompositionStrategy.F_REUSABLE_DAG,
            ):
                pick = _prefer_spec_child(
                    node,
                    helper_indices,
                    config,
                    cost=use_cost,
                    inlined_ops=inlined_ops,
                    inlined_cost=inlined_cost,
                )
            else:
                pick = _largest_child(
                    node,
                    helper_indices,
                    cost=use_cost,
                    inlined_ops=inlined_ops,
                    inlined_cost=inlined_cost,
                )
            if pick is None:
                break
            if (
                inlined_ops.get(pick.index, 0) < config.min_chunk
                and not is_spec_boundary(pick.expr)
            ):
                # Never emit a tiny helper; stop rather than violate the floor.
                break
            helper_indices.add(pick.index)
            inlined_ops[node.index] -= inlined_ops.get(pick.index, 0)
            inlined_cost[node.index] -= inlined_cost.get(pick.index, 0)
    return helper_indices


def _dag_reuse_indices(
    nodes: Sequence[TNode],
    config: DecompositionConfig,
    helper_indices: set[int],
    keys: dict[int, int],
    subtree_ops: dict[int, int] | None = None,
) -> tuple[set[int], dict[int, int]]:
    """Extract maximal repeated canonical subtrees; map copies onto the first."""
    counts = _key_counts(nodes, keys)
    parent: dict[int, int] = {}
    for node in nodes:
        for child in node.children:
            parent[child.index] = node.index
    ops = subtree_ops or {}

    candidates: list[TNode] = []
    for node in nodes:
        if is_leaf(node.expr) or node.index == 0:
            continue
        n_ops = ops.get(node.index)
        if n_ops is None:
            n_ops = op_count(node.expr)
        if n_ops < config.min_reuse_ops:
            continue
        key = keys[node.index]
        if counts.get(key, 0) < 2:
            continue
        candidates.append(node)
    cand_ids = {node.index for node in candidates}

    def nested_in_larger_share(index: int) -> bool:
        cur = parent.get(index)
        while cur is not None:
            if cur in cand_ids:
                return True
            cur = parent.get(cur)
        return False

    first: dict[int, int] = {}
    reuse: dict[int, int] = {}
    extra: set[int] = set()
    for node in candidates:
        if nested_in_larger_share(node.index):
            continue
        extra.add(node.index)
        key = keys[node.index]
        if key not in first:
            first[key] = node.index
            continue
        reuse[node.index] = first[key]
    helper_indices |= extra
    return helper_indices, reuse


def plan_simd_decomposition(
    expr: Expr,
    config: DecompositionConfig | DecompositionStrategy | str | None = None,
    *,
    ident_of: dict[int, str] | None = None,
) -> SimdDecompPlan:
    """Choose coarse SIMD helper roots for ``expr`` under ``config``."""
    cfg = resolve_decomposition(config)
    nodes = number_nodes(expr)

    def idents() -> tuple[tuple[int, str], ...]:
        mapping = ident_of or {}
        return tuple((node.index, mapping.get(node.index, f"e{node.index}")) for node in nodes)

    if not nodes:
        return SimdDecompPlan(cfg, (), frozenset(), (), (), True, ())
    root = nodes[0]
    subtree_ops, _subtree_cost = _subtree_metrics(root)
    total_ops = subtree_ops.get(root.index, op_count(expr))
    if cfg.strategy is DecompositionStrategy.A_MONOLITHIC:
        return SimdDecompPlan(cfg, tuple(nodes), frozenset(), (), (), True, idents())
    if not cfg.apply_to_simd:
        return SimdDecompPlan(cfg, tuple(nodes), frozenset(), (), (), True, idents())
    want_reuse = cfg.strategy is DecompositionStrategy.F_REUSABLE_DAG
    keys: dict[int, int] | None = None
    if total_ops <= cfg.small_expr_ops:
        if not want_reuse:
            return SimdDecompPlan(cfg, tuple(nodes), frozenset(), (), (), True, idents())
        keys = _interned_keys(root)
        counts = _key_counts(nodes, keys)
        heavy_reuse = any(
            counts.get(keys[node.index], 0) >= 2
            and subtree_ops.get(node.index, 0) >= cfg.min_reuse_ops
            for node in nodes
            if not is_leaf(node.expr)
        )
        if not heavy_reuse:
            return SimdDecompPlan(cfg, tuple(nodes), frozenset(), (), (), True, idents())

    depths = _depth_map(nodes)
    reuse: dict[int, int] = {}
    helper_indices: set[int] = set()
    # Extract maximal shared subtrees first so later chunking only splits the
    # representative cone (copies become a single helper call).
    if cfg.strategy is DecompositionStrategy.F_REUSABLE_DAG:
        if keys is None:
            keys = _interned_keys(root)
        helper_indices, reuse = _dag_reuse_indices(
            nodes, cfg, helper_indices, keys, subtree_ops=subtree_ops
        )
    helper_indices |= _split_helpers(
        root, cfg, depths, reuse=reuse, existing=set(helper_indices)
    )

    # Never wrap the whole tree as a helper; eval_tile8 is the composition root.
    helper_indices.discard(0)
    reuse.pop(0, None)

    def ident(index: int) -> str:
        if ident_of is not None and index in ident_of:
            return ident_of[index]
        return f"e{index}"

    # Stable helper numbering: unique representatives first, then copies.
    unique_order = sorted(
        idx for idx in helper_indices if reuse.get(idx, idx) == idx
    )
    fn_by_repr = {
        index: f"eval_tile8_part_{pos}" for pos, index in enumerate(unique_order)
    }
    chunks: list[SimdChunk] = []
    reuse_pairs: list[tuple[int, int]] = []
    for index in sorted(helper_indices):
        repr_index = reuse.get(index, index)
        node = nodes[index]
        chunks.append(
            SimdChunk(
                index=index,
                ident=ident(repr_index if index in reuse else index),
                site_ident=ident(index),
                fn_name=fn_by_repr[repr_index],
                ops=subtree_ops.get(node.index, op_count(node.expr)),
                canonical="",
                repr_index=repr_index,
                reused=index in reuse,
            )
        )
        if index in reuse:
            reuse_pairs.append((index, repr_index))

    monolithic = not chunks
    return SimdDecompPlan(
        config=cfg,
        nodes=tuple(nodes),
        helper_indices=frozenset(helper_indices),
        chunks=tuple(chunks),
        reuse_of=tuple(reuse_pairs),
        monolithic=monolithic,
        ident_of=idents(),
    )


def plan_scalar_decomposition(
    expr: Expr,
    config: DecompositionConfig | DecompositionStrategy | str | None = None,
) -> frozenset[int]:
    """Optional scalar helper roots. Empty unless ``apply_to_scalar`` is set.

    Default scalar lowering keeps ``helpers.MAX_INLINE_OPS`` (5). Pass
    ``apply_to_scalar=True`` (or ``using_decomposition(..., apply_to_scalar=True)``)
    to reuse A–F for ``eval_row`` helper placement in scaling benches.
    """
    cfg = resolve_decomposition(config)
    if not cfg.apply_to_scalar:
        return frozenset()
    plan = plan_simd_decomposition(expr, cfg)
    return plan.helper_indices
