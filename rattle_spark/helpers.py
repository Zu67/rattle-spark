"""Split an expression into helper roots of at most MAX_INLINE_OPS operators.

Rattle's auto-prover hits a cliff around ten inlined operators: `rattle theorem`
fails on `eval_row-returns` / `run_batch-returns-in-Err` once a transparent
`abbrev` spec unfolds a long chain. Each helper inlines at most five IR
operators, and callee helpers stay behind opaque `unfoldable pub` specs so
proofs stay linear in the number of helpers.
"""

from __future__ import annotations

from dataclasses import dataclass

from rattle_spark.ir import (
    And,
    CaseWhen,
    CastNull,
    Column,
    Expr,
    Literal,
    Or,
    origin_of,
)

MAX_INLINE_OPS = 5


def is_leaf(expr: Expr) -> bool:
    return isinstance(expr, (Column, Literal, CastNull))


def op_count(expr: Expr) -> int:
    """Number of non-leaf IR operators in this subtree."""
    if is_leaf(expr):
        return 0
    return 1 + sum(op_count(child) for child in expr.children())


@dataclass(frozen=True)
class TNode:
    expr: Expr
    index: int
    children: tuple["TNode", ...]


@dataclass(frozen=True)
class HelperPlan:
    """Tree numbering matches `specs._Spec.emit` (parent, then spec-order children).

    `spec_index[i]` is the ident number of `nodes[i]` in the root-spec tree.
    Empty means identity (the plan *is* the spec tree). `-1` means the impl
    node has no origin or structural match in the spec tree (F-025/F-036:
    a folded root with no surviving pre-opt subtree).
    """

    root: TNode
    nodes: tuple[TNode, ...]
    helper_indices: frozenset[int]
    spec_index: tuple[int, ...] = ()

    def spec_ident_of(self, index: int) -> int | None:
        if not self.spec_index:
            return index
        mapped = self.spec_index[index]
        return None if mapped < 0 else mapped

    def ident(self, index: int) -> str:
        mapped = self.spec_ident_of(index)
        return f"e{index if mapped is None else mapped}"

    def helper_fn(self, index: int) -> str:
        return f"h_{self.ident(index)}"

    def by_id(self) -> dict[int, TNode]:
        return {id(node.expr): node for node in self.nodes}

    def inlined_indices(self, root_index: int) -> tuple[int, ...]:
        """Nodes whose spec bodies are inlined into the function at `root_index`."""
        found: list[int] = []

        def walk_node(node: TNode, is_root: bool) -> None:
            if not is_root and node.index in self.helper_indices:
                return
            found.append(node.index)
            for child in node.children:
                walk_node(child, False)

        walk_node(self.nodes[root_index], True)
        return tuple(found)

    def extra_helpers(self) -> tuple[TNode, ...]:
        """Helper roots other than eval_row, callees before callers."""
        return tuple(
            self.nodes[index]
            for index in sorted(self.helper_indices, reverse=True)
        )

    def helper_call_count(self, root_index: int) -> int:
        """How many callee helpers the function at `root_index` matches."""
        inlined = set(self.inlined_indices(root_index))
        count = 0
        for index in inlined:
            for child in self.nodes[index].children:
                if child.index in self.helper_indices and child.index != root_index:
                    count += 1
        return count


def plan_helpers(expr: Expr) -> HelperPlan:
    root = _number(expr)
    nodes = _flatten(root)
    helper_indices: set[int] = set()

    def inlined_ops(node: TNode) -> int:
        if is_leaf(node.expr) or node.index in helper_indices:
            return 0
        return 1 + sum(inlined_ops(child) for child in node.children)

    def extract(node: TNode) -> None:
        if is_leaf(node.expr):
            return
        for child in node.children:
            extract(child)
        while inlined_ops(node) > MAX_INLINE_OPS:
            best: TNode | None = None
            best_n = -1
            for child in node.children:
                if is_leaf(child.expr) or child.index in helper_indices:
                    continue
                n = inlined_ops(child)
                if n > best_n:
                    best = child
                    best_n = n
            if best is None:
                break
            helper_indices.add(best.index)

    extract(root)
    return HelperPlan(root=root, nodes=tuple(nodes), helper_indices=frozenset(helper_indices))


def spec_names_for(expr: Expr, ident: str) -> list[str]:
    """AnTT names `_Spec` emits for this node, used on `unfolding` lines."""
    names = [f"{ident}_null", f"{ident}_val", f"{ident}_over"]
    if isinstance(expr, (And, Or)):
        names.append(f"{ident}_skip")
    if isinstance(expr, CaseWhen):
        names.extend([f"{ident}_else_null", f"{ident}_else_val", f"{ident}_else_over"])
        for index in range(len(expr.branches)):
            names.extend(
                [
                    f"{ident}_b{index}_taken",
                    f"{ident}_b{index}_null",
                    f"{ident}_b{index}_val",
                    f"{ident}_b{index}_over",
                ]
            )
    return names


def unfolding_names(plan: HelperPlan, root_index: int, spec_plan: HelperPlan | None = None) -> list[str]:
    names: list[str] = []
    if root_index == 0:
        names.append("agrees")
        if spec_plan is not None:
            names.extend(spec_names_for(spec_plan.nodes[0].expr, spec_plan.ident(0)))
    else:
        names.append(f"{plan.ident(root_index)}_agrees")
    mapped_spec: set[int] = set()
    inlined_spec: list[int] = []
    for index in plan.inlined_indices(root_index):
        spec_id = plan.spec_ident_of(index)
        if spec_id is None and plan.spec_index:
            continue
        if spec_plan is not None and spec_id is not None:
            mapped_spec.add(spec_id)
            inlined_spec.append(spec_id)
            names.extend(spec_names_for(spec_plan.nodes[spec_id].expr, spec_plan.ident(spec_id)))
        else:
            names.extend(spec_names_for(plan.nodes[index].expr, plan.ident(index)))
    # Spec descendants dropped by a semantics-preserving rewrite (F-036
    # constant folding) still have to be opened so grind can see `1+2`.
    if spec_plan is not None:
        for spec_id in inlined_spec:
            for desc in _spec_descendants(spec_plan, spec_id):
                if desc in mapped_spec:
                    continue
                mapped_spec.add(desc)
                names.extend(spec_names_for(spec_plan.nodes[desc].expr, spec_plan.ident(desc)))
    # Unique, stable order.
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _spec_descendants(spec_plan: HelperPlan, spec_id: int) -> list[int]:
    """Spec-tree children of `spec_id` that stay in this function's cone.

    Stop at callee helper roots (F-038) so their `unfoldable pub`
    `eN_null` / `eN_val` / `eN_over` never leak into the caller's
    `unfolding` line.
    """
    found: list[int] = []

    def rec(node: TNode) -> None:
        for child in node.children:
            if child.index in spec_plan.helper_indices:
                continue
            found.append(child.index)
            rec(child)

    rec(spec_plan.nodes[spec_id])
    return found


def all_expression_spec_names(plan: HelperPlan) -> list[str]:
    names = ["agrees"]
    for node in plan.nodes:
        ident = plan.ident(node.index)
        names.extend(spec_names_for(node.expr, ident))
        if node.index in plan.helper_indices:
            names.append(f"{ident}_agrees")
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def number_nodes(expr: Expr) -> tuple[TNode, ...]:
    """Spec-order numbering of `expr` without extracting helpers."""
    return tuple(_flatten(_number(expr)))


def match_spec_indices(impl_nodes: tuple[TNode, ...], spec_nodes: tuple[TNode, ...]) -> tuple[int, ...]:
    """Bind each impl node to a pre-opt spec node.

    Prefer `_origin` stamped before optimization (F-036) so a semantics-
    preserving rewrite inside a surviving helper (constant folding `1+2`
    to `3`) still maps onto the original subtree. Fall back to canonical
    form, first-unused in spec-order, so a live else-chain matches the
    else-chain in a pre-opt CASE that still contains a dead overflowing
    THEN (F-025).
    """
    unused = list(range(len(spec_nodes)))
    by_origin: dict[int, list[int]] = {}
    for spec_i, spec_node in enumerate(spec_nodes):
        origin = origin_of(spec_node.expr)
        if origin is not None:
            by_origin.setdefault(origin, []).append(spec_i)
    mapped: list[int] = []
    for node in impl_nodes:
        found = -1
        origin = origin_of(node.expr)
        if origin is not None:
            for spec_i in by_origin.get(origin, ()):
                if spec_i in unused:
                    found = spec_i
                    unused.remove(spec_i)
                    break
        if found < 0:
            target = node.expr.canonical()
            for pos, spec_i in enumerate(unused):
                if spec_nodes[spec_i].expr.canonical() == target:
                    found = spec_i
                    unused.pop(pos)
                    break
        mapped.append(found)
    return tuple(mapped)


def aligned_plans(impl_expr: Expr, spec_expr: Expr) -> tuple[HelperPlan, HelperPlan]:
    """Helpers from the body tree, bound to the root-spec tree by origin.

    Helper functions are planned on `impl_expr` (the kernel body). Their
    `eN` ident numbers are the matching nodes in `spec_expr`, which is the
    frozen pre-optimization tree used for `agrees` / `run_batch`. Binding
    uses pre-opt subtree origin when present so constant folding inside a
    helper still agrees with the original spec node (F-036); otherwise
    structural identity (F-025).
    """
    impl = plan_helpers(impl_expr)
    if impl_expr.canonical() == spec_expr.canonical():
        return impl, impl
    spec_nodes = number_nodes(spec_expr)
    mapping = match_spec_indices(impl.nodes, spec_nodes)
    unmatched_helpers = [
        index for index in impl.helper_indices if mapping[index] < 0
    ]
    if unmatched_helpers:
        raise RuntimeError(
            "F-025: helper roots "
            + ", ".join(f"e{index}" for index in sorted(unmatched_helpers))
            + " have no structural match in the pre-optimization spec tree"
        )
    impl_aligned = HelperPlan(
        root=impl.root,
        nodes=impl.nodes,
        helper_indices=impl.helper_indices,
        spec_index=mapping,
    )
    spec_helpers = frozenset(mapping[index] for index in impl.helper_indices)
    spec_plan = HelperPlan(
        root=spec_nodes[0],
        nodes=spec_nodes,
        helper_indices=spec_helpers,
    )
    return impl_aligned, spec_plan


def _number(expr: Expr) -> TNode:
    counter = [0]

    def rec(node: Expr) -> TNode:
        index = counter[0]
        counter[0] += 1
        if isinstance(node, CaseWhen):
            otherwise = rec(node.otherwise) if node.otherwise is not None else None
            rev: list[tuple[TNode, TNode]] = []
            for cond, value in reversed(list(node.branches)):
                rev.append((rec(cond), rec(value)))
            branches = list(reversed(rev))
            kids: list[TNode] = []
            for cond_t, value_t in branches:
                kids.append(cond_t)
                kids.append(value_t)
            if otherwise is not None:
                kids.append(otherwise)
            return TNode(node, index, tuple(kids))
        return TNode(node, index, tuple(rec(child) for child in node.children()))

    return rec(expr)


def _flatten(root: TNode) -> list[TNode]:
    nodes: list[TNode] = []

    def walk_spec(node: TNode) -> None:
        nodes.append(node)
        if isinstance(node.expr, CaseWhen):
            otherwise = node.expr.otherwise
            n_branches = len(node.expr.branches)
            ir_kids = node.children
            # children() order: cond0, val0, ..., otherwise. Spec order is
            # otherwise, then reversed (cond, val) pairs.
            if otherwise is not None:
                walk_spec(ir_kids[-1])
            for index in range(n_branches - 1, -1, -1):
                walk_spec(ir_kids[2 * index])
                walk_spec(ir_kids[2 * index + 1])
        else:
            for child in node.children:
                walk_spec(child)

    walk_spec(root)
    return nodes
