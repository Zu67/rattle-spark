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
    """Tree numbering matches `specs._Spec.emit` (parent, then spec-order children)."""

    root: TNode
    nodes: tuple[TNode, ...]
    helper_indices: frozenset[int]

    def ident(self, index: int) -> str:
        return f"e{index}"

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


def unfolding_names(plan: HelperPlan, root_index: int) -> list[str]:
    names: list[str] = []
    if root_index == 0:
        names.append("agrees")
    else:
        names.append(f"{plan.ident(root_index)}_agrees")
    for index in plan.inlined_indices(root_index):
        names.extend(spec_names_for(plan.nodes[index].expr, plan.ident(index)))
    # Unique, stable order.
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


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
