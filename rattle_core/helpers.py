"""Split an expression into helper roots of at most MAX_INLINE_OPS operators.

Rattle's auto-prover hits a cliff around ten inlined operators: `rattle theorem`
fails on `eval_row-returns` / `run_batch-returns-in-Err` once a transparent
`abbrev` spec unfolds a long chain. Each helper inlines at most five IR
operators, nested CASE is its own helper, and callee helpers stay behind
opaque `unfoldable pub` specs so proofs stay linear in the number of helpers.

Identity rewrites (`x+0`, `and-same` after not-compare) lift a helper onto
the outer spec node they replaced, so `Fits 32 (x +ℤ 0)` is discharged
inside `h_e5` rather than in `eval_row` next to several CASE branches.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rattle_core.ir import (
    And,
    Arith,
    CaseWhen,
    CastNull,
    Column,
    Compare,
    Expr,
    Literal,
    Not,
    Or,
    can_overflow,
    is_literal_false,
    is_literal_true,
    origin_of,
    walk,
)

MAX_INLINE_OPS = 5
# tax_bracket eval_row unfolds ~61 names and proves. A single grind goal
# that also has to discharge `Fits 32 (x +ℤ 0)` / `2^this_target.are_powers`
# falls over somewhere past ~80–100 names (clamped_kpi eval_row was 269).
# and-same of two copies of `w` opens both orig subtrees (~74 names).
MAX_UNFOLD_NAMES = 80
# Split a cone once it exceeds the previous 70-name grind ceiling so a
# Compare of a 4-op arith becomes `h_e59` + `w > 100`. tax_bracket
# eval_row (~61) stays under this and is not split further.
_SPLIT_UNFOLD_NAMES = 70

_NEGATE_CMP = {
    "gt": "le",
    "ge": "lt",
    "lt": "ge",
    "le": "gt",
    "eq": "neq",
    "neq": "eq",
}


def is_leaf(expr: Expr) -> bool:
    return isinstance(expr, (Column, Literal, CastNull))


def op_count(expr: Expr) -> int:
    """Number of non-leaf IR operators in this subtree."""
    total = 0
    stack = [expr]
    while stack:
        node = stack.pop()
        if is_leaf(node):
            continue
        total += 1
        stack.extend(node.children())
    return total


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
        stack: list[tuple[TNode, bool]] = [(self.nodes[root_index], True)]
        while stack:
            node, is_root = stack.pop()
            if not is_root and node.index in self.helper_indices:
                continue
            found.append(node.index)
            for child in reversed(node.children):
                stack.append((child, False))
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

    def overflow_return_site_count(self, root_index: int, *, branchless: bool = False) -> int:
        """How many ``if overflow { return Err(1); }`` sites ``_Emit`` writes.

        Matches codegen: one trailing site in ``_emit_fn``, plus one before
        each right-hand helper on inlined ``Add``/``Sub``/``Mul``/compare
        and on the And/Or skip-else. Shareable overflow-free nodes are
        emitted once per function (same as ``_Emit.shared``). Count is ≥ 1.
        """
        helper_ids = {id(self.nodes[index].expr) for index in self.helper_indices}
        shareable = _shareable_keys(self.nodes[0].expr)
        seen_shared: set[str] = set()

        def contains_helper(expr: Expr) -> bool:
            stack = [expr]
            while stack:
                node = stack.pop()
                if id(node) in helper_ids:
                    return True
                stack.extend(node.children())
            return False

        count = 1
        for index in self.inlined_indices(root_index):
            expr = self.nodes[index].expr
            if not can_overflow(expr):
                key = expr.canonical()
                if key in shareable:
                    if key in seen_shared:
                        continue
                    seen_shared.add(key)
            if isinstance(expr, (Arith, Compare)):
                right = expr.right
                gate_right = (
                    not branchless or can_overflow(right) or contains_helper(right)
                )
                if gate_right and contains_helper(right):
                    count += 1
            elif isinstance(expr, (And, Or)):
                right = expr.right
                if branchless and not can_overflow(right):
                    continue
                if contains_helper(right):
                    count += 1
        return count


def plan_helpers(expr: Expr) -> HelperPlan:
    root = _number(expr)
    nodes = _flatten(root)
    helper_indices: set[int] = set()

    def inlined_ops(node: TNode) -> int:
        total = 0
        stack = [node]
        while stack:
            cur = stack.pop()
            if is_leaf(cur.expr) or cur.index in helper_indices:
                continue
            total += 1
            stack.extend(cur.children)
        return total

    post: list[TNode] = []
    walk_stack: list[tuple[TNode, bool]] = [(root, False)]
    while walk_stack:
        node, seen = walk_stack.pop()
        if is_leaf(node.expr):
            continue
        if seen:
            post.append(node)
            continue
        walk_stack.append((node, True))
        for child in reversed(node.children):
            walk_stack.append((child, False))

    for node in post:
        # Nested CASE is its own grind cone (branches + inner arith). Leaving
        # it inlined next to sibling helper calls (risk_score `h_e14`) blows
        # the single-goal SMT budget even when inlined_ops stays at 5.
        for child in node.children:
            if isinstance(child.expr, CaseWhen) and child.index not in helper_indices:
                helper_indices.add(child.index)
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

    # Optional A–F coarse roots for scalar eval_row scaling benches. Default
    # configs leave this empty so the 5-op split is unchanged.
    from rattle_core.planner import plan_scalar_decomposition

    extra = plan_scalar_decomposition(expr)
    if extra:
        helper_indices |= set(extra)
        helper_indices.discard(0)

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


def called_helper_spec_ids(plan: HelperPlan, root_index: int) -> frozenset[int]:
    """Spec ident numbers of helpers this function's body actually calls.

    A nested spec helper that the body inlines (does not ``match h_eN``) is
    not a callee: its ``eN_*`` must stay on this function's ``unfolding``
    line so grind can see the inlined cone.
    """
    found: set[int] = set()
    inlined = set(plan.inlined_indices(root_index))
    for index in inlined:
        for child in plan.nodes[index].children:
            if child.index in plan.helper_indices and child.index != root_index:
                spec_id = plan.spec_ident_of(child.index)
                if spec_id is not None:
                    found.add(spec_id)
    return frozenset(found)


def duplicated_callee_spec_ids(
    plan: HelperPlan,
    root_index: int,
    spec_plan: HelperPlan | None,
) -> frozenset[int]:
    """Callee helpers that also appear as a non-callee copy in this spec cone.

    ``boolean:and-same`` / ``or-same`` leave two orig copies of the same
    subtree (``e59`` vs ``e68``). The body calls one helper, so F-038 would
    keep that helper opaque; grind then cannot see ``e59 ≡ e68``. Open the
    duplicated callee's orig symbols in this function's ``unfolding`` line.
    """
    if spec_plan is None:
        return frozenset()
    callees = called_helper_spec_ids(plan, root_index)
    if not callees:
        return frozenset()
    by_canon: dict[str, int] = {}
    for cid in callees:
        if cid < len(spec_plan.nodes):
            by_canon[spec_plan.nodes[cid].expr.canonical()] = cid
    starts: list[int] = []
    for index in plan.inlined_indices(root_index):
        spec_id = plan.spec_ident_of(index)
        if spec_id is not None:
            starts.append(spec_id)
    found: set[int] = set()
    for spec_id in starts:
        for desc in _spec_descendants(spec_plan, spec_id, stop_at=callees):
            canon = spec_plan.nodes[desc].expr.canonical()
            if canon in by_canon:
                found.add(by_canon[canon])
    return frozenset(found)


def unfolding_names(plan: HelperPlan, root_index: int, spec_plan: HelperPlan | None = None) -> list[str]:
    names: list[str] = []
    mapped_spec: set[int] = set()
    inlined_spec: list[int] = []
    if root_index == 0:
        names.append("agrees")
        if spec_plan is not None:
            names.extend(spec_names_for(spec_plan.nodes[0].expr, spec_plan.ident(0)))
            # Root-level rewrites (``e0 = e1 + e40 → e1`` via add-zero, CASE
            # same-branch, …) bind impl node 0 to an inner spec_id. Spec node
            # 0's names are opened above; it must also be a walk start so
            # dropped siblings (``e40`` of ``IF(cap > floor, 0, 0)``) unfold
            # into ``eval_row-returns``. Stop at ``walk_stop`` still applies.
            mapped_spec.add(0)
            inlined_spec.append(0)
    else:
        names.append(f"{plan.ident(root_index)}_agrees")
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
    # Non-root helpers: the helper's own spec root is normally in
    # ``inlined_indices(root_index)``. If a rewrite rebound it away, still
    # walk that spec node so dropped siblings of the helper root unfold.
    if root_index != 0 and spec_plan is not None:
        own = plan.spec_ident_of(root_index)
        if own is not None and own not in mapped_spec:
            mapped_spec.add(own)
            inlined_spec.append(own)
            names.extend(spec_names_for(spec_plan.nodes[own].expr, spec_plan.ident(own)))
    # Spec descendants dropped by a semantics-preserving rewrite (F-036
    # constant folding) still have to be opened so grind can see `1+2`.
    # Stop only at helpers this function calls (F-038), except when the
    # same orig subtree also appears as a non-callee copy (and-same):
    # those callee symbols must unfold so grind can equate the two copies.
    stop_at = called_helper_spec_ids(plan, root_index)
    walk_stop = stop_at - duplicated_callee_spec_ids(plan, root_index, spec_plan)
    if spec_plan is not None:
        for spec_id in inlined_spec:
            for desc in _spec_descendants(spec_plan, spec_id, stop_at=walk_stop):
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


def _spec_descendants(
    spec_plan: HelperPlan,
    spec_id: int,
    stop_at: frozenset[int] | None = None,
) -> list[int]:
    """Spec-tree children of `spec_id` that stay in this function's cone.

    Stop at callee helper roots (F-038) so their `unfoldable pub`
    `eN_null` / `eN_val` / `eN_over` never leak into the caller's
    `unfolding` line. ``stop_at`` defaults to every spec helper; callers
    that know the body should pass only the helpers this function calls.
    """
    blocked = spec_plan.helper_indices if stop_at is None else stop_at
    found: list[int] = []
    stack = list(reversed(spec_plan.nodes[spec_id].children))
    while stack:
        child = stack.pop()
        if child.index in blocked:
            continue
        found.append(child.index)
        stack.extend(reversed(child.children))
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


def _impl_parent_map(nodes: tuple[TNode, ...]) -> dict[int, int]:
    parent: dict[int, int] = {}
    for node in nodes:
        for child in node.children:
            parent[child.index] = node.index
    return parent


def _impl_ancestors(parent: dict[int, int], index: int) -> list[int]:
    found: list[int] = []
    cur = parent.get(index)
    while cur is not None:
        found.append(cur)
        cur = parent.get(cur)
    return found


def _spec_subtree_indices(spec_nodes: tuple[TNode, ...], spec_i: int) -> set[int]:
    found: set[int] = set()
    stack = [spec_nodes[spec_i]]
    while stack:
        node = stack.pop()
        found.add(node.index)
        stack.extend(node.children)
    return found


def _rebind_helpers_to_caller_cones(
    impl: HelperPlan,
    spec_nodes: tuple[TNode, ...],
    mapping: tuple[int, ...],
) -> tuple[int, ...]:
    """Prefer a spec node in this helper's impl-parent cone.

    Shared IR objects (a Python local used twice) stamp one ``_origin`` and
    greedy first-unused matching binds a helper to the first spec walk of
    that object. After CASE flatten, a sibling helper can then land *inside*
    that cone even though the body calls it from ``eval_row``. Rebind each
    helper (deepest first) to a same-shape spec node under its caller, and
    never to a spec node strictly inside a sibling helper's cone.
    """
    if not impl.helper_indices:
        return mapping
    mapped = list(mapping)
    parent = _impl_parent_map(impl.nodes)
    depth = {h: len(_impl_ancestors(parent, h)) for h in impl.helper_indices}
    for helper in sorted(impl.helper_indices, key=lambda h: (-depth[h], h)):
        ancestors = set(_impl_ancestors(parent, helper))
        cone: set[int] | None = None
        for anc in _impl_ancestors(parent, helper):
            spec_anc = mapped[anc] if anc < len(mapped) else -1
            if spec_anc >= 0:
                cone = _spec_subtree_indices(spec_nodes, spec_anc)
                break
        if cone is None:
            cone = set(range(len(spec_nodes)))
        blocked: set[int] = set()
        for other in impl.helper_indices:
            if other == helper or other in ancestors:
                continue
            spec_other = mapped[other]
            if spec_other >= 0:
                blocked |= _spec_subtree_indices(spec_nodes, spec_other)
        expr = impl.nodes[helper].expr
        origin = origin_of(expr)
        canon = expr.canonical()
        candidates: list[int] = []
        for spec_i in sorted(cone):
            if spec_i in blocked:
                continue
            if spec_nodes[spec_i].expr.canonical() != canon:
                continue
            candidates.append(spec_i)
        if not candidates:
            continue
        origin_hits = [
            spec_i
            for spec_i in candidates
            if origin is not None and origin_of(spec_nodes[spec_i].expr) == origin
        ]
        chosen = origin_hits[0] if origin_hits else candidates[0]
        if chosen == mapped[helper]:
            continue
        previous = mapped[helper]
        for index, spec_i in enumerate(mapped):
            if index != helper and spec_i == chosen:
                mapped[index] = previous
                break
        mapped[helper] = chosen
    return tuple(mapped)


def _nonnull_int_lit(expr: Expr, value: int) -> bool:
    return isinstance(expr, Literal) and expr.value == value and not expr.nullable


def _and_redundant_not_compare(expr: And) -> bool:
    """``NOT (a op b) AND (a nop b)`` (or swapped) — and-same after not-compare."""

    def pair(neg: Expr, cmp: Expr) -> bool:
        if not (
            isinstance(neg, Not)
            and isinstance(neg.child, Compare)
            and isinstance(cmp, Compare)
        ):
            return False
        flipped = _NEGATE_CMP.get(neg.child.op)
        return (
            flipped == cmp.op
            and neg.child.left.canonical() == cmp.left.canonical()
            and neg.child.right.canonical() == cmp.right.canonical()
        )

    return pair(expr.left, expr.right) or pair(expr.right, expr.left)


def _is_identity_wrapper(parent: TNode, child_spec_id: int) -> bool:
    """True when ``parent`` is a sound identity rewrite of ``child_spec_id``.

    ``add-zero`` / ``sub-zero`` / ``mul-one`` replace ``e5 = e6 + 0`` with
    ``e6``. Binding the helper to the inner child leaves ``Fits 32 (e6 + 0)``
    in the caller. The same happens for ``and-true`` / ``or-false`` /
    ``and-same`` and for ``x AND NOT (negated x)`` after not-compare.
    """
    expr = parent.expr
    child_ids = {child.index for child in parent.children}
    if child_spec_id not in child_ids:
        return False
    if isinstance(expr, Arith):
        if expr.op == "add":
            if _nonnull_int_lit(expr.right, 0) and parent.children[0].index == child_spec_id:
                return True
            if _nonnull_int_lit(expr.left, 0) and parent.children[1].index == child_spec_id:
                return True
        elif expr.op == "sub":
            if _nonnull_int_lit(expr.right, 0) and parent.children[0].index == child_spec_id:
                return True
        elif expr.op == "mul":
            if _nonnull_int_lit(expr.right, 1) and parent.children[0].index == child_spec_id:
                return True
            if _nonnull_int_lit(expr.left, 1) and parent.children[1].index == child_spec_id:
                return True
        return False
    if isinstance(expr, And):
        if is_literal_true(expr.right) and parent.children[0].index == child_spec_id:
            return True
        if is_literal_true(expr.left) and parent.children[1].index == child_spec_id:
            return True
        if expr.left.canonical() == expr.right.canonical():
            return True
        return _and_redundant_not_compare(expr)
    if isinstance(expr, Or):
        if is_literal_false(expr.right) and parent.children[0].index == child_spec_id:
            return True
        if is_literal_false(expr.left) and parent.children[1].index == child_spec_id:
            return True
        if expr.left.canonical() == expr.right.canonical():
            return True
        return False
    if isinstance(expr, CaseWhen) and expr.otherwise is not None and expr.branches:
        if any(can_overflow(cond) for cond, _ in expr.branches):
            return False
        values = [value for _, value in expr.branches]
        values.append(expr.otherwise)
        key = values[0].canonical()
        if any(value.canonical() != key for value in values):
            return False
        # Only lift when ``v`` is a leaf: a CASE of two fat copies would dump
        # duplicated spec arith into the helper and blow the grind cone.
        if not is_leaf(values[0]):
            return False
        return any(
            child.index == child_spec_id and child.expr.canonical() == key
            for child in parent.children
        )
    return False


def _shareable_keys(expr: Expr) -> set[str]:
    """Canonical keys codegen CSE-lets at depth 0 (overflow-free, used twice)."""
    counts: dict[str, int] = {}
    for node in walk(expr):
        if isinstance(node, (Column, Literal, CastNull)):
            continue
        if can_overflow(node):
            continue
        key = node.canonical()
        counts[key] = counts.get(key, 0) + 1
    return {key for key, n in counts.items() if n > 1}


def _identity_parent_spec_id(
    spec_nodes: tuple[TNode, ...],
    parent_map: dict[int, int],
    spec_id: int,
) -> int | None:
    parent_id = parent_map.get(spec_id)
    if parent_id is None or parent_id == 0:
        return None
    parent = spec_nodes[parent_id]
    if _is_identity_wrapper(parent, spec_id):
        return parent_id
    # ``NOT (NOT x)``: bind through both Nots onto the outer node.
    if isinstance(parent.expr, Not):
        grand_id = parent_map.get(parent_id)
        if (
            grand_id is not None
            and grand_id != 0
            and isinstance(spec_nodes[grand_id].expr, Not)
        ):
            return grand_id
    return None


def _lift_helpers_through_identity_parents(
    impl: HelperPlan,
    spec_nodes: tuple[TNode, ...],
    mapping: tuple[int, ...],
) -> tuple[int, ...]:
    """Prefer the outer spec node an identity rewrite replaced.

    ``inherit_origin`` does not overwrite an existing child origin, so
    ``add-zero`` cannot stamp ``e5`` onto shared ``e6``. Lift the helper's
    spec ident to that parent so ``h_e5`` proves ``e5_agrees`` (including
    ``Fits 32 (e6_val +ℤ 0)``) instead of pushing it into ``eval_row``.
    """
    if not impl.helper_indices:
        return mapping
    mapped = list(mapping)
    parent_map = _impl_parent_map(spec_nodes)
    impl_parent = _impl_parent_map(impl.nodes)
    depth = {h: len(_impl_ancestors(impl_parent, h)) for h in impl.helper_indices}
    for helper in sorted(impl.helper_indices, key=lambda h: (-depth[h], h)):
        spec_id = mapped[helper]
        if spec_id < 0:
            continue
        helper_specs = {
            mapped[h] for h in impl.helper_indices if h != helper and mapped[h] >= 0
        }
        while True:
            nxt = _identity_parent_spec_id(spec_nodes, parent_map, spec_id)
            if nxt is None or nxt in helper_specs:
                break
            previous = spec_id
            for index, other in enumerate(mapped):
                if index != helper and other == nxt:
                    mapped[index] = previous
                    break
            mapped[helper] = nxt
            spec_id = nxt
    return tuple(mapped)


def _plans_with_mapping(
    impl: HelperPlan,
    spec_nodes: tuple[TNode, ...],
    mapping: tuple[int, ...],
    helper_indices: frozenset[int] | None = None,
) -> tuple[HelperPlan, HelperPlan]:
    helpers = impl.helper_indices if helper_indices is None else helper_indices
    impl_aligned = HelperPlan(
        root=impl.root,
        nodes=impl.nodes,
        helper_indices=helpers,
        spec_index=mapping,
    )
    spec_helpers = frozenset(
        mapping[index] for index in helpers if index < len(mapping) and mapping[index] >= 0
    )
    spec_plan = HelperPlan(
        root=spec_nodes[0],
        nodes=spec_nodes,
        helper_indices=spec_helpers,
    )
    return impl_aligned, spec_plan


def _extract_heavy_spec_helpers(
    impl: HelperPlan,
    spec_nodes: tuple[TNode, ...],
    mapping: tuple[int, ...],
) -> tuple[HelperPlan, tuple[int, ...]]:
    """Split inlined children whose spec cones blow ``_SPLIT_UNFOLD_NAMES``.

    ``plan_helpers`` budgets impl ``op_count``. Identity rewrites and
    duplicated spec CASE copies (SQL expanding a local) inflate the
    *spec* unfolding line without adding impl ops. Extract the heaviest
    mapped child until each function's unfolding fits, or no child helps.
    A split that only drops impl ops is kept even when unfolding stays
    large (``boolean:and-same`` reopens the callee copy).
    """
    helper_indices = set(impl.helper_indices)
    mapped = list(mapping)
    stuck: set[int] = set()
    for _ in range(len(impl.nodes)):
        cur_impl, spec_plan = _plans_with_mapping(
            impl, spec_nodes, tuple(mapped), frozenset(helper_indices)
        )
        grew = False
        for root in (0, *sorted(helper_indices, reverse=True)):
            if root in stuck:
                continue
            names = unfolding_names(cur_impl, root, spec_plan=spec_plan)
            if len(names) <= _SPLIT_UNFOLD_NAMES:
                continue
            before = len(names)
            before_ops = len(
                [i for i in cur_impl.inlined_indices(root) if not is_leaf(cur_impl.nodes[i].expr)]
            )
            inlined = set(cur_impl.inlined_indices(root))
            best: int | None = None
            best_size = -1
            for index in inlined:
                for child in cur_impl.nodes[index].children:
                    if child.index in helper_indices or is_leaf(child.expr):
                        continue
                    if child.index >= len(mapped) or mapped[child.index] < 0:
                        continue
                    size = len(_spec_subtree_indices(spec_nodes, mapped[child.index]))
                    if size > best_size:
                        best = child.index
                        best_size = size
            if best is None:
                stuck.add(root)
                continue
            helper_indices.add(best)
            trial = HelperPlan(
                root=impl.root,
                nodes=impl.nodes,
                helper_indices=frozenset(helper_indices),
            )
            trial_map = _rebind_helpers_to_caller_cones(trial, spec_nodes, tuple(mapped))
            trial_map = _lift_helpers_through_identity_parents(trial, spec_nodes, trial_map)
            trial_impl, trial_spec = _plans_with_mapping(
                trial, spec_nodes, trial_map, frozenset(helper_indices)
            )
            after = len(unfolding_names(trial_impl, root, spec_plan=trial_spec))
            after_ops = len(
                [i for i in trial_impl.inlined_indices(root) if not is_leaf(trial_impl.nodes[i].expr)]
            )
            # Keep a split that shrinks unfolding *or* impl ops. and-same
            # reopens the callee copy, so unfolding may stay large while
            # `h_e59` still takes the arith cone out of the caller body.
            if after > before or (after == before and after_ops >= before_ops):
                helper_indices.discard(best)
                stuck.add(root)
                continue
            mapped = list(trial_map)
            grew = True
            break
        if not grew:
            break
    final = HelperPlan(
        root=impl.root,
        nodes=impl.nodes,
        helper_indices=frozenset(helper_indices),
    )
    return final, tuple(mapped)


def aligned_plans(impl_expr: Expr, spec_expr: Expr) -> tuple[HelperPlan, HelperPlan]:
    """Helpers from the body tree, bound to the root-spec tree by origin.

    Helper functions are planned on `impl_expr` (the kernel body). Their
    `eN` ident numbers are the matching nodes in `spec_expr`, which is the
    frozen pre-optimization tree used for `agrees` / `run_batch`. Binding
    uses pre-opt subtree origin when present so constant folding inside a
    helper still agrees with the original spec node (F-036); otherwise
    structural identity (F-025). Helper roots are then rebound into their
    impl-parent spec cone so flatten/CSE cannot alias a sibling helper onto
    a nested spec node (``pricing``: ``h_e8`` must not sit inside ``h_e1``).

    Identity rewrites (``add-zero``, ``and-same`` after not-compare, …)
    then lift a helper onto the *outer* spec node they replaced, so
    ``Fits 32 (x +ℤ 0)`` stays inside ``h_e5`` instead of ``eval_row``.
    Nested CASE nodes are helper roots, and remaining cones whose spec
    unfolding exceeds ``_SPLIT_UNFOLD_NAMES`` split one more child.
    """
    impl = plan_helpers(impl_expr)
    if impl_expr.canonical() == spec_expr.canonical():
        return impl, impl
    spec_nodes = number_nodes(spec_expr)
    mapping = match_spec_indices(impl.nodes, spec_nodes)
    mapping = _rebind_helpers_to_caller_cones(impl, spec_nodes, mapping)
    mapping = _lift_helpers_through_identity_parents(impl, spec_nodes, mapping)
    impl, mapping = _extract_heavy_spec_helpers(impl, spec_nodes, mapping)
    unmatched_helpers = [
        index for index in impl.helper_indices if mapping[index] < 0
    ]
    if unmatched_helpers:
        raise RuntimeError(
            "F-025: helper roots "
            + ", ".join(f"e{index}" for index in sorted(unmatched_helpers))
            + " have no structural match in the pre-optimization spec tree"
        )
    return _plans_with_mapping(impl, spec_nodes, mapping)


def _number_process_children(node: Expr) -> tuple[Expr, ...]:
    """Child visit order used while assigning spec indices (pre-order)."""
    if isinstance(node, CaseWhen):
        kids: list[Expr] = []
        if node.otherwise is not None:
            kids.append(node.otherwise)
        for cond, value in reversed(node.branches):
            kids.append(cond)
            kids.append(value)
        return tuple(kids)
    return node.children()


def _number_assemble(node: Expr, index: int, processed: Sequence[TNode]) -> TNode:
    """Rebuild ``TNode.children`` in ``Expr.children()`` order."""
    if not isinstance(node, CaseWhen):
        return TNode(node, index, tuple(processed))
    n_branches = len(node.branches)
    pos = 0
    otherwise_t: TNode | None = None
    if node.otherwise is not None:
        otherwise_t = processed[pos]
        pos += 1
    rev_branches: list[tuple[TNode, TNode]] = []
    for _ in range(n_branches):
        rev_branches.append((processed[pos], processed[pos + 1]))
        pos += 2
    kids: list[TNode] = []
    for cond_t, value_t in reversed(rev_branches):
        kids.append(cond_t)
        kids.append(value_t)
    if otherwise_t is not None:
        kids.append(otherwise_t)
    return TNode(node, index, tuple(kids))


def _number(expr: Expr) -> TNode:
    counter = 0
    frames: list[tuple[Expr, int, tuple[Expr, ...], list[TNode], int]] = []
    node = expr
    index = counter
    counter += 1
    children = _number_process_children(node)
    processed: list[TNode] = []
    child_i = 0
    while True:
        if child_i < len(children):
            frames.append((node, index, children, processed, child_i + 1))
            node = children[child_i]
            index = counter
            counter += 1
            children = _number_process_children(node)
            processed = []
            child_i = 0
            continue
        tnode = _number_assemble(node, index, processed)
        if not frames:
            return tnode
        node, index, children, processed, child_i = frames.pop()
        processed.append(tnode)


def _flatten_spec_children(node: TNode) -> tuple[TNode, ...]:
    if isinstance(node.expr, CaseWhen):
        otherwise = node.expr.otherwise
        n_branches = len(node.expr.branches)
        ir_kids = node.children
        # children() order: cond0, val0, ..., otherwise. Spec order is
        # otherwise, then reversed (cond, val) pairs.
        kids: list[TNode] = []
        if otherwise is not None:
            kids.append(ir_kids[-1])
        for index in range(n_branches - 1, -1, -1):
            kids.append(ir_kids[2 * index])
            kids.append(ir_kids[2 * index + 1])
        return tuple(kids)
    return node.children


def _flatten(root: TNode) -> list[TNode]:
    nodes: list[TNode] = []
    stack = [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(_flatten_spec_children(node)))
    return nodes
