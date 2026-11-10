"""Checks of a causal diagram and of an adjustment set, by code.

A diagram is ``{"nodes": [{"name": str, "measured": bool}], "edges": [[from, to]]}``. The
adjustment set must name measured nodes, hold no descendant of the exposure, and block every
backdoor path from the exposure to the outcome. The last check is d-separation of the two in the
diagram without the exposure's outgoing edges, decided on the moral graph of the ancestors of the
exposure, the outcome and the set."""

from __future__ import annotations

from collections import deque
from typing import Any

_MAX_PATHS = 20_000


def _parse(dag: Any) -> tuple[dict[str, bool], list[tuple[str, str]], list[str]]:
    """The nodes (name -> measured), the edges, and the shape problems found."""
    problems: list[str] = []
    nodes: dict[str, bool] = {}
    edges: list[tuple[str, str]] = []
    if not isinstance(dag, dict) or not isinstance(dag.get("nodes"), list):
        return nodes, edges, ["the diagram needs a list of nodes"]
    for node in dag["nodes"]:
        name = node.get("name") if isinstance(node, dict) else None
        if not isinstance(name, str) or not name:
            problems.append("every node needs a non-empty name")
        elif name in nodes:
            problems.append(f"node {name!r} is listed twice")
        elif not isinstance(node.get("measured"), bool):
            problems.append(f"node {name!r} needs a true or false value for measured")
        else:
            nodes[name] = node["measured"]
    raw_edges = dag.get("edges", [])
    if not isinstance(raw_edges, list):
        return nodes, edges, [*problems, "the diagram needs a list of edges"]
    for edge in raw_edges:
        if not (isinstance(edge, (list, tuple)) and len(edge) == 2):
            problems.append(f"edge {edge!r} needs exactly two node names: from and to")
            continue
        source, target = edge
        unknown = [n for n in (source, target) if n not in nodes]
        if unknown:
            problems.append(f"edge {source!r} -> {target!r} names unknown node {unknown[0]!r}")
        elif source == target:
            problems.append(f"edge {source!r} -> {target!r} points a node at itself")
        elif (source, target) not in edges:
            edges.append((source, target))
    return nodes, edges, problems


def _cycle(nodes: dict[str, bool], edges: list[tuple[str, str]]) -> list[str]:
    """The nodes that lie on or behind a cycle (empty when the graph is acyclic)."""
    indegree = {n: 0 for n in nodes}
    for _, target in edges:
        indegree[target] += 1
    queue = deque(n for n, d in indegree.items() if d == 0)
    while queue:
        node = queue.popleft()
        indegree.pop(node)
        for source, target in edges:
            if source == node and target in indegree:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
    return sorted(indegree)


def dag_problems(dag: dict, exposure: str, outcome: str, measured: set[str]) -> list[str]:
    """What is wrong with the diagram itself; ``measured`` holds the dictionary columns."""
    nodes, edges, problems = _parse(dag)
    if problems:
        return problems
    for role, name in (("exposure", exposure), ("outcome", outcome)):
        if name not in nodes:
            problems.append(f"the {role} {name!r} is not a node of the diagram")
    if exposure == outcome:
        problems.append("the exposure and the outcome must be two different nodes")
    for name, is_measured in nodes.items():
        if is_measured and name not in measured:
            problems.append(f"node {name!r} is marked measured but is not a column of the dataset")
    loop = _cycle(nodes, edges)
    if loop:
        problems.append(f"the diagram has a cycle through {', '.join(repr(n) for n in loop)}")
    return problems


def _descendants(edges: list[tuple[str, str]], start: str) -> set[str]:
    found: set[str] = set()
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for source, target in edges:
            if source == node and target not in found:
                found.add(target)
                queue.append(target)
    return found


def _ancestors(edges: list[tuple[str, str]], start: set[str]) -> set[str]:
    found = set(start)
    queue = deque(start)
    while queue:
        node = queue.popleft()
        for source, target in edges:
            if target == node and source not in found:
                found.add(source)
                queue.append(source)
    return found


def _connected(
    edges: list[tuple[str, str]], keep: set[str], given: set[str], start: str, goal: str
) -> bool:
    """Whether ``start`` and ``goal`` are joined in the moral graph of the subgraph on ``keep``
    once the nodes of ``given`` are removed."""
    inside = [(s, t) for s, t in edges if s in keep and t in keep]
    links: dict[str, set[str]] = {n: set() for n in keep}
    for source, target in inside:
        links[source].add(target)
        links[target].add(source)
    for node in keep:
        parents = sorted(s for s, t in inside if t == node)
        for i, first in enumerate(parents):
            for second in parents[i + 1 :]:
                links[first].add(second)
                links[second].add(first)
    seen = {start}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return True
        for other in links[node]:
            if other not in seen and other not in given:
                seen.add(other)
                queue.append(other)
    return False


def _open_path(
    edges: list[tuple[str, str]], given: set[str], start: str, goal: str
) -> list[str] | None:
    """One open path from ``start`` to ``goal`` given ``given``, drawn with arrows."""
    with_given = _ancestors(edges, given)  # a collider opens when it or a descendant is given
    steps: dict[str, list[tuple[str, str]]] = {}
    for source, target in edges:
        steps.setdefault(source, []).append((target, "->"))
        steps.setdefault(target, []).append((source, "<-"))
    budget = [_MAX_PATHS]

    def walk(node: str, arrow_in: str | None, trail: list[str]) -> list[str] | None:
        if node == goal:
            return trail
        budget[0] -= 1
        if budget[0] < 0:
            return None
        for other, arrow in steps.get(node, []):
            if other in trail[0::2]:
                continue
            if arrow_in is not None:
                collider = arrow_in == "->" and arrow == "<-"
                if collider and node not in with_given:
                    continue
                if not collider and node in given:
                    continue
            found = walk(other, arrow, [*trail, arrow, other])
            if found:
                return found
        return None

    return walk(start, None, [start])


def backdoor_problems(dag: dict, exposure: str, outcome: str, adjustment: list[str]) -> list[str]:
    """Why ``adjustment`` is not a valid backdoor adjustment set for the effect of the exposure on
    the outcome; an empty list when it is valid. Assumes ``dag_problems`` found nothing."""
    nodes, edges, problems = _parse(dag)
    if problems or exposure not in nodes or outcome not in nodes:
        return problems or ["the exposure and the outcome must be nodes of the diagram"]
    chosen = set(adjustment)
    descendants = _descendants(edges, exposure)
    for name in adjustment:
        if name not in nodes:
            problems.append(f"adjustment node {name!r} is not a node of the diagram")
        elif name in (exposure, outcome):
            problems.append(f"the adjustment set must not hold the {name!r} itself")
        elif not nodes[name]:
            problems.append(f"adjustment node {name!r} is not measured")
        elif name in descendants:
            problems.append(
                f"adjustment node {name!r} is a descendant of the exposure {exposure!r}; "
                "adjusting for it blocks part of the effect or opens a path"
            )
    if problems:
        return problems
    backdoor = [(s, t) for s, t in edges if s != exposure]
    keep = _ancestors(backdoor, {exposure, outcome, *chosen})
    if _connected(backdoor, keep, chosen, exposure, outcome):
        path = _open_path(backdoor, chosen, exposure, outcome)
        shown = " ".join(path) if path else f"{exposure} ... {outcome}"
        problems.append(f"the backdoor path {shown} is open given the adjustment set")
    return problems
