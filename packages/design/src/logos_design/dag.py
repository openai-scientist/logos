"""Checks of a causal diagram and of an adjustment set, by code (step 2).

Ported unchanged from the run's experiment design stage (``logos_experiment_design.science.dag``):
import rules keep the design core apart from that stage, so the same checks live here too.

A diagram is ``{"nodes": [{"name": str, "measured": bool}], "edges": [[from, to]]}``. The
adjustment set must name measured nodes, hold no descendant of the exposure, and block every
backdoor path from the exposure to the outcome. The last check is d-separation of the two in the
diagram without the exposure's outgoing edges, decided on the moral graph of the ancestors of the
exposure, the outcome and the set."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

_MAX_PATHS = 20_000
#: How many open paths the residual check reads.
_MAX_SHOWN_PATHS = 50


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
        if not is_measured and name in measured:
            problems.append(
                f"node {name!r} is a column of the dictionary, so mark it measured; the diagram's "
                "measured nodes are the dataset's columns"
            )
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


def directed_path(dag: dict, start: str, goal: str) -> list[str] | None:
    """The shortest chain of nodes the diagram draws from ``start`` to ``goal``, both ends
    included; None when it draws none, or when its shape is broken."""
    nodes, edges, problems = _parse(dag)
    if problems or start == goal or start not in nodes or goal not in nodes:
        return None
    came_from: dict[str, str] = {}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for source, target in edges:
            if source == node and target != start and target not in came_from:
                came_from[target] = node
                queue.append(target)
    if goal not in came_from:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(came_from[path[-1]])
    return path[::-1]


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


def _open_paths(
    edges: list[tuple[str, str]], given: set[str], start: str, goal: str, limit: int
) -> list[list[str]]:
    """Up to ``limit`` open paths from ``start`` to ``goal`` given ``given``, drawn with arrows."""
    with_given = _ancestors(edges, given)  # a collider opens when it or a descendant is given
    steps: dict[str, list[tuple[str, str]]] = {}
    for source, target in edges:
        steps.setdefault(source, []).append((target, "->"))
        steps.setdefault(target, []).append((source, "<-"))
    budget = [_MAX_PATHS]
    found: list[list[str]] = []

    def walk(node: str, arrow_in: str | None, trail: list[str]) -> None:
        if node == goal:
            found.append(trail)
            return
        budget[0] -= 1
        if budget[0] < 0:
            return
        for other, arrow in steps.get(node, []):
            if len(found) >= limit:
                return
            if other in trail[0::2]:
                continue
            if arrow_in is not None:
                collider = arrow_in == "->" and arrow == "<-"
                if collider and node not in with_given:
                    continue
                if not collider and node in given:
                    continue
            walk(other, arrow, [*trail, arrow, other])

    walk(start, None, [start])
    return found


def _open_path(
    edges: list[tuple[str, str]], given: set[str], start: str, goal: str
) -> list[str] | None:
    """One open path from ``start`` to ``goal`` given ``given``, drawn with arrows."""
    paths = _open_paths(edges, given, start, goal, 1)
    return paths[0] if paths else None


def _has_collider(path: list[str]) -> bool:
    arrows = path[1::2]
    return any(a == "->" and b == "<-" for a, b in zip(arrows, arrows[1:], strict=False))


def _plain(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def named_among(names: Sequence[str], others: Sequence[str]) -> list[str]:
    """The ``names`` that match one of ``others``: the two agree in letters and digits, whatever
    the case or the separators, as a confounder the hypothesis names matches a node."""
    plain = {_plain(other) for other in others}
    return [name for name in names if _plain(name) in plain]


def effect_problems(dag: dict, exposure: str, outcome: str) -> list[str]:
    """The diagram of a causal claim draws a directed path from the exposure to the outcome."""
    nodes, edges, problems = _parse(dag)
    if problems or exposure not in nodes or outcome not in nodes:
        return problems or ["the exposure and the outcome must be nodes of the diagram"]
    if outcome in _descendants(edges, exposure):
        return []
    return [
        f"the outcome {outcome!r} does not descend from the exposure {exposure!r}: the diagram "
        "has no directed path between them, so it draws no effect to estimate. Draw the edge, or "
        "the chain of edges, through which the exposure is thought to act on the outcome"
    ]


def confounder_problems(
    dag: dict, exposure: str, outcome: str, confounders: Sequence[str]
) -> list[str]:
    """Each confounder the hypothesis names is a node that causes the exposure and causes the
    outcome by a path that does not run through the exposure. A node matches a name when the two
    agree in letters and digits, whatever the case or the separators."""
    nodes, edges, problems = _parse(dag)
    if problems or exposure not in nodes or outcome not in nodes:
        return problems or ["the exposure and the outcome must be nodes of the diagram"]
    by_name = {_plain(n): n for n in nodes}
    causes_exposure = _ancestors(edges, {exposure}) - {exposure}
    causes_outcome = _ancestors([(s, t) for s, t in edges if s != exposure], {outcome})
    found: list[str] = []
    for name in confounders:
        node = by_name.get(_plain(name))
        if node is None:
            found.append(
                f"the hypothesis names the confounder {name!r} and the diagram does not draw it. "
                "Add it as a node (measured false when the dataset lacks it) with an edge into "
                f"{exposure!r} and a path to {outcome!r}"
            )
        elif node in (exposure, outcome):
            continue
        elif node not in causes_exposure or node not in causes_outcome:
            lacking = []
            if node not in causes_exposure:
                lacking.append(f"a path into {exposure!r}")
            if node not in causes_outcome:
                lacking.append(f"a path to {outcome!r} that does not go through {exposure!r}")
            found.append(
                f"the hypothesis names {name!r} as a confounder and the diagram does not draw it "
                f"as one: node {node!r} lacks {' and '.join(lacking)}. Draw the missing edges"
            )
    return found


def instrument_warnings(
    dag: dict, exposure: str, outcome: str, adjustment: Sequence[str]
) -> list[str]:
    """The adjustment nodes that cause the exposure and reach the outcome only through it.
    Adjusting for such an instrument adds bias, and amplifies the bias of any confounder left
    unblocked (VanderWeele 2019, principles of confounder selection)."""
    nodes, edges, problems = _parse(dag)
    if problems or exposure not in nodes or outcome not in nodes:
        return []
    causes_exposure = _ancestors(edges, {exposure}) - {exposure}
    causes_outcome = _ancestors([(s, t) for s, t in edges if s != exposure], {outcome})
    return [
        f"adjustment node {name!r} causes the exposure {exposure!r} and reaches the outcome "
        f"{outcome!r} only through it, so it is an instrument; adjusting for an instrument can "
        "add bias (VanderWeele 2019). Leave it out of the adjustment set unless you can defend it"
        for name in adjustment
        if name in causes_exposure and name not in causes_outcome
    ]


def backdoor_problems(
    dag: dict,
    exposure: str,
    outcome: str,
    adjustment: list[str],
    *,
    confounders: Sequence[str] = (),
    residual: Sequence[str] = (),
    barred: Sequence[str] = (),
) -> list[str]:
    """Why ``adjustment`` is not a valid backdoor adjustment set for the effect of the exposure on
    the outcome; an empty list when it is valid. Assumes ``dag_problems`` found nothing.

    The outcome must descend from the exposure, and each of ``confounders`` (the names the
    hypothesis gives) must be drawn as a common cause. ``residual`` names unmeasured nodes the
    researcher declares as confounding the set cannot block: the backdoor check runs without them,
    and they must be what keeps a path open. ``barred`` names measured nodes code bars from the
    adjustment set; the check treats them as it treats ``residual``."""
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
    for name in residual:
        if name not in nodes:
            problems.append(f"residual confounder {name!r} is not a node of the diagram")
        elif name in (exposure, outcome) or name in chosen:
            problems.append(
                f"residual confounder {name!r} cannot be the exposure, the outcome or adjusted for"
            )
        elif nodes[name]:
            problems.append(
                f"residual confounder {name!r} is measured; put it in the adjustment set instead"
            )
    for name in barred:
        if name not in nodes:
            problems.append(f"barred confounder {name!r} is not a node of the diagram")
        elif name in (exposure, outcome) or name in chosen:
            problems.append(
                f"barred confounder {name!r} cannot be the exposure, the outcome or adjusted for"
            )
        elif not nodes[name]:
            problems.append(
                f"barred confounder {name!r} is not measured; name it as an unmeasured confounder"
            )
    if problems:
        return problems
    problems = effect_problems(dag, exposure, outcome)
    problems += confounder_problems(dag, exposure, outcome, confounders)
    if problems:
        return problems
    backdoor = [(s, t) for s, t in edges if s != exposure]
    keep = _ancestors(backdoor, {exposure, outcome, *chosen})
    if not _connected(backdoor, keep, chosen, exposure, outcome):
        if residual or barred:
            return [
                "the adjustment set already blocks every backdoor path, so there is no residual "
                f"confounding to declare ({', '.join(sorted({*residual, *barred}))}); leave "
                "the unmeasured confounders empty"
            ]
        return []
    declared = {*residual, *barred}
    if declared:
        # residual confounding is a fork the set cannot block; a path the adjustment itself opens
        # (through a collider) is not that, and neither is a path that avoids the declared nodes
        for path in _open_paths(backdoor, chosen, exposure, outcome, _MAX_SHOWN_PATHS):
            if _has_collider(path):
                return [
                    f"the adjustment set opens the backdoor path {' '.join(path)} through a "
                    "collider; remove that node from the adjustment set"
                ]
            if not declared & set(path[0::2]):
                return [
                    f"the backdoor path {' '.join(path)} stays open outside the declared "
                    "residual confounders; adjust for a measured node on it or declare its "
                    "unmeasured cause"
                ]
        return []
    path = _open_path(backdoor, chosen, exposure, outcome) or [exposure, "...", outcome]
    hint = (
        "; if an unmeasured common cause on it cannot be adjusted for, name it in "
        "the unmeasured confounders and the plan states the residual confounding"
        if not _has_collider(path) and any(not nodes[n] for n in path[::2])
        else ""
    )
    return [f"the backdoor path {' '.join(path)} is open given the adjustment set{hint}"]
