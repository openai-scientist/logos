"""S06 AIF Argument Graph Construction: the cards become an AIF graph. Statements are I-nodes;
inferences (RA), conflicts (CA) and preferences (PA) connect them; the science lives in an
extensions namespace, never in the AIF core fields. An inference with no premise is removed."""

from __future__ import annotations

from logos_engine import RunContext, StepResult

from logos_writing.argument import build_graph
from logos_writing.steps.common import (
    GRAPH,
    GRAPH_EVIDENCE,
    frame_of,
    in_researcher_words,
    stage_event,
)
from logos_writing.steps.debate import exchanges_of
from logos_writing.steps.toulmin import cards_of


def run(ctx: RunContext) -> StepResult:
    frame = frame_of(ctx, frozen=False)
    frame.statements = in_researcher_words(ctx, frame.statements)
    graph = build_graph(list(frame.statements.values()), cards_of(ctx), exchanges_of(ctx))
    evidence_map = [
        {
            "node_id": n.node_id,
            "keys": n.extensions.get("asw", {}).get("keys", []),
            "sources": n.extensions.get("asw", {}).get("sources", []),
            "record": frame.ledger[n.node_id[2:]].source
            if n.node_id.startswith("D:") and n.node_id[2:] in frame.ledger
            else None,
        }
        for n in graph.nodes
        if n.kind == "I"
    ]
    kinds = {k: sum(n.kind == k for n in graph.nodes) for k in ("I", "RA", "CA", "PA")}
    stage_event(
        ctx,
        "graph_built",
        {"nodes": kinds, "removed": len(graph.removed)},
        summary=f"Graph: {kinds['I']} I-nodes, {kinds['RA']} inferences, {kinds['CA']} conflicts, "
        f"{kinds['PA']} preferences; {len(graph.removed)} removed",
    )
    return StepResult(
        outputs={
            GRAPH: graph.model_dump(mode="json"),
            GRAPH_EVIDENCE: {"nodes": evidence_map},
        }
    )
