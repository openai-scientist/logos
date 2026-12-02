"""The research ideas of the stage: studies worth doing next that this review did not do.

The agent writes them from what the run left open: a gap of the evidence map, a rival the table
cannot tell from a hypothesis, or studies whose results disagree. Each idea names what it comes
from, and code checks that the source exists; the idea itself and why it adds something are the
agent's words. The ideas go into the hypothesis set, where a reader of the set sees what the
review leaves for later."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff import IdeaChange, ResearchIdea
from logos_engine import Tool
from logos_engine.ask_text import agent_text_problems, citable_ids
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import gaps
from logos_hypothesis.hypotheses import _hypotheses
from logos_hypothesis.inquiry import inquiry_of

RECORD_IDEAS = ActionType(name="hypothesis.record_ideas", group=ActionGroup.content_judgment)
#: The workspace object: the ideas as the agent last wrote them.
OBJECT = "research_ideas"
_TEXT_CHARS = 500
_HELD = ("cards", "evidence_map", "protocol", "snapshot")


class ChangeArgs(BaseModel):
    target: str = Field(
        min_length=1,
        description="The hypothesis id (H1) or the rival (H1#2) whose standing the result would "
        "change, or none when it would change no present conclusion.",
    )
    reason: str = Field(
        min_length=10,
        description="Which way the result would move it, with no number.",
    )


class IdeaArgs(BaseModel):
    idea: str = Field(
        min_length=10,
        description="The question of the next study in one plain statement, with no number.",
    )
    source: Literal["gap", "rival", "conflict"] = Field(
        description="gap: an open gap of the evidence map; rival: an explanation the table "
        "cannot tell from a hypothesis; conflict: studies whose results disagree."
    )
    refs: list[str] = Field(
        min_length=1,
        description="What it comes from. gap: gap ids of the ranked gaps. rival: "
        "<hypothesis id>#<position of the rival among that hypothesis's rivals, from 1>, for "
        "example H1#2. conflict: the ids of the cards that disagree, at least two.",
    )
    why: str = Field(
        min_length=10,
        description="Why this study adds what the hypotheses of the set do not, with no number.",
    )
    would_change: ChangeArgs | None = Field(
        default=None,
        description="Optional: the conclusion this study's result would change, and which way.",
    )


class RecordIdeasArgs(BaseModel):
    ideas: list[IdeaArgs] = Field(
        description="The studies worth doing next; replaces the ideas written before. May be "
        "empty when the run leaves nothing worth doing."
    )


def _gap_ids(ws: Workspace) -> set[str]:
    return {g["id"] for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []}


def rival_refs(ws: Workspace) -> dict[str, bool]:
    """Each rival of each hypothesis as ``<id>#<position>``, with whether the table can tell it
    from its hypothesis."""
    found: dict[str, bool] = {}
    for h in _hypotheses(ws):
        for n, rival in enumerate(inquiry_of(ws, h).rivals, start=1):
            found[f"{h['id']}#{n}"] = rival.distinguishable
    return found


def _problems(ws: Workspace, ideas: list[IdeaArgs]) -> list[str]:
    cards = citable_ids(ws)
    sources = {"gap": _gap_ids(ws), "rival": set(rival_refs(ws)), "conflict": cards}
    targets = {h["id"] for h in _hypotheses(ws)} | set(rival_refs(ws))
    held = [json.dumps(ws.get(k), ensure_ascii=False, default=str) for k in _HELD]
    found: list[str] = []
    for n, idea in enumerate(ideas, start=1):
        name = f"idea {n}"
        if unknown := [r for r in idea.refs if r not in sources[idea.source]]:
            found.append(f"{name}: {', '.join(unknown)} is no {idea.source} source of this run")
        if idea.source == "conflict" and len(set(idea.refs)) < 2:
            found.append(f"{name}: a conflict names at least two cards")
        change = idea.would_change
        if change and change.target.strip() not in targets | {"none"}:
            found.append(f"{name}: {change.target} is no hypothesis or rival of this run")
        for label, text in (
            ("idea", idea.idea),
            ("why", idea.why),
            *((("would_change", change.reason),) if change else ()),
        ):
            if len(text) > _TEXT_CHARS:
                found.append(f"{name}: {label} is longer than {_TEXT_CHARS} characters")
        found += [
            f"{name}: {p}"
            for p in agent_text_problems(
                [idea.idea, idea.why, *([change.reason] if change else [])],
                held,
                language=getattr(ws.ctx, "language", None),
                cite_ids=cards,
            )
        ]
    return found


def _record(ctx: RunContext, args: RecordIdeasArgs) -> dict[str, Any]:
    ws = current_workspace()
    if ws.get("hypotheses") is None:
        return {"error": "no hypothesis is written yet, so the run has no next study to name"}
    if problems := _problems(ws, args.ideas):
        return {
            "error": "; ".join(problems),
            "gaps": sorted(_gap_ids(ws)),
            "rivals": rival_refs(ws),
        }
    stored = [
        ResearchIdea(
            id=f"R{n}", idea=i.idea.strip(), source=i.source, refs=list(dict.fromkeys(i.refs)),
            why=i.why.strip(),
            would_change=(
                IdeaChange(
                    target=i.would_change.target.strip(), reason=i.would_change.reason.strip()
                )
                if i.would_change
                else None
            ),
        ).model_dump(mode="json")
        for n, i in enumerate(args.ideas, start=1)
    ]  # fmt: skip
    ws.put(OBJECT, stored, Actor.agent)
    return {"ok": True, "ideas": stored}


def open_sources(ws: Workspace) -> list[str]:
    """What the run left open and no idea names: a count of gaps and of rivals the table cannot
    tell apart, as one line each; empty when there is nothing or the ideas were written, even when
    the agent wrote none because nothing is worth doing."""
    if ws.get(OBJECT) is not None:
        return []
    chosen = set((ws.get(gaps.SELECTED) or {}).get("ids") or [])
    left = len(_gap_ids(ws) - chosen)
    blind = sum(1 for told in rival_refs(ws).values() if not told)
    lines = []
    if left:
        lines.append(f"{left} gaps the set did not take")
    if blind:
        lines.append(f"{blind} rivals the table cannot tell from their hypotheses")
    if not lines:
        return []
    return [f"research ideas: none written, though the run leaves {' and '.join(lines)}"]


def idea_tools() -> list[HarnessTool]:
    tool = Tool(
        "record_research_ideas",
        "Write the studies worth doing next, after the set is chosen: from a gap the set did not "
        "take, a rival the table cannot tell from its hypothesis, or studies whose results "
        "disagree. Each idea names its source (gap ids, rival as H1#2, or card ids) and says why "
        "it adds what the set does not; it may also say which hypothesis or rival its result "
        "would change and which way (would_change). Write none when nothing is worth doing. A "
        "call replaces the ideas written before. Never write a number.",
        RecordIdeasArgs,
        _record,
        mutates=True,
    )
    return [HarnessTool(tool, RECORD_IDEAS.name)]
