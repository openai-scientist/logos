"""The question of a run that began from a dataset and a goal, without one.

The agent forms it from the dataset's leads, the gaps of the evidence map and the cards, and states
it. The hand-off carries it with who proposed it and what it comes from, so the researcher reviews
it with the set and the stages after read it once the set is accepted. Code checks that each source
exists; the question is the agent's words."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.case import TEXT_MIN
from logos_contract.handoff import ResearchQuestion
from logos_engine import Tool
from logos_engine.ask_text import citable_ids
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import gaps

PIN_QUESTION = ActionType(name="hypothesis.pin_question", group=ActionGroup.content_judgment)
#: The workspace object: the question as the agent last stated it.
OBJECT = "pinned_question"
_TEXT_CHARS = 600  # leave room for the selected hypotheses in the same question


class PinQuestionArgs(BaseModel):
    question: str = Field(
        description="The research question the run answers, in one plain sentence, with no number.",
    )
    refs: list[str] = Field(
        min_length=1,
        description="What it comes from: the stored ID of a research lead of the snapshot, "
        "gap:<id> for a ranked gap, card:<id> for an evidence card.",
    )


def _sources(ws: Workspace) -> dict[str, set[str]]:
    leads = (ws.get("snapshot") or {}).get("leads") or []
    return {
        "lead": {
            entry["id"].removeprefix("lead:")
            for entry in leads
            if isinstance(entry, dict) and str(entry.get("id", "")).startswith("lead:")
        },
        "gap": {g["id"] for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []},
        "card": citable_ids(ws),
    }


def same_question(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Whether two stored questions say the same thing: the same words and the same sources, in any
    order of the sources."""
    if a is None or b is None:
        return a is b
    return a.get("text") == b.get("text") and set(a.get("refs") or []) == set(b.get("refs") or [])


def held_question(ws: Workspace) -> str:
    """The question the run holds now, as a short key an approval can be bound to; empty when the
    run has none."""
    held = ws.get(OBJECT)
    if not held:
        return ""
    sources = ", ".join(sorted(set(held.get("refs") or [])))
    return hashlib.sha256(f"{held.get('text')}|{sources}".encode()).hexdigest()[:16]


def _pin(ctx: RunContext, args: PinQuestionArgs) -> dict[str, Any]:
    ws = current_workspace()
    if (ws.get("entry") or {}).get("problem_by") == "researcher":
        return {"error": "the researcher stated the question; it is already the run's question"}
    question = " ".join(args.question.split())
    if not TEXT_MIN <= len(question) <= _TEXT_CHARS:
        return {"error": f"write a question of {TEXT_MIN} to {_TEXT_CHARS} characters"}
    sources = _sources(ws)
    bad = []
    for ref in args.refs:
        kind, _, name = ref.partition(":")
        if name not in sources.get(kind, set()):
            bad.append(ref)
    if bad:
        return {
            "error": f"no such source in this run: {', '.join(bad)}",
            "sources": {kind: sorted(found) for kind, found in sources.items()},
        }
    stored = ResearchQuestion(
        text=question,
        proposed_by="agent",
        refs=list(dict.fromkeys(args.refs)),
    ).model_dump(mode="json")
    if not same_question(stored, ws.get(OBJECT)):
        ws.put(OBJECT, stored, Actor.agent)
        if ws.get("selected_set") is not None:
            ws.put("selected_set", None, Actor.code)
    return {"ok": True, "question": stored}


def question_tools() -> list[HarnessTool]:
    tool = Tool(
        "pin_research_question",
        "State the research question of a run that has none yet: the researcher gave a goal and a "
        "table, and this question is what the set of hypotheses answers. Form it from the "
        "snapshot's research leads, the ranked gaps and the evidence cards, name each source "
        "(stored lead ID, gap:<id>, card:<id>) before select_set, so the researcher sees it with "
        "the set. A changed question returns the set to the existing approval. "
        "Never write a number.",
        PinQuestionArgs,
        _pin,
        mutates=True,
    )
    return [HarnessTool(tool, PIN_QUESTION.name)]
