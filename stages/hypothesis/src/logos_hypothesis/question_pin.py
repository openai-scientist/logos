"""The question of a run that began from a dataset and a goal, without one.

The agent forms it from the dataset's leads, the gaps of the evidence map and the cards, and states
it. The hand-off carries it with who proposed it and what it comes from, so the researcher reviews
it with the set and the stages after read it once the set is accepted. Code checks that each source
exists; the question is the agent's words."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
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
_TEXT_CHARS = 600


class PinQuestionArgs(BaseModel):
    question: str = Field(
        min_length=10,
        description="The research question the run answers, in one plain sentence, with no number.",
    )
    refs: list[str] = Field(
        min_length=1,
        description="What it comes from: lead:<column> for a research lead of the snapshot, "
        "gap:<id> for a ranked gap, card:<id> for an evidence card.",
    )


def _sources(ws: Workspace) -> dict[str, set[str]]:
    leads = (ws.get("snapshot") or {}).get("leads") or []
    return {
        "lead": {str(lead.get("column")) for lead in leads if isinstance(lead, dict)}
        | {str(lead.get("target")) for lead in leads if isinstance(lead, dict)},
        "gap": {g["id"] for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []},
        "card": citable_ids(ws),
    }


def _pin(ctx: RunContext, args: PinQuestionArgs) -> dict[str, Any]:
    ws = current_workspace()
    if (ws.get("entry") or {}).get("problem_by") == "researcher":
        return {"error": "the researcher stated the question; it is already the run's question"}
    if len(args.question) > _TEXT_CHARS:
        return {"error": f"the question is longer than {_TEXT_CHARS} characters"}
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
        text=" ".join(args.question.split()),
        proposed_by="agent",
        refs=list(dict.fromkeys(args.refs)),
    ).model_dump(mode="json")
    ws.put(OBJECT, stored, Actor.agent)
    return {"ok": True, "question": stored}


def question_tools() -> list[HarnessTool]:
    tool = Tool(
        "pin_research_question",
        "State the research question of a run that has none yet: the researcher gave a goal and a "
        "table, and this question is what the set of hypotheses answers. Form it from the "
        "snapshot's research leads, the ranked gaps and the evidence cards, name each source "
        "(lead:<column>, gap:<id>, card:<id>), and call it before select_set, so the researcher "
        "sees it with the set. A "
        "call replaces the question stated before. It is recorded as the agent's proposal, for the "
        "researcher to review with the set. Never write a number.",
        PinQuestionArgs,
        _pin,
        mutates=True,
    )
    return [HarnessTool(tool, PIN_QUESTION.name)]
