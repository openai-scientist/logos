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
#: The most ids of one kind a refusal lists; the answer is read again in every turn after it.
_IDS_SHOWN = 8


class PinQuestionArgs(BaseModel):
    question: str = Field(
        description="The research question the run answers, in one plain sentence, with no number.",
    )
    refs: list[str] = Field(
        min_length=1,
        description="What it comes from: the stored ID of a research lead of the snapshot, "
        "gap:<id> for a ranked gap, card:<id> for an evidence card, "
        "dataset_question:<id> for a question in the dataset brief, "
        "or mapping:dataset for the working question of the dataset reading, when it has one.",
    )
    reason: str = Field(
        default="",
        max_length=300,
        description="Why this question serves the researcher's brief and fits the evidence.",
    )


def _sources(ws: Workspace) -> dict[str, set[str]]:
    snapshot = ws.get("snapshot") or {}
    leads = snapshot.get("leads") or []
    reading = snapshot.get("question_reading") or {}
    return {
        "mapping": {"dataset"} if reading.get("question") else set(),
        "dataset_question": {
            q["id"] for q in (ws.get("question") or {}).get("dataset_candidates", [])
        },
        "lead": {
            entry["id"].removeprefix("lead:")
            for entry in leads
            if isinstance(entry, dict) and str(entry.get("id", "")).startswith("lead:")
        },
        "gap": {g["id"] for g in (ws.get(gaps.CANDIDATES) or {}).get("ranked") or []},
        "card": citable_ids(ws),
    }


def same_question(a: dict[str, Any] | None, b: dict[str, Any] | None) -> bool:
    """Whether two proposals have the same text, rationale and sources in any order."""
    if a is None or b is None:
        return a is b
    return all(a.get(k) == b.get(k) for k in ("text", "refines", "reason")) and set(
        a.get("refs") or []
    ) == set(b.get("refs") or [])


def held_question(ws: Workspace) -> str:
    """The question the run holds now, as a short key an approval can be bound to; empty when the
    run has none."""
    held = ws.get(OBJECT)
    if not held:
        return ""
    sources = ", ".join(sorted(set(held.get("refs") or [])))
    key = f"{held.get('text')}|{sources}"
    if held.get("refines"):
        key += f"|{held['refines']}|{held.get('reason', '')}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _pin(ctx: RunContext, args: PinQuestionArgs) -> dict[str, Any]:
    ws = current_workspace()
    entry = ws.get("entry") or {}
    has_owner = entry.get("problem_by") == "researcher" or entry.get("problem_original")
    original = entry.get("problem") if has_owner else None
    reason = args.reason.strip()
    if original and (not ws.get("snapshot") or not reason):
        return {"error": "give a reason for a refinement grounded in the dataset"}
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
        wrong = {ref.partition(":")[0] for ref in bad}
        return {
            "error": f"no such source in this run: {', '.join(bad)}",
            "available": {kind: len(found) for kind, found in sources.items()},
            "ids_of_the_kind_named": {
                kind: [*sorted(found)[:_IDS_SHOWN], *(["..."] if len(found) > _IDS_SHOWN else [])]
                for kind, found in sources.items()
                if kind in wrong
            },
        }
    stored = ResearchQuestion(
        text=question,
        proposed_by="agent",
        refs=list(dict.fromkeys(args.refs)),
        refines=original,
        reason=reason if original else None,
    ).model_dump(mode="json")
    if not same_question(stored, ws.get(OBJECT)):
        ws.put(OBJECT, stored, Actor.agent)
        if ws.get("selected_set") is not None:
            ws.put("selected_set", None, Actor.code)
    return {"ok": True, "question": stored}


def review_lines(ws: Workspace) -> list[str]:
    """What both existing approval gates show of the proposal."""
    held = ws.get(OBJECT)
    if not held:
        return []
    lines = [f"Question (the agent's proposal): {held['text']}"]
    if before := held.get("refines"):
        short = " ".join(before.split())
        reason = " ".join(held["reason"].split())
        lines.append(f"Why this question: {reason[:120]}{'…' if len(reason) > 120 else ''}")
        lines.append(f"Researcher's brief: {short[:120]}{'…' if len(short) > 120 else ''}")
    return lines


def question_tools() -> list[HarnessTool]:
    tool = Tool(
        "pin_research_question",
        "Propose the question this set answers when the researcher gave a goal. If their words "
        "already state a question, keep it or explain why a refinement serves their aim. Form it "
        "from the dataset reading, research leads, ranked gaps or cards. Cite their IDs before "
        "select_set so the researcher sees it with the set. A changed question returns the set "
        "to approval. "
        "Never write a number.",
        PinQuestionArgs,
        _pin,
        mutates=True,
    )
    return [HarnessTool(tool, PIN_QUESTION.name)]
