"""A record in the researcher's name needs an explicit researcher answer behind it; a default code
took is code's. The write path refuses the false actor, whatever site writes it."""

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.base import InteractionMode
from logos_contract.handoff_decisions import COVARIATE_ROLE, Decision

from logos_engine import decisions
from logos_engine.answering import ResearcherAnswerRequired, under_answer
from logos_engine.context import Answer, AskOption
from logos_engine.harness import Actor, Ask, Question, Workspace, ask_or_decide, bound_workspace

from .toy_engine import ToyCtx


def _write(by: str, **extra: Any):
    return decisions.record(
        [], kind=COVARIATE_ROLE, subject="a->b:c", value="common_cause", by=by, stage="toy",
        reason="stated", **extra,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("by", "answer", "given", "refused", "ref"),
    [
        ("researcher", None, None, True, None),
        ("researcher", "gate:g1", None, False, "gate:g1"),  # control: their answer is running
        ("researcher", None, "quote:note-2", False, "quote:note-2"),  # control: their quote
        ("agent", None, None, False, None),  # control: the agent needs no answer
        ("code", "gate:g1", None, False, None),  # their answer never makes code's record theirs
    ],
)
def test_a_record_by_the_researcher_rests_on_an_answer_of_theirs(by, answer, given, refused, ref):
    with under_answer(answer or ""):
        if refused:
            with pytest.raises(decisions.DecisionRefused):
                _write(by, **({"answer_ref": given} if given else {}))
            return
        _, made = _write(by, **({"answer_ref": given} if given else {}))
    assert (made.by, made.answer_ref) == (by, ref)
    if by == "researcher":
        assert made.status == "confirmed"


@pytest.mark.parametrize(
    ("actor", "answer", "refused"),
    [
        (Actor.user, "", True),
        (Actor.user, "gate:g1", False),  # control: the same put inside their answer
        (Actor.agent, "", False),
        (Actor.code, "", False),
    ],
)
def test_a_put_as_the_researcher_is_refused_outside_their_answer(actor, answer, refused):
    ws = Workspace(ToyCtx([]))
    with under_answer(answer):
        if refused:
            with pytest.raises(ResearcherAnswerRequired):
                ws.put("lock", {"a": 1}, actor)
            assert ws.get("lock") is None
        else:
            ws.put("lock", {"a": 1}, actor)
            assert ws.get("lock") == {"a": 1}


async def test_a_question_not_owed_is_decided_by_code_and_not_in_the_researchers_name():
    ctx = ToyCtx([])
    ctx.request = SimpleNamespace(
        permission_policy=None, interaction_mode=InteractionMode.light, stage_key="toy"
    )
    ctx.assume = lambda *_a: None
    options = (
        AskOption(id="keep", label="Keep it", description="Leave it as it is."),
        AskOption(id="drop", label="Drop it", description="Take it out."),
    )
    seen: list[Answer] = []

    def on_answer(ws: Workspace, answer: Answer) -> None:
        seen.append(answer)
        ws.put("choice", {"by": answer.by}, Actor.user if answer.by == "researcher" else Actor.code)

    question = Question(
        "pick", lambda _ws: Ask("Pick", "Keep it?", options, "keep"), on_answer, feeds=("choice",)
    )
    ws = Workspace(ctx)
    with bound_workspace(ws):
        taken = await ask_or_decide(ctx, question, why="a default")
    assert (taken.by, taken.option_id, taken.ref()) == ("code", "keep", "")
    assert [a.by for a in seen] == ["code"] and ws.get("choice") == {"by": "code"}


def test_a_researcher_record_stored_without_an_answer_still_loads():
    stored = {
        "id": "covariate_role:a->b:c#1", "kind": COVARIATE_ROLE, "subject": "a->b:c",
        "value": "common_cause", "by": "researcher", "status": "confirmed", "stage": "toy",
        "at": "2026-11-19",
    }  # fmt: skip
    loaded = Decision.model_validate(stored)
    assert (loaded.by, loaded.answer_ref) == ("researcher", None)
    assert "answer_ref" not in loaded.model_dump(mode="json")


async def test_an_answer_does_not_outlive_the_question_it_settled():
    ctx = ToyCtx([])
    ws = Workspace(ctx)
    options = (
        AskOption(id="keep", label="Keep it", description="Leave it as it is."),
        AskOption(id="drop", label="Drop it", description="Take it out."),
    )

    class Gate(ToyCtx):
        async def ask_async(self, question, options, recommended, why, **_):
            return Answer(option_id="keep", label="Keep it", text="", by="researcher", gate_id="g1")

    gate = Gate([])
    with bound_workspace(ws):
        taken = await gate.ask_async("Keep it?", list(options), "keep", "why")
        assert taken.by == "researcher"
        with pytest.raises(ResearcherAnswerRequired):
            ws.put("lock", {"a": 1}, Actor.user)  # the question is over: nothing runs in their name
        with under_answer(taken.ref("pick")):
            ws.put("lock", {"a": 1}, Actor.user)  # control: inside the scope of that answer
        with pytest.raises(ResearcherAnswerRequired):
            ws.put("lock", {"a": 2}, Actor.user)  # and the scope ends with it
    assert ws.get("lock") == {"a": 1}
