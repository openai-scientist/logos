"""A record in the researcher's name needs an explicit researcher answer behind it; a default code
took is code's. The write path refuses the false actor, whatever site writes it."""

from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.base import InteractionMode
from logos_contract.handoff_decisions import COVARIATE_ROLE, EXPLORATION_SEEN, Decision

from logos_engine import decisions
from logos_engine.answering import OptionSets
from logos_engine.context import Answer, AskOption
from logos_engine.harness import Actor, Ask, Question, Workspace, ask_or_decide, bound_workspace

from .toy_engine import ToyCtx


def _write(by: str, kind: str = COVARIATE_ROLE, **extra: Any):
    return decisions.record(
        [], kind=kind, subject="a->b:c", value="common_cause", by=by, stage="toy",
        reason=extra.pop("reason", "stated"), **extra,
    )  # fmt: skip


def _chose(option: str, sets: list[OptionSets], text: str = "") -> Answer:
    return Answer(
        option_id=option, label=option, text=text, by="researcher", gate_id="g1", sets=sets
    )


_CAUSE = OptionSets(kind=COVARIATE_ROLE, subject="a->b:c", value="common_cause")
_MEDIATOR = OptionSets(kind=COVARIATE_ROLE, subject="a->b:c", value="mediator")


@pytest.mark.parametrize(
    ("by", "kind", "extra", "refused"),
    [
        # nothing stands behind it, an earlier answer is no ground, and a kind that is not theirs
        ("researcher", COVARIATE_ROLE, {}, "not a gate answer"),
        ("researcher", COVARIATE_ROLE, {"answer_ref": "earlier:r1:rec2"}, "not a gate answer"),
        ("researcher", COVARIATE_ROLE, {"answer_ref": "answer:x:keep"}, "not a gate answer"),
        (
            "researcher",
            EXPLORATION_SEEN,
            {"answer_ref": "gate:g1"},
            "not a decision the researcher",
        ),
        # a gate answer whose chosen option decides another value, or only an agent gave
        (
            "researcher",
            COVARIATE_ROLE,
            {"answer": _chose("pick", [_MEDIATOR])},
            "decides covariate_role:a->b:c=mediator",
        ),
        (
            "researcher",
            COVARIATE_ROLE,
            {"answer": _chose("pick", [_CAUSE]).model_copy(update={"by": "agent"})},
            "was the agent's",
        ),
        # their words must be in the record as they wrote them
        (
            "researcher",
            COVARIATE_ROLE,
            {"answer_ref": "quote:n1", "said": "it is a mediator", "quote": "a common cause"},
            "not in the record",
        ),
        ("researcher", COVARIATE_ROLE, {"answer_ref": "quote:n1"}, "typed no words"),
        # a gate ref with no answer of that gate behind it is a name, not an answer
        ("researcher", COVARIATE_ROLE, {"answer_ref": "gate:made-up"}, "no answer of that gate"),
        # a word as short as "yes" is not found in a long value: only the value inside their words
        (
            "researcher",
            COVARIATE_ROLE,
            {"answer_ref": "quote:n1", "said": "yes", "quote": "common cause"},
            "not in the record",
        ),
        # controls: each way a record is theirs
        ("researcher", COVARIATE_ROLE, {"answer": _chose("pick", [_CAUSE])}, None),
        (
            "researcher",
            COVARIATE_ROLE,
            {"answer_ref": "quote:n1", "said": "a common cause, I think", "quote": "common cause"},
            None,
        ),
        (
            "agent",
            EXPLORATION_SEEN,
            {},
            None,
        ),  # the agent needs no answer, and no list holds it back
        ("code", COVARIATE_ROLE, {"answer_ref": "gate:made-up"}, None),  # never theirs
    ],
)
def test_a_record_by_the_researcher_rests_on_an_answer_that_decides_it(by, kind, extra, refused):
    if refused:
        with pytest.raises(decisions.ResearcherAnswerRefused, match=refused):
            _write(by, kind, **extra)
        return
    _, made = _write(by, kind, **extra)
    assert made.by == by
    if by == "researcher":
        assert made.status == "confirmed" and made.answer_ref.startswith(("gate:", "quote:"))


def test_a_refused_record_of_the_researcher_is_kept_as_the_agents_with_the_refusal():
    held, made = decisions.record_downgrading(
        [], kind=EXPLORATION_SEEN, subject="H1", value=["Age"], by="researcher", stage="toy",
        reason="they said so", answer_ref="gate:g1",
    )  # fmt: skip
    assert (made.by, made.status, made.evidence_refs, made.answer_ref) == (
        "agent",
        "standing",
        ["gate:g1"],
        None,
    )
    assert "not a decision the researcher" in made.reason and "they said so" in made.reason
    assert held == [made]


_CHOICE = OptionSets(kind="lock")
_OTHER = OptionSets(kind="lock", value={"a": 2})


@pytest.mark.parametrize(
    ("actor", "given", "theirs"),
    [
        (Actor.user, {}, False),  # no answer behind it
        (Actor.user, {"answer_ref": "gate:made-up"}, False),  # a gate the run never answered
        (
            Actor.user,
            {"answer": _chose("pick", [_OTHER])},
            False,
        ),  # the option decides another value
        (
            Actor.user,
            {"answer": _chose("pick", []).model_copy(update={"by": "agent"})},
            False,
        ),  # an agent's answer
        # controls: the choice of a finding in the smoke, an option that sets nothing, a gate held
        (Actor.user, {"answer": _chose("pick", [_CHOICE])}, True),
        (Actor.user, {"answer": _chose("pick", [])}, True),
        (Actor.user, {"answer_ref": "gate:g1"}, True),
        (Actor.agent, {}, False),
        (Actor.code, {}, False),
    ],
)
def test_a_put_as_the_researcher_needs_the_answer_it_rests_on(actor, given, theirs):
    ctx = ToyCtx([])
    ctx.gate_answers = {"g1": _chose("pick", [])}
    ws = Workspace(ctx)
    ws.put("lock", {"a": 1}, actor, **given)
    assert ws.get("lock") == {"a": 1}  # the value is kept whoever it is written as
    assert ws.take_user_put("lock") is theirs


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
        ws.put("lock", {"a": 1}, Actor.user)  # the question is over: no answer runs in their name
        assert ws.take_user_put("lock") is False
        ws.put("lock", {"a": 1}, Actor.user, answer=taken)  # control: given the answer itself
        assert ws.take_user_put("lock") is True
        ws.put("lock", {"a": 2}, Actor.user)  # and the answer is not left behind for the next
        assert ws.take_user_put("lock") is False
    assert ws.get("lock") == {"a": 2}
