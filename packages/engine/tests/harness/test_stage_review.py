"""The question at the end of a stage: only a present researcher accepts, a note alone does not
accept, the rounds are bounded and what is left over stays a gap."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from logos_contract.actions import ActionGroup, ActionType, Level, Presence
from logos_contract.handoff_decisions import Decision

from logos_engine.harness import (
    Actor,
    Checkpoint,
    HarnessFinding,
    HarnessTool,
    requests,
    to_engine_spec,
)
from logos_engine.harness.actions import DecisionEntry, Outcome
from logos_engine.harness.review import Revision
from logos_engine.harness.stage_review import SEND_BACK, pass_words
from logos_engine.testing import EngineHarness, FakeLLMFactory
from logos_engine.testing.backoff import Backoff

from .toy_engine import GOOD_REPLIES, TOY, TOY_WITH_REVIEW, published, set_greeting_tool

DRAFT = ActionType(name="toy.draft_greeting", group=ActionGroup.object_drafting)
WORDS = "Write the greeting of the report"
MILESTONES = {"presets": {"toy": "milestones"}, "presence": "present"}
NOTE = "Hello and welcome, friend"


def _seen_notes(log: list[str], changes: bool = True, closes: bool = True):
    """A fix that writes the note as the greeting and, when ``closes``, answers each request of
    the researcher: done by the call it made, or declined with a reason when it changed nothing."""

    async def fix(ctx, ws, findings: list[HarnessFinding]) -> Revision:
        log.extend(f.evidence for f in findings)
        if changes:
            ws.put("greeting", {"text": findings[0].evidence}, Actor.agent)
        for r in requests.open_of(ws) if closes else []:
            did = [_entry("toy.draft_greeting", Outcome.done, affected=["greeting"])]
            requests.answer(
                ws,
                did if changes else [],
                r["id"],
                "done" if changes else "declined",
                "draft_greeting",
                "the greeting is already what the report needs",
            )
        return Revision(frozenset({"text"} if changes else ()))

    return fix


def _spec(
    log: list[str],
    *,
    changes: bool = True,
    drafting: bool = True,
    stage_review: bool = True,
    closes: bool = True,
):
    """A toy whose greeting tool is a drafting action: at ``milestones`` it runs and becomes a
    review item. Its fix writes the researcher's note as the greeting."""
    tools = [HarnessTool(set_greeting_tool, DRAFT.name)] if drafting else TOY.tools
    return to_engine_spec(
        replace(
            TOY_WITH_REVIEW,
            tools=tools,
            actions={**TOY.actions, DRAFT.name: DRAFT},
            reviewers=[],
            stage_review=stage_review,
            review_object="greeting",
            fix=_seen_notes(log, changes, closes),
            checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        )
    )


def _entry(
    action: str, outcome: Outcome, reason: str = "", affected: list[str] | None = None
) -> DecisionEntry:
    return DecisionEntry(
        action=action,
        level=Level.auto,
        policy_version="v",
        actor=Actor.agent,
        presence=Presence.present,
        args_digest="d",
        outcome=outcome,
        reason=reason,
        affected=affected or [],
    )


def test_what_was_done_in_a_pass_is_built_from_done_and_refused_calls_only():
    checkpoints = {"toy.search": Checkpoint("Search the literature.", "w", "a", "r")}
    entries = [
        _entry("toy.search", Outcome.refused, "the protocol is locked"),
        _entry("toy.draft_greeting", Outcome.done),
        _entry("toy.draft_greeting", Outcome.queued),  # control: a queued call is not done
        _entry("toy.step.ask", Outcome.done),  # control: a question is not an action
    ]
    assert pass_words(entries, checkpoints).split("\n") == [
        "- draft greeting",
        "- refused: Search the literature [the protocol is locked]",
    ]


async def _next_gate(h, run_id, after: str | None = None):
    pause = Backoff()
    async with asyncio.timeout(5):
        while True:
            gate = (await h.state(run_id))["open_gate"]
            if gate and gate["gate_id"] != after:
                return gate
            await pause()


async def _finish(h, run_id):
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)


def _factory() -> FakeLLMFactory:
    return FakeLLMFactory(tool_replies={"stage": GOOD_REPLIES})


async def _run(tmp_path, spec, answers, policy=MILESTONES, settings=None):
    """Answer each question with the next of ``answers`` (option id, text); return the prompts, the
    gaps, the body and the run directory."""
    prompts: list[str] = []
    async with EngineHarness(spec, tmp_path, client_factory=_factory(), settings=settings) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        gate = None
        for option, text in answers:
            gate = await _next_gate(h, run_id, gate["gate_id"] if gate else None)
            prompts.append(gate["prompt"])
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id=option, text=text
            )
            assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        gaps, body = published(h)
    return prompts, gaps, body


def _with_summary(tmp, summary=lambda ws: ["The code says fit."], accepted=None):
    spec = replace(
        TOY_WITH_REVIEW,
        tools=[HarnessTool(set_greeting_tool, DRAFT.name)],
        actions={**TOY.actions, DRAFT.name: DRAFT},
        reviewers=[],
        stage_review=True,
        review_object="greeting",
        fix=_seen_notes([]),
        checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        stage_review_summary=summary,
        on_stage_accepted=accepted,
    )
    return tmp, to_engine_spec(spec)


async def test_the_summary_of_the_stage_shows_in_the_question_and_only_a_researcher_accepts(
    tmp_path,
):
    accepted: list[str] = []

    def record(ws):
        accepted.append("yes")

    tmp, spec = _with_summary(tmp_path, accepted=record)
    [prompt], _, _ = await _run(tmp, spec, [("approve", None)])
    assert "The code says fit." in prompt and accepted == ["yes"]
    silent: list[str] = []
    tmp, spec = _with_summary(tmp_path / "away", accepted=lambda ws: silent.append("yes"))
    await _run(tmp, spec, [], policy={"presets": {"toy": "milestones"}, "presence": "away"})
    assert silent == []  # no researcher, nothing accepted


async def test_a_note_keeps_the_summary_unaccepted(tmp_path):
    accepted: list[str] = []
    tmp, spec = _with_summary(tmp_path, accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), ("approve", None)])
    assert accepted == ["yes"]  # the last answer accepted; the note alone did not
    accepted.clear()
    tmp, spec = _with_summary(tmp_path / "two", accepted=lambda ws: accepted.append("yes"))
    await _run(tmp, spec, [(SEND_BACK, NOTE), (SEND_BACK, NOTE), (SEND_BACK, NOTE)])
    assert accepted == []


@pytest.mark.parametrize(
    ("text", "read"),
    [
        # the researcher's note is read by code before a revise that does nothing but finish
        (NOTE, [NOTE]),
        # control: a send-back with no words is the harness's own note, which code never reads
        ("", []),
    ],
)
async def test_a_note_is_read_by_code_before_the_agent_revises(tmp_path, text, read):
    called: list[str] = []
    held: list[object] = []

    def on_note(ctx, ws, note):
        called.append(note)
        ws.put("note_marker", {"note": note}, Actor.code)

    async def finish_only(ctx, ws, findings: list[HarnessFinding]) -> Revision:
        held.append(ws.get("note_marker"))
        return Revision(frozenset())

    spec = to_engine_spec(
        replace(
            TOY_WITH_REVIEW,
            tools=[HarnessTool(set_greeting_tool, DRAFT.name)],
            actions={**TOY.actions, DRAFT.name: DRAFT},
            reviewers=[],
            stage_review=True,
            review_object="greeting",
            fix=finish_only,
            on_note=on_note,
            checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        )
    )
    # the request the note opens stays open, so accepting asks once more
    await _run(tmp_path, spec, [(SEND_BACK, text), ("approve", None), ("approve", None)])
    assert called == read
    assert held[0] == ({"note": text} if read else None)


async def test_the_limit_leaves_the_note_as_a_gap_and_the_run_goes_on(tmp_path):
    seen: list[str] = []
    _, gaps, body = await _run(
        tmp_path,
        _spec(seen),
        [(SEND_BACK, "Hello first"), (SEND_BACK, "Hello second")],
        settings={"stage_review_max_rounds": 1},
    )
    assert seen == ["Hello first"] and body == {"greeting": "Hello first"}
    # the note is a request, carried as the stage's known risk: one gap, not a second plain one
    assert len(gaps) == 1


async def test_a_note_that_changed_nothing_is_asked_again_and_the_researcher_decides(tmp_path):
    seen: list[str] = []
    prompts, gaps, _ = await _run(
        tmp_path, _spec(seen, changes=False), [(SEND_BACK, NOTE), ("approve", None)]
    )
    assert seen == [NOTE] and len(prompts) == 2 and gaps == []


@pytest.mark.parametrize(
    ("closes", "changes", "carried", "rounds"),
    [
        # an agent that ignores the request: accepting asks it again, and what stays open is a
        # blocking finding the Platform carries as an obligation
        (False, True, True, 2),
        # the extra round is made once: with rounds to spare, a second accept still goes through
        (False, True, True, 5),
        # controls: done with an entry, or declined with a reason, leaves nothing open
        (True, True, False, 2),
        (True, False, False, 2),
    ],
)
async def test_a_request_in_a_note_stays_open_until_it_is_done_or_declined(
    tmp_path, closes, changes, carried, rounds
):
    seen: list[str] = []
    answers = [(SEND_BACK, NOTE), ("approve", None)] + ([("approve", None)] if carried else [])
    spec = _spec(seen, changes=changes, closes=closes)
    settings = {"stage_review_max_rounds": rounds}
    async with EngineHarness(spec, tmp_path, client_factory=_factory(), settings=settings) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        gate = None
        for option, text in answers:
            gate = await _next_gate(h, run_id, gate["gate_id"] if gate else None)
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id=option, text=text
            )
            assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        reports = [
            json.loads(content)
            for meta, content in h.platform.artifacts.values()
            if meta.schema_id == "review.findings/v1"
        ]
    found = [f for r in reports for f in r["findings"]]
    # one note and, over an open request, exactly one more round
    assert seen == [NOTE] * (2 if carried else 1)
    assert bool(found) is carried
    assert all(f["severity"] == "blocking" and NOTE in f["issue"] for f in found)


@pytest.mark.parametrize(
    ("outcome", "entries", "reason", "state"),
    [
        ("done", [("toy.draft_greeting", Outcome.done, ["greeting"])], "", "done"),
        # a call that changed nothing, one that was refused, or no call: done is not allowed
        ("done", [("toy.draft_greeting", Outcome.done, [])], "", "open"),
        ("done", [("toy.draft_greeting", Outcome.refused, ["greeting"])], "", "open"),
        ("done", [], "", "open"),
        # declined needs the reason the researcher reads
        ("declined", [], "no", "open"),
        ("declined", [], "the table holds no such column", "declined"),
    ],
)
def test_a_request_closes_only_on_a_later_changing_call_or_a_reason(
    ws, outcome, entries, reason, state
):
    [request] = requests.add(ws, [NOTE], "toy")
    held = [_entry(a, o, affected=x) for a, o, x in entries]
    requests.answer(ws, held, request["id"], outcome, "draft_greeting", reason)
    assert [r["state"] for r in requests.held(ws)] == [state]


SUBJECTS = ("source", "citation")


def _records(made: tuple[str | None, str | None]) -> list[dict]:
    """The ledger records of the two subjects; ``at`` is a day, as the ledger writes it."""
    return [
        Decision(
            id=f"{by}-{subject}",
            kind="origin_part",
            subject=subject,
            by=by,
            status="confirmed" if by == "researcher" else "standing",
            reason="stated",
            stage="toy",
            at=datetime.now(UTC).date().isoformat(),
        ).model_dump(mode="json")
        for subject, by in zip(SUBJECTS, made, strict=True)
        if by
    ]


def _bound(ws, before=(None, None)):
    """A request made when the ledger holds ``before``, bound to the two subjects."""
    ws.put("decisions", _records(before), Actor.code)
    [request] = requests.add(ws, [NOTE], "toy")
    requests.bind(ws, request["id"], [{"kind": "origin_part", "subject": s} for s in SUBJECTS])
    return request


@pytest.mark.parametrize(
    ("before", "after", "state", "answered"),
    [
        # every bound item has the researcher's own record made after the request: closed
        ((None, None), ("researcher", "researcher"), "done", [True, True]),
        # one of two: still open, and the match says which
        ((None, None), ("researcher", None), "open", [True, False]),
        # controls: the agent's records, or the researcher's made before the request, close nothing
        ((None, None), ("agent", "agent"), "open", [False, False]),
        (("researcher", "researcher"), ("researcher", "researcher"), "open", [False, False]),
    ],
)
def test_a_bound_request_closes_only_when_every_item_has_the_researchers_record_after_it(
    ws, before, after, state, answered
):
    _bound(ws, before)
    ws.put("decisions", _records(after), Actor.code)
    requests.settle(ws)
    [held] = requests.held(ws)
    assert held["state"] == state
    assert requests.matched(held, requests._records(ws)) == answered


@pytest.mark.parametrize(
    ("outcome", "reason", "state"),
    [
        ("done", "", "open"),  # a bound request never closes by the agent's say-so
        ("declined", "the file holds no such source", "declined"),  # control: a reason is allowed
    ],
)
def test_the_agent_cannot_mark_a_bound_request_done(ws, outcome, reason, state):
    request = _bound(ws)
    did = [_entry("toy.draft_greeting", Outcome.done, affected=["greeting"])]
    requests.answer(ws, did, request["id"], outcome, "draft_greeting", reason)
    assert [r["state"] for r in requests.held(ws)] == [state]


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("I meant Q1 when I asked", "open"),  # the researcher names it: reopened
        ("something else", "done"),  # control: no id named, it stays closed
    ],
)
def test_a_researcher_reopens_a_closed_request_by_naming_it(ws, text, state):
    _bound(ws)
    ws.put("decisions", _records(("researcher", "researcher")), Actor.code)
    requests.settle(ws)
    assert [r["state"] for r in requests.held(ws)] == ["done"]
    requests.reopen(ws, text)
    requests.settle(ws)  # the records predate the reopen: they close nothing again
    assert [r["state"] for r in requests.held(ws)] == [state]


def test_only_a_request_the_model_found_is_kept_and_a_reading_of_requests_counts(ws, monkeypatch):
    from types import SimpleNamespace

    from logos_engine import statements

    frame = statements.Frame(stage="toy", columns={"a": ""}, pairs=[("a", "b")])
    ask = SimpleNamespace(option_id="not_meant", label="", text="", by="researcher")
    monkeypatch.setattr(statements, "_ask", lambda *_: ask)
    for kind, kept in (("request", 1), ("unclear", 0)):
        found = [statements._Item(kind=kind, quote=NOTE)]
        monkeypatch.setattr(
            statements,
            "run_call_blocking",
            lambda *_a, items=found, **_k: SimpleNamespace(output=statements._Read(items=items)),
        )
        statements.take(None, ws, NOTE, frame, "k")
        assert len(requests.open_of(ws)) == kept
        ws.put(requests.REQUESTS, None, Actor.user)
    assert statements.Reading(requests=(NOTE,))


@pytest.mark.parametrize(
    ("order", "facts", "challenged"),
    [
        # "X came first" while the table records one wave in one questionnaire: a challenge line,
        # and the statement itself stays whole (a challenge, never a block)
        ("before", ["x and e were recorded in the same questionnaire"], True),
        # controls: no such fact, or a column placed after the exposure
        ("before", [], False),
        ("after", ["x and e were recorded in the same questionnaire"], False),
    ],
)
def test_a_column_placed_before_is_challenged_when_the_records_cannot_show_it(
    order, facts, challenged
):
    from logos_engine import statements

    frame = statements.Frame(
        stage="toy", columns={"x": "", "e": ""}, pairs=[("e", "o")], facts=lambda column: facts
    )
    said = statements.Statement("column_time", "x", order, "x came first", "x line")
    shown = statements.against(statements.Reading(statements=(said,)), [], frame)
    assert bool(shown.differs) is challenged
    assert shown.statements == (said,)


@pytest.mark.parametrize(
    "policy",
    [
        {"presets": {"toy": "milestones"}, "presence": "away"},
        {"presets": {"toy": "autopilot"}, "presence": "present"},
    ],
)
async def test_no_question_when_away_or_at_autopilot_and_nothing_is_accepted(tmp_path, policy):
    async with EngineHarness(_spec([]), tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        await _finish(h, run_id)
        assert h.platform.of_type("toy.ask_user") == []
    assert not list(tmp_path.rglob("stage_review.json"))
