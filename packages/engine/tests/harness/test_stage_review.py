"""The question at the end of a stage: only a present researcher accepts, a note alone does not
accept, the rounds are bounded and what is left over stays a gap."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from logos_contract.actions import ActionGroup, ActionType, Level, Presence
from logos_contract.handoff_decisions import Decision
from pydantic import BaseModel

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
from logos_engine.harness.stage_review import STAGE_REVIEW_POINTS, pass_words
from logos_engine.testing import EngineHarness, FakeLLMFactory, tool_reply
from logos_engine.testing.backoff import Backoff

from .toy_engine import (
    GOOD_REPLIES,
    STUBBORN_REPLIES,
    TOY,
    TOY_SPEC_PRELUDE_ONLY,
    TOY_WITH_REVIEW,
    published,
    set_greeting_tool,
)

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


@pytest.mark.parametrize("own_account", [False, True])
async def test_stage_review_gate_keeps_every_grounded_point_before_acceptance(
    tmp_path, own_account
):
    class ReviewSettings(BaseModel):
        outcome_tasks: bool = False

    points = [
        f"{name}: " + "The table leaves this limitation open for the researcher to consider. " * 4
        for name in (
            "population",
            "exposure",
            "outcome",
            "timing",
            "missingness",
            "measurement",
            "confounding",
            "selection",
            "precision",
            "generalisability",
            "replication",
        )
    ]
    kept: list = []
    spec = to_engine_spec(
        replace(
            TOY_SPEC_PRELUDE_ONLY,
            settings_model=ReviewSettings,
            stage_review=True,
            stage_review_summary=lambda ws: points,
            on_stage_accepted=lambda ws: kept.append(ws.get(STAGE_REVIEW_POINTS)),
        )
    )
    factory = FakeLLMFactory(
        tool_replies={
            "stage": [tool_reply(("finish", {"account": "The greeting is ready for your review."}))]
        }
    )
    async with EngineHarness(
        spec, tmp_path, client_factory=factory, settings={"outcome_tasks": own_account}
    ) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        gate = await _next_gate(h, run_id)
        assert [line[2:] for line in gate["prompt"].splitlines() if line.startswith("- ")] == points
        assert [option["option_id"] for option in gate["options"]] == [
            "approve",
            "send_back",
            "other",
        ]
        response = await h.answer(run_id, gate["gate_id"], action="answer", option_id="approve")
        assert response.status_code == 200, response.text
        await _finish(h, run_id)
    # the next stage gets the whole list, not the few the gate had room for
    assert kept == [points]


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
            answer_ref="gate:g1" if by == "researcher" else None,
        ).model_dump(mode="json")
        for subject, by in zip(SUBJECTS, made, strict=True)
        if by
    ]


@pytest.mark.parametrize(
    ("before", "after", "cited", "shown", "state"),
    [
        # the researcher's own record made after the request: shown, and citing it records it
        (
            (None, None),
            ("researcher", "agent"),
            "researcher-source",
            ["researcher-source"],
            "declined",
        ),  # noqa: E501
        # controls: the agent's record, a record made before the request, or none: not shown and
        # a citation of it leaves the request open
        ((None, None), ("researcher", "agent"), "agent-citation", ["researcher-source"], "open"),
        (("researcher", None), ("researcher", None), "researcher-source", [], "open"),
        ((None, None), (None, None), "researcher-source", [], "open"),
    ],
)
def test_a_request_is_recorded_only_by_citing_the_researchers_record_made_after_it(
    ws, before, after, cited, shown, state
):
    ws.put("decisions", _records(before), Actor.code)
    [request] = requests.add(ws, [NOTE], "toy")
    ws.put("decisions", _records(after), Actor.code)
    [seen] = requests.agent_view(ws, {"requests": requests.held(ws)})["requests"]
    assert [r["id"] for r in seen["researcher_records"]] == shown
    assert "baseline" not in seen
    requests.answer(ws, [], request["id"], "recorded", reason=RECORDED_WHY, record=cited)
    assert [r["state"] for r in requests.held(ws)] == [state]


@pytest.mark.parametrize(
    ("outcome", "reason", "record", "expected"),
    [
        ("open", "", "", ("open", None, None)),
        (
            "declined",
            "the table holds no such column",
            "",
            ("declined", "the table holds no such column", None),
        ),  # noqa: E501
        (
            "recorded",
            "the source is the researcher's own record",
            "researcher-source",
            ("recorded", "the source is the researcher's own record", "researcher-source"),
        ),
    ],
)
def test_every_request_reaches_the_ledger_with_its_words_state_and_reason(
    ws, outcome, reason, record, expected
):
    from logos_engine import research_ledger

    [request] = requests.add(ws, [NOTE], "toy")
    ws.put("decisions", _records(("researcher", None)), Actor.code)
    if outcome != "open":
        requests.answer(ws, [], request["id"], outcome, reason=reason, record=record)
    found = [e for e in research_ledger.entries(ws) if e.subject == f"request:{request['id']}"]
    assert [
        (e.kind, e.quote, e.by, e.request_state, e.request_reason, e.request_entry) for e in found
    ] == [("open_question", NOTE, "researcher", *expected)]


@pytest.mark.parametrize(
    ("text", "state"),
    [
        ("I meant Q1 when I asked", "open"),  # the researcher names it: reopened
        ("something else", "declined"),  # control: no id named, it stays closed
    ],
)
def test_a_researcher_reopens_a_closed_request_by_naming_it(ws, text, state):
    [request] = requests.add(ws, [NOTE], "toy")
    requests.answer(ws, [], request["id"], "declined", reason=DECLINED_WHY)
    assert [r["state"] for r in requests.held(ws)] == ["declined"]
    requests.reopen(ws, text)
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
        ws.put(requests.REQUESTS, None, Actor.code)
    assert statements.Reading(requests=(NOTE,))


@pytest.mark.parametrize(
    ("kind", "recorded"),
    [
        # no column and no hypothesis exists yet: what they say they saw is still their record
        ("prior_look", True),
        # control: words of another kind are not recorded by a frame that reads only this one
        ("request", False),
    ],
)
def test_a_declaration_of_a_prior_look_is_recorded_where_no_hypothesis_exists(
    ws, monkeypatch, kind, recorded
):
    from types import SimpleNamespace

    from logos_contract.handoff_decisions import PRIOR_LOOK, PRIOR_LOOK_SUBJECT, in_force

    from logos_engine import decisions, statements

    said = "An earlier run on this file already gave the opposite of my prediction."
    asked: list[object] = []

    def ask(*args):
        asked.append(args)
        return SimpleNamespace(option_id="record", label="", text="", by="researcher")

    monkeypatch.setattr(statements, "_ask", ask)
    monkeypatch.setattr(
        statements,
        "run_call_blocking",
        lambda *_a, **_k: SimpleNamespace(
            output=statements._Read(items=[statements._Item(kind=kind, quote=said)])
        ),
    )
    statements.take(None, ws, said, statements.declarations_frame("toy"), "k")
    found = in_force(decisions.of_workspace(ws), PRIOR_LOOK, PRIOR_LOOK_SUBJECT)
    assert (found is not None) is recorded
    assert bool(asked) is recorded
    if found is not None:
        assert (found.by, found.reason, found.stage, found.status) == (
            "researcher",
            said,
            "toy",
            "confirmed",
        )


#: A student's note of four numbered parts, as typed in a recorded run; the model quoted a fragment
#: inside each part.
RUN_NOTE = (
    "Em giữ H1 là giả thuyết chính, nhưng có mấy điều muốn đổi. "
    "(1) Em thấy danh sách bài, cảm ơn; bài Seo (2018) nói học thêm tác động lên điểm thông qua "
    "thời gian tự học. Vậy studytime có thể là cột trung gian chứ không phải nguyên nhân chung: "
    "em đổi studytime thành đo SAU paid (học thêm làm thay đổi thời gian tự học), nên không điều "
    "chỉnh theo studytime. "
    "(2) Câu hỏi của em là học thêm có TÁC ĐỘNG lên G3 không (câu hỏi nhân quả); em hiểu dữ liệu "
    "quan sát chỉ cho thấy liên hệ, nhưng muốn câu hỏi được ghi đúng là câu hỏi về tác động và "
    "giới hạn nhân quả được nêu rõ. "
    "(3) Em muốn thêm giả thuyết đối lập H2 thành một giả thuyết riêng: học sinh yếu hơn (từng "
    "trượt, điểm thấp) mới chọn đi học thêm, nên nhóm học thêm có thể có G3 thấp hơn dù lớp học "
    "thêm có ích. "
    "(4) Em thấy lần chạy trước trên tệp này (2836d4c9) đã cho kết quả ngược dự đoán; em hiểu "
    "lần này là phân tích khám phá."
)
#: A second recorded note: a time statement, a question asked as causal, and a competing
#: hypothesis in the student's own sentence, none of it behind a fixed prefix.
OWN_WORDS_NOTE = (
    "Em giữ H1 là giả thuyết chính, nhưng có mấy điều muốn đổi. (1) G1: sau. G2: sau. "
    "Em hiểu studytime là cột trung gian: học thêm làm thay đổi thời gian tự học, nên em đặt "
    "studytime đo SAU paid (studytime: sau) và không điều chỉnh theo studytime. "
    "(2) Câu hỏi của em là học thêm có TÁC ĐỘNG lên G3 không (câu hỏi nhân quả); em hiểu dữ liệu "
    "quan sát chỉ cho thấy liên hệ, nhưng muốn câu hỏi được ghi đúng là câu hỏi về tác động. "
    "(3) Em muốn thêm giả thuyết đối lập H2 thành một giả thuyết riêng: học sinh yếu hơn mới "
    "chọn đi học thêm, nên nhóm học thêm có thể có G3 thấp hơn dù lớp học thêm có ích. "
    "(4) Em hiểu lần này là phân tích khám phá."
)
RUN_PREFACE = "Em giữ H1 là giả thuyết chính, nhưng có mấy điều muốn đổi."
RUN_FRAGMENTS = (
    "nên không điều chỉnh theo studytime",
    "Câu hỏi của em là học thêm có TÁC ĐỘNG lên G3 không",
    "Em muốn thêm giả thuyết đối lập H2",
    "em hiểu lần này là phân tích khám phá",
)
LONE_UNIT = "Em thấy mọi thứ trong bảng này hơi lạ."
HELD_ORDER = {
    "id": "d1",
    "kind": "column_time",
    "subject": "a",
    "value": "before",
    "by": "agent",
    "status": "standing",
    "reason": "the documentation",
    "stage": "toy",
    "at": "2026-11-01",
}


@pytest.mark.parametrize(
    ("note", "items", "owed", "held", "asked", "whole_requests", "unplaced"),
    [
        # four numbered parts, a fragment quoted inside each: four requests, each its whole part
        (
            RUN_NOTE,
            [("request", q) for q in RUN_FRAGMENTS],
            False,
            [],
            None,
            4,
            [RUN_PREFACE],
        ),
        # a competing hypothesis typed as a plain sentence is a request as typed, like the rest
        (
            OWN_WORDS_NOTE,
            [("request", q) for q in ("đo SAU paid", "TÁC ĐỘNG lên G3", "đối lập H2", "khám phá")],
            False,
            [],
            None,
            4,
            [RUN_PREFACE],
        ),
        # words code could not place, alone, in a run that asks only what is owed: no gate, and the
        # whole unit waits in the ledger as an open question
        (LONE_UNIT, [("unclear", "hơi lạ")], True, [], 0, 0, [LONE_UNIT]),
        # control: the same words with a statement that differs from a record in force open one
        (
            f"{LONE_UNIT} A sau E.",
            [("unclear", "hơi lạ"), ("order", "A sau E")],
            True,
            [HELD_ORDER],
            1,
            0,
            [LONE_UNIT],
        ),
    ],
)
def test_a_request_is_a_whole_unit_and_words_not_placed_alone_open_no_gate(
    ws, monkeypatch, note, items, owed, held, asked, whole_requests, unplaced
):
    from types import SimpleNamespace

    from logos_contract.runs import InteractionMode

    from logos_engine import researcher_additions, statements

    frame = statements.Frame(
        stage="toy",
        columns={"a": "", "e": "", "o": ""},
        pairs=[("e", "o")],
        upstream=lambda _ws: held,
    )
    gates: list[object] = []

    def ask(*args):
        gates.append(args)
        return SimpleNamespace(option_id="not_meant", label="", text="", by="researcher")

    read = [
        statements._Item(kind=k, quote=q, column="a", exposure="e", outcome="o", value="after")
        for k, q in items
    ]
    monkeypatch.setattr(statements, "_ask", ask)
    monkeypatch.setattr(
        statements,
        "run_call_blocking",
        lambda *_a, **_k: SimpleNamespace(output=statements._Read(items=read)),
    )
    request = SimpleNamespace(
        permission_policy=None, interaction_mode=InteractionMode.light, stage_key="toy"
    )
    told = statements.take(SimpleNamespace(request=request) if owed else None, ws, note, frame, "k")
    if asked is not None:
        assert len(gates) == asked
    assert len(told.get("requests", [])) == whole_requests
    if whole_requests:
        # a request is the numbered part as typed, never the fragment the model quoted
        parts = [p for p in statements.units(note) if note[p[0] : p[1]].startswith("(")]
        assert told["requests"] == [" ".join(note[a:b].split()) for a, b in parts]
    assert told.get("not_placed", []) == unplaced
    # the words stay verbatim in the request store: no prefix of the line decides what is kept
    assert [r["quote"] for r in requests.held(ws)] == told.get("requests", [])
    if owed and unplaced == [LONE_UNIT]:
        assert LONE_UNIT in researcher_additions.words(ws)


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


AUTOPILOT = {"presets": {"toy": "autopilot"}, "presence": "present"}
AWAY = {"presets": {"toy": "milestones"}, "presence": "away"}


def _open_request(ctx, ws) -> None:
    requests.add(ws, [NOTE], "toy")


@pytest.mark.parametrize(
    ("cause", "policy", "asks"),
    [
        ("needs_you", MILESTONES, 1),
        ("needs_you", AUTOPILOT, 0),
        ("needs_you", AWAY, 0),
        # a request still open when the stage would end: the question is asked, and an accept
        # over it closes it as not done and asks once more
        ("open request", MILESTONES, 2),
        ("open request", AUTOPILOT, 0),
        ("open request", AWAY, 0),
    ],
)
async def test_an_item_handed_to_the_researcher_is_asked_in_the_review_gate_only_when_present(
    tmp_path, cause, policy, asks
):
    accepted: list[str] = []
    owes = {"prelude": [_open_request]} if cause == "open request" else {}
    spec = to_engine_spec(
        replace(
            TOY,
            stage_review=True,
            review_in_ask=True,
            review_object="greeting",
            on_stage_accepted=lambda ws: accepted.append("researcher"),
            **owes,
        )
    )
    replies = GOOD_REPLIES if cause == "open request" else STUBBORN_REPLIES
    factory = FakeLLMFactory(tool_replies={"stage": replies})
    async with EngineHarness(spec, tmp_path, client_factory=factory, token_cap=1000) as h:
        run_id = await h.create(mode="light", permission_policy=policy)
        gate = None
        for _ in range(asks):
            gate = await _next_gate(h, run_id, gate["gate_id"] if gate else None)
            if cause == "needs_you":
                assert "greeting" in gate["prompt"].lower()
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id="approve", text=""
            )
            assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        assert len(h.platform.of_type("toy.ask_user")) == asks
    # the stage completes as accepted only by the researcher's own answer
    assert accepted == (["researcher"] if asks else [])


@pytest.mark.parametrize(
    ("mode", "option", "text", "approved", "gap_left"),
    [
        ("light", "approve", "", ["ask_user-1"], False),
        ("light", "send_back", "not this one", [], True),
        ("auto", "", "", [], True),
    ],
)
async def test_only_the_researchers_accept_approves_what_the_stage_handed_over(
    tmp_path, mode, option, text, approved, gap_left
):
    given: list[str] = []

    def approve(ws, gate_id):
        given.append(gate_id)
        ws.put(
            "greeting",
            {"text": "Hello from the researcher"},
            Actor.user,
            answer_ref=f"gate:{gate_id}",
        )

    spec = to_engine_spec(
        replace(
            TOY,
            stage_review=True,
            review_in_ask=True,
            review_object="greeting",
            on_stage_approved=approve,
        )
    )
    factory = FakeLLMFactory(tool_replies={"stage": STUBBORN_REPLIES})
    async with EngineHarness(spec, tmp_path, client_factory=factory, token_cap=1000) as h:
        run_id = await h.create(mode=mode, permission_policy=MILESTONES)
        if mode == "light":
            gate = await _next_gate(h, run_id)
            reply = await h.answer(
                run_id, gate["gate_id"], action="answer", option_id=option, text=text
            )
            assert reply.status_code == 200, reply.text
            if option == "send_back":  # the request the note made is asked once more
                again = await _next_gate(h, run_id, gate["gate_id"])
                reply = await h.answer(
                    run_id, again["gate_id"], action="answer", option_id=option, text=text
                )
                assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        gaps, _ = published(h)
        # in auto no gate opens and nothing is approved for the researcher
        assert len(h.platform.of_type("toy.ask_user")) == int(mode == "light") * (
            1 + int(option == "send_back")
        )
    assert given == approved
    assert bool(gaps) is gap_left


@pytest.mark.parametrize(("second", "approved"), [("approve", ["ask_user-2"]), ("send_back", [])])
async def test_a_note_sent_back_does_not_end_the_review_while_something_is_handed_over_unapproved(
    tmp_path, second, approved
):
    given: list[str] = []

    def approve(ws, gate_id):
        given.append(gate_id)
        ws.put(
            "greeting",
            {"text": "Hello from the researcher"},
            Actor.user,
            answer_ref=f"gate:{gate_id}",
        )

    spec = to_engine_spec(
        replace(
            TOY,
            stage_review=True,
            review_in_ask=True,
            review_object="greeting",
            on_stage_approved=approve,
            stage_review_owes=lambda ws: not given,
            fix=_seen_notes([], changes=False),  # answers the note: every request is closed
        )
    )
    factory = FakeLLMFactory(tool_replies={"stage": STUBBORN_REPLIES})
    async with EngineHarness(spec, tmp_path, client_factory=factory, token_cap=1000) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        gate = await _next_gate(h, run_id)
        reply = await h.answer(
            run_id, gate["gate_id"], action="answer", option_id="send_back", text="not this one"
        )
        assert reply.status_code == 200, reply.text
        # the revision closed the request, yet the hand-over is still unapproved: asked again once
        again = await _next_gate(h, run_id, gate["gate_id"])
        reply = await h.answer(
            run_id, again["gate_id"], action="answer", option_id=second, text="not this one"
        )
        assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
        assert len(h.platform.of_type("toy.ask_user")) == 2
    assert given == approved


#: A note of three numbered parts: one request each, closed three ways by the agent.
TYPED = (
    "(1) Say hello to the whole class.",
    "(2) Add a joke about the p value.",
    "(3) Use the source we agreed on.",
)
DECLINED_WHY = "a joke would hide what the greeting has to say"
RECORDED_WHY = "the source is the researcher's own record"


async def _closes_three(ctx, ws, findings: list[HarnessFinding]) -> Revision:
    """Answer the three requests of ``TYPED``: done by a call that wrote the greeting, declined with
    a reason, and found already on record."""
    ws.put("greeting", {"text": "Hello, whole class"}, Actor.agent)
    ws.put("decisions", _records(("researcher", None)), Actor.code)
    done, declined, recorded = (r["id"] for r in requests.open_of(ws))
    did = [_entry(DRAFT.name, Outcome.done, affected=["greeting"])]
    requests.answer(ws, did, done, "done", "draft_greeting")
    requests.answer(ws, [], declined, "declined", reason=DECLINED_WHY)
    requests.answer(ws, [], recorded, "recorded", reason=RECORDED_WHY, record="researcher-source")
    return Revision(frozenset({"text"}))


def _latest(root, name: str):
    """The last version of the workspace object ``name`` the run stored."""
    saved = sorted(root.rglob(f"{name}.v*.json"), key=lambda p: int(p.name.split(".v")[1][:-5]))
    return json.loads(saved[-1].read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("part", "state", "reason"),
    [
        (0, "done", ""),  # control: the request the agent did is carried
        (1, "declined", DECLINED_WHY),
        (2, "declined", f"already recorded (researcher-source): {RECORDED_WHY}"),
    ],
)
async def test_every_request_of_a_typed_note_is_carried_with_its_state_and_reason(
    tmp_path, part, state, reason
):
    spec = to_engine_spec(
        replace(
            TOY_WITH_REVIEW,
            tools=[HarnessTool(set_greeting_tool, DRAFT.name)],
            actions={**TOY.actions, DRAFT.name: DRAFT},
            reviewers=[],
            stage_review=True,
            review_object="greeting",
            split_note=True,
            fix=_closes_three,
            checkpoints={DRAFT.name: Checkpoint(f"{WORDS}.", "w", "a", "r")},
        )
    )
    async with EngineHarness(spec, tmp_path, client_factory=_factory()) as h:
        run_id = await h.create(mode="light", permission_policy=MILESTONES)
        gate = await _next_gate(h, run_id)
        reply = await h.answer(
            run_id, gate["gate_id"], action="answer", option_id="send_back", text=" ".join(TYPED)
        )
        assert reply.status_code == 200, reply.text
        await _finish(h, run_id)
    asked = _latest(tmp_path, requests.REQUESTS)["requests"]
    assert [r["quote"] for r in asked] == list(TYPED)
    assert (asked[part]["state"], asked[part]["reason"]) == (state, reason)
    # what the next stage's first screen carries: one line for the request, with its reason
    carried = [x for x in _latest(tmp_path, "agent_changes") if TYPED[part] in x]
    assert len(carried) == 1 and reason in carried[0]


def test_a_request_another_stage_raised_reaches_the_ledger_of_the_stage_and_is_not_carried_on(ws):
    from logos_contract.artifacts import ProjectRecordView, ProjectViews

    from logos_engine import research_ledger

    def asked(to):
        return ProjectRecordView(
            record_id=f"rec-{to}",
            kind="request",
            run_id="r1",
            recorded_at="2026-12-01T00:00:00Z",
            source="model",
            from_scope="execution",
            to=to,
            request_kind="change_design",
            reasons=["the finding is an ordered trend"],
            request_state="open",
        )

    views = ProjectViews(run_id="r1", requests=[asked("experiment_design"), asked("dataset")])
    research_ledger.seed(ws, [], asked=research_ledger.asked_of(views, "experiment_design"))
    found = [e for e in research_ledger.entries(ws) if e.id.startswith(research_ledger.ASKED)]
    assert [(e.kind, e.stage, e.request_state, e.value["reasons"]) for e in found] == [
        ("open_question", "execution", "open", ["the finding is an ordered trend"])
    ]
    # the request addressed to another scope is not seeded, and the next stage reads the project
    assert research_ledger.carry(ws) == []
