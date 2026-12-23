"""The events of a turn as the researcher sees them: their order, the rules that fire, the modes,
the approvals, cancelling, and that the record rebuilds what was sent. The model is scripted."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from agents.testing import ModelStep, ScriptedModel, assistant_message, function_call
from agents.testing.model import _stream_events_for_step
from agents.usage import Usage

from logos_agent import (
    CellDisclosure,
    MemoryRecord,
    Mode,
    PredictionRequired,
    Refused,
    Result,
    Role,
    Runtime,
    tool,
)

ALL_MODES = [Mode.GUIDED, Mode.TOGETHER, Mode.AUTO]
RAW_VALUE = "Le Thi Raw 1987-03-04"  # a raw value of a row: never in an event, record or log
DELTA = "message.delta"


def usage(i: int, o: int) -> Usage:
    return Usage(requests=1, input_tokens=i, output_tokens=o, total_tokens=i + o)


def make(model, tools, *, record=None, mode=Mode.TOGETHER, **kw) -> Runtime:
    return Runtime(
        model=model,
        tools=tools,
        instructions="You are a research assistant.",
        record=record if record is not None else MemoryRecord(),
        disclosure=CellDisclosure(),
        mode=mode,
        **kw,
    )


async def collect(stream) -> list[dict]:
    return [event async for event in stream]


def types(events: list[dict]) -> list[str]:
    """The types in order, with a run of deltas shown once."""
    out: list[str] = []
    for e in events:
        if not (e["type"] == DELTA and out and out[-1] == DELTA):
            out.append(e["type"])
    return out


@tool(reads_outcome=False, changes_data=False, decision=False, title="Đếm số dòng của {group}")
def count_rows(group: str) -> Result:
    """Count the rows of a group."""
    return Result({"count": {"n": 50}}, refs=[{"kind": "dataset", "id": "d1", "version": 2}])


async def test_a_turn_with_a_tool_streams_its_events_in_order_and_the_record_rebuilds_them():
    model = ScriptedModel(
        [
            {"output": [function_call("count_rows", {"group": "a"}, call_id="c1")],
             "usage": usage(30, 8)},
            {"output": [assistant_message("There are 50 rows.")], "usage": usage(50, 6)},
        ]
    )  # fmt: skip
    record = MemoryRecord()
    rt = make(model, [count_rows], record=record, role=Role.CRITIC)

    events = await collect(rt.stream("how many rows?"))

    assert types(events) == [
        "turn.started",
        "tool.started",
        "tool.finished",
        DELTA,
        "message.done",
        "usage",
        "turn.finished",
    ]
    assert events[-1]["status"] == "done"
    assert "".join(e["text"] for e in events if e["type"] == DELTA) == "There are 50 rows."
    # every event is the agent's, says which agent, and reads as a sentence
    assert {(e["role"], e["model"], e["v"]) for e in events} == {("critic", "ScriptedModel", 1)}
    assert all(e["summary"] for e in events)
    started, finished = events[1], events[2]
    assert started["summary"] == "Started: Đếm số dòng của a."
    assert (started["arguments"], finished["status"]) == ({"group": "a"}, "ran")
    assert finished["refs"] == [{"kind": "dataset", "id": "d1", "version": 2}]
    # the call's own time, not the time since the clock began
    assert 0 <= finished["duration_ms"] < 60_000
    (used,) = [e for e in events if e["type"] == "usage"]
    assert (used["calls_started"], used["input_tokens"], used["output_tokens"]) == (2, 80, 14)
    # the record holds every event but the deltas, in the order they were sent
    assert record.entries == [e for e in events if e["type"] != DELTA]
    assert rt.outcome.output == "There are 50 rows."


async def test_deltas_are_gathered_for_at_most_the_window():
    text = "abcdefgh"
    step = ModelStep(output=[assistant_message(text)])
    base = _stream_events_for_step(step, preserve_raw_usage=False)

    async def events(_call):
        for event in base:
            if getattr(event, "type", None) == "response.output_text.delta":
                for i, piece in enumerate(text):
                    if i == 4:
                        await asyncio.sleep(0.15)  # a pause longer than the window
                    yield event.model_copy(update={"delta": piece})
            else:
                yield event

    model = ScriptedModel([ModelStep.stream(events, output=[assistant_message(text)])])
    out = await collect(make(model, [], delta_window=0.05).stream("write"))

    deltas = [e["text"] for e in out if e["type"] == DELTA]
    assert deltas == ["abcd", "efgh"]


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_an_outcome_read_runs_before_any_seal_and_is_recorded_as_a_look(mode):
    @tool(reads_outcome=True, changes_data=False, decision=False)
    def outcome_rate(group: str) -> dict:
        """Share of positive outcomes."""
        return {"n": 40, "positive": 12}

    model = ScriptedModel(
        [
            [function_call("outcome_rate", {"group": "a"}, call_id="early")],
            [assistant_message("done")],
        ]
    )
    rt = make(model, [outcome_rate], mode=mode)

    events = await collect(rt.stream("look"))
    assert types(events)[1:4] == ["tool.started", "rule.look_recorded", "tool.finished"]
    assert events[3]["status"] == "ran"


def change_tool(tier, ran: list, *, target=None):
    @tool(
        reads_outcome=False,
        changes_data=tier,
        decision=False,
        words={"changed"},
        title="Sửa {dataset}",
        target=target,
    )
    def change(dataset: str, evidence: list[str]) -> dict:
        """Change values of a dataset."""
        ran.append(dataset)
        return {"changed": {"n": 3}}

    return change


def call_change(evidence: list[str]):
    return ScriptedModel(
        [
            [function_call("change", {"dataset": "d1", "evidence": evidence}, call_id="c1")],
            [assistant_message("ok")],
        ]
    )


@pytest.mark.parametrize(
    ("mode", "tier", "asks"),
    [
        (Mode.GUIDED, "format", True),
        (Mode.GUIDED, "value", True),
        (Mode.GUIDED, "rows", True),
        (Mode.GUIDED, "outcome", True),
        (Mode.TOGETHER, "format", False),
        (Mode.TOGETHER, "value", True),
        (Mode.TOGETHER, "rows", True),
        (Mode.TOGETHER, "outcome", True),
        (Mode.AUTO, "format", False),
        (Mode.AUTO, "value", False),  # with evidence the Study Record confirms
        (Mode.AUTO, "rows", True),
        (Mode.AUTO, "outcome", True),
    ],
)
async def test_the_mode_decides_which_tiers_of_change_wait(mode, tier, asks):
    record = MemoryRecord()
    record.put_object("d1", "dataset_version", 2)
    record.put_object(
        "f1", "finding", 1, based_on=[{"kind": "dataset_version", "id": "d1", "version": 2}]
    )
    ran: list[str] = []
    rt = make(
        call_change(["f1"]), [change_tool(tier, ran, target="dataset")], record=record, mode=mode
    )

    events = await collect(rt.stream("fix the values"))

    if asks:
        assert ran == []
        assert types(events)[-3:] == ["approval.requested", "usage", "turn.finished"]
        assert events[-1]["status"] == "waiting_approval"
    else:
        assert ran == ["d1"]
        assert events[-1]["status"] == "done"
        if tier == "value":  # the evidence that let it run is in the record
            (started,) = record.of_type("tool.started")
            assert started["evidence"] == ["f1"]


@pytest.mark.parametrize(
    "case", ["empty", "unknown_id", "not_a_finding", "other_version", "other_object"]
)
async def test_auto_asks_for_a_value_change_whose_evidence_does_not_hold(case):
    record = MemoryRecord()
    record.put_object("d1", "dataset_version", 2)
    record.put_object("d9", "dataset_version", 1)
    based = {"other_version": ("d1", 1), "other_object": ("d9", 1)}.get(case, ("d1", 2))
    kind = "look" if case == "not_a_finding" else "finding"
    record.put_object(
        "f1", kind, 1, based_on=[{"kind": "dataset_version", "id": based[0], "version": based[1]}]
    )
    evidence = {"empty": [], "unknown_id": ["f404"]}.get(case, ["f1"])
    ran: list[str] = []
    rt = make(
        call_change(evidence),
        [change_tool("value", ran, target="dataset")],
        record=record,
        mode=Mode.AUTO,
    )

    events = await collect(rt.stream("fix the values"))

    assert ran == []
    assert events[-1]["status"] == "waiting_approval"
    assert "evidence" not in record.of_type("approval.requested")[0]


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_an_approval_resumes_the_same_turn_and_a_rejection_runs_nothing(decision):
    ran: list[str] = []
    model = call_change([])
    record = MemoryRecord()
    rt = make(model, [change_tool("rows", ran)], record=record)

    first = await collect(rt.stream("drop the bad rows"))
    assert types(first)[-3:] == ["approval.requested", "usage", "turn.finished"]
    assert first[-1]["status"] == "waiting_approval"
    state = rt.outcome.state

    # as after a restart; the nudge for a fast approval is tested on its own
    again = make(model, [change_tool("rows", ran)], record=record, fast_approval_seconds=0)
    later = await collect(again.resume_stream(state, **{decision: ["c1"]}))

    assert {e["turn_id"] for e in first + later} == {first[0]["turn_id"]}
    assert later[0]["type"] == "approval.decided"
    assert later[0]["decision"] == ("approved" if decision == "approve" else "rejected")
    if decision == "approve":
        assert ran == ["d1"]
        assert types(later)[1:3] == ["tool.started", "tool.finished"]
    else:
        assert ran == []
        assert "tool.started" not in types(later)
    assert later[-1]["status"] == "done"
    assert record.entries == [e for e in first + later if e["type"] != DELTA]


async def test_guided_asks_for_a_prediction_before_an_approval_and_records_it():
    ran: list[str] = []
    model = call_change([])
    record = MemoryRecord()
    rt = make(model, [change_tool("format", ran)], record=record, mode=Mode.GUIDED)
    await collect(rt.stream("tidy the formats"))
    (asked,) = record.of_type("approval.requested")
    assert asked["question"] == "What do you expect to happen?"
    assert asked["summary"].endswith("What do you expect to happen?")

    with pytest.raises(PredictionRequired):
        await collect(rt.resume_stream(rt.outcome.state, approve=["c1"]))
    assert ran == [] and record.of_type("approval.decided") == []

    await collect(rt.resume_stream(rt.outcome.state, approve=["c1"], predictions={"c1": "3 ô đổi"}))
    (decided,) = record.of_type("approval.decided")
    assert decided["prediction"] == "3 ô đổi"
    assert ran == ["d1"]


@pytest.mark.parametrize(("seconds", "nudged"), [(1.0, True), (10.0, False)])
async def test_a_fast_approval_is_nudged(seconds, nudged):
    now = [100.0]
    ran: list[str] = []
    rt = make(call_change([]), [change_tool("rows", ran)], clock=lambda: now[0])
    await collect(rt.stream("drop rows"))
    now[0] += seconds

    later = await collect(rt.resume_stream(rt.outcome.state, approve=["c1"]))

    assert later[0]["elapsed_ms"] == round(seconds * 1000)
    nudges = [e for e in later if e["type"] == "nudge.fast_approval"]
    assert bool(nudges) == nudged
    if nudged:
        assert types(later)[:3] == ["approval.decided", "nudge.fast_approval", "tool.started"]
        assert nudges[0]["role"] == "assistant" and nudges[0]["model"] == "ScriptedModel"


@pytest.mark.parametrize("mode", ALL_MODES)
async def test_raw_rows_are_withheld_from_events_record_and_log(mode, caplog):
    @tool(reads_outcome=False, changes_data=False, decision=False, words={"rows", "name"})
    def peek(column: str) -> dict:
        """Peek at a column."""
        logging.getLogger("tool-author").info("peeked")
        return {"rows": [{"name": RAW_VALUE}]}

    model = ScriptedModel(
        [[function_call("peek", {"column": "name"}, call_id="p1")], [assistant_message("ok")]]
    )
    record = MemoryRecord()
    with caplog.at_level(logging.DEBUG):
        events = await collect(make(model, [peek], record=record, mode=mode).stream("peek"))

    assert types(events)[1:4] == ["tool.started", "rule.withheld", "tool.finished"]
    assert events[3]["status"] == "withheld"
    for text in (json.dumps(events), json.dumps(record.entries), caplog.text):
        assert RAW_VALUE not in text


async def test_cancelling_lets_the_running_tool_finish_drops_its_result_and_leaves_nothing():
    started, release = asyncio.Event(), asyncio.Event()
    finished: list[str] = []

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def slow(group: str) -> dict:
        """A slow count."""
        started.set()
        await release.wait()
        finished.append(group)
        return {"n": 5}

    model = ScriptedModel(
        [[function_call("slow", {"group": "a"}, call_id="s1")], [assistant_message("never")]]
    )
    rt = make(model, [slow])
    events: list[dict] = []

    async def consume():
        async for event in rt.stream("count slowly"):
            events.append(event)

    consumer = asyncio.create_task(consume())
    await started.wait()
    cancelling = asyncio.create_task(rt.cancel())
    await asyncio.sleep(0.05)
    assert not cancelling.done()  # it waits for the running tool
    release.set()
    await cancelling
    await asyncio.wait_for(consumer, 5)

    assert finished == ["a"]
    assert types(events) == [
        "turn.started",
        "tool.started",
        "tool.finished",
        "usage",
        "turn.finished",
    ]
    assert events[2]["discarded"] is True
    assert events[-1]["status"] == "cancelled"
    assert rt.outcome.state is None
    assert model.remaining_steps == 1  # the model was not called again
    await asyncio.sleep(0)
    others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert others == []


async def test_a_refusal_is_on_the_record_in_the_words_the_model_read():
    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read a paper")
    def read_paper(paper: str) -> str:
        """Read one paper of the searches."""
        raise Refused(f"no paper {paper} in the searches")

    model = ScriptedModel(
        [[function_call("read_paper", {"paper": "p9"}, call_id="r")], [assistant_message("ok")]]
    )
    record = MemoryRecord()
    await make(model, [read_paper], record=record).run("read it")
    (finished,) = record.of_type("tool.finished")
    assert finished["status"] == "refused"
    assert finished["refusal"] == "refused: no paper p9 in the searches"


async def test_the_same_refusal_again_says_another_try_changes_nothing():
    @tool(reads_outcome=False, changes_data=False, decision=False, title="Review")
    def run_review(scope: str) -> str:
        """Run the review."""
        raise Refused("the review of this question ran")

    calls = [[function_call("run_review", {"scope": "all"}, call_id=f"r{i}")] for i in range(3)]
    model = ScriptedModel([*calls, [assistant_message("ok")]])
    record = MemoryRecord()
    await make(model, [run_review], record=record).run("review it")
    first, second, third = (f["refusal"] for f in record.of_type("tool.finished"))
    assert first == "refused: the review of this question ran"
    assert "refusal 2 of run_review" in second and "will not change it" in second
    assert "refusal 3 of run_review" in third


async def test_a_failed_tool_leaves_its_error_type_and_where_it_was_raised_never_its_message(
    caplog,
):
    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read a paper")
    def read_paper(paper: str) -> str:
        """Read one paper of the searches."""
        raise ValueError(f"secret row {paper}")

    model = ScriptedModel(
        [[function_call("read_paper", {"paper": "p9"}, call_id="r")], [assistant_message("ok")]]
    )
    record = MemoryRecord()
    with caplog.at_level("WARNING", logger="logos_agent.runtime"):
        await make(model, [read_paper], record=record).run("read it")
    (finished,) = record.of_type("tool.finished")
    assert finished["status"] == "failed" and finished["error"] == "ValueError"
    (logged,) = [r.getMessage() for r in caplog.records if "read_paper" in r.getMessage()]
    assert "ValueError" in logged and "test_events.py:" in logged
    assert "secret" not in logged


def _card_preview(subject: str) -> Result:
    if subject == "stale":
        raise Refused("no question stale: name the latest version (current: q2)")
    return Result({"proposed": subject}, words=["proposed"])


@tool(reads_outcome=False, changes_data=False, decision=True, preview=_card_preview,
      title="Choose {subject}")  # fmt: skip
def choose_card(subject: str) -> Result:
    """Ask the researcher to choose a subject."""
    raise Refused("This decision needs a researcher approval of its preview.")


@pytest.mark.parametrize("subject", ["stale", "q2"])
async def test_a_card_whose_preview_refuses_is_never_asked_and_says_why(subject):
    record = MemoryRecord()
    model = ScriptedModel(
        [
            [function_call("choose_card", {"subject": subject, "why": "w"}, call_id="c1")],
            [assistant_message("ok")],
        ]
    )
    events = await collect(make(model, [choose_card], record=record).stream("choose"))
    if subject == "stale":
        assert not record.of_type("approval.requested")
        (finished,) = record.of_type("tool.finished")
        assert finished["status"] == "refused" and finished["reason"] == "preview"
        assert (
            finished["refusal"]
            == "refused: no question stale: name the latest version (current: q2)"
        )
        assert events[-1]["status"] == "done"
    else:  # a preview that holds is put to the researcher, as before
        (asked,) = record.of_type("approval.requested")
        assert asked["preview"] == {"proposed": "q2"}
        assert events[-1]["status"] == "waiting_approval"


async def test_a_decision_that_waits_for_nobody_is_made_at_once():
    made = []

    @tool(reads_outcome=False, changes_data=False, decision=True,
          waits=lambda arguments: arguments.get("to") == "back")  # fmt: skip
    def move(to: str) -> Result:
        """Move."""
        made.append(to)
        return Result({"moved": to})

    record = MemoryRecord()
    model = ScriptedModel(
        [[function_call("move", {"to": "next", "why": "w"}, call_id="c1")],
         [function_call("move", {"to": "back", "why": "w"}, call_id="c2")],
         [assistant_message("ok")]]
    )  # fmt: skip
    events = await collect(make(model, [move], record=record).stream("go"))
    assert made == ["next"]
    (asked,) = record.of_type("approval.requested")
    assert asked["arguments"]["to"] == "back"
    assert events[-1]["status"] == "waiting_approval"
