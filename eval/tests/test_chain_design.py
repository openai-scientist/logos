"""Drive the Design agent leg through a simulated phase itinerary."""

from types import SimpleNamespace

import pytest

from logos_eval.chain import legs, person


class FakeDesign:
    def __init__(self):
        self.calls = []
        self.turns = 0

    async def session(self, target, mode):
        assert mode == "auto"
        return f"{target}/sessions/fake"

    async def say(self, target, session, dataset, text):
        self.turns += 1
        assert session == f"{target}/sessions/fake"
        return True

    async def call(self, method, path, **kwargs):
        self.calls.append((method, path))
        if path.endswith("/phases"):
            return {
                "phases": [
                    {"key": key, "current": True, "exit": []}
                    for key in ["analysis" if self.turns == 1 else "lock"]
                ]
            }
        return {"id": "design-1", "decisions": {}, "protocol": {"critique": {"independent": True}}}

    async def records(self, target):
        return [
            {"kind": "turn.finished", "payload": {"turn_id": str(t)}} for t in range(self.turns)
        ] + [
            {
                "kind": "design.decided",
                "actor_kind": "agent",
                "payload": {"approved_by": "person", "set_by": "agent"},
            },
            {
                "kind": "design.phase",
                "payload": {"core": '{"type":"phase_entered","object":{"phase":"lock"}}'},
            },
        ]


@pytest.mark.asyncio
async def test_agent_drives_until_lock():
    live = FakeDesign()
    made = {}
    view = await legs._agent_design(
        live,
        "/workspace",
        "/workspace/design/designs/design-1",
        {"id": "design-1"},
        {},
        "generated-0",
        made,
    )
    assert view["id"] == "design-1"
    assert live.turns == 2
    assert made["agent"]["decisions"] == made["agent"]["approved"] == 1
    assert made["agent"]["turns"] == 2
    assert made["agent"]["phases"] == ["lock"]


def test_design_cli_defaults_to_agent_and_accepts_control():
    from logos_eval.chain.__main__ import _parser

    args = _parser()
    assert args.parse_args(["run"]).design == "agent"
    assert args.parse_args(["run", "--design", "prefilled"]).design == "prefilled"


def test_person_answers_sourced_sesoi_and_refuses_outcome_approval():
    decide = person.design_decider(
        {"id": "d", "decisions": {"primary_metric": "average_precision"}}, {}
    )
    answer = decide(
        "generated-0", {"call_id": "s", "tool": "ask_researcher", "arguments": {"stop": "sesoi"}}
    )
    assert answer["response"] == "answer" and "0.02" in answer["answer"]
    assert "source" in answer["answer"]
    assert not decide("generated-0", {"call_id": "a", "labels": {"reads_outcome": True}})["approve"]


@pytest.mark.asyncio
async def test_prefilled_control_still_submits_without_an_agent_session(monkeypatch):
    view = {
        "id": "d",
        "base_seq": 1,
        "status": "draft",
        "decisions": {"level": "exploration", "primary_metric": "average_precision", "sesoi": 0.02},
    }
    calls = []

    class Control:
        async def call(self, method, path, **kwargs):
            calls.append((method, path))
            if path.endswith("/handoff/link"):
                return [{"sha256": "snapshot", "document": {}}]
            if path.endswith("/submit"):
                return {**view, "status": "proposed"}
            return view

    async def joined(*_):
        return Control()

    async def workspace(*_):
        return "/workspace"

    async def linked(*_, **kwargs):
        assert kwargs["start_assistant"] is False
        return {"asked": {"id": "link"}}

    monkeypatch.setattr(legs, "_join", joined)
    monkeypatch.setattr(legs, "_workspace", workspace)
    monkeypatch.setattr(legs, "link", linked)
    monkeypatch.setattr(person, "hypothesis", lambda _: {"id": "Q"})
    monkeypatch.setattr(person, "fields", lambda *_: {})
    monkeypatch.setattr(person, "deviations", lambda _: [])
    monkeypatch.setattr(person, "needs_dry_run", lambda _: False)
    leg = SimpleNamespace(keep=lambda *_: None)
    made = {}
    outcome = await legs.design(
        leg, {"data": {"workspace": "/data"}},
        {"data": SimpleNamespace(data=b""), "design_mode": "prefilled"}, made,
    )  # fmt: skip
    assert outcome == "package" and made["mode"] == "prefilled"
    assert made["submitted"]["status"] == "proposed"
    assert not any("sessions" in path for _, path in calls)


def test_scripted_model_drives_the_design_tools_for_the_chain():
    from logos_eval.live.fake_model import next_call

    body = {
        "messages": [{"role": "user", "content":
                      "Design the experiment for draft-42 from the approved Question."}],
        "tools": [{"function": {"name": name}} for name in ("design_decide", "design_read")],
    }  # fmt: skip
    assert next_call(body, ()) == ("fake-0", "design_read", {"design_id": "draft-42"})
