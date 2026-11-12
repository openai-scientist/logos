"""What the stage declares to the shared harness: the interpretation call with its rules, the one
view of each object an agent may read, and the time limits."""

from __future__ import annotations

import json

import pytest
from logos_engine.harness import Actor, system_of
from logos_engine.harness.loop import _builtins, _ReadArgs
from logos_engine.harness.rules import violations

from logos_execution import engine
from logos_execution.tools import interpret
from logos_execution.tools.interpret import CALL, RULES, Reading, answer_problems
from logos_execution.workspace import AGENT_VIEWS, put
from tests.support import world


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    """A run after the unseal, an exploration and a confirmed candidate: every object the run
    writes is in its workspace."""
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("declarations")))
    world.call(ctx, ws, "request_unseal")
    world.call(ctx, ws, "explore", hypothesis_id="H1", modifiers=["site"])
    world.call(ctx, ws, "propose_candidate", ledger_index=0, statement="Site s differs.")
    world.call(ctx, ws, "confirm_candidates")
    return ctx, ws


def _read(monkeypatch, ctx, ws, name):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    read = next(t for t in _builtins(engine.build_spec(), ws, []) if t.name == "read_object")
    return read.run(ctx, _ReadArgs(name=name))


def test_every_object_a_run_writes_has_a_view(done):
    _, ws = done
    assert {"results", "verdicts", "candidates", "run_record"} <= set(
        ws.names()
    )  # positive control
    assert sorted(set(ws.names()) - set(AGENT_VIEWS)) == []


def test_an_object_with_no_view_cannot_be_read_and_is_not_listed(done, monkeypatch):
    ctx, ws = done
    put(ws, "scratch", {"x": 1}, Actor.code)
    refused = _read(monkeypatch, ctx, ws, "scratch")
    assert "value" not in refused and "scratch" not in refused["objects"]
    assert "results" in refused["objects"]  # positive control: an object with a view stays listed


def test_the_run_record_is_shown_without_the_machine_it_ran_on(done, monkeypatch):
    ctx, ws = done
    stored = json.dumps(ws.get("run_record"))
    assert "hardware" in stored and "os" in stored  # positive control: code keeps them
    shown = json.loads(_read(monkeypatch, ctx, ws, "run_record")["value"])
    assert "hardware" not in json.dumps(shown) and '"os"' not in json.dumps(shown)
    assert shown["runs"] == ws.get("run_record")["runs"]
    assert shown["environments"][0]["runtime"] == ws.get("run_record")["environments"][0]["runtime"]


def test_the_spec_declares_its_call_its_views_and_its_time_limits(monkeypatch):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    spec = engine.build_spec()
    assert spec.calls == (CALL,) and spec.views_only and spec.agent_views is AGENT_VIEWS
    assert spec.budgets is not None and spec.budgets.stage_s and spec.budgets.call_s


def test_every_rule_of_the_call_is_in_its_prompt_and_every_rule_has_a_check():
    assert RULES and all(rule.check is not None for rule in RULES)
    shown = system_of(CALL, interpret.PROSE)
    assert shown == interpret.SYSTEM_PROMPT
    assert all(f"- {rule.text}" in shown for rule in RULES)


def _subject(ws, raw):
    return Reading(
        interpret._Answer.model_validate(raw),
        [h for h, _ in interpret.held_mains(ws)],
        interpret.records_of(ws),
        interpret.facts_of(ws),
        [],
    )


def _good(ws):
    records = interpret.records_of(ws)
    return {
        "readings": [
            {
                "hypothesis_id": h["id"],
                "explanations": [
                    {
                        "kind": kind,
                        "statement": f"A {kind.split('_')[0]} story could be behind {h['id']}.",
                        "test": f"Compare the {kind.split('_')[0]} story with the others.",
                        "refs": [sorted(records[h["id"]])[0]],
                    }
                    for kind in interpret.KINDS
                ],
            }
            for h, _ in interpret.mains(ws)
        ],
        "premortem": [],
    }


def test_a_good_answer_breaks_no_rule_and_each_fault_breaks_its_own_rule(done):
    _, ws = done
    good = _good(ws)
    assert violations(RULES, _subject(ws, good)) == []  # positive control

    def broken(raw):
        return {rule.text for rule, _ in violations(RULES, _subject(ws, raw))}

    cases = {}
    no_refs = _good(ws)
    no_refs["readings"][0]["explanations"][0]["refs"] = []
    cases["An explanation has refs"] = no_refs
    digit = _good(ws)
    digit["readings"][0]["explanations"][0]["statement"] = "It rose by 12 points."
    cases["Write no number"] = digit
    short = _good(ws)
    short["readings"][0]["explanations"].pop()
    cases["A reading has exactly six"] = short
    for start, raw in cases.items():
        found = broken(raw)
        assert len(found) == 1 and next(iter(found)).startswith(start), (start, found)
    # the helper and the old entry point say the same
    subject = _subject(ws, digit)
    assert answer_problems(
        subject.answer, subject.hypotheses, subject.records, subject.facts, subject.items
    ) == [p for _, p in interpret._found(subject)]


#: What the stage still does outside the harness, each with its reason. A fix removes its line; a
#: new violation fails the test.
#: - A checkpoint has no topic label (``header``): the questions about a pinned action keep the
#:   words they have, and a label changes what the researcher reads, which is a decision for the
#:   stage's own upgrade of its questions.
#: - A tool states no ``Hard rules`` block in its description: its checks refuse in code and answer
#:   the agent with the reason; stating each rule in the description is a change of 12 prompts.
OPEN_HEADERS = {
    "execution.unseal",
    "execution.rerun",
    "execution.explore",
    "execution.propose_candidate",
    "execution.confirm_candidate",
    "execution.post_hoc",
    "execution.interpret",
    "execution.redesign",
    "execution.deviate",
}
OPEN_TOOLS_WITHOUT_RULES = 12


def test_the_stage_leaves_exactly_the_violations_named_above(monkeypatch):
    monkeypatch.setattr(engine, "to_engine_spec", lambda harness: harness)
    spec = engine.build_spec()
    no_header = {a for a, c in spec.checkpoints.items() if not 0 < len(c.header or "") <= 12}
    assert no_header == OPEN_HEADERS
    bare = [t.tool.name for t in spec.tools if "Hard rules" not in t.tool.description]
    assert len(bare) == OPEN_TOOLS_WITHOUT_RULES, bare
    assert spec.calls and all(c.rules and c.fallback for c in spec.calls)


async def test_the_call_emits_its_event_and_a_span_with_its_milliseconds(done):
    from logos_engine.harness import bound_workspace
    from logos_engine.testing import ProbeCtx, tool_reply

    _, ws = done
    assert ws.get("interpretation") is None  # the call has not run in this workspace yet
    model = ProbeCtx("execution", [tool_reply(("finish", _good(ws)))])
    model.run_id = "span-run"
    with bound_workspace(ws):
        await interpret.interpret(model, ws)
    spans = [e for e in model.events if e["type"] == "execution.span"]
    assert [(s["kind"], s["name"], s["result"]) for s in spans] == [
        ("call", "interpretation", "accepted")
    ]
    assert isinstance(spans[0]["ms"], int)
    calls = [e for e in model.events if e["type"] == "execution.agent.call"]
    assert calls and calls[0]["call"] == "interpretation" and calls[0]["check"] == "accepted"
