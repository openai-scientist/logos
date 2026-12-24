"""Data preparation by the agent, part two, through the API with a scripted model: a cleaning step
the agent writes as code runs in the Docker sandbox, shows its measured effect with its approval,
is built again there and is only rebuildable; a chart the agent writes rests on a run and keeps
the honesty rules; a chart of the outcome waits for the researcher's prediction; and the nine
phases run to the handoff. No route, record or event
holds a raw value."""

import asyncio
import json
from uuid import UUID

import pytest
from agents.testing import assistant_message, function_call
from logos_agent.runtime import SETTLE_NUDGES
from logos_data.objects import Run
from logos_dataset import charts

from management.workspace.data import reading, results, service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from management.workspace.sandbox import image
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    at_phase,
    phases_url,
    records,
    settle,
    turn,
    verify,
)
from tests.integration.workspace.test_workspace_data import _job
from tests.integration.workspace.test_workspace_data_agent import needs_docker
from tests.integration.workspace.test_workspace_prepare import (
    _approve,
    _count,
    _finished,
    _prepared,
    _received,
    _say,
)

NINES = "def step(df):\n    df['pdays'] = df['pdays'].mask(df['pdays'] == 999)\n    return df\n"
QUESTION = {
    "question": "Which column do you think goes with y?",
    "kind": "value",
    "context": {"seen": "a chart of the outcome needs a prediction first", "refs": []},
    "options": [
        {"label": "pdays", "consequence": "the chart reads the outcome once", "recommended": True},
        {"label": "none of them", "consequence": "the chart reads the outcome once",
         "recommended": False},
    ],
    "explanation": "the prediction is yours",
    "scope": [],
    "blocks": [],
}  # fmt: skip


async def _run(harness, ws, output: dict, reads_outcome: bool = False) -> str:
    """A run of the sandbox, recorded as ``on_run`` records one."""

    def add(r):
        return r.append(
            Run(command="python3 -c 'summary'", image="logos-sandbox:test", status="ok",
                output=output, reads_outcome=reads_outcome, sequence=r.count(Run),
                based_on=[service.latest(r).id])
        )  # fmt: skip

    made = await jobs_of(harness.app.state).run(
        harness.app.state, UUID(ws["id"]), add, Actor("agent", None, "assistant:test")
    )
    return made.id


def _spec(**scale) -> str:
    spec = charts.bars(
        "Clients by city", [{"label": "a", "count": 120}, {"label": "b", "count": 80}],
        n=200, part="exploration", layer="columns", label_title="city",
    )  # fmt: skip
    spec["encoding"]["x"]["scale"].update(scale)
    return json.dumps(spec)


def _text(rows) -> str:
    return json.dumps([r.payload for r in rows], ensure_ascii=False, default=str)


async def _ask_then(harness, client, s, ws, sess, after: list[str]) -> None:
    """A turn that asks the researcher for a prediction and, once answered, draws the outcome
    chart (``o*``) and verifies (``v*``)."""
    calls = {"o": ("data_outcome_chart", {"prediction": "pdays"}), "v": ("data_verify", {})}
    s.model.extend([
        [function_call("ask_researcher", QUESTION, call_id="q1")],
        *([function_call(*calls[c[0]], call_id=c)] for c in after),
        [assistant_message("xong")],
    ])  # fmt: skip
    await turn(harness, client, s, ws["id"], sess["id"])


def _docker():
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    import docker

    return DockerSandboxClient(docker.from_env()), DockerSandboxClientOptions(
        image=image(), network_mode="none"
    )


# ---- a step written as code --------------------------------------------------------------------


@needs_docker
async def test_a_code_step_runs_in_the_sandbox_shows_its_effect_and_is_only_rebuildable(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        harness.app.state.workspace_sandbox = _docker
        sess = await agent_session(client, s, ws["id"])
        # the step is left proposed, so the runtime reminds the model to ask for it, up to its
        # limit: the model answers each reminder and the turn ends with the step still proposed
        s.model.extend([
            [function_call(
                "data_propose_code_step",
                {"code": NINES, "reason": "999 is no number of days", "alternative": "to_missing",
                 "why_not": "to try code"}, call_id="p1")],
            *([assistant_message("xong")] for _ in range(1 + SETTLE_NUDGES)),
        ])  # fmt: skip
        await turn(harness, client, s, ws["id"], sess["id"])
        turns = [r.payload for r in await records(harness, ws["id"]) if r.kind == "turn.finished"]
        assert turns[-1]["status"] != "failed", turns[-1]
        assert _finished(await records(harness, ws["id"]))["p1"]["status"] == "ran", _received(
            s, "p1"
        )
        steps = (await client.get(f"{base}/steps")).json()["data"]
        step = next(x for x in steps if x["kind"] == "code")
        assert step["step_class"] == "value" and step["columns"] == ["pdays"]
        assert step["locality"]["local"] is True
        approve = function_call("data_approve_step", {"step_id": step["id"]}, call_id="a1")
        await _say(harness, client, s, ws, sess, approve)
        rows = await records(harness, ws["id"])
        (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
        assert asked["preview"]["cells_changed"]["n"] > 0
        assert asked["preview"]["rows_dropped"]["n"] == 0
        await _approve(harness, client, s, ws, sess, "a1")
        verified = await _job(harness, client, base, await client.post(
            f"{base}/verify", json={}, headers=s.headers))  # fmt: skip
        # publishing builds the table again: the code step runs anew in a sandbox, not refused
        number = max(r.version for r in await records(harness, ws["id"])
                     if r.object_kind == "recipe")  # fmt: skip
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/{number}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        drop = "def step(df):\n    return df[df['age'] < 70]\n"
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_code_step",
            {"code": drop, "reason": "over age", "alternative": "keep", "why_not": "to try"},
            call_id="p2"))  # fmt: skip
        steps = (await client.get(f"{base}/steps")).json()["data"]
    rebuild = next(c for c in verified["conditions"] if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_in"] == "sandbox"
    assert any("only rebuildable" in (x.get("text") or "") for x in verified["limitations"])
    dropped = next(x for x in steps if x["kind"] == "code" and x["state"] == "proposed")
    assert dropped["step_class"] == "rows"
    assert RAW_VALUE not in _text(await records(harness, ws["id"]))


# ---- charts -------------------------------------------------------------------------------------


async def test_a_chart_rests_on_a_run_keeps_the_honesty_rules_and_the_outcome_waits(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "explore")
        run = await _run(harness, ws, {"a": {"n": 120}, "b": {"n": 80}})
        read = await _run(harness, ws, {"a": {"n": 120}, "b": {"n": 80}}, reads_outcome=True)
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness, client, s, ws, sess,
            function_call("data_add_chart", {"run_id": run, "spec_json": _spec()}, call_id="c1"),
            function_call("data_add_chart", {"run_id": run, "spec_json": _spec(zero=False)},
                          call_id="c2"),
            function_call("data_add_chart", {"run_id": read, "spec_json": _spec()}, call_id="c3"),
            function_call("data_outcome_chart", {"prediction": "pdays"}, call_id="o1"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        assert [r.payload["data"]["run"] for r in rows if r.object_kind == "data.chart"]
        assert "bar_not_from_zero" in _received(s, "c2")
        assert "read the outcome" in _received(s, "c3")
        # a prediction is the researcher's own: one the agent wrote is refused
        assert _received(s, "o1").startswith("refused") and "researcher's answer" in _received(
            s, "o1"
        )
        assert sum(1 for r in rows if r.object_kind == "data.chart"
                   and r.kind == "object.committed") == 1  # fmt: skip
        await _ask_then(harness, client, s, ws, sess, ["o2"])
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        done = await client.post(
            url, json={"decisions": [{"call_id": "q1", "approve": True, "answer": "pdays"}]},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 202, done.text
        await settle(harness)
        rows = await records(harness, ws["id"])
    assert _finished(rows)["o2"]["status"] == "ran", _received(s, "o2")
    outcome = [r.payload["data"] for r in rows if r.object_kind == "data.chart"
               and r.kind == "object.committed" and "look" in r.payload["data"]]  # fmt: skip
    assert len(outcome) == 1 and outcome[0]["spec"]["usermeta"]["logos"]["prediction"]
    assert RAW_VALUE not in _text(rows)


# ---- the nine phases ----------------------------------------------------------------------------


async def test_the_nine_phases_reach_the_handoff(harness: Harness):
    """Choose and take in (upload and checks), seal, understand (the outcome's role), survey,
    diagnose (every problem classified), treat (999 as missing), explore (a hidden feature, a
    pattern with its question, the outcome chart after a prediction), verify, hand off."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess,
                   function_call("data_seal", {"method": "tail_by_order", "fraction": 0.2},
                                 call_id="seal"))  # fmt: skip
        # each phase's work in its phase, as the researcher moved through them
        await at_phase(harness, ws["id"], "understand")
        await _say(harness, client, s, ws, sess, function_call(
            "data_propose_meaning", {"items": [{"column": "y", "meaning": "the client said yes",
                                               "role": "outcome"}]}, call_id="mean"))  # fmt: skip
        await _say(harness, client, s, ws, sess,
                   function_call("data_confirm_role", {
                       "column": "y", "role": "outcome", "reason": "the document says so",
                       "evidence_json": '[{"ref": "column:y"}]'}, call_id="role"))  # fmt: skip
        await _say(harness, client, s, ws, sess, function_call("data_findings", {}, call_id="f1"))
        found = (await client.get(f"{base}/findings")).json()["data"]
        for f in found:
            if f["kind"] in ("clear", "skipped") or f["reads_outcome"] or f["status"] != "unknown":
                continue
            answer = await client.post(
                f"{base}/findings/{f['id']}/classification",
                json={"status": "signal", "reason": "keep it as a signal"}, headers=s.headers,
            )  # fmt: skip
            assert answer.status_code == 200, answer.text
        nines = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        # a code among the values needs a decision: pdays gets a step, any other is kept with why
        latest = (await client.get(f"{base}/findings")).json()["data"]
        for f in latest:
            codes = ("end_code", "missing_word", "zero_at_end")
            if f["kind"] in codes and f["columns"] != ["pdays"] and f["status"] != "rejected":
                kept = await client.post(
                    f"{base}/findings/{f['id']}/keep",
                    json={"reason": "read it as a code in the analysis"}, headers=s.headers,
                )  # fmt: skip
                assert kept.status_code == 200, kept.text
        await at_phase(harness, ws["id"], "treat")
        await _say(harness, client, s, ws, sess, function_call("data_propose_step", {
            "kind": "to_missing", "columns": ["pdays"],
            "params_json": '{"values": [999], "reason": "not_applicable"}',
            "findings": [nines["id"]], "evidence": [nines["id"]],
            "reason": "999 is the code of no contact",
            "alternative": "flag_value", "why_not": "not needed"}, call_id="p1"))  # fmt: skip
        step = next(x for x in (await client.get(f"{base}/steps")).json()["data"]
                    if x["kind"] == "to_missing")  # fmt: skip
        approve = function_call("data_approve_step", {"step_id": step["id"]}, call_id="a1")
        await _say(harness, client, s, ws, sess, approve)
        run = await _run(harness, ws, {"hanoi": {"n": 3, "share": 0.5}})
        await _say(
            harness, client, s, ws, sess,
            function_call("data_propose_feature", {"kind": "ratio", "name": "income_per_age",
                          "columns": ["income", "age"], "reason": "income by age"},
                          call_id="ft"),
        )  # fmt: skip
        await at_phase(harness, ws["id"], "explore")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_add_pattern", {"description": "3 groups, half in one group",
                          "run_id": run, "columns": ["city"], "size": 3,
                          "question": "Why is half in one group?"}, call_id="pt"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        attempts = {"runs": _count(rows, "data.run"), "looks": _count(rows, "data.look")}
        features = await client.get(f"{base}/features")
        patterns = await client.get(f"{base}/patterns")
        await _ask_then(harness, client, s, ws, sess, ["o1", "v1"])
        url = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
        done = await client.post(
            url, json={"decisions": [{"call_id": "q1", "approve": True, "answer": "pdays"}]},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 202, done.text
        await settle(harness)
        handoff = (await client.get(f"{base}/handoff", headers=s.headers)).json()["data"]
        progress = (await client.get(phases_url(base), headers=s.headers)).json()["data"]
        rows = await records(harness, ws["id"])
    finished = _finished(rows)
    for call in ("seal", "role", "f1", "p1", "a1", "ft", "pt", "o1", "v1"):
        assert finished[call]["status"] == "ran", (call, _received(s, call))
    # each shows how many runs and looks came before it, as the Study Record counts them
    (feature,) = features.json()["data"]
    (pattern,) = patterns.json()["data"]
    assert attempts["runs"] == 1 and attempts["looks"] > 0
    assert feature["attempts"] == pattern["attempts"] == attempts
    assert pattern["run"] == run and pattern["question_label"] == "raised after looking"
    assert RAW_VALUE not in features.text + patterns.text
    states = {p["key"]: p["state"] for p in progress["phases"]}
    assert len(states) == 9
    asked = handoff["candidate_questions"]
    # the pattern's question, then those the outcome's chart raised, each traced to its look
    assert asked[0]["text"] == "Why is half in one group?" and asked[0]["run"]
    raised = asked[1:]
    assert raised and all(q["look"] and q["prediction"] and q["runs"] == 0 for q in raised)
    assert handoff["verification"] is not None
    treat = next(p for p in progress["phases"] if p["key"] == "treat")
    assert states["treat"] == "done", [(c["why"], c["evidence"]) for c in treat["exit"]]
    assert any(x["kind"] == "kept_as_is" for x in handoff["limitations"]), handoff["limitations"]
    # the pattern rests on a run that was neither checked against chance nor corrected: the
    # exploration is explored and looked at, and stays open on that one criterion
    explore = next(p for p in progress["phases"] if p["key"] == "explore")
    criteria = {c["key"]: c["state"] for c in explore["exit"]}
    assert criteria == {
        "explored": "pass", "outcome_looked": "pass", "patterns_checked": "unknown",
        "patterns_challenged": "unknown",
        "patterns_assessed": "unknown",  # the pattern still waits in the candidate registry
        "metric_settled": "unknown",  # y is a class: how it is scored is not settled
    }, explore["exit"]  # fmt: skip
    assert explore["decision"] == "open"
    assert RAW_VALUE not in _text(rows) + json.dumps(handoff) + json.dumps(progress)


@pytest.mark.parametrize("phase", ["treat", "verify"])
async def test_the_analyses_the_report_reads_are_made_from_the_verification_of_its_phase(
    harness: Harness, monkeypatch, phase
):
    made = []
    kept = results.analyses_of
    monkeypatch.setattr(results, "analyses_of", lambda x: made.append(1) or kept(x))
    verify = service.verify

    def left_open(r, version):
        found = verify(r, version)
        *others, rerun = found["conditions"]
        new = [{"check": "key_candidates", "columns": ["age"]}]
        return {**found, "conditions": [*others, {**rerun, "holds": False, "new_unhandled": new}]}

    monkeypatch.setattr(service, "verify", left_open)
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)
        await at_phase(harness, ws["id"], phase)
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, function_call("data_verify", {}, call_id="v"))
        await asyncio.gather(*reading._MAKING.values())
        assert bool(made) == (phase == "verify")
        rows = await records(harness, ws["id"])
    (sent,) = [r.payload for r in rows
               if r.kind == "tool.finished" and r.payload["tool"] == "data_verify"]  # fmt: skip
    # each condition that does not hold is named: a count alone was asked for 13 times in one run
    told = json.loads(sent["sent_text"])
    assert told["conditions_failing"]["n"] == 1
    # the critique reads the finished recipe: started in Treat, it ran again after each approval
    assert told["critique_running"]["n"] == int(phase == "verify")
    assert told["not_met"] == ["running the checks again finds nothing new left untreated: "
                               "not met; key_candidates on age"]  # fmt: skip
