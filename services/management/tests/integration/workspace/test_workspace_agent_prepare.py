"""Data preparation by the agent, through the API with a scripted model: a cleaning step written as
code is measured, approved and rebuilt, and the nine phases run to the handoff. No route, record
or event holds a raw value."""

import json
from uuid import UUID

from agents.testing import assistant_message, function_call
from logos_agent.runtime import SETTLE_NUDGES
from logos_data.objects import Run
from logos_dataset.intake import build_intake
from logos_dataset.rebuild import build_from_table
from logos_dataset.steps import StepRefused, code_runner

from management.workspace.data import code, service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    add_step,
    agent_session,
    approve_step,
    at_phase,
    change,
    phases_url,
    propose,
    records,
    settle,
    to_missing,
    turn,
    verify,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_data import _job, table
from tests.integration.workspace.test_workspace_prepare import (
    _approve,
    _count,
    _finished,
    _prepared,
    _received,
    _say,
)

NINES = "def step(df):\n    df['pdays'] = df['pdays'].mask(df['pdays'] == 999)\n    return df\n"
#: a look with the researcher's own prediction: refused until they said it
CHART = {"look": "chart", "prediction": "pdays"}
QUESTION = {
    "question": "Which column do you think goes with y?",
    "kind": "value",
    "context": {"seen": "a chart of the outcome needs a prediction first"},
    "options": [
        {"label": "pdays", "consequence": "the chart reads the outcome once", "recommended": True},
        {"label": "none of them", "consequence": "the chart reads the outcome once",
         "recommended": False},
    ],
    "scope": [],
    "blocks": [],
}  # fmt: skip


class HereRunner:
    """The sandbox's runner, run in this process."""

    def __call__(self, table, code, parts):
        space: dict = {}
        exec(compile(code, "step.py", "exec"), space)  # noqa: S102 - the test's own code
        try:
            return [space["step"](table.copy()),
                    *(space["step"](table.loc[p].copy()) for p in parts)]  # fmt: skip
        except KeyError as failed:  # as the sandbox says it: the name of the error only
            raise StepRefused("code_failed", "the code failed: exit code 1, KeyError") from failed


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


def _text(rows) -> str:
    return json.dumps([r.payload for r in rows], ensure_ascii=False, default=str)


async def _ask_then(harness, client, s, ws, sess, after: list[str]) -> None:
    """A turn that asks the researcher for a prediction and, once answered, draws the outcome
    chart (``o*``) and verifies (``v*``)."""
    calls = {"o": ("data_look_at_outcome", {"look": CHART}), "v": ("data_verify", {})}
    s.model.extend([
        [function_call("ask_researcher", QUESTION, call_id="q1")],
        *([function_call(*calls[c[0]], call_id=c)] for c in after),
        [assistant_message("xong")],
    ])  # fmt: skip
    await turn(harness, client, s, ws["id"], sess["id"])


# ---- a step written as code --------------------------------------------------------------------


async def test_a_code_step_runs_in_the_sandbox_shows_its_effect_and_is_only_rebuildable(
    harness: Harness, monkeypatch
):
    box = LocalSandbox()  # the runner's own files and command, with no container
    monkeypatch.setattr(code, "client_and_options", lambda _app_state: (box, None))
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])
        # the step is left proposed, so the runtime reminds the model to ask for it, up to its
        # limit: the model answers each reminder and the turn ends with the step still proposed
        s.model.extend([
            [propose("p1", change("code", "999 is no number of days", code=NINES))],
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
        approve = function_call("data_decide", {"approve": [step["id"]]}, call_id="a1")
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
        output = published.json()["data"]["output_sha256"]
        drop = "def step(df):\n    return df[df['age'] < 70]\n"
        await _say(harness, client, s, ws, sess,
                   propose("p2", change("code", "over age", code=drop)))  # fmt: skip
        steps = (await client.get(f"{base}/steps")).json()["data"]
    # the published version is built from exactly the steps of the Working Revision
    intake = build_intake(table(), "bank.csv").table_bytes()
    recipe = [{k: step[k] for k in ("kind", "step_class", "columns", "params")}]
    with code_runner(HereRunner()):
        with_step = build_from_table(intake, recipe, "y")[1]["output_sha256"]
    assert output == with_step != build_from_table(intake, [], "y")[1]["output_sha256"]
    rebuild = next(c for c in verified["conditions"] if c["name"] == "rebuild")
    assert rebuild["holds"] and rebuild["rebuilt_in"] == "sandbox"
    assert any("only rebuildable" in (x.get("text") or "") for x in verified["limitations"])
    dropped = next(x for x in steps if x["kind"] == "code" and x["state"] == "proposed")
    assert dropped["step_class"] == "rows"
    assert RAW_VALUE not in _text(await records(harness, ws["id"]))


# ---- charts -------------------------------------------------------------------------------------


# ---- the nine phases ----------------------------------------------------------------------------


async def test_an_explanation_added_goes_on_without_a_card_and_a_change_says_what_it_is(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        sess = await agent_session(client, s, ws["id"])

        def context(call_id: str, **parts):
            return function_call("data_settle_context", {
                "domain": "bank calls", "certainty": "uncertain",
                "evidence": [{"ref": "column:age"}], **parts}, call_id=call_id)  # fmt: skip

        def topic(name: str, conclusion: str) -> dict:
            return {"topic": name, "conclusion": conclusion, "confidence": "medium",
                    "implication": "", "evidence": [{"ref": "column:age"}]}  # fmt: skip

        def hand_on(call_id: str):
            return function_call("data_request_handoff", {"summary": "Checked."}, call_id=call_id)

        async def cards() -> list[str]:
            return [r.payload["preview"]["agreeing"] for r in await records(harness, ws["id"])
                    if r.kind == "approval.requested"]  # fmt: skip

        async def approve(call_id: str) -> None:
            await _approve(harness, client, s, ws, sess, call_id)

        who = {"what": "Who was called twice", "implication": "Rows may repeat a person."}
        await at_phase(harness, ws["id"], "understand")
        await _say(harness, client, s, ws, sess, context(
            "first", unknowns=[who], understanding=[topic("entity", "A call.")]))  # fmt: skip
        await verify(harness, client, s, base)
        await at_phase(harness, ws["id"], "handoff")
        await _say(harness, client, s, ws, sess, hand_on("h1"))
        (first,) = await cards()
        assert "changed" not in first
        await approve("h1")

        # an unknown and a topic more: handed on with no card, and what was unknown still is
        when = {"what": "When the calls were made", "implication": "It may not hold today."}
        await _say(harness, client, s, ws, sess, context(
            "more", unknowns=[when], understanding=[topic("environment", "A bank.")]),
            hand_on("h2"))  # fmt: skip
        assert len(await cards()) == 1
        told = json.loads(_received(s, "h2"))
        assert told["changed"] == [] and not told["unchanged"]
        assert json.loads(_received(s, "more"))["still_unknown"] == [who["what"], when["what"]]

        # a doubt taken away and a conclusion turned round are theirs to agree to
        await _say(harness, client, s, ws, sess, context(
            "less", now_known=[who["what"]], understanding=[topic("entity", "A person.")]),
            hand_on("h3"))  # fmt: skip
        _, last = await cards()
        assert who["what"] in last and "concluded about entity" in last
        assert when["what"] not in last and "environment" not in last
        await approve("h3")

        # a step they approved is agreed to; what is told anew beside it is not
        step = await add_step(
            harness, client, s, ws, kind="to_missing", columns=["pdays"],
            params={"values": [999], "reason": "not_applicable"}, reason="a code",
        )  # fmt: skip
        await approve_step(harness, client, s, ws, step.json()["data"]["steps"][-1]["id"])
        await verify(harness, client, s, base)
        await _say(harness, client, s, ws, sess, context(
            "other", understanding=[topic("entity", "A whole bank.")]), hand_on("h4"))  # fmt: skip
        assert "concluded about entity" in (await cards())[2]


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
            "data_declare_outcome", {
                "column": "y", "positive": "yes", "rests_on": "assumed",
                "reason": "yes is the usual word for it happened"}, call_id="role"))  # fmt: skip
        # the agent's settling is named as the agent's, a person's correction as the person's
        corrected = await client.post(
            f"{base}/dictionary/y/confirm", json={"role": "outcome"}, headers=s.headers
        )
        assert corrected.status_code == 200, corrected.text
        named = [r.payload["data"]["confirmed_by"] for r in await records(harness, ws["id"])
                 if r.object_kind == "data.columnmeaning"
                 and r.payload["data"]["column"] == "y"]  # fmt: skip
        assert "agent:assistant" in named[:-1] and named[-1] == s.session["user"]["id"]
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
        latest = (await client.get(f"{base}/findings")).json()["data"]
        other = next(f for f in latest if f["status"] == "signal" and f["columns"] != ["pdays"])
        kept = await client.post(
            f"{base}/findings/{other['id']}/keep",
            json={"reason": "read as it is in the analysis"}, headers=s.headers,
        )  # fmt: skip
        assert kept.status_code == 200, kept.text
        await at_phase(harness, ws["id"], "treat")
        await _say(harness, client, s, ws, sess, propose("p1", to_missing(
            "pdays", 999, "not_applicable", answers=[nines["id"]], evidence=[nines["id"]],
            reason="999 is the code of no contact")))  # fmt: skip
        run = await _run(harness, ws, {"hanoi": {"n": 3, "share": 0.5}})
        await _say(
            harness, client, s, ws, sess,
            propose("ft", change("feature", formula="ratio", name="income_per_age",
                                 columns=["income", "age"])),
        )  # fmt: skip
        await at_phase(harness, ws["id"], "explore")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_pattern", {"record": {
                "description": "3 groups, half in one group", "run_id": run, "columns": ["city"],
                "size": 3, "question": "Why is half in one group?"}}, call_id="pt"),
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
    for call in ("seal", "role", "f1", "p1", "ft", "pt", "o1", "v1"):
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
