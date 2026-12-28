"""The independent critic of a data Workspace, run by code: a blind analysis on its own model that
sees nothing of the assistant's work, locked before the comparison; each difference judged by the
evidence of both sides, replayed; nobody right by default; the verification done only once the
critique ran (or could not, for want of an independent model), and again not once a new revision
makes it stale. The models are scripted; the replay is too, except where Docker runs it."""

import json
from uuid import UUID

import pytest
from agents.sandbox.errors import ExecTransportError
from agents.sandbox.types import ExecResult
from agents.testing import ScriptedModel, assistant_message, function_call
from agents.testing.sandbox import scripted_sandbox_session
from logos_agent import Role
from logos_agent.events import NOT_INDEPENDENT
from logos_data.objects import digest
from logos_dataset.runs import add_run
from sqlalchemy import select

from management.core.errors import APIError
from management.research.models import CostEntry
from management.workspace import objects
from management.workspace.data import critic as critic_module
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.lifecycle import recipe_id
from management.workspace.exposure import OPEN
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, core_id, object_id, study_writes
from management.workspace.sandbox import image
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    add_step,
    agent_session,
    approve_step,
    intake_of,
    latest_revision,
    open_data,
    phases_url,
    records,
    study,
    turn,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table
from tests.integration.workspace.test_workspace_data_agent import needs_docker, sent
from tests.integration.workspace.test_workspace_spending import usage

SECRET_FINDING = "ghi-chu-rieng-cua-tro-ly-ve-thu-nhap"
SECRET_STEP = "ghi-chu-rieng-cua-tro-ly-ve-tuoi"
SECRET_TEXT = "loi-ket-luan-rieng-cua-tro-ly"
ASSISTANT = "assistant:ScriptedModel"
CRITIC = "critic:critic-model"


async def _ready(harness, client, *, sealed=True):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: None

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, ws, version, outcome="y")
        body = {"dataset_version_id": version, "outcome": "y", "positive": "yes"}
        await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                            headers=s.headers))  # fmt: skip
        if sealed:
            body = {"method": "tail_by_order", "fraction": 0.2}
            await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                                headers=s.headers))  # fmt: skip
        return ws, base

    ws, base = await harness.remembered(client, ("checked_data", sealed), build)
    return s, ws, base


def _critic(harness, s, steps) -> ScriptedModel:
    critic = ScriptedModel(steps)
    critic.model = "critic-model"
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
    return critic


async def _work(harness, ws, label: str, work):
    return await jobs_of(harness.app.state).run(
        harness.app.state, UUID(ws["id"]), work, Actor("agent", None, label)
    )


async def _run(harness, ws, label: str, output: dict, command="python3 x.py") -> str:
    """A run of the sandbox recorded as ``on_run`` records one, by ``label``'s agent."""
    made = await _work(
        harness,
        ws,
        label,
        lambda r: add_run(r, command=command, image=image(), status="ok",
                          version_id=service.latest(r).id, output=output),
    )  # fmt: skip
    return object_id(made.id, UUID(ws["id"]))


async def _assistant_work(harness, ws) -> dict:
    """The assistant's own work: a run, a finding, a step and a message."""
    run = await _run(harness, ws, ASSISTANT, {"pdays": {"n": 400, "max": 999}})

    def work(r):
        cleaning = service.cleaning(r)
        finding = cleaning.add_finding(
            name="lech", kind="post_event", columns=["income"],
            evidence_id=[run.split("~")[0]], reason=SECRET_FINDING,
        )  # fmt: skip
        step = service.propose(
            r, "agent:assistant", kind="clip", columns=["age"], params={"upper": 70},
            reason=SECRET_STEP,
        )  # fmt: skip
        return finding.id, step["id"]

    finding, step = await _work(harness, ws, ASSISTANT, work)
    async with study_writes(harness.app.state) as db:
        await append_record(
            db, UUID(ws["id"]), kind="message.done",
            payload={"summary": "The agent answered.", "text": SECRET_TEXT, "role": "assistant"},
            actor_kind="agent", actor_user_id=None, actor_label=ASSISTANT,
        )  # fmt: skip
    return {"run": run, "finding": finding, "step": step}


async def _critic_review(harness, client, s, base) -> dict:
    started = await client.post(f"{base}/critique", headers=s.headers)
    assert started.status_code == 202, started.text
    await critic_module.critics_of(harness.app.state).settle()
    found = (await client.get(f"{base}/critique")).json()["data"]
    assert found is not None
    return found


async def _progress(client, base) -> dict:
    answer = await client.get(f"{base}/progress")
    assert answer.status_code == 200, answer.text
    phases = (await client.get(phases_url(base))).json()["data"]["phases"]
    return {**answer.json()["data"], "phases": phases}


def _phase(progress: dict, key: str = "verify") -> dict:
    return next(p for p in progress["phases"] if p["key"] == key)


def _end_code(found: list[dict]) -> str:
    return next(f["id"] for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])


async def test_the_blind_analysis_sees_nothing_of_the_assistant_and_is_locked_first(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        mine = await _assistant_work(harness, ws)
        library = (await client.get(f"{base}/findings")).json()["data"]
        end_code = _end_code([f for f in library if f["source"] == "library"])
        own = await _run(harness, ws, CRITIC, {"pdays": {"n": 400, "max": 999}}, "python3 y.py")
        await _work(harness, ws, "user", lambda r: service.verify(r, None))
        harness.app.state.workspace_replay = lambda run: run["output"]
        before = len(await _entries(harness, s.project["id"]))
        blind = [
            [function_call("critic_note", {
                "name": "ma-dac-biet", "columns": ["pdays"], "evidence": [end_code],
                "reason": "pdays uses a special code", "treatment": "turn the code into missing"},
                call_id="b4")],
            {"output": [assistant_message("Blind analysis done.")], "usage": usage(20, 5)},
        ]  # fmt: skip
        compare = [
            [function_call("critic_assistant_work", {}, call_id="c1")],
            [function_call("critic_disagree", {
                "kind": "missed", "text": "The assistant missed the code 999 of pdays.",
                "critic_evidence": [own], "assistant_evidence": [mine["run"]]},
                call_id="c2")],
            [function_call("data_propose_step", {
                "kind": "to_missing", "columns": ["pdays"],
                "params_json": '{"values": [999], "reason": "not_applicable"}',
                "reason": "999 is a code, not a number of days", "alternative": "keep as is",
                "why_not": "the median would be off", "findings": [end_code]}, call_id="c3")],
            {"output": [assistant_message("Comparison done.")], "usage": usage(30, 4)},
        ]  # fmt: skip
        critic = _critic(harness, s, blind + compare)

        found = await _critic_review(harness, client, s, base)
        progress = await _progress(client, base)
        steps = (await client.get(f"{base}/steps")).json()["data"]

    # the blind run saw nothing of the assistant's work
    seen = json.dumps([c.input for c in critic.calls[: len(blind)]], ensure_ascii=False,
                      default=str)  # fmt: skip
    for secret in (SECRET_FINDING, SECRET_STEP, SECRET_TEXT, mine["finding"], mine["step"],
                   mine["run"].split("~")[0]):  # fmt: skip
        assert secret not in seen, secret
    # the columns and the library's findings open both runs: neither has a tool to ask again
    for first in (critic.calls[0], critic.calls[len(blind)]):
        assert end_code in str(first.input) and '"columns": {"age"' in str(first.input)
        assert not {"critic_columns", "critic_library_findings"} & {t.name for t in first.tools}
    later = json.dumps([c.input for c in critic.calls[len(blind) :]], ensure_ascii=False,
                       default=str)  # fmt: skip
    assert mine["finding"] in later  # the comparison reads the assistant's work

    rows = await records(harness, ws["id"])
    (locked,) = [
        r for r in rows if r.object_kind == critic_module.BLIND and r.kind == "object.committed"
    ]
    content = {k: v for k, v in locked.payload["data"].items() if k != "sha256"}
    assert locked.status == "committed" and locked.payload["data"]["sha256"] == digest(content)
    assert locked.payload["data"]["findings"][0]["name"] == "ma-dac-biet"
    first_read = next(
        r for r in rows
        if r.kind == "tool.started" and r.payload.get("tool") == "critic_assistant_work"
    )  # fmt: skip
    assert locked.seq < first_read.seq
    # it rests on the data and the revision it read, never on the assistant's work
    assert {b["kind"] for b in locked.based_on} == {"data.datasetversion", "recipe"}

    # the critique: its own model, the difference both sides reproduced, its proposal waiting
    data = found["critique"]
    assert found["state"] == "done" and data["model"] == "critic-model"
    assert data["blind_analysis"]["id"] == locked.object_id
    (difference,) = data["disagreements"]
    assert difference["status"] == "open" and set(difference["replays"].values()) == {"reproduced"}
    # its step waits in the Working Revision, the only store of steps
    proposed = [x for x in steps if x["proposed_by"] == "agent:critic"]
    assert len(proposed) == 1 and proposed[0]["state"] == "proposed"
    assert data["steps"] == [x["id"] for x in proposed]
    # the label carries the difference until the researcher decides
    assert any("The assistant missed the code 999" in x for x in progress["critique_limitations"])
    assert "The assistant missed the code 999" in progress["label"]

    # its turns are traced and booked like any turn
    reports = [r.payload for r in rows if r.kind == "usage" and r.payload["role"] == "critic"]
    assert len(reports) == 2 and all(u["spans"] for u in reports)
    assert all(u["model"] == "critic-model" for u in reports)
    booked = (await _entries(harness, s.project["id"]))[before:]
    assert {(e.role, e.model) for e in booked} == {("critic", "critic-model")}
    assert all(e.source == "workspace" for e in booked)
    # one entry per turn: the blind analysis and the comparison
    assert sorted((e.input_tokens, e.output_tokens) for e in booked) == [(20, 5), (30, 4)]

    # the blind analysis is never changed
    async with study_writes(harness.app.state) as db:
        row_ws = await db.get(Workspace, UUID(ws["id"]))
        with pytest.raises(APIError) as changed:
            await objects.create_object(
                db, row_ws, object_kind=critic_module.BLIND, data={"findings": []},
                status="committed", actor_kind="user", actor_user_id=None,
                object_id=locked.object_id,
            )  # fmt: skip
        assert changed.value.status_code == 409
        with pytest.raises(APIError):
            await objects.transition(
                db, row_ws.project_id, locked.object_id, 1, "superseded",
                actor_kind="user", actor_user_id=None,
            )  # fmt: skip


async def _entries(harness, project_id) -> list:
    async with harness.factory() as db:
        return list(
            await db.scalars(select(CostEntry).where(CostEntry.project_id == UUID(project_id)))
        )


async def test_each_difference_is_judged_by_the_replayed_evidence_of_both_sides(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        await _work(harness, ws, "user", lambda r: service.verify(r, None))
        good = await _run(harness, ws, CRITIC, {"pdays": {"n": 400, "max": 999}}, "python3 a.py")
        bad = await _run(harness, ws, CRITIC, {"income": {"n": 400, "mean": 1.5}}, "python3 b.py")
        theirs = await _run(harness, ws, ASSISTANT, {"pdays": {"n": 400, "max": 999}})
        step = await _work(harness, ws, "user", lambda r: service.propose(
            r, "agent:assistant", kind="to_missing", columns=["pdays"],
            params={"values": [999], "reason": "not_applicable"}, reason="a code",
            evidence=[theirs],
        ))  # fmt: skip
        # the researcher said yes to it, on that measurement
        await _work(harness, ws, "user", lambda r: service.approve(r, step["id"], "u", "yes"))
        await _work(harness, ws, "user", lambda r: service.verify(r, None))
        # the replay gives every run its output again, but b.py another one
        harness.app.state.workspace_replay = lambda run: (
            {"income": {"n": 400, "mean": 2.5}} if run["command"] == "python3 b.py"
            else run["output"]
        )  # fmt: skip

        def disagree(call_id, text, critic, assistant, kind="step", **more):
            return [function_call("critic_disagree", {
                "kind": kind, "text": text, "critic_evidence": critic,
                "assistant_evidence": assistant, **more}, call_id=call_id)]  # fmt: skip

        stops = {"rule": "provenance", "blocking_purposes": ["predict_or_test"],
                 "clear_when": "Undo the step."}  # fmt: skip

        _critic(
            harness,
            s,
            [
                [assistant_message("Blind analysis done.")],
                disagree("open", "The code 999 of pdays is handled wrongly.", [good], [theirs]),
                disagree("unrep", "The mean income is 1.5.", [bad], [theirs]),
                disagree("bare", "The assistant is wrong on pdays.", [good], []),
                disagree("number", "There are 12345 rows off in pdays.", [good], [theirs]),
                disagree("wrong_side", "The code 999 of pdays.", [theirs], [good]),
                # the step disputed is the assistant's evidence; a missed problem needs none
                disagree(
                    "on_step", "The step on 999 of pdays loses it.", [good], [step["id"]], **stops
                ),
                disagree("missed", "The assistant missed 999 in pdays.", [good], [], kind="missed"),
                disagree(
                    "no_such", "Something is missed in pdays.", [good], ["nope"], kind="missed"
                ),
                [assistant_message("Comparison done.")],
            ],
        )
        found = await _critic_review(harness, client, s, base)
        progress = await _progress(client, base)

        judged = {d["text"]: d for d in found["critique"]["disagreements"]}
        opened = judged["The code 999 of pdays is handled wrongly."]
        assert opened["status"] == "open"
        unrep = judged["The mean income is 1.5."]
        assert unrep["status"] == "unreproduced" and unrep["unreproduced"] == ["critic"]
        assert unrep["reason"] == "the critic's evidence did not reproduce"
        bare = judged["The assistant is wrong on pdays."]
        assert bare["status"] == "rejected" and "no evidence from the assistant" in bare["reason"]
        # a number no evidence gives is flagged, not a reason to reject
        flagged = judged["There are 12345 rows off in pdays."]
        assert flagged["status"] != "rejected" and flagged["unsourced_numbers"] == ["12345"]
        assert judged["The code 999 of pdays."]["status"] == "rejected"  # each side cites its own
        # a change that was measured and approved is traced: a doubt about it stops nothing. Twice
        # one undid the right repair of 840 prices the newcomer had approved
        on_step = judged["The step on 999 of pdays loses it."]
        assert on_step["status"] == "open" and "rule" not in on_step
        # and it is passed on to the person who approved the change, who decides
        (passed,) = [r.payload for r in await records(harness, ws["id"])
                     if r.payload.get("key", "").startswith("objection:")]  # fmt: skip
        assert passed["evidence"][0]["says"] == on_step["text"] and "pdays" in passed["headline"]
        assert judged["The assistant missed 999 in pdays."]["status"] == "open"
        # an id that names nothing goes back to the critic with the ids there are
        assert "Something is missed in pdays." not in judged
        told = [r.payload["refusal"] for r in await records(harness, ws["id"])
                if r.kind == "tool.finished" and r.payload["call_id"] == "no_such"]  # fmt: skip
        assert "nope" in told[0] and step["id"] in told[0]
        assert "assistant_evidence empty" in told[0]  # a live critic gave its point up here
        # only the differences both sides reproduced are limitations; the critic is not right by
        # default and nothing it said was applied
        assert len(progress["critique_limitations"]) == 4
        assert "The code 999 of pdays is handled wrongly." in progress["critique_limitations"][0]
        assert "numbers not in the evidence: 12345" in progress["critique_limitations"][1]

        index = found["critique"]["disagreements"].index(opened)
        decided = await client.post(
            f"{base}/critique/disagreements/{index}/decision",
            json={"choice": "assistant", "reason": "keep the assistant's way"},
            headers=s.headers,
        )
        assert decided.status_code == 200, decided.text
        again = await client.post(
            f"{base}/critique/disagreements/{index}/decision",
            json={"choice": "critic", "reason": "changed my mind"},
            headers=s.headers,
        )
        assert again.status_code == 409
        left = (await _progress(client, base))["critique_limitations"]
        # the decided difference is gone, the others still wait
        assert len(left) == 3 and "12345" in left[0]


async def _open_lifecycle(harness, client, *, level=None):
    """A Workspace opened from an intake, with a purpose: its recipe has revisions. ``level``:
    the dataset's classification (``confidential`` keeps every result behind the disclosure)."""
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: None
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    made = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    dataset = made.json()["data"]
    if level is not None:
        raised = await client.post(
            f"{s.base.rsplit('/workspaces', 1)[0]}/datasets/{dataset['id']}/classification",
            json={"level": level}, headers=s.headers,
        )  # fmt: skip
        assert raised.status_code in (200, 201), raised.text
    versions = await client.get(
        f"{s.base.rsplit('/workspaces', 1)[0]}/datasets/{dataset['id']}/versions",
        params={"kind": "intake"},
    )
    (intake,) = versions.json()["data"]
    opened = await client.post(
        f"{base}/open",
        json={"version_id": intake["id"], "purpose": "predict_or_test", "outcome": "y"},
        headers=s.headers,
    )
    assert opened.status_code == 201, opened.text
    body = {"dataset_version_id": intake["id"], "outcome": "y", "positive": "yes"}
    await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                        headers=s.headers))  # fmt: skip
    body = {"method": "tail_by_order", "fraction": 0.2}
    await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                        headers=s.headers))  # fmt: skip
    return s, ws, base


async def test_the_verification_waits_for_the_critic_review_and_a_new_revision_makes_it_stale(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        # verified clean, but the critique never ran: the assistant cannot end the
        # verification phase alone
        verified = await _work(harness, ws, "user", lambda r: service.verify(r, None))
        assert verified["clean"], verified["label"]
        progress = await _progress(client, base)
        assert progress["critique"] is None and _phase(progress)["decision"] == "open"

        # the verification starts the critique by code; with no critic model it is recorded as
        # not independent, a limitation, and the verification phase may end
        await _job(harness, client, base, await client.post(f"{base}/verify", json={},
                                                            headers=s.headers))  # fmt: skip
        await critic_module.critics_of(harness.app.state).settle()
        progress = await _progress(client, base)
        assert progress["critique"] == "not_independent"
        assert _phase(progress)["decision"] == "complete"
        assert NOT_INDEPENDENT in progress["critique_limitations"]
        assert NOT_INDEPENDENT in progress["label"]
        found = (await client.get(f"{base}/critique")).json()["data"]
        assert found["critique"]["reason"] == "missing"
        assert {b["kind"] for b in (await _critic_review_row(harness, ws)).based_on} == {
            "data.datasetversion",
            "recipe",
        }

        # a new revision of the recipe: the critique is stale, the verification phase
        # is open again
        added = await client.post(
            f"{base}/revisions/1/steps",
            json={"kind": "clip", "columns": ["age"], "params": {"upper": 70},
                  "reason": "the codebook says so"},
            headers=s.headers,
        )  # fmt: skip
        assert added.status_code == 201, added.text
        progress = await _progress(client, base)
        assert progress["critique"] == "stale" and _phase(progress)["decision"] == "open"
        assert (await client.get(f"{base}/critique")).json()["data"]["state"] == "stale"


async def test_the_critique_of_explore_waits_for_the_last_step_to_be_decided(harness: Harness):
    """A live run approved two steps 33 seconds after Explore began: the critique started by the
    phase was stale at once and ran again, five minutes more."""
    from management.workspace.data import phase_hooks

    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        step = await _work(harness, ws, ASSISTANT, lambda r: service.propose(
            r, "agent:assistant", kind="clip", columns=["age"], params={"upper": 70},
            reason="the codebook says so"))  # fmt: skip

        async def state():
            await phase_hooks.entered(
                harness.app.state, UUID(ws["id"]), UUID(s.session["user"]["id"]), "explore"
            )
            await critic_module.critics_of(harness.app.state).settle()
            return (await _progress(client, base))["critique"]

        assert await state() is None
        await _work(harness, ws, "user", lambda r: service.reject(r, step["id"], "ana", "no"))
        assert await state() == "not_independent"  # it ran: this harness has no critic model


async def test_a_critique_that_fails_again_holds_the_study_no_more(harness: Harness, monkeypatch):
    """Its state comes from the record: a restart forgets nothing, and the version is published
    with the missing review as its limitation."""

    async def down(*args, **kwargs):
        raise ConnectionError("no model")

    monkeypatch.setattr(critic_module, "_critique", down)
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        seen = []
        for _ in range(2):
            await _job(harness, client, base, await client.post(f"{base}/verify", json={},
                                                                headers=s.headers))  # fmt: skip
            await critic_module.critics_of(harness.app.state).settle()
            progress = await _progress(client, base)
            seen.append((progress["critique"], _phase(progress)["decision"]))
            if len(seen) == 1:
                early = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
                assert early.status_code == 409 and "verify again" in early.text
        # once: the verification is asked again; twice: it goes on, and the label says so
        assert seen == [("failed", "open"), ("unavailable", "complete")]
        assert "No independent review" in progress["critique_limitations"][0]
        harness.app.state.workspace_critics = critic_module.Critics()  # the server started again
        assert (await _progress(client, base))["critique"] == "unavailable"
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        (handed,) = [
            r
            for r in await records(harness, ws["id"])
            if r.object_kind == objects.DATA_HANDOFF and r.kind == "object.committed"
        ]
    contract = handed.payload["data"]["research_contract"]
    assert "No independent review" in json.dumps(contract["limitations"])
    assert contract["critic_review"]["state"] == "unavailable"


async def test_a_failed_attempt_never_hides_the_review_before_it(harness: Harness, monkeypatch):
    """The work changed after a review with a point nobody settled: attempts that fail since leave
    the change said and the point on the label, and an answer to the point is no new review."""
    doubt = "No document confirms the unit of campaign."

    async def down(*args, **kwargs):
        raise ConnectionError("no model")

    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        library = await _work(harness, ws, "user", lambda r: [
            f.id for f in service.cleaning(r).findings() if f.source == "library"
            and f.kind not in ("clear", "skipped") and not f.reads_outcome
        ])  # fmt: skip
        point = {"kind": "missed", "text": doubt, "assistant_evidence": [],
                 "critic_evidence": [object_id(library[0], UUID(ws["id"]))]}  # fmt: skip
        _critic(harness, s, [
            [assistant_message("Blind analysis done.")],
            [function_call("critic_disagree", point, call_id="doubt")],
            [assistant_message("Comparison done.")],
        ])  # fmt: skip
        await verify(harness, client, s, base)
        added = await add_step(harness, client, s, ws, kind="clip", columns=["age"],
                               params={"upper": 70}, reason="the codebook says so")  # fmt: skip
        assert added.status_code == 201, added.text
        (step,) = added.json()["data"]["steps"]
        approved = await approve_step(harness, client, s, ws, step["id"], "seen")
        assert approved.is_success, approved.text
        number = await latest_revision(harness, ws)
        monkeypatch.setattr(critic_module, "_critique", down)

        async def attempt():
            await _job(harness, client, base, await client.post(f"{base}/verify", json={},
                                                                headers=s.headers))  # fmt: skip
            await critic_module.critics_of(harness.app.state).settle()
            return (await client.get(f"{base}/critique")).json()["data"]

        once = await attempt()
        published = await client.post(f"{base}/revisions/{number}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        twice = await attempt()
        decided = await client.post(
            f"{base}/critique/disagreements/0/decision",
            json={"choice": "assistant", "reason": "The codebook names it."}, headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 200, decided.text
        answered = (await client.get(f"{base}/critique")).json()["data"]
    (handed,) = [
        r for r in await records(harness, ws["id"])
        if r.object_kind == objects.DATA_HANDOFF and r.kind == "object.committed"
    ]  # fmt: skip
    contract = handed.payload["data"]["research_contract"]
    assert once["state"] == "stale" and contract["critic_review"]["state"] == "repaired"
    limits = json.dumps(contract["limitations"])
    assert doubt in limits and "did not finish" in limits
    assert twice["state"] == answered["state"] == "unavailable"
    assert "No independent review" in twice["limitations"][0] and doubt in twice["limitations"][1]
    assert "No independent review" in answered["limitations"][0]


class _LosesReplies:
    """A sandbox client whose first ``lost`` sessions lose Docker's exec reply while the files are
    copied in; ``exec`` is what each session does with one command (none: no command is run)."""

    def __init__(self, lost: int, exec_: dict | None = None) -> None:
        self.lost, self.exec, self.created, self.deleted = lost, exec_, [], []

    async def create(self, *, snapshot=None, manifest=None, options=None):
        steps = [{"method": "exec", **self.exec}] if self.exec else []
        session = scripted_sandbox_session(steps, manifest=manifest)
        start, number = session.start, len(self.created)

        async def started() -> None:
            if number < self.lost:
                raise ExecTransportError(command=["mkdir", "-p", "/workspace"])
            await start()

        session.start = started
        self.created.append(session)
        return session

    async def delete(self, session):
        self.deleted.append(session)
        return session


@pytest.mark.parametrize(("lost", "state"), [(1, "done"), (2, "failed")])
async def test_the_critique_starts_its_sandbox_again_once_when_docker_loses_a_reply(
    harness: Harness, lost, state
):
    """As in bench run 1221-105537-c0ba: Docker lost the reply of a file copy while the critic's
    sandbox started. No code had run, so the critique starts it once more; a second loss closes
    the critic's turn on the record with its cause, and the critique reads failed."""
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        _critic(harness, s, [[assistant_message("Blind.")], [assistant_message("Compared.")]])
        box = _LosesReplies(lost)
        harness.app.state.workspace_sandbox = lambda: (box, object())
        found = await client.post(f"{base}/critique", headers=s.headers)
        assert found.status_code == 202, found.text
        await critic_module.critics_of(harness.app.state).settle()
        review = (await client.get(f"{base}/critique")).json()["data"]
    assert review["state"] == state, review
    rows = [
        r for r in await records(harness, ws["id"]) if (r.payload or {}).get("role") == "critic"
    ]
    started = [r.payload["turn_id"] for r in rows if r.kind == "turn.started"]
    ended = {r.payload["turn_id"]: r.payload for r in rows if r.kind == "turn.finished"}
    assert started and set(started) == set(ended)  # no turn is left open
    assert box.deleted == box.created
    if state == "failed":
        assert len(box.created) == 2 and ended[started[0]]["error"] == "ExecTransportError"
        assert "ExecTransportError" in review["limitations"][0]


async def test_a_replayed_command_starts_again_only_when_it_did_not_run():
    ran = {"result": ExecResult(stdout=b"{}", stderr=b"", exit_code=0)}
    box = _LosesReplies(1, ran)
    done = await critic_module._run_again((box, object()), {}, "python3 a.py")
    assert done.exit_code == 0 and len(box.created) == 2 and box.deleted == box.created
    # the reply of the command itself was lost: it may have run, so it is not run again
    box = _LosesReplies(0, {"error": ExecTransportError(command=["python3", "a.py"])})
    with pytest.raises(ExecTransportError):
        await critic_module._run_again((box, object()), {}, "python3 a.py")
    assert len(box.created) == 1 and box.deleted == box.created


async def _critic_review_row(harness, ws):
    rows = await records(harness, ws["id"])
    return next(r for r in rows if r.object_kind == critic_module.CRITIQUE)


async def test_a_critic_on_the_assistants_own_model_is_not_independent(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        harness.app.state.workspace_models = lambda role: s.model
        found = await _critic_review(harness, client, s, base)
    assert found["state"] == "not_independent"
    assert found["critique"]["reason"] == "same_model"
    assert found["limitations"] == [NOT_INDEPENDENT]
    rows = await records(harness, ws["id"])
    assert not any((r.payload or {}).get("role") == "critic" for r in rows if r.kind == "usage")


def _docker():
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    import docker

    return DockerSandboxClient(docker.from_env()), DockerSandboxClientOptions(
        image=image(), network_mode="none"
    )


MEAN = (
    "python3 -c \"import pandas as pd, json; d = pd.read_parquet('features.parquet'); "
    "print(json.dumps({'age': {'n': len(d), 'mean': float(d.age.mean())}}))\""
)
SHARE = (
    "python3 -c \"import pandas as pd, json; e = pd.read_csv('exploration.csv'); "
    "print(json.dumps({'y': {'n': len(e), 'positive_share': float((e.y == 'yes').mean())}}))\""
)

WORDS = (
    "python3 -c \"import pandas as pd, sys; e = pd.read_csv('clean_exploration.csv'); "
    "print('columns seen:', list(e.columns)); print('a warning', file=sys.stderr)\""
)


@needs_docker
async def test_the_critic_runs_code_in_its_sandbox_under_the_seal_and_its_runs_replay(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client, sealed=False)
        harness.app.state.workspace_sandbox = _docker
        _critic(
            harness,
            s,
            [
                [function_call("exec_command", {"cmd": MEAN}, call_id="m1")],
                [function_call("data_load_outcome", {}, call_id="early")],
                [assistant_message("Not sealed yet.")],
                [assistant_message("Comparison done.")],
            ],
        )
        await _critic_review(harness, client, s, base)
        body = {"method": "tail_by_order", "fraction": 0.2}
        await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                            headers=s.headers))  # fmt: skip

        def clean(r):
            work = service.cleaning(r)
            asked = {"values": [999], "reason": "not_applicable"}
            step = work.propose("to_missing", ["pdays"], asked, reason="a code", by="agent:a")
            work.approve(step.id, "ana", "a code")

        await _work(harness, ws, "assistant:m", clean)
        _critic(
            harness,
            s,
            [
                [function_call("data_load_outcome", {}, call_id="load")],
                [function_call("exec_command", {"cmd": SHARE}, call_id="share")],
                [assistant_message("Saw the exploration rows.")],
                [function_call("data_load_outcome", {}, call_id="load2")],
                [function_call("exec_command", {"cmd": WORDS}, call_id="words")],
                [assistant_message("Comparison done.")],
            ],
        )
        found = await _critic_review(harness, client, s, base)

    rows = await records(harness, ws["id"])
    runs = [r for r in rows if r.object_kind == "data.run" and r.kind == "object.committed"]
    assert [r.payload["data"]["execution_status"] for r in runs] == ["succeeded"] * 3
    assert [r.payload["data"]["output_status"] for r in runs] == ["shown"] * 3
    assert all(r.actor_label == CRITIC for r in runs)
    # the critic reviews independently: its look at the outcome waits for the seal
    early = next(r for r in rows if r.kind == "tool.finished" and r.payload["call_id"] == "early")
    assert early.payload["role"] == "critic" and early.payload["status"] == "refused"
    looks = [r for r in rows if r.object_kind == "data.look" and r.actor_label == CRITIC]
    # the columns given to both runs are one look; then each load, and the run after it
    assert [x.payload["data"]["check"] for x in looks] == [
        "critic_columns", *["agent_sandbox", "agent_run"] * 2]  # fmt: skip
    assert all(x.payload["data"]["rows_read"] == 320 for x in looks)
    assert found["critique"]["runs"] == [r.object_id for r in runs[1:]]
    assert found["critique"]["looks"] == 5

    # the critic's first run gives the same output again in a new sandbox
    context = critic_module.WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(ws["id"]), study_id=UUID(s.project["id"]),
        kind="data", user_id=None, role="critic", model="critic-model", scope=OPEN,
    )  # fmt: skip
    actor = Actor("agent", None, CRITIC)
    for run in runs:  # the last read the cleaned rows too, and prints words and a warning
        again = await critic_module.replay(harness.app.state, context, actor, run.payload["data"])
        assert again == "reproduced"
    # the repaired rows are the assistant's work: the blind analysis never holds them
    assert "clean_exploration.csv" not in runs[1].payload["data"]["tables"]
    assert "clean_exploration.csv" in runs[2].payload["data"]["tables"]


def _output(critic: ScriptedModel, call_id: str) -> str:
    """What a tool gave the critic: the output the model read back for ``call_id``."""
    for call in critic.calls:
        for item in call.input if isinstance(call.input, list) else []:
            if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
                return str(item["output"])
    raise AssertionError(f"no output for {call_id}")


async def test_after_the_seal_the_critic_counts_the_outcome_on_the_exploration_rows_only(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        critic = _critic(
            harness,
            s,
            [
                [assistant_message("Blind analysis done.")],
                [assistant_message("Comparison done.")],
            ],
        )
        await _critic_review(harness, client, s, base)

    opened = critic.calls[0].input
    text = opened if isinstance(opened, str) else str(opened[0]["content"])
    columns = json.loads(text.split("What the library read of the data:\n", 1)[1])["columns"]
    assert columns["age"]["n"] == 400
    assert columns["y"]["n"] == 320 and columns["y"]["distinct"] == 2
    rows = await records(harness, ws["id"])
    (look,) = [r for r in rows if r.object_kind == "data.look" and r.actor_label == CRITIC]
    assert look.payload["data"]["check"] == "critic_columns"
    assert look.payload["data"]["rows_read"] == 320


async def test_a_critic_review_on_an_older_working_revision_is_stale(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        await _work(harness, ws, "user", lambda r: service.verify(r, None))
        await _job(harness, client, base, await client.post(f"{base}/verify", json={},
                                                            headers=s.headers))  # fmt: skip
        await critic_module.critics_of(harness.app.state).settle()
        assert _phase(await _progress(client, base))["decision"] == "complete"
        version = await _work(harness, ws, "user", critic_module._version_id)
        # a critique that started on revision 1, recorded after revision 2 was committed: the
        # critic's own write marks it stale (``object.stale``), nothing compares later
        async with study_writes(harness.app.state) as db:
            row_ws = await db.get(Workspace, UUID(ws["id"]))
            recipe = await recipe_id(db, row_ws.id)
        added = await client.post(
            f"{base}/revisions/1/steps",
            json={"kind": "clip", "columns": ["age"], "params": {"upper": 70},
                  "reason": "the codebook says so"},
            headers=s.headers,
        )  # fmt: skip
        assert added.status_code == 201, added.text
        based_on = [objects.ref("data.datasetversion", object_id(version, UUID(ws["id"])), 1),
                    objects.ref("recipe", recipe, 1)]  # fmt: skip
        async with study_writes(harness.app.state) as db:
            row_ws = await db.get(Workspace, UUID(ws["id"]))
            await objects.create_object(
                db, row_ws, object_kind=critic_module.CRITIQUE,
                data={"state": "not_independent", "reason": "missing",
                      "limitation": NOT_INDEPENDENT, "model": None, "dataset_version": version},
                status="committed", actor_kind="user", actor_user_id=None, based_on=based_on,
            )  # fmt: skip
        await critic_module._stale_if_behind(harness.app.state, UUID(ws["id"]), based_on)
        progress = await _progress(client, base)

    assert progress["critique"] == "stale"
    assert _phase(progress)["decision"] == "open"


async def test_the_data_agent_holds_the_tools_that_recheck_the_critique(harness: Harness):
    """The handoff refuses a blocker of the critique nobody rechecked: the agent that hands off
    can read the critique and record its recheck."""
    from management.workspace.models import AgentSession
    from management.workspace.models import Workspace as Held
    from management.workspace.turns import make_runtime
    from tests.integration.workspace.helpers import agent_session

    async with harness.client() as client:
        s, ws, _ = await _ready(harness, client, sealed=False)
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        sess = await agent_session(client, s, ws["id"])
    async with harness.factory() as db:
        row = await db.get(AgentSession, UUID(sess["id"]))
        held = await db.get(Held, UUID(ws["id"]))
    runtime = await make_runtime(harness.app.state, held, row, row.created_by)
    assert {"read_review_feedback", "record_finding_recheck"} <= set(runtime.specs)
    assert "run_final_review" not in runtime.specs  # verification starts the data critique


async def test_a_critic_may_cite_a_library_finding_and_a_source_document(harness: Harness):
    """The library's findings are neither side's, and a source document is what both read: a
    difference citing them is judged, never rejected for want of evidence."""
    from logos_data.objects import Document

    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        text = "pdays: 999 means client was not previously contacted"
        await _work(harness, ws, "user", lambda r: r.append(
            Document(name="codebook.txt", source="upload", sha256=digest(text), text=text)
        ))  # fmt: skip
        library = await _work(harness, ws, "user", lambda r: [
            f.id for f in service.cleaning(r).findings() if f.source == "library"
            and f.kind not in ("clear", "skipped") and not f.reads_outcome
        ])  # fmt: skip
        cited = object_id(library[0], UUID(ws["id"]))
        # a later version of the finding keeps the id its first version had on the record
        await _work(harness, ws, "user", lambda r: service.classify(
            r, library[0], "signal", "looked again", by="agent:assistant"
        ))  # fmt: skip

        def disagree(call_id, text, critic, assistant, kind="missed"):
            return [function_call("critic_disagree", {
                "kind": kind, "text": text, "critic_evidence": critic,
                "assistant_evidence": assistant}, call_id=call_id)]  # fmt: skip

        _critic(
            harness,
            s,
            [
                [assistant_message("Blind analysis done.")],
                disagree("finding", "The assistant missed a problem.", [cited], [cited]),
                disagree("document", "The codebook says otherwise.", [cited, digest(text)], []),
                [assistant_message("Comparison done.")],
            ],
        )
        found = await _critic_review(harness, client, s, base)
    judged = {d["text"]: d for d in found["critique"]["disagreements"]}
    assert judged["The assistant missed a problem."]["status"] == "open", judged
    assert judged["The codebook says otherwise."]["status"] == "open", judged


async def test_a_pattern_is_assessed_in_the_registry_on_the_workspace_record(harness: Harness):
    """The agent places a pattern in the candidate registry: a new version of the pattern on
    the record, its status read back."""
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client)
        run = await _run(harness, ws, ASSISTANT, {"p_value": 0.01, "tests": 3})
        made = await _work(harness, ws, "agent:assistant", lambda r: service.add_pattern(
            r, "agent:assistant", description="a group", run=run, columns=["pdays"], size=3,
        ))  # fmt: skip
        assessed = await _work(harness, ws, "agent:assistant", lambda r: service.assess_pattern(
            r, made["id"], "not_relevant", "off the aim", [run],
        ))  # fmt: skip
        rows = await records(harness, ws["id"])
    assert assessed["status"] == "not_relevant"
    versions = [r.payload["data"] for r in rows
                if r.object_kind == "data.pattern" and "data" in r.payload]  # fmt: skip
    # recorded, corrected for the p value of its run, then assessed
    assert [v["status"] for v in versions] == ["pending", "pending", "not_relevant"]
    assert [v["claim"] for v in versions] == ["exploratory_uncorrected", "corrected", "corrected"]
    assert versions[-1]["status_evidence"] == [core_id(run)]


async def test_findings_only_the_seal_or_the_plan_can_close_travel_to_the_handoff_as_limitations(
    harness: Harness,
):
    """As in bench run 1221-104500-1072, on a confidential dataset: the review finds that the
    sealed rows hold no outcome and that neighbouring intervals depend on each other. The agent
    reads the review and the outcome of its recheck (neither is a row): it records the first
    confirmed with what only the seal and the plan give, the second confirmed with nothing named.
    The second still stops the handoff until the researcher accepts it as a limitation; then the
    handoff goes through with both on its contract."""
    holdout = "The sealed last fifth holds no outcome to explore."
    dependence = "Neighbouring intervals depend on each other."
    # it names no integrity rule: it travels, and stops nothing, though the critic asks it to
    doubt = "No document confirms the unit of campaign."
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client, level="confidential")
        library = await _work(harness, ws, "user", lambda r: [
            f.id for f in service.cleaning(r).findings() if f.source == "library"
            and f.kind not in ("clear", "skipped") and not f.reads_outcome
        ])  # fmt: skip
        cited = object_id(library[0], UUID(ws["id"]))

        def disagree(call_id, text, rule="provenance"):
            return [function_call("critic_disagree", {
                "kind": "missed", "text": text, "critic_evidence": [cited],
                "assistant_evidence": [], "severity": "high",
                "blocking_purposes": ["predict_or_test"], "rule": rule,
                "clear_when": "Record it as a limitation of the handoff.",
            }, call_id=call_id)]  # fmt: skip

        _critic(harness, s, [
            [assistant_message("Blind analysis done.")],
            disagree("holdout", holdout), disagree("dependence", dependence),
            disagree("doubt", doubt, rule=None),
            [assistant_message("Comparison done.")],
        ])  # fmt: skip
        await verify(harness, client, s, base)
        review = (await client.get(f"{base}/critique")).json()["data"]
        assert [d["status"] for d in review["critique"]["disagreements"]] == ["open"] * 3

        # before any recheck the handoff refuses, naming the review the recheck goes to
        refused = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "REVIEW_RECHECK_REQUIRED"
        assert f"review_id {review['object_id']}, version {review['version']}" in refused.text
        assert dependence in refused.text and doubt not in refused.text

        needs = {
            0: "the sealed part, opened once the confirmation plan is fixed; the researcher "
            "accepted it as a limitation",
            1: "a dependence-aware design of a later stage; the researcher accepted it as a "
            "limitation",
        }
        recheck = {
            "review_id": review["object_id"], "version": review["version"], "index": 0,
            "verdict": "confirmed", "evidence": [cited], "reason": "It holds.",
            "needs": needs[0],
            "also": [{"index": 1, "verdict": "confirmed", "evidence": [cited],
                      "reason": "It holds."}],
        }  # fmt: skip
        s.model = ScriptedModel([
            [function_call("read_review_feedback", {}, call_id="feedback")],
            [function_call("record_finding_recheck", recheck, call_id="recheck")],
            [assistant_message("Both findings travel as limitations.")],
        ])  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "Recheck the review")

        # the assistant read the review and the outcome of its recheck: no row is in either
        shown = json.loads(json.loads(sent(s.model, "feedback"))["review"])
        assert shown["review_id"] == review["object_id"]
        assert [f["text"] for f in shown["findings"]] == [holdout, dependence, doubt]
        rechecked = json.loads(json.loads(sent(s.model, "recheck"))["recheck"])
        assert "refused" not in rechecked
        first, second = rechecked["recorded"]
        assert first["carried_as_limitation"] == needs[0] and "needs" in second["next"]

        # confirmed with nothing named: it still stops the handoff, saying how to clear it
        blocked = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert blocked.status_code == 409 and blocked.json()["error"]["code"] == "REVIEW_BLOCKED"
        assert dependence in blocked.text and holdout not in blocked.text
        # the researcher accepts it as a limitation
        accepted = await client.post(
            f"{base}/critique/disagreements/1/decision",
            json={"choice": "critic", "reason": "Time series data.", "needs": needs[1]},
            headers=s.headers,
        )
        assert accepted.status_code == 200, accepted.text

        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
    (handoff,) = [r for r in await records(harness, ws["id"]) if r.object_kind == "data.handoff"]
    carried = [
        item["text"] for item in handoff.payload["data"]["research_contract"]["limitations"]
        if item.get("kind") == "critique"
    ]  # fmt: skip
    assert any(holdout in t and needs[0] in t for t in carried), carried
    assert any(doubt in t for t in carried), carried
    assert any(dependence in t and needs[1] in t for t in carried), carried
