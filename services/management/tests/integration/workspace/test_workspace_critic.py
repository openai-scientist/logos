"""The independent critic of a data Workspace, run by code: a blind analysis on its own model that
sees nothing of the assistant's work, locked before the comparison; each difference judged by the
evidence of both sides, replayed; nobody right by default; the verification done only once the
critique ran (or could not, for want of an independent model), and again not once a new revision
makes it stale. The models are scripted; the replay is too, except where Docker runs it."""

import asyncio
import io
import json
from pathlib import Path
from uuid import UUID

import pandas as pd
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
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
from management.workspace.exposure import OPEN
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, object_id, study_writes
from management.workspace.review import background_of
from management.workspace.run_scope import requested_run
from management.workspace.sandbox import image
from management.workspace.statements import state
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    add_step,
    agent_session,
    approve_step,
    intake_of,
    latest_revision,
    open_data,
    open_run,
    phases_url,
    propose,
    records,
    study,
    to_missing,
    turn,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table
from tests.integration.workspace.test_workspace_data_agent import needs_docker, sent
from tests.integration.workspace.test_workspace_spending import usage

SECRET_FINDING = "ghi-chu-rieng-cua-tro-ly-ve-thu-nhap"
SECRET_STEP = "ghi-chu-rieng-cua-tro-ly-ve-tuoi"
SECRET_REASON = "ly-do-rieng-cua-tro-ly-ve-thoi-diem"
SECRET_TEXT = "loi-ket-luan-rieng-cua-tro-ly"
ASSISTANT = "assistant:ScriptedModel"
CRITIC = "critic:critic-model"


async def _ready(harness, client, *, sealed=True, personal=()):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: None

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version = await intake_of(client, s, uploaded.json()["data"], personal=personal)
        await open_data(client, s, ws, version, outcome="y")
        body = {"dataset_version_id": version, "outcome": "y", "positive": "yes"}
        await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                            headers=s.headers))  # fmt: skip
        if sealed:
            body = {"method": "tail_by_order", "fraction": 0.2}
            await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                                headers=s.headers))  # fmt: skip
        return ws, base

    ws, base = await harness.remembered(client, ("checked_data", sealed, personal), build)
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
        who = Actor("agent", None, ASSISTANT)
        await state(db, UUID(ws["id"]), who, "age", "timing", "before_outcome",
                    because=SECRET_REASON)  # fmt: skip
        await state(db, UUID(ws["id"]), who, "income", "timing", "before_outcome",
                    document=("sha", "income at the first visit"))  # fmt: skip
    return {"run": run, "finding": finding, "step": step}


def _point(call_id, text, evidence, level="minor", **more) -> list:
    """The critic's call that records one point of the review."""
    return [function_call("review_point", {
        "where": "pdays", "text": text, "harm": "The number of calls would be read wrongly.",
        "evidence": evidence, "level": level, **more}, call_id=call_id)]  # fmt: skip


async def _critic_review(harness, client, s, base) -> dict:
    started = await client.post(f"{base}/critique", headers=s.headers)
    assert started.status_code == 202, started.text
    await background_of(harness.app.state).settle()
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
                "name": "ma-dac-biet", "columns": ["pdays"],
                "evidence": [end_code, own.removeprefix("run-")],
                "reason": "pdays uses a special code", "treatment": "turn the code into missing"},
                call_id="b4")],
            {"output": [assistant_message("Blind analysis done.")], "usage": usage(20, 5)},
        ]  # fmt: skip
        compare = [
            _point("c2", "The assistant missed the code 999 of pdays.", [own, mine["run"]]),
            [propose("c3", to_missing("pdays", 999, "not_applicable", answers=[end_code],
                                      reason="999 is a code, not a number of days"))],
            {"output": [assistant_message("Comparison done.")], "usage": usage(30, 4)},
        ]  # fmt: skip
        critic = _critic(harness, s, blind + compare)

        found = await _critic_review(harness, client, s, base)
        progress = await _progress(client, base)
        steps = (await client.get(f"{base}/steps")).json()["data"]

    # the blind run saw nothing of the assistant's work
    seen = json.dumps([c.input for c in critic.calls[: len(blind)]], ensure_ascii=False,
                      default=str)  # fmt: skip
    for secret in (SECRET_FINDING, SECRET_STEP, SECRET_TEXT, SECRET_REASON,
                   mine["finding"], mine["step"], mine["run"].split("~")[0]):  # fmt: skip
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
    # an assumed moment comes as such, with no reason; the quote of a source stays
    timed = {t["column"]: t for t in content["brief"]["timing_answers"]}
    assert timed["age"] == {"column": "age", "when": "known before the outcome",
                            "status": "assumed"}  # fmt: skip
    assert timed["income"]["reason"] == "income at the first visit"
    assert locked.status == "committed" and locked.payload["data"]["sha256"] == digest(content)
    assert locked.payload["data"]["findings"][0]["name"] == "ma-dac-biet"
    assert locked.payload["data"]["findings"][0]["evidence"] == [end_code, own]
    first_read = next(
        r for r in rows if r.kind == "tool.started" and r.payload["tool"] == "review_point"
    )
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

        stops = {"rule": "provenance", "clear_when": "Undo the step."}

        _critic(
            harness,
            s,
            [
                [assistant_message("Blind analysis done.")],
                _point("open", "The code 999 of pdays is handled wrongly.", [good, theirs]),
                _point("unrep", "The mean income is 1.5.", [bad, theirs]),
                _point("bare", "The assistant is wrong on pdays.", [good]),
                _point("number", "There are 12345 rows off in pdays.", [good, theirs]),
                _point("wrong_side", "The code 999 of pdays.", [theirs]),
                # the step disputed is the assistant's evidence; a missed problem needs none
                _point(
                    "on_step", "The step on 999 of pdays loses it.", [good, step["id"]], **stops
                ),
                _point("missed", "The assistant missed 999 in pdays.", [good]),
                _point("no_such", "Something is missed in pdays.", [good, "nope"]),
                _point("unrep_step", "The step on pdays drops a group.", [bad, step["id"]]),
                [assistant_message("Comparison done.")],
            ],
        )
        found = await _critic_review(harness, client, s, base)
        progress = await _progress(client, base)

        judged = {d["text"]: d for d in found["critique"]["disagreements"]}
        opened = judged["The code 999 of pdays is handled wrongly."]
        assert opened["status"] == "open"
        unrep = judged["The mean income is 1.5."]
        assert unrep["status"] == "open" and unrep["unreproduced"] == ["critic"]
        assert any(
            unrep["text"] in x and "the critic's run did not repeat" in x
            for x in progress["critique_limitations"]
        )
        bare = judged["The assistant is wrong on pdays."]
        assert bare["status"] == "open"  # the critic's own evidence is enough to be heard
        # a number no evidence gives is flagged, not a reason to reject
        flagged = judged["There are 12345 rows off in pdays."]
        assert flagged["status"] != "rejected" and flagged["unsourced_numbers"] == ["12345"]
        assert judged["The code 999 of pdays."]["status"] == "rejected"  # nothing of its own
        # a change the researcher approved is traced: a doubt about it stops nothing. Twice
        # one undid the right repair of 840 prices the newcomer had approved
        on_step = judged["The step on 999 of pdays loses it."]
        assert on_step["status"] == "open" and on_step["rule"] is None
        # and it is passed on to the person who approved the change, who decides
        passed, doubtful = [r.payload for r in await records(harness, ws["id"])
                            if r.payload.get("key", "").startswith("objection:")]  # fmt: skip
        assert passed["evidence"][0]["says"] == on_step["text"] and "pdays" in passed["headline"]
        # with what came of running the evidence again, as it was
        assert passed["unsure"].startswith("Every run it cites gave the same output again.")
        assert (
            "Not all the evidence held up: the critic's run did not repeat." in doubtful["unsure"]
        )
        assert judged["The assistant missed 999 in pdays."]["status"] == "open"
        # an id that names nothing goes back to the critic with the ids there are
        assert "Something is missed in pdays." not in judged
        told = [r.payload["refusal"] for r in await records(harness, ws["id"])
                if r.kind == "tool.finished" and r.payload["call_id"] == "no_such"]  # fmt: skip
        assert "nope" in told[0] and step["id"] in told[0]
        assert "needs none of its ids" in told[0]  # a live critic gave its point up here
        # the critic is not right by default and nothing it said was applied
        assert len(progress["critique_limitations"]) == 7
        assert "The code 999 of pdays is handled wrongly." in progress["critique_limitations"][0]
        assert "numbers not in the evidence: 12345" in progress["critique_limitations"][3]

        index = found["critique"]["disagreements"].index(opened)
        decided = await client.post(
            f"{base}/critique/disagreements/{index}/decision",
            json={"answer": "limit", "reason": "only the owner knows"},
            headers=s.headers,
        )
        assert decided.status_code == 200, decided.text
        again = await client.post(
            f"{base}/critique/disagreements/{index}/decision",
            json={"answer": "disagree", "reason": "keep the assistant's way"},
            headers=s.headers,
        )
        assert again.status_code == 200, again.text  # the latest answer counts
        left = (await _progress(client, base))["critique_limitations"]
        # the researcher's word goes with the point: only its reviewer closes one
        assert len(left) == 7 and "the researcher disagrees: keep the assistant's way" in left[0]


async def _open_lifecycle(harness, client, *, level=None, purpose="prepare_for_others"):
    """A Workspace opened from an intake, with a purpose: its recipe has revisions. ``level``:
    the dataset's classification (``confidential`` keeps every result behind the disclosure)."""
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = lambda: None
    harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model

    async def build():
        return await _build_lifecycle(harness, client, s, level, purpose)

    ws, base = await harness.remembered(client, ("open_lifecycle", level, purpose), build)
    return s, ws, base


async def _build_lifecycle(harness, client, s, level, purpose):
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
    intake = await intake_of(client, s, dataset)
    opened = await client.post(
        f"{base}/open",
        json={"version_id": intake, "purpose": purpose, "outcome": "y"},
        headers=s.headers,
    )
    assert opened.status_code == 201, opened.text
    body = {"dataset_version_id": intake, "outcome": "y", "positive": "yes"}
    await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                        headers=s.headers))  # fmt: skip
    body = {"method": "tail_by_order", "fraction": 0.2}
    await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                        headers=s.headers))  # fmt: skip
    return ws, base


async def test_the_verification_waits_for_the_critic_review_and_another_table_makes_it_stale(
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
        await background_of(harness.app.state).settle()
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

        # a step proposed is a new revision that gives the same table: the critique stands. Approved
        # it gives another one: the critique is stale, the verification phase is open again
        added = await client.post(
            f"{base}/revisions/1/steps",
            json={"kind": "clip", "columns": ["age"], "params": {"upper": 70},
                  "reason": "the codebook says so"},
            headers=s.headers,
        )  # fmt: skip
        assert added.status_code == 201, added.text
        progress = await _progress(client, base)
        assert progress["critique"] == "not_independent"
        assert _phase(progress)["decision"] == "complete"
        (step,) = added.json()["data"]["steps"]
        approved = await approve_step(harness, client, s, ws, step["id"], "seen")
        assert approved.is_success, approved.text
        progress = await _progress(client, base)
        assert progress["critique"] == "stale" and _phase(progress)["decision"] == "open"
        assert (await client.get(f"{base}/critique")).json()["data"]["state"] == "stale"


async def _reviews(harness, ws) -> int:
    return sum(r.kind == "final_review.started" for r in await records(harness, ws["id"]))


async def _handed(harness, ws) -> dict:
    (row,) = [
        r for r in await records(harness, ws["id"])
        if r.object_kind == objects.DATA_HANDOFF and r.kind == "object.committed"
    ]  # fmt: skip
    return row.payload["data"]["research_contract"]


async def test_a_study_that_ends_at_data_has_one_review_and_one_that_goes_on_has_none(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _open_lifecycle(harness, client)
        _critic(harness, s, [[assistant_message("Blind.")], [assistant_message("Compared.")]])
        early = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert early.status_code == 409, early.text
        for _ in range(2):  # the same table verified again is not read again
            await verify(harness, client, s, base)
        done = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert done.status_code == 201, done.text
        assert await _reviews(harness, ws) == 1
        assert (await _handed(harness, ws))["critic_review"]["state"] == "done"
    # run 1227-122714 was opened to explore, went no further, and was reviewed twice on the way
    kept = Path(__file__).parents[2] / "fixtures/real_runs/ends_at_data.json"
    opened, *rest = json.loads(kept.read_text("utf-8"))["records"]
    assert sum(r["kind"] == "final_review.started" for r in rest) == 2
    async with harness.client() as client:
        purpose = opened["payload"]["data"]["purpose"]
        s, ws, base = await _open_lifecycle(harness, client, purpose=purpose)
        await verify(harness, client, s, base)
        assert (await client.get(f"{base}/critique")).json()["data"] is None
        assert _phase(await _progress(client, base))["decision"] == "complete"
        done = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert done.status_code == 201, done.text
        contract = await _handed(harness, ws)
        # the page a study ends with says so, at Data as at Question
        ends = {"Dataset": ws, "Question": await workspace(client, s, kind="question", name="Q")}
        for name, at in ends.items():
            runs = f"{s.base}/{at['id']}/runs"
            held = (await client.get(runs)).json()["data"]
            if not held:
                held = [{"id": await open_run(client, s, at["id"])}]
            page = (await client.get(f"{runs}/{held[-1]['id']}/closing")).json()["data"]
            assert f"{name}: not reviewed independently" in page["not_done"], page
    assert await _reviews(harness, ws) == 0
    assert contract["critic_review"]["state"] == "not_reviewed"
    assert "critique" in [x["kind"] for x in contract["limitations"]]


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
        cited = [object_id(library[0], UUID(ws["id"]))]
        _critic(harness, s, [
            [assistant_message("Blind analysis done.")],
            _point("doubt", doubt, cited),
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
            await background_of(harness.app.state).settle()
            return (await client.get(f"{base}/critique")).json()["data"]

        once = await attempt()
        published = await client.post(f"{base}/revisions/{number}/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        twice = await attempt()
        decided = await client.post(
            f"{base}/critique/disagreements/0/decision",
            json={"answer": "disagree", "reason": "The codebook names it."}, headers=s.headers,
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


@pytest.mark.slow  # the container is what is tested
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

    # its last run, which read the cleaned rows and printed words and a warning, gives the same
    # output again in a new sandbox
    context = critic_module.WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(ws["id"]), study_id=UUID(s.project["id"]),
        kind="data", user_id=None, role="critic", model="critic-model", scope=OPEN,
    )  # fmt: skip
    actor = Actor("agent", None, CRITIC)
    again = await critic_module.replay(harness.app.state, context, actor, runs[2].payload["data"])
    assert again == "reproduced"
    # the repaired rows are the assistant's work: the blind analysis never holds them
    assert "clean_exploration.csv" not in runs[1].payload["data"]["tables"]
    assert "clean_exploration.csv" in runs[2].payload["data"]["tables"]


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

        def heavy(call_id, text, rule="provenance"):
            return _point(call_id, text, [cited], "important", rule=rule,
                          clear_when="Record it as a limitation of the handoff.")  # fmt: skip

        _critic(harness, s, [
            [assistant_message("Blind analysis done.")],
            heavy("holdout", holdout), heavy("dependence", dependence),
            heavy("doubt", doubt, rule=None),
            [assistant_message("Comparison done.")],
        ])  # fmt: skip
        await verify(harness, client, s, base)
        review = (await client.get(f"{base}/critique")).json()["data"]
        assert [d["status"] for d in review["critique"]["disagreements"]] == ["open"] * 3

        # before any recheck the handoff refuses, naming each point
        refused = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "REVIEW_RECHECK_REQUIRED"
        assert dependence in refused.text and doubt not in refused.text

        needs = {
            0: "the sealed part, opened once the confirmation plan is fixed; the researcher "
            "accepted it as a limitation",
            1: "a dependence-aware design of a later stage; the researcher accepted it as a "
            "limitation",
        }
        recheck = {
            "answers": [{"point": "0", "answer": "limit", "evidence": [cited],
                         "reason": needs[0]},
                     {"point": "1", "answer": "limit", "evidence": [cited], "reason": " "}],
        }  # fmt: skip
        s.model = ScriptedModel([
            [function_call("read_review_feedback", {}, call_id="feedback")],
            [function_call("answer_review", recheck, call_id="recheck")],
            [assistant_message("Both findings travel as limitations.")],
        ])  # fmt: skip
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"], "Recheck the review")

        # the assistant read the review and the outcome of its recheck: no row is in either
        shown = json.loads(json.loads(sent(s.model, "feedback"))["review"])
        assert shown["review_id"] == review["object_id"]
        assert [f["text"] for f in shown["points"]] == [holdout, dependence, doubt]
        answered = json.loads(json.loads(sent(s.model, "recheck"))["answered"])
        assert [r["point"] for r in answered["recorded"]] == ["0"]
        assert "say why" in answered["refused"]["1"]

        # one with no answer still stops the handoff, saying how to clear it
        blocked = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert blocked.status_code == 409 and dependence in blocked.text
        assert holdout not in blocked.text
        # the researcher accepts it as a limitation
        accepted = await client.post(
            f"{base}/critique/disagreements/1/decision",
            json={"answer": "limit", "reason": needs[1]},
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


async def test_a_review_of_data_whose_names_nobody_read_is_no_review(harness: Harness):
    """A person may prepare the data alone: the tables then hold no column, and a review of them
    read nothing and said done. The assistant's model reads the names, not the reviewer's."""
    async with harness.client() as client:
        s, ws, base = await _ready(harness, client, personal=None)
        _critic(harness, s, [[assistant_message("Nothing to say.")]])
        s.model.extend([[assistant_message("I cannot say.")]] * 2)
        unread = await _critic_review(harness, client, s, base)
        s.model.extend([
            [function_call("name_personal_columns", {"personal": ["city"]}, call_id="n1")],
            [assistant_message("Named.")],
        ])  # fmt: skip
        critic = _critic(harness, s, [
            [assistant_message("Blind analysis done.")],
            [assistant_message("Comparison done.")],
        ])  # fmt: skip
        read = await _critic_review(harness, client, s, base)

    assert unread["state"] == "failed"
    assert read["state"] == "done"
    assert len(critic.calls) == 2 and "could not be read" in str(unread["limitations"])
    files = await _work(harness, ws, CRITIC, critic_module.data_sandbox_module.features)
    held = pd.read_parquet(io.BytesIO(files["files"]["features.parquet"]))
    assert len(held) == 400 and "age" in held and "city" not in held


async def test_critique_cannot_write_after_its_run_finishes(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/runs"
        run_id = await open_run(client, s, ws["id"], "First")
        started, release = asyncio.Event(), asyncio.Event()

        async def delayed():
            started.set()
            await release.wait()
            async with study_writes(harness.app.state, UUID(ws["id"])) as db:
                await append_record(
                    db,
                    UUID(ws["id"]),
                    kind="critic.stale_test",
                    payload={"summary": "late"},
                    actor_kind="user",
                    actor_user_id=UUID(s.session["user"]["id"]),
                )

        manager = background_of(harness.app.state)
        scope = requested_run.set((UUID(ws["id"]), run_id))  # a review is of one Run
        assert manager.start(UUID(ws["id"]), delayed)
        requested_run.reset(scope)
        await started.wait()
        finished = await client.post(
            f"{base}/{run_id}/finish",
            json={"status": "stopped", "reason": "done"},
            headers=s.headers,
        )
        assert finished.status_code == 200, finished.text
        release.set()
        await manager.settle()
        assert all(row.kind != "critic.stale_test" for row in await records(harness, ws["id"]))
