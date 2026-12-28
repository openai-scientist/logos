"""Data preparation in a data Workspace, through the agent's tools and the read routes: a feature
learnt from the outcome waits for the seal and looks once, a cleaning step's evidence never read
the outcome, a change of values on evidence is applied at once and one on an assumption waits. The
model is scripted; no route, record or event holds a raw value."""

import json
from uuid import UUID

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call
from logos_agent import Role
from logos_data.objects import Run

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    add_step,
    agent_session,
    approve_step,
    at_phase,
    change,
    intake_of,
    latest_revision,
    open_data,
    propose,
    records,
    settle,
    study,
    to_missing,
    turn,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table


async def _prepared(harness, client, *, sealed=True, critic=False, content=None, personal=()):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    if not critic:
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=content or table(), filename="bank.csv"
        )
        version_id = await intake_of(client, s, uploaded.json()["data"], personal=personal)
        await open_data(client, s, ws, version_id, outcome="y")
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        if sealed:
            await _job(
                harness,
                client,
                base,
                await client.post(
                    f"{base}/seal",
                    json={"method": "tail_by_order", "fraction": 0.2},
                    headers=s.headers,
                ),
            )
        return ws, base

    ws, base = await harness.remembered(client, ("prepared_data", sealed, content, personal), build)
    return s, ws, base


async def _say(harness, client, s, ws, sess, *steps) -> None:
    """One turn in which the model makes ``steps`` (calls), then answers."""
    s.model.extend([*([step] for step in steps), [assistant_message("xong")]])
    await turn(harness, client, s, ws["id"], sess["id"])


def _finished(rows) -> dict[str, dict]:
    return {r.payload["call_id"]: r.payload for r in rows if r.kind == "tool.finished"}


def _received(s, call_id: str) -> str:
    for call in s.model.calls:
        for item in call.input:
            if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
                return item["output"]
    raise AssertionError(f"the model never received an output for {call_id}")


def _count(rows, kind: str) -> int:
    return sum(1 for r in rows if r.object_kind == kind and r.kind == "object.committed")


async def _approve(harness, client, s, ws, sess, call_id: str) -> None:
    decision = {"call_id": call_id, "approve": True}
    response = await client.post(
        f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
        json={"decisions": [decision]},
        headers=s.headers,
    )
    assert response.status_code == 202, response.text
    from tests.integration.workspace.helpers import settle

    await settle(harness)


async def test_a_label_encoding_waits_for_the_seal_then_looks_once_and_always_asks(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])
        early = function_call(
            "data_propose",
            {
                "items": [
                    {
                        "change": {
                            "kind": "feature",
                            "formula": "outcome_mean",
                            "name": "city_rate",
                            "columns": ["city"],
                        },
                        "reason": "the rate of the city",
                    }
                ]
            },
            call_id="e1",
        )
        await _say(harness, client, s, ws, sess, early)
        before_seal = await records(harness, ws["id"])
        # a feature learnt from the outcome is built on the exploration rows: it needs the seal,
        # and the refusal says what to do next (a mere look at the outcome would have run)
        assert _finished(before_seal)["e1"]["status"] == "refused"
        assert "data_seal" in _received(s, "e1")
        assert not any(r.object_kind == "data.feature" for r in before_seal)

        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
            ),
        )
        looks = _count(await records(harness, ws["id"]), "data.look")
        late = function_call(
            "data_propose",
            {
                "items": [
                    {
                        "change": {
                            "kind": "feature",
                            "formula": "outcome_mean",
                            "name": "city_rate",
                            "columns": ["city"],
                        },
                        "reason": "the rate of the city",
                    }
                ]
            },
            call_id="l1",
        )
        await _say(harness, client, s, ws, sess, late)
        rows = await records(harness, ws["id"])
        assert json.loads(_received(s, "l1"))["steps"][0]["state"] == "waits"
        assert _count(rows, "data.look") == looks + 1
        (feature,) = (await client.get(f"{base}/features")).json()["data"]
        assert feature["label"] == "learns from the outcome"
        assert feature["learned_from"] == "exploration"
        sealed = next(r for r in rows if r.object_kind == "data.seal").payload["data"]
        assert feature["rows_digest"] == sealed["exploration_digest"]

        asked = function_call("data_decide", {"approve": [feature["id"]]}, call_id="a1")
        await _say(harness, client, s, ws, sess, asked)
        waiting = await records(harness, ws["id"])
        assert any(r.kind == "approval.requested" and r.payload["call_id"] == "a1" for r in waiting)
        await _approve(harness, client, s, ws, sess, "a1")
        (approved,) = (await client.get(f"{base}/features")).json()["data"]

    rows = await records(harness, ws["id"])
    assert approved["state"] == "approved"
    folds = [
        r.payload["data"]
        for r in rows
        if r.object_kind == "data.constraint" and r.payload["data"]["kind"] == "learn_in_fold"
    ]
    assert folds and folds[-1]["value"]["feature"] == "city_rate"
    life = [r for r in rows if r.object_kind == "data.feature"]
    assert [r.status for r in life] == ["proposed", "approved"]
    assert len({r.object_id for r in life}) == 1
    assert all(RAW_VALUE not in str(r.payload) for r in rows)


async def test_evidence_that_read_the_outcome_counts_for_nothing_and_rows_steps_ask(
    harness: Harness,
):
    lines = table().splitlines(keepends=True)
    doubled = b"".join([*lines, lines[1]])  # one row twice: dropping it changes the table
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=doubled)
        await at_phase(harness, ws["id"], "treat")

        def add(r):
            return r.append(
                Run(command="python3 -c 'rates'", image="logos-sandbox:test", status="ok",
                    output={"pdays_999": {"n": 340}}, reads_outcome=True,
                    sequence=r.count(Run), based_on=[service.latest(r).id])
            )  # fmt: skip

        read = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), add, Actor("agent", None, "assistant:test")
        )
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            propose("o1", to_missing("pdays", 999, "not_applicable", evidence=[read.id])),
            propose("r1", change("drop_duplicates", "a copy")),
        )  # fmt: skip
        (nines,) = json.loads(_received(s, "o1"))["steps"]
        assert read.id in nines["not_evidence"] and nines["state"] == "waits"
        steps = (await client.get(f"{base}/steps")).json()["data"]
        assert next(x for x in steps if x["id"] == nines["id"])["basis"] == "assumption"
        rows_step = next(x for x in steps if x["kind"] == "drop_duplicates")
        assert rows_step["step_class"] == "rows"
        asked = function_call("data_decide", {"approve": [rows_step["id"]]}, call_id="a1")
        await _say(harness, client, s, ws, sess, asked)
    rows = await records(harness, ws["id"])
    done = _finished(rows)
    assert done["r1"]["status"] == "ran"
    assert any(r.kind == "approval.requested" and r.payload["call_id"] == "a1" for r in rows)
    assert "a1" not in done  # waits for the researcher even in auto mode


async def test_the_agent_approves_a_change_of_values_on_evidence_only(
    harness: Harness,
):
    """The agent approves a change of values that cites a run itself and the step says so; one
    that cites nothing rests on an assumption and waits for the researcher, its basis kept."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")

        def add(r):
            return r.append(
                Run(command="python3 -c 'codes'", image="logos-sandbox:test", status="ok",
                    output={"pdays_999": {"n": 340}}, reads_outcome=False,
                    sequence=r.count(Run), based_on=[service.latest(r).id])
            )  # fmt: skip

        run = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), add, Actor("agent", None, "assistant:test")
        )
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, propose(
            "p1",
            to_missing("pdays", 999, "not_applicable", evidence=[run.id],
                       reason="999 is the code of no contact"),
            to_missing("city", "unknown", "unknown", reason="unknown is probably missing"),
        ))  # fmt: skip
        steps = (await client.get(f"{base}/steps")).json()["data"]
        nines = next(x for x in steps if x["columns"] == ["pdays"])
        unknown = next(x for x in steps if x["columns"] == ["city"])
        made = {x["id"]: x["state"] for x in json.loads(_received(s, "p1"))["steps"]}
        await _say(harness, client, s, ws, sess,
                   function_call("data_decide", {"approve": [unknown["id"]]},
                                 call_id="a2"))  # fmt: skip
        rows = await records(harness, ws["id"])
    assert made == {nines["id"]: "applied", unknown["id"]: "waits"}
    assert nines["basis"] == "evidence" and nines["evidence"] == [run.id]
    assert unknown["basis"] == "assumption" and unknown["evidence"] == []
    assert "a2" not in _finished(rows)
    (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
    assert asked["call_id"] == "a2"
    # the card says what agreeing does, and asks in the words of who made the file
    assert asked["preview"]["agreeing"].startswith("Your uploaded file stays as it is")
    assert nines["state"] == "approved" and nines["approved_by"] == "agent"
    # the agent reviewed it, not the researcher who never saw it
    assert nines["reviewer"].startswith("agent:")
    assert unknown["state"] == "proposed"


async def test_several_steps_wait_on_one_card_and_each_can_be_left_out(
    harness: Harness, monkeypatch
):
    """One card says what each step changes; a decline leaves them proposed, as the researcher
    may mean only one of them; approving it without one applies the others and rejects that one."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, propose(
            "p", to_missing("pdays", 999, "not_applicable"),
            to_missing("city", "unknown", "unknown"),
        ))  # fmt: skip
        ids = [x["id"] for x in (await client.get(f"{base}/steps")).json()["data"]
               if x["state"] == "proposed"]  # fmt: skip
        assert len(ids) == 2

        async def card(call_id: str, approve: bool, before=None, **more) -> tuple[dict, list[str]]:
            await _say(
                harness,
                client,
                s,
                ws,
                sess,
                function_call("data_decide", {"approve": ids}, call_id=call_id),
            )
            asked = [
                r.payload
                for r in await records(harness, ws["id"])
                if r.kind == "approval.requested" and r.payload["call_id"] == call_id
            ]
            to = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
            if before:
                wrong = await client.post(to, json={"decisions": [before]}, headers=s.headers)
                assert wrong.status_code == 422, wrong.text
            decided = await client.post(
                to, json={"decisions": [{"call_id": call_id, "approve": approve, **more}]},
                headers=s.headers,
            )  # fmt: skip
            assert decided.status_code == 202, decided.text
            await settle(harness)
            steps = (await client.get(f"{base}/steps")).json()["data"]
            return asked[0], [x["state"] for i in ids for x in steps if x["id"] == i]

        shown, left = await card("no", False)
        assert set(shown["preview"]["steps"]) == set(ids)
        assert shown["preview"]["steps"][ids[1]]["cells_changed"]["n"] > 0
        assert left == ["proposed", "proposed"]
        # the first of the two would not have waited alone: on their card, it is theirs too
        monkeypatch.setattr(service, "researcher_approves", lambda _record, step: step == ids[1])
        # what is left out must be on the card: nothing is applied that they thought they had not
        stray = {"call_id": "yes", "approve": True, "without": ["step-elsewhere"]}
        _, left = await card("yes", True, before=stray, without=[ids[1]])
        assert left == ["approved", "rejected"]
        steps = (await client.get(f"{base}/steps")).json()["data"]
        assert {x["id"]: x["approved_by"] for x in steps}[ids[0]] == "researcher"


async def test_the_first_handoff_waits_on_a_card_that_says_what_agreeing_does(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "handoff")
        sess = await agent_session(client, s, ws["id"])
        ask = {"summary": "Checked data."}
        s.model.extend([[function_call("data_request_handoff", ask, call_id="early")],
                        [assistant_message("done")]])  # fmt: skip
        await turn(harness, client, s, ws["id"], sess["id"])
        # it would be refused after their yes: told to the assistant, with no card
        assert "not verified" in _received(s, "early")
        await verify(harness, client, s, base)
        await _say(harness, client, s, ws, sess, function_call(
            "data_request_handoff", ask, call_id="h"))  # fmt: skip
        rows = await records(harness, ws["id"])
    (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
    assert asked["tool"] == "data_request_handoff"
    assert "Your file stays as it is" in asked["preview"]["agreeing"]


async def test_a_changed_step_makes_stale_only_what_rests_on_its_columns(harness: Harness):
    """Approving a step on pdays makes the pattern on pdays stale; the one on city stands."""
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client)
        await at_phase(harness, ws["id"], "treat")
        actor = Actor("agent", None, "assistant:test")

        def explore(r):
            run = r.append(
                Run(command="python3 -c 'groups'", image="logos-sandbox:test", status="ok",
                    output={"n": 3}, reads_outcome=False, sequence=r.count(Run),
                    based_on=[service.latest(r).id])
            )  # fmt: skip
            on = {
                column: service.add_pattern(
                    r, "agent:assistant", description=f"groups of {column}", run=run.id,
                    columns=[column], size=3,
                )["id"]
                for column in ("pdays", "city")
            }  # fmt: skip
            return on

        made = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), explore, actor
        )
        step = await add_step(
            harness, client, s, ws, kind="to_missing", columns=["pdays"],
            params={"values": [999], "reason": "not_applicable"}, reason="999 is a code",
        )  # fmt: skip
        assert step.status_code == 201, step.text
        step_id = step.json()["data"]["steps"][-1]["id"]
        assert (await approve_step(harness, client, s, ws, step_id)).status_code == 200
        rows = await records(harness, ws["id"])
    stale = {r.object_id for r in rows if r.kind == "object.stale"}
    from management.workspace.record import object_id

    assert object_id(made["pdays"], UUID(ws["id"])) in stale
    assert object_id(made["city"], UUID(ws["id"])) not in stale


async def test_a_decision_after_the_verification_reaches_the_version_handed_on(harness: Harness):
    """A run handed on "exploration" for a table that was ready for analysis: its verification was
    older than the decision that settled the last error, and the assistant's second handoff was
    refused as already published."""
    rng = np.random.default_rng(5)
    income = rng.normal(2000, 300, 300).round(0)
    income[:6] = 9999
    content = pd.DataFrame(
        {"age": rng.integers(18, 80, 300) + 0.5, "income": income,
         "y": np.where(rng.random(300) < 0.3, "yes", "no")}
    ).to_csv(index=False).encode()  # fmt: skip
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=content)

        async def decide(kind, status):
            def work(record):
                cleaning = service.cleaning(record)
                found = next(f for f in cleaning.findings() if f.kind == kind)
                made = cleaning.classify(found.id, status, "read", "agent:t")
                if status == "error":
                    return lambda r: service.keep_as_is(r, made.id, "real clients", "agent:t")

            run = jobs_of(harness.app.state).run
            actor = Actor("agent", None, "assistant:t")
            return await run(harness.app.state, UUID(ws["id"]), work, actor), run, actor

        async def handed():
            return [
                (r.payload["data"]["version_number"],
                 r.payload["data"]["research_contract"]["readiness"]["level"])
                for r in await records(harness, ws["id"])
                if r.object_kind == "data.handoff" and r.kind == "object.committed"
            ]  # fmt: skip

        keep, run, actor = await decide("end_code", "error")
        assert not (await verify(harness, client, s, base))["clean"]
        await run(harness.app.state, UUID(ws["id"]), keep, actor)
        number = await latest_revision(harness, ws)
        publish = f"{base}/revisions/{number}/publish"
        first = await client.post(publish, headers=s.headers)
        assert first.status_code == 201, first.text
        assert await handed() == [(1, "analysis")]
        # nothing new: the version it has, with no card for the researcher to approve
        await at_phase(harness, ws["id"], "handoff")
        sess = await agent_session(client, s, ws["id"])
        ask = {"summary": "Nothing changed."}
        s.model.extend([[function_call("data_request_handoff", ask, call_id="h1")],
                        [assistant_message("done")]])  # fmt: skip
        await turn(harness, client, s, ws["id"], sess["id"])
        assert "unchanged" in _received(s, "h1")
        assert await handed() == [(1, "analysis")]
        # a decision the next stage reads: the same revision is handed on again
        await run(harness.app.state, UUID(ws["id"]),
                  lambda r: service.cleaning(r).add_limitation("noted", "two clients are rich"),
                  actor)  # fmt: skip
        again = await client.post(publish, headers=s.headers)
        assert again.status_code == 201 and again.json()["data"]["version_number"] == 2
        assert await handed() == [(1, "analysis"), (2, "analysis")]
