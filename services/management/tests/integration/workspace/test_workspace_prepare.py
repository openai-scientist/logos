"""Data preparation in a data Workspace, through the agent's tools and the read routes: a feature
learnt from the outcome waits for the seal and looks once, a cleaning step's evidence never read
the outcome, a change of values on evidence is applied at once and one on an assumption waits. The
model is scripted; no route, record or event holds a raw value."""

import json
from uuid import UUID

from agents.testing import assistant_message, function_call
from logos_agent import Role
from logos_data.objects import Document, Run
from logos_dataset.cleaning import CleaningError

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    at_phase,
    change,
    intake_of,
    open_data,
    propose,
    records,
    settle,
    study,
    to_missing,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table


async def _prepared(harness, client, *, sealed=True, critic=False, content=None, personal=()):
    s = await study(harness, client)
    harness.app.state.workspace_toolkits = None  # the platform's own tools
    # no code runs unless the test gives a sandbox: each turn would start a Docker container
    harness.app.state.workspace_sandbox = lambda: None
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
    await settle(harness)


async def test_a_label_encoding_waits_for_the_seal_then_looks_once_and_always_asks(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, sealed=False)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])
        rate = change("feature", "the rate of the city", formula="outcome_mean",
                      name="city_rate", columns=["city"])  # fmt: skip
        await _say(harness, client, s, ws, sess, propose("e1", rate))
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
        await _say(harness, client, s, ws, sess, propose("l1", rate))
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
    assert approved["reviewer"] == s.session["user"]["id"]  # the person, never the agent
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


async def test_a_column_of_numbers_left_as_text_is_told_until_it_is_cast(harness: Harness):
    """1228-213636-0bc8: "?" was emptied and the cast forgotten. Nothing said so, the outcome went
    on as words, and the design could not compare its averages."""
    head, *lines = table().decode().splitlines()
    at = head.split(",").index("income")
    cells = [line.split(",") for line in lines]
    for row in cells[:9]:
        row[at] = "?"
    content = "\n".join([head, *map(",".join, cells), ""]).encode()
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=content)
        await at_phase(harness, ws["id"], "treat")
        sess = await agent_session(client, s, ws["id"])

        async def said(call_id: str, call) -> dict:
            await _say(harness, client, s, ws, sess, call)
            return json.loads(_received(s, call_id))

        made = await said("p", propose("p", to_missing("income", "?", "unknown")))
        step = made["steps"][0]
        assert step["state"] == "waits" and "numbers_stored_as_text" not in made
        await _say(harness, client, s, ws, sess, function_call(
            "data_decide", {"approve": [step["id"]], "reason": "r"}, call_id="d"))  # fmt: skip
        await _approve(harness, client, s, ws, sess, "d")
        for told in (json.loads(_received(s, "d")),
                     await said("v", function_call("data_verify", {}, call_id="v"))):  # fmt: skip
            assert told["numbers_stored_as_text"]["columns"] == ["income"]
        cast = propose("c", change("cast", columns=["income"], to="float"))
        assert "numbers_stored_as_text" not in await said("c", cast)


async def test_who_decides_each_change_and_what_one_card_does(harness: Harness, monkeypatch):
    """Applied at once and in the agent's name: a change of values on evidence, a column made of
    its own row. The researcher's: rows, a column learnt from other rows, and a change whose only
    evidence read the outcome, which counts for nothing. One card says what each step changes; a
    decline leaves the steps proposed, as they may mean only one; a yes without one applies the
    others and rejects that one, and says what could not be done."""
    lines = table().splitlines(keepends=True)
    doubled = b"".join([*lines, lines[1]])  # one row twice: dropping it changes the table
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=doubled)
        person = s.session["user"]["id"]
        await at_phase(harness, ws["id"], "treat")

        def runs(r):
            said = "A city written unknown is one nobody noted."
            note = Document(name="answer", source="the researcher", sha256="d" * 64, text=said)
            return [
                r.append(
                    Run(command="python3 -c 'codes'", image="logos-sandbox:test", status="ok",
                        output={"n": 340}, reads_outcome=outcome, sequence=r.count(Run),
                        based_on=[service.latest(r).id])
                ).id
                for outcome in (True, False)
            ] + [r.append(note).id]  # fmt: skip

        read, clean, told_so = await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), runs, Actor("agent", None, "assistant:test")
        )
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, propose(
            "p",
            to_missing("pdays", 999, "not_applicable", evidence=[read]),
            to_missing("city", "unknown", "unknown", evidence=[clean, told_so]),
            change("drop_duplicates", "a copy"),
            change("feature", formula="frequency", name="city_share", columns=["city"]),
            change("feature", formula="ratio", name="income_per_age", columns=["income", "age"]),
            change("cast", columns=["age"], to="int"),
        ))  # fmt: skip
        told = json.loads(_received(s, "p"))
        assert "changes no cell" in told["refused"]["5: cast"]
        (told_nines,) = [x for x in told["steps"] if x.get("not_evidence")]
        assert read in told_nines["not_evidence"] and told_nines["state"] == "waits"

        async def held(what: str, key: str) -> dict:
            return {x[key]: x for x in (await client.get(f"{base}/{what}")).json()["data"]}

        steps = await held("steps", "kind")
        rows_step = steps["drop_duplicates"]
        steps = {x["columns"][0]: x for x in (await held("steps", "id")).values() if x["columns"]}
        nines, city = steps["pdays"], steps["city"]
        assert nines["id"] == told_nines["id"] and nines["basis"] == "assumption"
        assert rows_step["step_class"] == "rows" and rows_step["state"] == "proposed"
        # a count says no meaning
        assert city["basis"] == "evidence" and city["evidence"] == [told_so]
        assert (city["state"], city["approved_by"]) == ("approved", "agent")
        assert city["reviewer"].startswith("agent:")  # not the researcher, who never saw it

        async def card(call_id: str, given: dict, *decisions: dict) -> dict:
            """The card of ``given``; every decision but the last is refused."""
            call = function_call("data_decide", {"reason": "r", **given}, call_id=call_id)
            await _say(harness, client, s, ws, sess, call)
            (asked,) = [
                r.payload
                for r in await records(harness, ws["id"])
                if r.kind == "approval.requested" and r.payload["call_id"] == call_id
            ]
            to = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"
            for n, decision in enumerate(decisions, start=1):
                body = {"decisions": [{"call_id": call_id, **decision}]}
                sent = await client.post(to, json=body, headers=s.headers)
                assert sent.status_code == (202 if n == len(decisions) else 422), sent.text
            await settle(harness)
            return asked["preview"]

        # one feature declined is closed: left proposed, it was asked for again five times
        share = (await held("features", "name"))["city_share"]
        # a learner's question stands on the first card itself: told with its phase, it came late
        first = await card("share", {"approve": [share["id"]]}, {"approve": False})
        assert "mistakes" in first["try_first"]
        made = await held("features", "name")
        assert made["city_share"]["state"] == "rejected"
        assert made["city_share"]["reviewer"] == person
        assert made["income_per_age"]["state"] == "approved"
        assert made["income_per_age"]["reviewer"].startswith("agent:")

        ids = [nines["id"], rows_step["id"]]
        shown = await card("no", {"approve": ids}, {"approve": False})
        assert shown["agreeing"].startswith("Your uploaded file stays as it is")
        assert set(shown["steps"]) == set(ids)
        assert "try_first" not in shown
        assert shown["steps"][nines["id"]]["cells_changed"]["n"] > 0
        now = await held("steps", "id")
        assert [now[i]["state"] for i in ids] == ["proposed", "proposed"]

        # the first of the two would not have waited alone: on their card, it is theirs too
        monkeypatch.setattr(
            service, "researcher_approves", lambda _record, step: step == rows_step["id"]
        )
        reject = service.reject

        def broken(record, step, *given):
            if step == city["id"]:
                raise CleaningError("cannot be rejected now")
            return reject(record, step, *given)

        monkeypatch.setattr(service, "reject", broken)
        # what is left out must be on the card: nothing is applied that they thought they had not
        await card(
            "yes", {"approve": ids, "reject": [city["id"]]},
            {"approve": True, "without": ["step-elsewhere"]},
            {"approve": True, "without": [rows_step["id"]]},
        )  # fmt: skip
        now = await held("steps", "id")
        rows = await records(harness, ws["id"])
    assert [now[i]["state"] for i in ids] == ["approved", "rejected"]
    assert now[nines["id"]]["approved_by"] == "researcher"
    done = json.loads(_received(s, "yes"))
    assert done["approved"] == [nines["id"]]
    assert "cannot be rejected now" in done["refused"][city["id"]]
    asked = [r.payload["call_id"] for r in rows if r.kind == "approval.requested"]
    assert asked == ["share", "no", "yes"]  # the agent's own two asked nobody
