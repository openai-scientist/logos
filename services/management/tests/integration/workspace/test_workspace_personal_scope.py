"""The columns of personal data never reach a model, whoever reads: the assistant names them from
the column names alone, a person confirms them on the card of the handoff, and until somebody has
read the names no row value is sent. The probe searches every text sent to a model for the personal
values planted in the table; what people write themselves is not searched, and not planted."""

import asyncio
import base64
import io
import json
from uuid import UUID

import httpx
import pandas as pd
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_dataset.dictionary import add_document
from logos_dataset.runs import add_run
from sqlalchemy import select

from management.datasets.models import Dataset, DatasetVersion
from management.datasets.personal_columns import (
    NOT_SENT_AGAIN,
    personal_of,
    record_reading,
    stored_overrides,
)
from management.explore import explanations
from management.explore import service as project_explore
from management.workspace import objects
from management.workspace.data import critic as critic_module
from management.workspace.data import formulator, reading, service
from management.workspace.data.jobs import jobs_of
from management.workspace.exposure import OPEN, READ_THE_NAMES, STRICT, UNREAD, scope_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, object_id
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS
from tests.integration.workspace.helpers import (
    add_step,
    agent_session,
    approve_step,
    at_phase,
    records,
    settle,
    study,
    turn,
    verify,
)
from tests.integration.workspace.test_project_explore import (
    REPLY,
    _ask,
    _explorer,
    _frame,
    _session,
    _upload,
)
from tests.integration.workspace.test_workspace_data import table
from tests.integration.workspace.test_workspace_line_files import _line
from tests.integration.workspace.test_workspace_prepare import _prepared, _received, _say

ACTOR = Actor("agent", None, "assistant:test")
NAMED = ["full_name", "patient_code"]
MARK = "zq"  # in every planted value, and in nothing else


def people() -> bytes:
    """The bank table with a name, a code and an e-mail of its person in each row."""
    frame = pd.read_csv(io.BytesIO(table()))
    n = range(len(frame))
    frame.insert(0, "full_name", [f"Zqann Zqlee{i}" for i in n])
    frame.insert(1, "patient_code", [f"ZQ-{i}" for i in n])
    frame.insert(2, "contact", [f"zqmail{i}@example.com" for i in n])
    frame.loc[3, "income"] = 9_000_000
    return frame.to_csv(index=False).encode()


async def _workspace(harness: Harness, ws: dict) -> Workspace:
    async with harness.app.state.session_factory() as db:
        return await db.get(Workspace, UUID(ws["id"]))


async def _scope(harness: Harness, workspace_id: str) -> str:
    async with harness.app.state.session_factory() as db:
        return await scope_of(db, await db.get(Workspace, UUID(workspace_id)))


async def _work(harness, ws, work):
    return await jobs_of(harness.app.state).run(harness.app.state, UUID(ws["id"]), work, ACTOR)


async def _columns_url(client, s) -> str:
    base = f"{PROJECTS}/{s.project['id']}/datasets"
    (dataset,) = (await client.get(base)).json()["data"]
    return f"{base}/{dataset['id']}/personal-columns"


async def _classified(client, s) -> dict:
    held = (await client.get(await _columns_url(client, s))).json()["data"]["columns"]
    return {c["column"]: (c["personal"], c["source"]) for c in held}


def _name(call_id: str, *personal: str):
    return function_call("data_describe_columns", {"personal": list(personal)}, call_id=call_id)


def _read(call_id: str):
    return function_call("data_columns", {}, call_id=call_id)


def _overview(call_id: str, analysis: str = ""):
    return function_call("data_overview", {"analysis": analysis}, call_id=call_id)


def _sent(model) -> str:
    return repr([(vars(c) if hasattr(c, "__dict__") else c) for c in model.calls])


async def test_no_value_is_sent_before_the_names_are_read_and_none_of_theirs_after(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=people(), personal=None)
        # a document that quotes a row of the table: its line is withheld from every reader
        said = "One row is one client.\n" + people().decode().splitlines()[2]
        note = await _work(harness, ws, lambda r: add_document(r, "notes.txt", said, "upload"))
        assert await _scope(harness, ws["id"]) == UNREAD
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, _read("c1"), _overview("o1"), _name("n1", *NAMED),
                   _read("c2"), _overview("o2"), _overview("o3", "contents"),
                   function_call("data_eda", {}, call_id="e1"),
                   function_call("data_findings", {}, call_id="f1"),
                   function_call("study_record", {}, call_id="r1"))  # fmt: skip
        found = json.loads(_received(s, "f1"))["findings"]
        ids = [f["id"] for f in found]
        await _say(harness, client, s, ws, sess,
                   function_call("data_findings", {"finding_ids": ids}, call_id="f2"),
                   function_call("data_documents", {"sha256": note.sha256},
                                 call_id="d1"),
                   function_call("data_propose", {"items": [
                       {"change": {"kind": "structure", "column": "full_name", "holds": "list",
                                   "separator": " "}, "reason": "names are lists",
                        "evidence": ["its name"]},
                       {"change": {"kind": "map_values", "columns": ["full_name"],
                                   "mapping": [{"old": "a", "new": "b"}]}, "reason": "one name"},
                   ]}, call_id="p1"))  # fmt: skip
        # the tutor and the critic read the same study
        s.model.extend([[_read("t1")], [assistant_message("read")]])
        asked = await client.post(
            f"{s.base}/{ws['id']}/ask", json={"text": "What do the columns hold?"},
            headers=s.headers,
        )  # fmt: skip
        assert asked.status_code == 202, asked.text
        await settle(harness)
        assert "hanoi" in _received(s, "t1")
        critic = ScriptedModel([
            [function_call("critic_read_document", {"sha256": note.sha256}, call_id="k1")],
            [assistant_message("Blind done.")], [assistant_message("Done.")],
        ])  # fmt: skip
        critic.model = "critic-model"
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        lead = UUID(s.session["user"]["id"])
        judged = await critic_module.critique(harness.app.state, UUID(ws["id"]), lead, by="person")
        rows = await records(harness, ws["id"])
        # the person's own results page gives every column with its numbers
        page = await reading.gathered(harness.app.state, await _workspace(harness, ws), ACTOR)

    contents = next(a for a in page["overview"]["analyses"] if a["key"] == "contents")
    assert {"full_name", "age"} <= {r["column"] for r in contents["rows"]}
    unread, read = json.loads(_received(s, "c1")), json.loads(_received(s, "c2"))
    assert unread["first"] == READ_THE_NAMES and "hanoi" not in json.dumps(unread)
    assert "levels" not in unread["columns"]["age"] and "hanoi" not in _received(s, "o1")
    shown = {c["name"]: c for c in read["columns"]}
    assert shown["city"]["levels"][0]["value"] in ("hanoi", "hue", "danang")  # the rest is shown
    assert "income" in read["sample"][0] and "full_name" not in read["sample"][0]
    # the two it named, and the one whose cells are e-mails, which nobody named
    assert {n for n, c in shown.items() if c.get("personal")} == {*NAMED, "contact"}
    assert _received(s, "p1").count("researcher's to add") == 2
    assert "One row is one client" in _received(s, "d1") and "city" in _received(s, "o3")
    assert judged["state"] == "done" and len(critic.calls) == 3
    for model in (s.model, critic):
        assert model.calls and MARK not in _sent(model).lower()
    # what the ledger holds as sent is what was sent
    assert not [r for r in rows if MARK in str((r.payload or {}).get("sent_text", "")).lower()]


async def test_the_card_of_the_handoff_confirms_adds_and_clears(harness: Harness):
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=people(), personal=None)
        await verify(harness, client, s, f"{s.base}/{ws['id']}/data")
        await at_phase(harness, ws["id"], "handoff")
        sess = await agent_session(client, s, ws["id"])
        ask = function_call("data_request_handoff", {"summary": "Checked."}, call_id="h")
        s.model.extend([[_name("n1", "full_name", "age")], [ask], [assistant_message("done")]])
        await turn(harness, client, s, ws["id"], sess["id"])
        assert (await _classified(client, s))["age"] == (True, "detected")
        rows = await records(harness, ws["id"])
        (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
        assert asked["preview"]["personal"] == ["age", "contact", "full_name"]
        assert asked["preview"]["unread"] == []

        to = f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals"

        async def answer(personal):
            decision = {"call_id": "h", "approve": True, "personal": personal}
            return await client.post(to, json={"decisions": [decision]}, headers=s.headers)

        assert (await answer(["nowhere"])).status_code == 422
        # named by a person while the card waits: it was not on it, so the answer leaves it
        late = {"columns": [{"column": "income", "personal": True}]}
        url = await _columns_url(client, s)
        assert (await client.put(url, json=late, headers=s.headers)).status_code == 200
        # age is no personal datum, the code the assistant forgot is one
        decided = await answer(["contact", "full_name", "patient_code"])
        assert decided.status_code == 202, decided.text
        await settle(harness)
        now = await _classified(client, s)
        assert now["age"] == (False, "confirmed") and now["patient_code"] == (True, "confirmed")
        assert now["income"] == (True, "confirmed")
        async with harness.app.state.session_factory() as db:
            said = await stored_overrides(db, (await db.scalar(select(Dataset))).id)
        assert said["age"] is False and "city" not in said  # not named is no decision
        assert now["full_name"] == (True, "confirmed") and now["city"] == (False, "detected")
        # one forgotten by both is named later, and the assistant clears none a person confirmed
        await _say(harness, client, s, ws, sess, _name("n2", "city", "age"), _read("c3"))
        later = await _classified(client, s)
        assert later["city"] == (True, "detected") and later["age"] == (False, "confirmed")
    last = {c["name"]: c for c in json.loads(_received(s, "c3"))["columns"]}
    assert last["city"].get("personal") and "levels" not in last["city"] and "levels" in last["age"]


async def test_the_level_the_person_chose_is_stronger_and_tells_only_how_far(harness: Harness):
    """A confidential dataset stays in the limited scope once its names are read; each column then
    says how far its furthest value lies, not the value nor its row."""
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=people(), personal=None)
        async with harness.app.state.session_factory() as db:
            from management.datasets.models import DatasetClassification

            dataset = await db.scalar(select(Dataset))
            db.add(
                DatasetClassification(
                    dataset_id=dataset.id,
                    project_id=dataset.project_id,
                    level="confidential",
                    reason="t",
                    created_by_user_id=dataset.created_by_user_id,
                )
            )
            await db.commit()
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, _read("c1"), _name("n1", *NAMED, "age"),
                   _read("c2"))  # fmt: skip
        assert await _scope(harness, ws["id"]) == STRICT
        whole = await _work(harness, ws, lambda r: service.columns_view(r, 0, 0))
    before, after = (json.loads(_received(s, i))["columns"] for i in ("c1", "c2"))
    key = "middle_halves_from_median"
    assert before["income"][key] == after["income"][key]  # that a value is far is no value
    income = next(c for c in whole["columns"] if c["name"] == "income")
    assert after["income"][key] == max(map(abs, income[key].values())) > 1000
    assert key not in after["age"] and key not in after["y"] and key not in after["full_name"]
    assert MARK not in _sent(s.model).lower() and "9000000" not in _sent(s.model)


async def test_a_question_to_the_explorer_leaves_out_what_nobody_read(
    harness: Harness, monkeypatch
):
    sent: list[dict] = []

    def explorer(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"status": "error", "message": "no"})

    async def model(db, app_state):
        return formulator.Model("http://gateway/v1", "key", "m")

    monkeypatch.setattr(formulator, "model", model)
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=people(), personal=None)
        harness.app.state.settings.explorer_url = "http://explorer"
        harness.app.state.explorer_transport = httpx.MockTransport(explorer)
        ask = {"question": "How much do people earn?"}
        none = await client.post(f"{base}/ask", json=ask, headers=s.headers)
        assert none.status_code == 200 and not sent, none.text
        assert (
            none.json()["data"]["status"] == "error" and "income" in none.json()["data"]["message"]
        )
        sess = await agent_session(client, s, ws["id"])
        await _say(harness, client, s, ws, sess, _name("n1", *NAMED))
        asked = await client.post(f"{base}/ask", json=ask, headers=s.headers)
        assert asked.status_code == 200, asked.text
    (request,) = sent
    read = pd.read_parquet(io.BytesIO(base64.b64decode(request.pop("table"))))
    assert "age" in read and MARK not in (json.dumps(request) + read.to_csv()).lower()


async def test_a_table_made_from_a_scanned_version_keeps_its_scan(harness: Harness):
    """A published table's parent is an Intake: what its original was scanned for still counts,
    until a person clears it; a row written before anybody could be told apart still loads."""
    async with harness.client() as client:
        s, _, _ = await _prepared(harness, client, content=people(), personal=None)
        async with harness.app.state.session_factory() as db:
            intake = await db.scalar(select(DatasetVersion).where(DatasetVersion.kind == "intake"))
            original = await db.get(DatasetVersion, intake.parent_version_id)
            intake.personal_values, original.personal_values = None, ["contact"]
            await db.flush()
            held = await personal_of(db, UUID(s.project["id"]), [intake])
            assert held.hidden == {"contact"} and "age" in held.unread
            await db.commit()
        url = await _columns_url(client, s)
        cleared = await client.put(
            url, json={"columns": [{"column": "contact", "personal": False}]}, headers=s.headers
        )
        assert cleared.status_code == 200, cleared.text
        async with harness.app.state.session_factory() as db:
            held = await personal_of(db, UUID(s.project["id"]), [intake])
            assert held.hidden == frozenset()


async def test_a_yes_on_the_card_reads_the_names_and_the_version_hides_what_was_made_of_them(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _prepared(harness, client, content=people(), personal=None)
        step = await add_step(
            harness, client, s, ws, kind="to_missing", columns=["full_name"],
            params={"values": ["Zqann Zqlee3"], "reason": "not_applicable"}, reason="a test entry",
        )  # fmt: skip
        assert step.status_code == 201, step.text
        await approve_step(harness, client, s, ws, step.json()["data"]["steps"][-1]["id"])
        await verify(harness, client, s, base)
        await at_phase(harness, ws["id"], "handoff")
        sess = await agent_session(client, s, ws["id"])
        ask = function_call("data_request_handoff", {"summary": "Checked."}, call_id="h")
        s.model.extend([[ask], [assistant_message("done")]])
        await turn(harness, client, s, ws["id"], sess["id"])
        (asked,) = [r.payload for r in await records(harness, ws["id"])
                    if r.kind == "approval.requested"]  # fmt: skip
        assert {"full_name", "age"} <= set(asked["preview"]["unread"])
        yes = {"call_id": "h", "approve": True, "personal": ["contact", *NAMED]}
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [yes]}, headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 202, decided.text
        await settle(harness)
        now = await _classified(client, s)
        assert now["full_name"] == (True, "confirmed") and now["age"] == (False, "confirmed")
        async with harness.app.state.session_factory() as db:
            version = await db.scalar(
                select(DatasetVersion).where(DatasetVersion.kind == "published")
            )
            held = await personal_of(db, UUID(s.project["id"]), [version])
            handed = await db.scalar(
                select(StudyRecord).where(StudyRecord.object_kind == objects.DATA_HANDOFF)
            )
        (flag,) = [c for c in version.column_names if c.startswith("full_name__")]
        assert held.hidden == {"contact", *NAMED, flag} and not held.unread
        # a column of any version can be settled, whichever version is the latest
        settled = {"columns": [{"column": c, "personal": False} for c in (flag, "age")]}
        put = await client.put(await _columns_url(client, s), json=settled, headers=s.headers)
        assert put.status_code == 200, put.text
        assert MARK not in json.dumps(handed.payload["data"]).lower()


async def test_project_explore_leaves_out_what_nobody_read_and_says_so(
    harness: Harness, monkeypatch
):
    async def model(db, app_state):
        return formulator.Model("http://gateway/v1", "key", "m")

    monkeypatch.setattr(formulator, "model", model)
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, read=False)
        session = await _session(client, s, [version])
        none = (await _ask(client, s, session, "jobs?")).json()["data"]
        assert none["status"] == "error" and not sent
        assert "personal-columns setting" in none["message"] and "job" in none["message"]
        (dataset,) = (await client.get(f"{PROJECTS}/{s.project['id']}/datasets")).json()["data"]
        url = f"{PROJECTS}/{s.project['id']}/datasets/{dataset['id']}/personal-columns"
        said = [{"column": "job", "personal": False}, {"column": "y", "personal": True}]
        put = await client.put(url, json={"columns": said}, headers=s.headers)
        assert put.status_code == 200, put.text
        some = (await _ask(client, s, session, "jobs?")).json()["data"]
        await asyncio.gather(*explanations.running.values(), return_exceptions=True)
    assert some["status"] == "ok" and list(_frame(sent[0]).columns) == ["job"]
    assert "age" in some["message"] and " y" not in some["message"].split(":")[-1]


async def _named(client, s, url=None, **personal: bool):
    said = [{"column": c, "personal": p} for c, p in personal.items()]
    url = url or await _columns_url(client, s)
    put = await client.put(url, json={"columns": said}, headers=s.headers)
    assert put.status_code == 200, put.text


async def _explorer_model(db, app_state):
    return formulator.Model("http://gateway/v1", "key", "m")


async def test_project_explore_reads_the_first_row_as_the_names_whatever_it_looks_like(
    harness: Harness, monkeypatch
):
    monkeypatch.setattr(formulator, "model", _explorer_model)
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    rows = "".join(f"Zqann{i},zqmail{i}@example.com,ok\n" for i in range(30))
    async with harness.client() as client:
        s = await study(harness, client)
        version = await _upload(client, s, content=f"name,email,2019\n{rows}".encode(), read=False)
        await _named(client, s, **{"name": True, "email": True, "2019": False})
        session = await _session(client, s, [version])
        asked = await _ask(client, s, session, "how many?")
        assert asked.status_code == 201, asked.text
        await asyncio.gather(*explanations.running.values(), return_exceptions=True)
        assert list(_frame(sent[0]).columns) == ["2019"]
        assert MARK not in _frame(sent[0]).to_csv().lower()
        # a column the version is not known to have was read by nobody: it is not let through
        monkeypatch.setattr(project_explore, "HEADER", False)
        before = len(sent)
        unknown = (await _ask(client, s, session, "how many?")).json()["data"]
        assert unknown["status"] == "error" and len(sent) == before


async def test_an_answer_of_project_explore_is_not_sent_again_once_its_column_is_left_out(
    harness: Harness, monkeypatch
):
    monkeypatch.setattr(formulator, "model", _explorer_model)
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s = await study(harness, client)
        settings = f"{PROJECTS}/{s.project['id']}/settings/data"
        off = await client.patch(
            settings, json={"version": 0, "values": {"mask": False}}, headers=s.headers
        )
        assert off.status_code == 200, off.text
        session = await _session(client, s, [await _upload(client, s, read=False)])
        first = (await _ask(client, s, session, "jobs?")).json()["data"]
        await asyncio.gather(*explanations.running.values(), return_exceptions=True)
        assert first["status"] == "ok" and "age" in _frame(sent[0])
        on = await client.patch(
            settings, json={"version": 1, "values": {"mask": True}}, headers=s.headers
        )
        assert on.status_code == 200, on.text
        before = len(sent)
        step = _step_url(s, session, first)
        for path in ("insight", "explain"):
            again = await client.post(f"{step}/{path}", json={}, headers=s.headers)
            assert again.status_code == 422, again.text
            assert "not sent to the model again" in again.json()["message"]
        follow = await _ask(client, s, session, "and by age?", first["id"])
        said = follow.json()["message"]
        assert follow.json()["error"]["code"] == "SOURCE_CHANGED"
        assert "personal-columns setting" in said and "age" in said
        assert len(sent) == before


def _step_url(s, session, step) -> str:
    base = f"{PROJECTS}/{s.project['id']}/explore/sessions"
    return f"{base}/{session['id']}/steps/{step['id']}"


async def test_a_follow_up_in_a_thread_leaves_out_an_answer_made_from_a_column_named_since(
    harness: Harness, monkeypatch
):
    monkeypatch.setattr(formulator, "model", _explorer_model)
    sent: list[dict] = []
    said = [{"role": "user", "content": "Zqann is the first"}]
    _explorer(harness, sent, {**REPLY, "rows": [{"city": "Zqhue"}], "dialog": said})
    async with harness.client() as client:
        s, _, base = await _prepared(harness, client)
        made = await client.post(f"{base}/threads", json={}, headers=s.headers)
        url = f"{base}/threads/{made.json()['data']['id']}/ask"

        async def ask(parent=None):
            body = {"question": "q?", **({"parent_step_id": parent} if parent else {})}
            asked = await client.post(url, json=body, headers=s.headers)
            assert asked.status_code == 201, asked.text
            return asked.json()["data"]

        first = await ask()
        await ask(first["id"])
        assert sent[1]["dialog"] == said
        await _named(client, s, city=True)
        left = await ask(first["id"])
        assert MARK not in json.dumps({**sent[2], "table": ""}).lower()
        assert "city" not in _frame(sent[2])
        assert "not sent to the model again" in left["message"]
        await ask(left["id"])  # made without the column: it goes again
        assert sent[3]["dialog"] == said


async def test_a_follow_up_over_stacked_files_keeps_its_context(harness: Harness, monkeypatch):
    monkeypatch.setattr(formulator, "model", _explorer_model)
    sent: list[dict] = []
    _explorer(harness, sent, REPLY)
    async with harness.client() as client:
        s, ws, inputs = await _line(harness, client)
        async with harness.app.state.session_factory() as db:
            ids = [UUID(i["dataset_version_id"]) for i in inputs]
            await record_reading(db, [await db.get(DatasetVersion, i) for i in ids], [])
            await db.commit()
        base = f"{s.base}/{ws['id']}"
        run = await client.post(
            f"{base}/runs", json={"title": "x", "inputs": inputs, "aim": "explore"},
            headers=s.headers,
        )  # fmt: skip
        assert run.status_code == 201, run.text
        await jobs_of(harness.app.state).settle()
        await settle(harness)
        made = await client.post(f"{base}/data/threads", json={}, headers=s.headers)
        url = f"{base}/data/threads/{made.json()['data']['id']}/ask"
        first = await client.post(url, json={"question": "q?"}, headers=s.headers)
        body = {"question": "and?", "parent_step_id": first.json()["data"]["id"]}
        again = await client.post(url, json=body, headers=s.headers)
    assert "source_file" in _frame(sent[0])
    assert sent[1]["dialog"] == REPLY["dialog"] and not again.json()["data"]["message"]


async def test_the_output_of_a_run_over_a_column_named_since_reaches_no_model_again(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client)

        def work(r):
            every = service.columns_read(r, ())
            runs = [
                add_run(r, command=f"python3 {n}.py", image="i", status="ok",
                        version_id=service.latest(r).id, output={"city": f"{mark}{n}"}, columns=c)
                for n, (mark, c) in enumerate([
                    ("Zqhue", None), ("Zqhue", every), ("shown", [c for c in every if c != "city"]),
                ])
            ]  # fmt: skip
            service.propose(
                r, "agent:assistant", kind="clip", columns=["age"], params={"upper": 70},
                reason="old", evidence=[x.id for x in runs],
            )  # fmt: skip
            return [x.id for x in runs]

        ids = await _work(harness, ws, work)
        context = critic_module.WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="data", user_id=None, role="critic",
            model="critic-model", scope=OPEN,
        )  # fmt: skip

        async def critic_reads() -> str:
            return repr(vars(await critic_module._assistant_tool(context, ACTOR).fn()))

        assert "Zqhue0" in await critic_reads()  # nothing is withheld yet
        await _named(client, s, city=True)
        said = await critic_reads()
        assert "Zqhue" not in said and NOT_SENT_AGAIN in said and "shown2" in said
        sess = await agent_session(client, s, ws["id"])
        named = [object_id(i, UUID(ws["id"])) for i in ids]
        await _say(harness, client, s, ws, sess,
                   *(function_call("read_input", {"object_id": n}, call_id=f"r{i}")
                     for i, n in enumerate(named)))  # fmt: skip
        for call in ("r0", "r1"):
            assert MARK not in _received(s, call).lower() and "not sent" in _received(s, call)
        assert "shown2" in _received(s, "r2")
