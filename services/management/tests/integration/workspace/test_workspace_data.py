"""A data Workspace through the API: a dataset version of the project is checked, sealed,
cleaned by reviewed steps and verified; every object is a Study Record chained into the audit
log, a person outside the project is refused, and no route returns a row of data."""

import io
import re
from uuid import UUID

import numpy as np
import pandas as pd
from sqlalchemy import select

from management.audit.chain import verify_chain
from management.workspace.data.jobs import jobs_of
from management.workspace.models import StudyRecord
from management.workspace.record import _sha256, record_content
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.integration.workspace.helpers import RAW_VALUE, records, study, workspace

LABEL = re.compile(r"^Sạch v(\d+) theo bộ kiểm tra ([\d.]+), còn (\d+) giới hạn")


def table(n: int = 400, seed: int = 3) -> bytes:
    rng = np.random.default_rng(seed)
    contacted = rng.random(n) < 0.15
    city = rng.choice(["hanoi", "hue", "danang"], n).astype(object)
    city[rng.choice(n, 12, replace=False)] = "unknown"
    city[7] = RAW_VALUE  # one row's own value: it must never leave a route
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "city": city,
            "income": rng.gamma(2.0, 900.0, n).round(0).astype(int),
            "pdays": np.where(contacted, rng.integers(0, 27, n), 999),
            "y": np.where(rng.random(n) < 0.2 + 0.3 * contacted, "yes", "no"),
        }
    )
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def _job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    queued = answer.json()["data"]
    assert queued["status"] == "queued"
    await jobs_of(harness.app.state).settle()
    state = await client.get(f"{base}/jobs/{queued['id']}")
    assert state.status_code == 200, state.text
    job = state.json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


async def test_a_dataset_version_is_checked_sealed_cleaned_and_verified_on_the_record(
    harness: Harness,
):
    bodies: list[str] = []
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        assert uploaded.status_code == 201, uploaded.text
        version_id = uploaded.json()["data"]["latest_version"]["id"]

        def keep(response):
            bodies.append(response.text)
            return response

        checked = await _job(
            harness,
            client,
            base,
            keep(
                await client.post(
                    f"{base}/checks",
                    json={"dataset_version_id": version_id, "outcome": "y", "positive": "yes"},
                    headers=s.headers,
                )
            ),
        )
        assert checked["seal"] is None and checked["findings"] > 0
        sealed = await _job(
            harness,
            client,
            base,
            keep(
                await client.post(
                    f"{base}/seal",
                    json={"method": "tail_by_order", "fraction": 0.2},
                    headers=s.headers,
                )
            ),
        )
        assert sealed["seal"]["confirmation_rows"] == 80

        found = keep(await client.get(f"{base}/findings")).json()["data"]
        end_code = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        proposed = keep(
            await client.post(
                f"{base}/steps",
                json={
                    "kind": "to_missing",
                    "columns": ["pdays"],
                    "params": {"values": [999], "reason": "not_applicable"},
                    "findings": [end_code["id"]],
                    "reason": "999 is no number of days",
                },
                headers=s.headers,
            )
        )
        assert proposed.status_code == 201, proposed.text
        step = proposed.json()["data"]
        seen = await _job(
            harness,
            client,
            base,
            keep(await client.post(f"{base}/steps/{step['id']}/preview", headers=s.headers)),
        )
        assert seen["cells_changed"] > 0 and seen["locality"]["local"] is True
        approved = keep(
            await client.post(
                f"{base}/steps/{step['id']}/approve",
                json={"reason": "the codebook says 999 is never contacted"},
                headers=s.headers,
            )
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["step"]["state"] == "approved"

        verify = f"{base}/verify"
        result = await _job(
            harness, client, base, keep(await client.post(verify, json={}, headers=s.headers))
        )
        rerun = next(c for c in result["conditions"] if c["name"] == "rerun")
        for new in rerun["new_unhandled"]:  # layer 2 shows what layer 1 hid: each one is read
            classified = keep(
                await client.post(
                    f"{base}/findings/{new['id']}/classification",
                    json={"status": "signal", "reason": "a consequence of the recipe, kept"},
                    headers=s.headers,
                )
            )
            assert classified.status_code == 200, classified.text
        result = await _job(
            harness, client, base, keep(await client.post(verify, json={}, headers=s.headers))
        )
        assert result["clean"], result["label"]
        assert LABEL.match(result["label"])
        card = keep(await client.get(f"{base}/coverage")).json()["data"]
        assert {e["state"] for e in card["entries"]} <= {"checked", "not_applicable", "unchecked"}
        keep(await client.get(f"{base}/versions"))
        keep(await client.get(f"{base}/steps"))

    assert all(RAW_VALUE not in body for body in bodies)
    rows = await records(harness, ws["id"])
    kinds = {r.object_kind for r in rows if r.object_kind}
    assert {"data.datasetversion", "data.seal", "data.finding", "data.step"} <= kinds
    assert {"data.cleanversion", "data.verification"} <= kinds
    assert any(r.kind == "seal.decided" for r in rows)
    # the step keeps one object: proposed, then approved, with what it is based on
    life = [r for r in rows if r.object_kind == "data.step"]
    assert [r.status for r in life] == ["proposed", "approved"]
    assert len({r.object_id for r in life}) == 1
    assert any(ref["kind"] == "data.finding" for ref in life[0].based_on)
    assert {"job.queued", "job.finished"} <= {r.kind for r in rows}
    assert all(RAW_VALUE not in str(r.payload) for r in rows)
    async with harness.factory() as db:
        report = await verify_chain(db, key=None)
        chained = await db.scalars(
            select(StudyRecord).where(StudyRecord.workspace_id == UUID(ws["id"]))
        )
        for row in chained:
            assert row.record_sha256 == _sha256(record_content(row))
    assert report.intact


async def test_an_outsider_is_refused_and_a_step_on_the_outcome_is_refused_with_its_reason(
    harness: Harness,
):
    async with harness.client() as client, harness.client() as outsider:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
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
        chosen = await client.post(
            f"{base}/steps",
            json={
                "kind": "to_missing",
                "columns": ["income"],
                "params": {"values": [0], "reason": "not_applicable"},
                "derived_from": ["y"],
                "reason": "the incomes of those who said no",
            },
            headers=s.headers,
        )
        assert chosen.status_code == 422, chosen.text
        assert chosen.json()["error"]["code"] == "STEP_REFUSED"

        other = await login(harness, outsider, uid="outsider", email="outsider@example.com")
        read = await outsider.get(f"{base}/findings")
        wrote = await outsider.post(
            f"{base}/checks",
            json={"dataset_version_id": version_id},
            headers=mutation_headers(other["csrf_token"]),
        )
        question = await workspace(client, s, kind="question", name="Câu hỏi")
        wrong_kind = await client.get(f"{s.base}/{question['id']}/data/findings")
    assert read.status_code in (403, 404)
    assert wrote.status_code in (403, 404)
    assert wrong_kind.status_code == 409


def test_every_tool_of_a_data_workspace_states_its_labels_and_a_vietnamese_title():
    from types import SimpleNamespace
    from uuid import uuid4

    from management.workspace.data.tools import data_toolkit
    from management.workspace.turns import DEFAULT_TOOLKITS

    assert DEFAULT_TOOLKITS["data"] is data_toolkit
    context = SimpleNamespace(
        app_state=None, workspace_id=uuid4(), user_id=uuid4(), role="assistant", model="m"
    )
    tools = {t.name: t for t in data_toolkit(context)}
    for spec in tools.values():
        assert spec.labels.decision is not None and spec.labels.reads_outcome is not None
        assert spec.title and spec.title[0].isupper(), spec.name
    assert tools["data_approve_step"].labels.decision is True
    assert tools["data_approve_step"].labels.changes_data == "value"
    assert tools["data_label_issues"].labels.reads_outcome is True
    assert tools["data_seal"].labels.decision is True


async def test_the_agent_reads_the_findings_as_counts_through_its_tools(harness: Harness):
    from agents.testing import assistant_message, function_call

    from tests.integration.workspace.helpers import agent_session, turn

    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("data_findings", {}, call_id="f1")],
                [function_call("data_coverage", {}, call_id="c1")],
                [assistant_message("đã đọc")],
            ],
        )
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version_id = uploaded.json()["data"]["latest_version"]["id"]
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
            ),
        )
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

    rows = await records(harness, ws["id"])
    finished = {r.payload["call_id"]: r.payload for r in rows if r.kind == "tool.finished"}
    assert finished["f1"]["status"] == "ran", finished["f1"]
    assert finished["c1"]["status"] == "ran", finished["c1"]
    assert any(ref["kind"] == "data.finding" for ref in finished["f1"]["refs"])
    assert all(RAW_VALUE not in str(r.payload) for r in rows)
    assert all(RAW_VALUE not in str(event) for event in s.tee.sent)


async def _checked(harness, client, s) -> tuple[dict, str]:
    """A data Workspace whose dataset version went through the checks: it and its data base."""
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="bank.csv"
    )
    version_id = uploaded.json()["data"]["latest_version"]["id"]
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
    return ws, base


async def test_a_step_the_agent_approves_names_the_person_who_said_yes(harness: Harness):
    from agents.testing import assistant_message, function_call

    from tests.integration.workspace.helpers import agent_session, settle, turn

    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        ws, base = await _checked(harness, client, s)
        proposed = await client.post(
            f"{base}/steps",
            json={
                "kind": "to_missing",
                "columns": ["pdays"],
                "params": {"values": [999], "reason": "not_applicable"},
                "reason": "999 is no number of days",
            },
            headers=s.headers,
        )
        assert proposed.status_code == 201, proposed.text
        step_id = proposed.json()["data"]["id"]
        s.model.extend(
            [
                [function_call("data_approve_step", {"step_id": step_id}, call_id="a1")],
                [assistant_message("đã duyệt")],
            ]
        )
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "a1", "approve": True}]},
            headers=s.headers,
        )
        assert decided.status_code == 202, decided.text
        await settle(harness)
        steps = (await client.get(f"{base}/steps")).json()["data"]
    (approved,) = [x for x in steps if x["state"] == "approved"]
    assert approved["reviewer"] == s.session["user"]["id"]


async def test_reading_the_coverage_card_writes_nothing_to_the_record(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws, base = await _checked(harness, client, s)
        before = await records(harness, ws["id"])
        read = await client.get(f"{base}/coverage")
        assert read.status_code == 200, read.text
        after = await records(harness, ws["id"])
    card = read.json()["data"]
    assert {e["state"] for e in card["entries"]} <= {"checked", "not_applicable", "unchecked"}
    assert [r.id for r in after] == [r.id for r in before]


async def test_the_coverage_card_that_is_only_read_has_no_id(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        _, base = await _checked(harness, client, s)
        read = await client.get(f"{base}/coverage")
    assert read.status_code == 200, read.text
    # the card is not in the record: an id would point at nothing
    assert read.json()["data"].get("id") is None
