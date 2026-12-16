"""Knowledge out of the code, in a data Workspace: the assistant and the critic read the index of
the Skills and ``read_skill`` (none with ``LOGOS_AGENT_SKILLS=off``), the Workspace keeps its own
thresholds (a change needs its reason, is in the Study Record, marks what it made stale, and keeps
the integrity bounds), the coverage card carries the unit of observation and the missing
mechanism with their readings, and the context of the data rests on evidence, is settled without
an answer, goes stale for what rested on it when the researcher corrects it, and is in the brief.
A catalogue's description is a document that can be quoted."""

import io
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pandas as pd
import pytest
from logos_agent import READ_SKILL
from logos_agent.events import Role

from management.workspace import objects
from management.workspace.data import critic, fetch, service
from management.workspace.data.brief import brief
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import Actor, object_id, study_reads
from management.workspace.turns import make_runtime
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    make_object,
    records,
    study,
    workspace,
)


def table(n_people: int = 60, visits: int = 4, seed: int = 4) -> bytes:
    rng = np.random.default_rng(seed)
    person = np.repeat(np.arange(n_people), visits)
    age = np.repeat(rng.integers(20, 80, n_people), visits)
    sex = np.repeat(rng.choice(["f", "m"], n_people), visits)
    level = np.repeat(rng.normal(0, 3, n_people), visits) + rng.normal(0, 1, len(person))
    income = rng.gamma(2.0, 900.0, len(person)).round(0)
    income[(level > 1) & (rng.random(len(person)) < 0.7)] = np.nan  # empty where level is high
    frame = pd.DataFrame(
        {"person": person, "age": age, "sex": sex, "level": level.round(2), "income": income}
    )
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def _checked(harness, client):
    s = await study(harness, client)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=table(), filename="visits.csv"
    )
    assert uploaded.status_code == 201, uploaded.text
    version_id = uploaded.json()["data"]["latest_version"]["id"]
    answer = await client.post(
        f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
    )
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    return s, ws, base


async def _core(harness, ws, work):
    actor = Actor("agent", None, "assistant:test")
    return await jobs_of(harness.app.state).run(harness.app.state, UUID(ws["id"]), work, actor)


async def test_the_assistant_and_the_critic_read_the_index_of_the_skills(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        async with study_reads(harness.app.state) as db:
            ws_row = await db.get(Workspace, UUID(ws["id"]))
            row = await db.get(AgentSession, UUID(sess["id"]))
        runtime = await make_runtime(harness.app.state, ws_row, row, row.created_by)
        assert "## Skills" in runtime.instructions
        assert "- codes-and-zeros:" in runtime.instructions
        assert READ_SKILL in runtime.specs

        context = SimpleNamespace(app_state=harness.app.state, workspace_id=ws_row.id)
        box = SimpleNamespace(available=False)
        platform = await critic._platform_skills(
            harness.app.state, ws_row.id, Actor("agent", None, "critic:test")
        )
        judge = critic._runtime(
            s.model, context, [], "Review.", box, blind=True, settings=None, skills=platform
        )
        assert judge.role == Role.CRITIC
        assert "- missing-mechanisms:" in judge.instructions and READ_SKILL in judge.specs

        listed = (await client.get(f"{s.base}/{ws['id']}/data/skills")).json()["data"]
        assert "dataset-context" in {x["name"] for x in listed}
        assert len(listed) == 11 and all(x["when"] for x in listed)

        harness.app.state.workspace_skills = False  # the ablation of the value bench
        bare = await make_runtime(harness.app.state, ws_row, row, row.created_by)
        assert "## Skills" not in bare.instructions and READ_SKILL not in bare.specs
        assert (await client.get(f"{s.base}/{ws['id']}/data/skills")).json()["data"] == []


async def test_a_change_of_a_threshold_is_recorded_and_marks_what_it_made_stale(harness: Harness):
    async with harness.client() as client:
        s, ws, base = await _checked(harness, client)
        read = (await client.get(f"{base}/params")).json()["data"]
        assert read["params"]["min_cell"] == 5 and read["changes"] == []
        assert read["integrity"]["min_cell"] == {"side": "min", "limit": 5}

        below = await client.post(
            f"{base}/params",
            json={"field": "min_cell", "value": 3, "reason": "show small cells"},
            headers=s.headers,
        )
        assert below.status_code == 409 and "integrity rule" in below.text
        silent = await client.post(
            f"{base}/params", json={"field": "min_cell", "value": 10}, headers=s.headers
        )
        assert silent.status_code == 422

        changed = await client.post(
            f"{base}/params",
            json={"field": "min_cell", "value": 10, "reason": "few people: wider cells"},
            headers=s.headers,
        )
        assert changed.status_code == 200, changed.text
        made = changed.json()["data"]
        assert made["change"]["old"] == 5 and made["change"]["new"] == 10
        assert made["stale"] > 0

        rows = await records(harness, ws["id"])
        (written,) = [r for r in rows if r.object_kind == "data.paramschange"]
        assert written.payload["data"]["reason"] == "few people: wider cells"
        assert written.actor_user_id is not None and written.created_at is not None
        stale = [r for r in rows if r.kind == "object.stale"]
        assert stale and all(r.payload["by"]["kind"] == "data.paramschange" for r in stale)
        assert any(r.object_kind == "data.finding" for r in stale)

        after = (await client.get(f"{base}/params")).json()["data"]
        assert after["params"]["min_cell"] == 10 and len(after["changes"]) == 1


async def test_the_coverage_card_holds_the_unit_and_the_missing_mechanism(harness: Harness):
    async with harness.client() as client:
        _, _, base = await _checked(harness, client)
        card = (await client.get(f"{base}/coverage")).json()["data"]
        entries = {e["kind"]: e for e in card["entries"]}
        units = entries["repeated_units"]
        assert units["skill"] == "unit-of-observation"
        (unit,) = [f for f in units["findings"] if f["kind"] == "unit_candidate"]
        assert unit["columns"] == ["person"] and unit["status"] == "unknown"
        assert len(unit["readings"]) == 2 and unit["skill"] == "unit-of-observation"
        missing = entries["missing"]
        assert missing["skill"] == "missing-mechanisms"
        assert missing["findings"], missing  # the mask of income follows level
        assert all(f["readings"] and f["skill"] for f in missing["findings"])


async def test_the_context_rests_on_evidence_goes_stale_when_corrected_and_is_briefed(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base = await _checked(harness, client)
        with pytest.raises(KNOWN, match="evidence"):
            await _core(
                harness, ws,
                lambda r: service.settle_data_context(
                    r, "agent:assistant", domain="clinic visits", certainty="settled",
                    evidence=[],
                ),
            )  # fmt: skip
        settled = await _core(
            harness, ws,
            lambda r: service.settle_data_context(
                r, "agent:assistant", domain="visits of people to a clinic",
                certainty="uncertain", evidence=[{"ref": "column:person"}, {"ref": "column:age"}],
                datasheet={"unit_of_observation": "one visit of one person"},
                unknowns=[{"what": "which clinic", "implication": "no site comparison"}],
            ),
        )  # fmt: skip
        first = settled["context"]
        assert first["certainty"] == "uncertain" and settled["replaced"] is None
        assert first["datasheet"]["creator"] == "unknown"

        old = objects.ref("data.datacontext", object_id(first["id"], UUID(ws["id"])), 1)
        built = await make_object(harness, ws["id"], "data.note", based_on=[old])

        given = await brief(harness.app.state, UUID(ws["id"]), Actor("agent", None, "critic:x"))
        assert given["context"]["domain"] == "visits of people to a clinic"
        assert given["context"]["certainty"] == "uncertain"

        corrected = await client.post(
            f"{base}/context",
            json={"reason": "It is a gym, not a clinic.", "domain": "visits to a gym"},
            headers=s.headers,
        )
        assert corrected.status_code == 200, corrected.text
        fixed = corrected.json()["data"]
        assert fixed["domain"] == "visits to a gym" and fixed["based_on"] == [first["id"]]
        assert (await client.get(f"{base}/context")).json()["data"]["id"] == fixed["id"]

        rows = await records(harness, ws["id"])
        stale = [r for r in rows if r.kind == "object.stale" and r.object_id == built["id"]]
        assert stale and stale[0].payload["by"]["kind"] == "data.datacontext"


def test_an_openml_description_becomes_text_to_keep_as_a_document(monkeypatch):
    import openml

    def get_dataset(dataset_id, **kwargs):
        return SimpleNamespace(
            dataset_id=int(dataset_id), name="bank", version=1, licence="CC0",
            default_target_attribute="y", url="https://www.openml.org/data/v1/download/7/bank.arff",
            creator="A bank",
            description="Phone calls of a bank to its clients.", citation=None,
        )  # fmt: skip

    monkeypatch.setattr(openml.datasets, "get_dataset", get_dataset)
    found, text = fetch.openml_described("61")
    assert found.key == "openml:61"
    assert "Phone calls of a bank to its clients." in text and "Creator: A bank" in text
