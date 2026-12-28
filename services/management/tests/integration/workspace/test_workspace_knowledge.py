"""A Workspace keeps its own thresholds: a change is recorded and marks what it made stale."""

import io

import numpy as np
import pandas as pd

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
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

    async def build():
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
        return ws, base

    return s, *await harness.remembered(client, ("checked_visits",), build)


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
