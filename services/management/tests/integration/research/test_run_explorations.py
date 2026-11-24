"""An exploration question reaches the explorer with the exploration rows of the run's table and
none of the others, and no lease is kept in the note it leaves (S2, and the lease never stored)."""

import json
from io import BytesIO

import httpx
import pandas as pd
import pytest
from logos_tables.split import CONFIRMATION, EXPLORATION, split_labels
from sqlalchemy import select

from management.research.models import ExplorationNote
from management.research.pi.context import allowed_actions, outcome_options
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS
from tests.helpers.research import open_pipeline
from tests.helpers.split_seed import FRACTIONS, seed_split, table_csv

ANSWER = {
    "status": "ok",
    "code": "result = df",
    "rows": [{"group": "a", "mean": 1.5}],
    "row_count": 1,
    "columns": ["group", "mean"],
    "chart": {"type": "bar"},
    "refined_goal": {"chart": {"type": "bar"}},
    "df_version": "0.7.0",
}


@pytest.mark.parametrize(("status", "offered"), [("COMPLETED", False), ("ACCEPTED", True)])
async def test_the_pi_is_offered_explore_only_where_the_route_would_accept_it(
    tmp_path, status, offered
):
    async with open_pipeline(tmp_path) as (harness, db, run, stage, _fakes):
        await seed_split(harness, db, run, table_csv(), status)
        harness.app.state.settings.explorer_url = "http://explorer.test"
        _targets, can_explore = await outcome_options(db, harness.app.state, run, stage)
        assert can_explore is offered
        wire = allowed_actions(run, "stage_outcome", stage, can_explore=can_explore)
        assert ("explore" in {a.action for a in wire}) is offered


@pytest.mark.parametrize("explorer", ["answers", "error_echoes_the_lease"])
async def test_only_exploration_rows_reach_the_explorer_and_no_lease_is_kept(tmp_path, explorer):
    async with open_pipeline(tmp_path) as (harness, db, run, _stage, _fakes):
        csv = table_csv()
        sha = await seed_split(harness, db, run, csv)
        harness.app.state.settings.explorer_url = "http://explorer.test"
        sent: list[dict] = []

        def explorer_app(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            sent.append(body)
            if explorer == "answers":
                return httpx.Response(200, json=ANSWER)
            return httpx.Response(
                200, json={"status": "error", "message": f"401 for key {body['lease']}"}
            )

        harness.app.state.explorer_transport = httpx.MockTransport(explorer_app)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            asked = await client.post(
                f"{PROJECTS}/{run.project_id}/runs/{run.id}/explorations",
                json={"question": "mean of y by group"},
                headers=mutation_headers(session["csrf_token"]),
            )
            listed = await client.get(f"{PROJECTS}/{run.project_id}/runs/{run.id}/explorations")
        assert asked.status_code == 200, asked.text
        assert [n["id"] for n in listed.json()["data"]] == [asked.json()["data"]["id"]]

        frame = pd.read_csv(BytesIO(csv))
        labels = split_labels(len(frame), sha, FRACTIONS, None, frame, [])
        # Positive control: the table does hold confirmation rows before anything is filtered.
        assert (labels == CONFIRMATION).sum() > 0
        assert len(frame) > (labels == EXPLORATION).sum()

        (request,) = sent
        sent_ids = {row["row_id"] for row in request["table"]}
        assert len(request["table"]) == int((labels == EXPLORATION).sum())
        assert sent_ids == set(frame["row_id"][labels == EXPLORATION])
        assert sent_ids.isdisjoint(frame["row_id"][labels == CONFIRMATION])

        async with harness.factory() as check:
            notes = (await check.scalars(select(ExplorationNote))).all()
        (note,) = notes
        stored_values = json.dumps(
            {c.name: getattr(note, c.name) for c in ExplorationNote.__table__.columns},
            default=str,
        )
        assert request["lease"] not in stored_values
        assert request["lease"] not in json.dumps(asked.json())
        assert note.status == ("ok" if explorer == "answers" else "error")
