"""The picture story and the handoff of a data Workspace through the API: every chart is an
honest, valid Vega-Lite spec of summaries with three levels of explanation; the chart of the
outcome is refused before the seal and without a prediction, and once open it carries the noise
bar and leaves a look based on the prediction in the Study Record; a column known only after the
outcome is handed on as forbidden in a document valid against its schema; the nine phases are
listed; no body carries a row."""

import io
import json
from uuid import UUID

import jsonschema
import numpy as np
import pandas as pd
from logos_dataset import charts

from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import RAW_VALUE, phases_url, records, study, workspace


def table(n: int = 1200, seed: int = 7) -> bytes:
    """A Bank-shaped table: codes for missing, an end code, columns that drift along the row
    order, a call length that follows the outcome, one row's own value."""
    rng = np.random.default_rng(seed)
    order = np.linspace(0, 1, n)
    job = rng.choice(["admin.", "blue-collar", "technician", "services"], n).astype(object)
    job[rng.choice(n, 24, replace=False)] = "unknown"
    job[7] = RAW_VALUE
    contacted = rng.random(n) < 0.1
    y = rng.random(n) < 0.05 + 0.25 * order + 0.3 * contacted
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": job,
            "marital": rng.choice(["married", "single", "divorced"], n),
            "duration": (rng.gamma(2.0, 120.0, n) + 400 * y).round(0).astype(int),
            "campaign": rng.integers(1, 8, n),
            "pdays": np.where(contacted, rng.integers(0, 27, n), 999),
            "emp_var_rate": (1.4 - 3.0 * order + rng.normal(0, 0.2, n)).round(1),
            "euribor3m": (4.9 - 4.0 * order + rng.normal(0, 0.1, n)).round(3),
            "y": np.where(y, "yes", "no"),
        }
    )
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


async def _job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    state = await client.get(f"{base}/jobs/{answer.json()['data']['id']}")
    job = state.json()["data"]
    assert job["status"] == "finished", job
    return job["result"]


def _specs_are_honest_summaries(specs: list[dict]) -> None:
    for spec in specs:
        assert charts.honesty(spec) == [], spec["title"]
        assert charts.schema_errors(spec) == [], spec["title"]
        values = charts.data_values(spec)
        assert {k for v in values for k in v} <= charts.FIELDS  # no column of a row
        assert len(values) <= charts.MAX_VALUES


async def test_the_story_the_gate_of_the_outcome_and_the_handoff_through_the_api(
    harness: Harness,
):
    bodies: list[str] = []

    def keep(response):
        bodies.append(response.text)
        return response

    async with harness.client() as client:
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

        # before the seal: the chart of the outcome is refused and nothing is recorded
        early = keep(
            await client.post(
                f"{base}/eda/outcome", json={"expected": ["duration"]}, headers=s.headers
            )
        )
        assert early.status_code == 409, early.text
        assert early.json()["error"]["code"] == "NOT_SEALED"
        kinds = {r.object_kind for r in await records(harness, ws["id"])}
        assert not {"data.prediction", "data.look"} & kinds

        story = await _job(
            harness, client, base, keep(await client.post(f"{base}/eda", headers=s.headers))
        )
        bodies.append(json.dumps(story))
        shown = [i for i in story["items"] if i["spec"] is not None]
        assert 8 <= len(shown) <= 12
        assert {x["layer"] for x in story["layers"]} == {
            "structure",
            "columns",
            "quality",
            "relations",
            "outcome",
            "multivariate",
            "time_and_groups",
        }
        for item in [*story["items"], *story["more"]]:
            assert all(item["explanation"][k] for k in ("see", "why", "detail")), item["title"]
            assert item["part"] in ("all", "exploration")
            assert item["spec"] is None or item["n"] > 0  # the gated chart has no spec yet
        assert not any(i["layer"] == "outcome" and i["spec"] for i in story["items"])
        _specs_are_honest_summaries([i["spec"] for i in shown])

        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/seal", json={"method": "tail_by_order", "fraction": 0.2}, headers=s.headers
            ),
        )
        # sealed, but no prediction: the chart is made and says so
        bare = keep(await client.post(f"{base}/eda/outcome", json={}, headers=s.headers))
        assert bare.status_code == 200, bare.text
        assert "no prediction stated before looking" in json.dumps(bare.json()["data"])
        rows = await records(harness, ws["id"])
        predictions_before = [r for r in rows if r.object_kind == "data.prediction"]
        looks_before = [r for r in rows if r.object_kind == "data.look"]

        opened = keep(
            await client.post(
                f"{base}/eda/outcome",
                json={"expected": ["duration"], "note": "longer calls sell more"},
                headers=s.headers,
            )
        )
        assert opened.status_code == 200, opened.text
        view = opened.json()["data"]
        spec = view["item"]["spec"]
        _specs_are_honest_summaries([spec])
        assert any("noise_bar" in v for v in charts.data_values(spec))  # the noise bar is drawn
        assert "exploratory, not tested" in json.dumps(spec)
        assert view["prediction"]["expected"] == ["duration"]

        rows = await records(harness, ws["id"])
        predictions = [r for r in rows if r.object_kind == "data.prediction"][
            len(predictions_before) :
        ]
        looks = [r for r in rows if r.object_kind == "data.look"][len(looks_before) :]
        assert len(predictions) == 1 and len(looks) == 1
        assert predictions[0].object_id in {ref["id"] for ref in looks[0].based_on}

        # the handoff: duration is asked about and answered as known after the call
        asked = keep(await client.get(f"{base}/handoff/questions")).json()["data"]
        assert "duration" in [q["column"] for q in asked]
        answered = keep(
            await client.post(
                f"{base}/handoff/answers",
                json={
                    "column": "duration",
                    "known_before": False,
                    "reason": "the length of a call is known when it ends",
                },
                headers=s.headers,
            )
        )
        assert answered.status_code == 201, answered.text
        refused = await client.post(
            f"{base}/handoff/views",
            json={
                "name": "model",
                "purpose": "predict y",
                "columns": ["age", "duration", "y"],
                "reason": "the deployed model",
            },
            headers=s.headers,
        )
        assert refused.status_code == 409, refused.text
        made_view = keep(
            await client.post(
                f"{base}/handoff/views",
                json={
                    "name": "model",
                    "purpose": "predict y",
                    "columns": ["age", "campaign", "pdays", "y"],
                    "filters": [
                        {"column": "age", "op": "<", "value": 60, "reason": "offer under 60"}
                    ],
                    "reason": "the deployed model",
                },
                headers=s.headers,
            )
        )
        assert made_view.status_code == 201, made_view.text

        document = keep(await client.get(f"{base}/handoff")).json()["data"]
        schema = (await client.get(f"{base}/handoff/schema")).json()["data"]
        jsonschema.validate(document, schema)
        kinds = {c["kind"]: c for c in document["constraints"]}
        assert kinds["forbidden_column"]["columns"] == ["duration"]
        assert kinds["keep_row_order"]["binding"] is True
        assert [v["name"] for v in document["views"]] == ["model"]

        # a class outcome is scored against a baseline before exploring is done: the same call
        # the agent's data_settle_context makes
        await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(ws["id"]),
            lambda r: service.settle_metric(r, "balanced accuracy", "the majority class",
                                            "the rare class matters", "researcher"),
            Actor("user", None),
        )  # fmt: skip
        progress = keep(await client.get(phases_url(base))).json()["data"]
        assert [p["phase"] for p in progress["phases"]] == list(range(9))
        decisions = {p["key"]: p["decision"] for p in progress["phases"]}
        # Charts alone do not complete the statistical exploration and metric decisions.
        assert decisions["explore"] == "open" and decisions["handoff"] != "complete"
        coverage = keep(await client.get(f"{base}/progress")).json()["data"]["coverage"]
        assert coverage["entries"]

    assert all(RAW_VALUE not in body for body in bodies)
    rows = await records(harness, ws["id"])
    kinds = {r.object_kind for r in rows if r.object_kind}
    assert {"data.prediction", "data.look", "data.timinganswer", "data.purposeview"} <= kinds
    assert all(RAW_VALUE not in str(r.payload) for r in rows)
