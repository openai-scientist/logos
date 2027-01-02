"""A data Workspace through the API: a dataset version of the project is checked, sealed,
cleaned by reviewed steps and verified; every object is a Study Record chained into the audit
log, a person outside the project is refused, and no route returns a row of data."""

import io
import re

import numpy as np
import pandas as pd

from management.workspace.data.jobs import jobs_of
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    add_step,
    approve_step,
    intake_of,
    open_data,
    records,
    study,
    workspace,
)

LABEL = re.compile(r"^Clean v(\d+) by checks ([\d.]+), (\d+) limitations left")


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
        version_id = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, ws, version_id, outcome="y")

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
            await add_step(
                harness, client, s, ws,
                kind="to_missing", columns=["pdays"],
                params={"values": [999], "reason": "not_applicable"},
                findings=[end_code["id"]], reason="999 is no number of days",
            )
        )  # fmt: skip
        assert proposed.status_code == 201, proposed.text
        step = proposed.json()["data"]["steps"][-1]
        seen = await _job(
            harness,
            client,
            base,
            keep(await client.post(f"{base}/steps/{step['id']}/preview", headers=s.headers)),
        )
        assert seen["cells_changed"] > 0 and seen["locality"]["local"] is True
        approved = keep(
            await approve_step(
                harness, client, s, ws, step["id"], "the codebook says 999 is never contacted"
            )
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["steps"][-1]["state"] == "approved"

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
        assert card.get("id") is None  # a read: the card is not in the record
        assert {e["state"] for e in card["entries"]} <= {"checked", "not_applicable", "unchecked"}
        keep(await client.get(f"{base}/versions"))
        keep(await client.get(f"{base}/steps"))
        # every phase gives what it ran and gathered, not only whether it is done
        package = keep(await client.get(f"{s.base}/{ws['id']}/results")).json()["data"]
        phases = {p["key"]: p for p in package["phases"]}
        parts = {k: {x["key"]: x["data"] for x in p["parts"]} for k, p in phases.items()}
        assert parts["intake"]["seal"]["confirmation_rows"] == 80
        names = {c["name"]: c for c in parts["survey"]["columns"]}
        assert names["y"] == {"name": "y", "outcome": True} and names["pdays"]["n"] == 400
        assert parts["survey"]["checks"] and parts["survey"]["soundness_charts"]
        assert any(f["id"] == end_code["id"] for f in parts["diagnose"]["findings"])
        looks = {f["check"]: f["analysis"] for f in parts["diagnose"]["findings"]}
        assert looks[end_code["check"]] == "ida"
        assert {c["analysis"] for c in parts["survey"]["checks"]} == {"ida"}  # none opened yet
        assert [x["state"] for x in parts["treat"]["recipe"]] == ["approved"]
        assert parts["treat"]["before_after"]
        assert all(c["explanation"] and c["spec"] for c in parts["explore"]["gallery"])
        assert parts["verify"]["verification"]["clean"]
        assert parts["handoff"]["readiness"]["levels"] and package["kept"] == []
        # and what it adds up to, for someone who reads nothing else
        first, overview = package["first_screen"], package["overview"]
        assert "400 rows" in first["what_it_is"] and 1 <= len(first["most_important"]) <= 5
        assert [j["phase"] for j in overview["journey"]][0] == "choose"
        assert all(x["rows"] or x["empty"] for x in overview["analyses"])
        url = f"{s.base}/{ws['id']}/results"
        # a reader never changes what the next one, or a file made after, is given
        assert (await client.get(url)).json()["data"]["first_screen"] == first
        printed = (await client.get(f"{url}/files/overview.md")).text
        assert "## First screen" in printed and "**What it is**" in printed
        assert first["what_it_is"] in (await client.get(f"{url}/files/report.md")).text
        detail = keep(await client.get(f"{url}/analyses/pair:pdays:city"))
        assert detail.json()["data"]["columns"] == ["pdays", "city"]
        assert (await client.get(f"{url}/analyses/nothing")).status_code == 404
        # kept for good, then read back as it was, while later versions are added
        for version in (1, 2):
            made = await client.post(f"{url}/keep", headers=s.headers)
            assert made.json()["data"]["versions"][0]["version"] == version, made.text
        old = (await client.get(f"{url}?version=1")).json()["data"]
        assert old["overview"]["takeaways"] == overview["takeaways"]
        for item in overview["take_away"]:
            got = await client.get(f"{url}/files/{item['name']}")
            assert got.status_code == 200 and got.content, item["name"]
            if item["name"] == "clean.csv":
                assert pd.read_csv(io.BytesIO(got.content))["kept_aside"].sum() == 80

    assert all(RAW_VALUE not in body for body in bodies)
    rows = await records(harness, ws["id"])
    kinds = {r.object_kind for r in rows if r.object_kind}
    assert {"data.datasetversion", "data.seal", "data.finding", "recipe"} <= kinds
    assert {"data.cleanversion", "data.verification"} <= kinds
    assert any(r.kind == "seal.decided" for r in rows)
    # the step lives in the Working Revision: proposed, then approved, with its findings
    life = [r for r in rows if r.object_kind == "recipe" and r.kind == "object.committed"]
    states = [[x["state"] for x in r.payload["data"]["steps"]] for r in life]
    assert states == [[], ["proposed"], ["approved"]]
    assert len({r.object_id for r in life}) == 1
    assert life[-1].payload["data"]["steps"][0]["findings"] == [end_code["id"]]
    assert {"job.queued", "job.finished"} <= {r.kind for r in rows}
    assert all(RAW_VALUE not in str(r.payload) for r in rows)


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
        version_id = await intake_of(client, s, uploaded.json()["data"])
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
        chosen = await add_step(
            harness, client, s, ws,
            kind="to_missing", columns=["income"],
            params={"values": [0], "reason": "not_applicable"},
            derived_from=["y"], reason="the incomes of those who said no",
        )  # fmt: skip
        assert chosen.status_code == 422, chosen.text
        assert chosen.json()["error"]["code"] == "STEP_REFUSED"

        other = await login(harness, outsider, uid="outsider", email="outsider@example.com")
        refused = {
            path: await outsider.get(f"{base}/{path}")
            for path in ("findings", "findings?source=rejected", "dictionary", "runs/run-x~0")
        }
        for path, body in (
            ("checks", {"dataset_version_id": version_id}),
            ("findings/finding-x/restore", {"reason": "x"}),
        ):
            refused[path] = await outsider.post(
                f"{base}/{path}", json=body, headers=mutation_headers(other["csrf_token"])
            )
        question = await workspace(client, s, kind="question", name="Questions")
        wrong_kind = await client.get(f"{s.base}/{question['id']}/data/findings")
    for path, answer in refused.items():
        assert answer.status_code in (403, 404), (path, answer.text)
    assert wrong_kind.status_code == 409
