"""The read routes of what a student hands over: cards, the comparison of two revisions, the
handoff with its Methods, the notebook (run here to its published hash) and the instructor's
zip."""

import hashlib
import io
import json
import zipfile

from sqlalchemy import select

from management.datasets.models import DatasetVersion
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import RAW_VALUE, records, study
from tests.integration.workspace.test_dataset_lifecycle import (
    _approve,
    _intake,
    _job,
    _opened,
    _published,
    _step,
    _upload,
    bank,
)


async def _get(client, s, ws: dict, path: str):
    answer = await client.get(f"{s.base}/{ws['id']}/data/{path}")
    assert answer.status_code == 200, answer.text
    assert RAW_VALUE.encode() not in answer.content
    return answer


def _run_notebook(made: dict, folder, raw: bytes, monkeypatch) -> dict:
    (folder / "data.csv").write_bytes(raw)
    monkeypatch.chdir(folder)
    names: dict = {}
    for cell in made["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)  # noqa: S102 - the notebook under test
    return names


async def _known_ids(harness: Harness, ws: dict) -> set[str]:
    rows = await records(harness, ws["id"])
    async with harness.factory() as db:
        versions = await db.scalars(select(DatasetVersion.id))
        return {
            *(r.object_id for r in rows if r.object_id),
            *(str(r.id) for r in rows),
            *(str(v) for v in versions),
        }


async def test_the_deliverables_of_a_published_revision(harness: Harness, tmp_path, monkeypatch):
    raw = bank()
    async with harness.client() as client:
        s = await study(harness, client)
        dataset = await _upload(client, s, raw, "Bank")
        intake = await _intake(client, s, dataset)
        ws = await _opened(client, s, intake["id"], outcome="y")
        await _job(
            harness, client, s, ws, "checks",
            {"dataset_version_id": intake["id"], "outcome": "y", "positive": "yes"},
        )  # fmt: skip
        two = await _step(
            client, s, ws, 1, kind="to_missing", columns=["city"],
            params={"values": ["hue"], "reason": "unknown"},
        )  # fmt: skip
        three = await _approve(client, s, ws, two)
        published = await _published(harness, client, s, ws, three["number"])
        proposed = await client.post(
            f"{s.base}/{ws['id']}/data/revisions/{three['number']}/steps",
            json={"kind": "clip", "columns": ["age"], "params": {"upper": 70}, "reason": "why"},
            headers=s.headers,
        )
        assert proposed.status_code == 201, proposed.text

        made = (await _get(client, s, ws, "cards")).json()["data"]
        assert made["findings"] and all(
            f["explanation"]["short"] and f["explanation"]["technical"]["sources"]
            for f in made["findings"]
        )
        assert not any(f["kind"] == "outcome_association" for f in made["findings"])
        # one card per step of the Working Revision, the only store of steps
        assert {p["source"] for p in made["proposals"]} == {"working_revision"}
        by_kind = {p["what"]["kind"]: p for p in made["proposals"]}
        assert by_kind["to_missing"]["impact"]["cells_changed"] > 0
        assert by_kind["clip"]["state"] == "proposed"
        for card in made["proposals"]:
            for key in ("impact", "risk", "alternatives", "question_effect"):
                assert card[key] is not None or card["missing"][key]

        compared = (await _get(client, s, ws, "revisions/1/compare/3")).json()["data"]
        assert [x["kind"] for x in compared["what"]["added"]] == ["to_missing"]
        assert compared["what"]["cells_by_column"]["city"] > 0
        assert compared["why"][0]["reason"] == "the codebook says so"
        assert (
            compared["who"][0]["review_reason"] == "checked" and compared["who"][0]["approved_at"]
        )
        assert "y" not in compared["impact"]["columns"]

        handed = (await _get(client, s, ws, "revisions/3/explained-handoff")).json()["data"]
        assert handed["handoff"]["schema_version"] and handed["handoff_missing"] is None
        known = await _known_ids(harness, ws)
        assert handed["methods"]
        for sentence in handed["methods"]:
            assert sentence["refs"], sentence
            assert {r["id"] for r in sentence["refs"]} <= known, sentence
        assert len(handed["defence_questions"]) == 7

        notebook = (await _get(client, s, ws, "revisions/3/notebook")).json()
        names = _run_notebook(notebook, tmp_path, raw, monkeypatch)
        assert names["result"] == published["output_sha256"]
        assert hashlib.sha256(raw).hexdigest() in json.dumps(notebook)
        assert "uploaded" in json.dumps(notebook)

        pack = await _get(client, s, ws, "revisions/3/review-pack")
        with zipfile.ZipFile(io.BytesIO(pack.content)) as z:
            assert {"notebook.ipynb", "handoff.json", "methods.md", "looks.json"} <= set(
                z.namelist()
            )
            assert json.loads(z.read("looks.json"))  # the checks read the outcome

        # a second line of work from the published version rebuilds through both recipes
        next_ws = await _opened(client, s, published["id"], name="Second")
        step = await _step(
            client, s, next_ws, 1, kind="clip", columns=["age"], params={"upper": 60}
        )
        notebook = (await _get(client, s, next_ws, f"revisions/{step['number']}/notebook")).json()
        names = _run_notebook(notebook, tmp_path, raw, monkeypatch)
        assert names["result"] == step["output_sha256"]
        bare = (await _get(client, s, next_ws, "cards")).json()["data"]
        assert bare["missing"] and [p["source"] for p in bare["proposals"]] == ["working_revision"]
        handed = (
            await _get(client, s, next_ws, f"revisions/{step['number']}/explained-handoff")
        ).json()["data"]
        assert handed["handoff"] is None and handed["handoff_missing"]

        missing = await client.get(f"{s.base}/{ws['id']}/data/revisions/99/notebook")
        assert missing.status_code == 404
