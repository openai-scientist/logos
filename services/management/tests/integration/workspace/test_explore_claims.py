"""An Explore Workspace on a sealed version reads its exploration rows through the part written at
publication, may open the confirmation part with a reason that is kept, and nominates a finding to
a question Workspace with the looks it took and the FDR correction."""

from __future__ import annotations

import base64
import io
from uuid import UUID

import pandas as pd
import pytest
from logos_design.ceiling import seen
from logos_design.model import DataFacts, Sealed

from management.datasets.models import DatasetVersion
from management.workspace.data.jobs import jobs_of
from management.workspace.design.facts import with_current_exposure
from management.workspace.opened import rows_opened
from management.workspace.question.store import with_openings
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    intake_of,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_explore_workspace import (  # noqa: F401 - the fixture
    DIALOG,
    LocalSandbox,
    _ask,
    _explorer,
    _meanings,
    _pin,
    agent_env,
    clinic_csv,
)
from tests.integration.workspace.test_workspace_data import _job

pytestmark = pytest.mark.usefixtures("agent_env")

EXPLORER = "http://explorer.test"
AGENT = Actor("agent", None, "assistant:test")
ROWS = 300
CONFIRMATION = 60
#: A result with a p value per clinic (made up by the code, as a test of the clinic would print).
P_CODE = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data.parquet')\n"
    "result_df = df.groupby('clinic', as_index=False).agg(n=('clinic', 'size'))\n"
    "result_df['p_value'] = [0.01, 0.04, 0.30][: len(result_df)]\n"
)


async def _published(harness, client, s, method: str, fraction: float, version_id=None):
    """A data Workspace that sealed the clinic rows and published: its version and its handoff."""
    data = await workspace(client, s)
    base = f"{s.base}/{data['id']}/data"
    if version_id is None:
        up = await upload_dataset(
            client, s.session, s.project["id"], content=clinic_csv(), filename="clinic.csv"
        )
        assert up.status_code == 201, up.text
        version_id = await intake_of(client, s, up.json()["data"])
    await open_data(client, s, data, version_id, outcome="no_show", purpose="explore")
    checks = await client.post(
        f"{base}/checks", json={"dataset_version_id": version_id}, headers=s.headers
    )
    await _job(harness, client, base, checks)
    sealed = await client.post(
        f"{base}/seal", json={"method": method, "fraction": fraction}, headers=s.headers
    )
    made = await _job(harness, client, base, sealed)
    assert made["seal"]["confirmation_rows"] == round(ROWS * fraction)
    await jobs_of(harness.app.state).run(harness.app.state, UUID(data["id"]), _meanings, AGENT)
    await verify(harness, client, s, base)
    published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
    assert published.status_code == 201, published.text
    (handoff,) = [r for r in await records(harness, data["id"]) if r.object_kind == "data.handoff"]
    return published.json()["data"], handoff, version_id


async def _sealed_setup(harness: Harness, client):
    """A data Workspace that sealed a fifth of the clinic rows and published, an Explore
    Workspace pinning the version, and a question Workspace."""
    s = await study(harness, client)

    async def build():
        version, handoff, _ = await _published(harness, client, s, "random", 0.2)
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        question = await workspace(client, s, kind="question", name="Hypothesis")
        return explore, pinned, question, version

    explore, pinned, question, version = await harness.remembered(
        client, ("sealed_explore",), build
    )
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    harness.app.state.settings.explorer_url = EXPLORER
    return s, explore, pinned, question, version


def _rows_sent(sent: dict) -> int:
    return len(pd.read_parquet(io.BytesIO(base64.b64decode(sent["table"]))))


async def test_a_sealed_version_is_read_through_its_part_and_each_question_is_a_look(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, _, _, version = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        cell = (await _ask(client, s, explore)).json()["data"]
        async with harness.factory() as db:
            stored = await db.get(DatasetVersion, UUID(version["id"]))
            recorded = stored.source_details["seal_part"]
            # the part file is changed behind the gate: the version is not read
            changed = io.BytesIO()
            pd.DataFrame({"confirmation": [False] * ROWS}).to_parquet(changed, index=False)

            async def chunks():
                yield changed.getvalue()

            await harness.app.state.file_store.delete(recorded["storage_key"])
            await harness.app.state.file_store.put(recorded["storage_key"], chunks())
        broken = await _ask(client, s, explore, question="again")
        looks = [r for r in await records(harness, explore["id"]) if r.kind == "explore.look"]

    assert recorded["rows"] == ROWS and recorded["confirmation_rows"] == CONFIRMATION
    assert stored.source_details["research_contract"]  # the contract still names the sealed part
    assert cell["status"] == "ok", cell
    assert cell["part"] == "exploration" and cell["part_text"]
    assert cell["rows_read"] == ROWS - CONFIRMATION
    assert _rows_sent(sent[0]) == ROWS - CONFIRMATION
    assert cell["chart"]["usermeta"]["logos"]["part"] == "exploration"
    assert [r.payload["cell"] for r in looks][0] == cell["id"]
    assert looks[0].payload["seal_id"] == recorded["seal_id"]
    assert [r.payload["part"] for r in looks] == ["exploration", "all_untraced"]
    # a part that no longer matches its record is not refused: every row is read, and said
    assert broken.status_code == 200, broken.text
    assert broken.json()["data"]["part"] == "all_untraced"
    assert broken.json()["data"]["rows_read"] == ROWS


async def test_the_confirmation_part_opens_only_with_a_reason_and_stays_open(harness: Harness):
    sent: list[dict] = []
    async with harness.client() as client:
        s, explore, pinned, _, _ = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        url = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation"
        short = await client.post(url, json={"reason": "  "}, headers=s.headers)
        reason = "The exploration rows hold too few east clinic visits to see the wait at all."
        opened = await client.post(url, json={"reason": reason}, headers=s.headers)
        again = await client.post(url, json={"reason": reason}, headers=s.headers)
        cell = (await _ask(client, s, explore)).json()["data"]
        kept = [
            r for r in await records(harness, explore["id"])
            if r.kind == "explore.confirmation_opened"
        ]  # fmt: skip

    assert short.status_code == 422 and short.json()["error"]["code"] == "REASON_REQUIRED"
    assert opened.status_code == 201, opened.text
    assert again.status_code == 409 and again.json()["error"]["code"] == "ALREADY_OPENED"
    (record,) = kept
    assert record.payload["reason"] == reason
    assert cell["part"] == "all_opened" and cell["rows_read"] == ROWS
    assert _rows_sent(sent[-1]) == ROWS


async def test_rows_opened_under_one_split_are_seen_under_another(harness: Harness):
    """The clinic table split three ways; only the first split is opened."""
    async with harness.client() as client:
        s = await study(harness, client)
        first, handoff, table = await _published(harness, client, s, "random", 0.2)
        wider, _, _ = await _published(harness, client, s, "random", 0.3, table)
        last, _, _ = await _published(harness, client, s, "tail_by_order", 0.2, table)
        masks, seals = [], []
        for version in (first, wider, last):
            async with harness.factory() as db:
                part = (await db.get(DatasetVersion, UUID(version["id"]))).source_details[
                    "seal_part"
                ]
            file = harness.app.state.file_store.open(part["storage_key"])
            raw = b"".join([chunk async for chunk in file])
            masks.append(pd.read_parquet(io.BytesIO(raw))["confirmation"])
            seals.append(part["seal_id"])
        project = UUID(s.project["id"])
        facts = [
            DataFacts(
                handoff_schema_version="1.3", workspace_id="ws", data_version_id="dv",
                clean_version_id="cv", clean_sha256="a" * 64, rows=ROWS, columns=[],
                outcome="no_show", outcome_kind="binary",
                readiness="confirmation", published=True,
                sealed=Sealed(id=seal, method="random", rows=int(mask.sum())),
            )
            for seal, mask in zip(seals, masks, strict=True)
        ]  # fmt: skip
        async with harness.factory() as db:
            before = [await with_current_exposure(db, project, f) for f in facts]
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        opened = await client.post(
            f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/open-confirmation",
            json={"reason": "Too few east clinic visits to see the wait."}, headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 201, opened.text
        async with harness.factory() as db:
            after = [await with_current_exposure(db, project, f) for f in facts]
            question = [await with_openings(db, project, {"seal": {"id": x}}) for x in seals]
            counts = [await rows_opened(db, project, x) for x in seals]
            unpublished = await rows_opened(db, project, "seal-of-no-version")

    assert [f.sealed.spent for f in before] == [False] * 3
    assert [f.sealed.spent for f in after] == [True] * 3
    # its rows cannot be followed to those opened: they count as seen
    assert unpublished is not None and unpublished.rows is None
    # counted on the parts themselves, row by row
    shared = [int((masks[0] & m).sum()) for m in masks]
    assert shared[1] == 60 and 0 < shared[2] < 60
    assert counts[0].same_split and [c.rows for c in counts[1:]] == shared[1:]
    for fact, asked, n in zip(after[1:], question[1:], shared[1:], strict=True):
        said = f"{n} of these rows were opened under another split of the same data"
        assert asked["seal"]["opened"] == said and said in seen(fact)


async def test_a_nomination_carries_the_looks_and_the_fdr_correction_through_a_link(
    harness: Harness,
):
    sent: list[dict] = []
    p_answer = {
        "status": "ok", "code": P_CODE, "rows": [], "row_count": 0,
        "chart": {"chart_type": "bar", "encodings": {"x": "clinic", "y": "n"}},
        "dialog": DIALOG, "output_variable": "result_df",
        "model_saw": {"calls": 1, "sample_rows": 10, "prompt_chars": 100},
    }  # fmt: skip
    async with harness.client() as client:
        s, explore, _, question, _ = await _sealed_setup(harness, client)
        _explorer(harness, sent)
        first = (await _ask(client, s, explore)).json()["data"]
        await _ask(client, s, explore, question="mean wait again")
        _explorer(harness, sent, answer=p_answer)
        tested = (await _ask(client, s, explore, question="does the clinic matter?")).json()["data"]
        nominated = await client.post(
            f"{s.base}/{explore['id']}/explore/nominations",
            json={"cell_ids": [first["id"], tested["id"]], "target_workspace_id": question["id"],
                  "statement": "The wait differs by clinic.",
                  "message": "A finding to test on the confirmation rows."},
            headers=s.headers,
        )  # fmt: skip
        assert nominated.status_code == 201, nominated.text
        body = nominated.json()["data"]
        projects = s.base[: -len("/workspaces")]
        link = (await client.get(f"{projects}/links/{body['link_id']}")).json()["data"]
        decided = await client.post(
            f"{projects}/links/{body['link_id']}/decision",
            json={"version": 1, "decision": "approve"}, headers=s.headers,
        )  # fmt: skip
        answered = await client.post(
            f"{projects}/links/{body['link_id']}/response", json={"accept": True},
            headers=s.headers,
        )  # fmt: skip
        pins = [r for r in await records(harness, question["id"]) if r.kind == "input.pinned"]

    assert tested["status"] == "ok", tested
    assert body["claim_level"] == "exploratory" and body["confirmation"] == "sealed"
    assert body["looks"] == 3  # every question asked of the sealed content
    one, two = body["cells"]
    assert one["correction"] == {"method": None, "m": 3, "label": "uncorrected"}
    correction = two["correction"]
    assert correction["method"] == "benjamini_hochberg" and correction["m"] == 3
    assert correction["adjusted"] == pytest.approx([0.03, 0.06, 0.30])
    (item,) = link["items"]
    assert item["kind"] == "explore.nomination"
    assert item["preview"]["statement"] == "The wait differs by clinic."
    assert decided.status_code == 200, decided.text
    assert answered.status_code == 200, answered.text
    assert any(r.refs and r.refs[0].get("kind") == "explore.nomination" for r in pins)
