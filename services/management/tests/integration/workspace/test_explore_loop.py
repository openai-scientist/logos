"""An Explore Workspace and the data Workspace work in a loop: a data issue goes back with the
evidence LOGOS measured, an open issue follows the cells it reaches, and a newer version runs the
cells again without the model, each saying what changed."""

from __future__ import annotations

from uuid import UUID

import pytest

from management.datasets.models import DatasetClassification
from management.workspace import objects
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    add_step,
    approve_step,
    intake_of,
    latest_revision,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_explore_workspace import (  # noqa: F401 - the fixture
    CODE,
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
#: Rows whose wait is the code -1, published as text: every tenth row from the fourth.
CODED = 30
#: Code that reads the wait and never handles -1.
UNHANDLED = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data.parquet')\n"
    "df['minutes_waited'] = pd.to_numeric(df['minutes_waited'])\n"
    "result_df = df.groupby('clinic', as_index=False).agg(\n"
    "    mean_wait=('minutes_waited', 'mean'), n=('minutes_waited', 'size'))\n"
)


def _answer(code: str) -> dict:
    return {
        "status": "ok",
        "code": code,
        "rows": [],
        "row_count": 0,
        "chart": {"chart_type": "bar", "encodings": {"x": "clinic", "y": "mean_wait"}},
        "dialog": DIALOG,
        "output_variable": "result_df",
        "model_saw": {"calls": 1, "sample_rows": 10, "prompt_chars": 100},
    }


async def _setup(harness: Harness, client):
    """A data Workspace that published the clinic data, and an Explore Workspace pinning it."""
    s = await study(harness, client)

    async def build():
        data = await workspace(client, s)
        base = f"{s.base}/{data['id']}/data"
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
        await jobs_of(harness.app.state).run(harness.app.state, UUID(data["id"]), _meanings, AGENT)
        await verify(harness, client, s, base)
        published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
        assert published.status_code == 201, published.text
        (handoff,) = [
            r for r in await records(harness, data["id"]) if r.object_kind == "data.handoff"
        ]
        explore = await workspace(client, s, kind="explore", name="Explore")
        pinned = await _pin(client, s, explore, handoff.object_id)
        return data, explore, pinned, published.json()["data"]

    data, explore, pinned, version = await harness.remembered(client, ("published_explore",), build)
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    harness.app.state.settings.explorer_url = EXPLORER
    return s, data, explore, pinned, version


async def _publish_without_code(harness: Harness, client, s, data: dict) -> None:
    """The data Workspace leaves the -1 waits empty and publishes the next version."""
    made = await add_step(
        harness, client, s, data, kind="to_missing", columns=["minutes_waited"],
        params={"values": ["-1"], "reason": "not_measured"},
        reason="the codebook says -1 is a wait not recorded",
    )  # fmt: skip
    assert made.status_code == 201, made.text
    step = made.json()["data"]["steps"][-1]
    approved = await approve_step(harness, client, s, data, step["id"], reason="checked")
    assert approved.status_code == 200, approved.text
    number = await latest_revision(harness, data)
    await verify(harness, client, s, f"{s.base}/{data['id']}/data")
    published = await client.post(
        f"{s.base}/{data['id']}/data/revisions/{number}/publish", headers=s.headers
    )
    assert published.status_code == 201, published.text


def _blanked_index(cell: dict) -> int:
    return next(i for i, e in enumerate(cell["effects"]["effects"]) if e["kind"] == "rows_dropped")


async def _report(client, s, ws: dict, cell: dict, message="-1 is not a wait"):
    return await client.post(
        f"{s.base}/{ws['id']}/explore/cells/{cell['id']}/issues",
        json={"effect_index": _blanked_index(cell), "message": message}, headers=s.headers,
    )  # fmt: skip


async def test_a_data_issue_goes_back_with_its_evidence_and_is_counted_once(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, data, explore, _, _ = await _setup(harness, client)
        _explorer(harness, sent)
        first = (await _ask(client, s, explore)).json()["data"]
        second = (await _ask(client, s, explore, question="mean wait again")).json()["data"]
        reported = await _report(client, s, explore, first)
        again = await _report(client, s, explore, second)
        listed = (await client.get(f"{s.base}/{explore['id']}/explore/issues")).json()["data"]
        to_data = [r for r in await records(harness, data["id"]) if r.object_kind == "data_issue"]
        from_explore = [r.kind for r in await records(harness, explore["id"])]

    assert reported.status_code == 201, reported.text
    issue = reported.json()["data"]
    assert issue["sent"] is True and issue["status"] == "proposed"
    evidence = issue["evidence"]
    assert evidence["column"] == "minutes_waited" and evidence["values"] == ["-1"]
    assert evidence["rows"] == CODED
    assert evidence["dataset_version_id"] == first["dataset_version_id"]
    # one request in the data Workspace, carrying the evidence and its preview
    (request,) = to_data
    body = request.payload["data"]
    assert request.status == "proposed"
    assert body["evidence"]["issue_key"] == evidence["issue_key"]
    assert body["preview"]["key"] == "data_issue.preview"
    assert "request.sent" in from_explore
    # the same column and values from another cell is counted on the open issue
    assert again.status_code == 200, again.text  # counted on the open issue
    assert again.json()["data"]["sent"] is False
    assert again.json()["data"]["seen_in"] == 2
    assert [i["seen_in"] for i in listed] == [2]


async def test_an_open_issue_reaches_the_cells_whose_code_does_not_handle_its_values(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, data, explore, _, _ = await _setup(harness, client)
        _explorer(harness, sent)
        handled = (await _ask(client, s, explore)).json()["data"]
        assert (await _report(client, s, explore, handled)).status_code == 201
        _explorer(harness, sent, answer=_answer(UNHANDLED))
        unhandled = (await _ask(client, s, explore, question="mean wait, plain")).json()["data"]
        cells = (await client.get(f"{s.base}/{explore['id']}/explore/cells")).json()["data"]
        # asked again with the issue's values as missing: the explorer is told so
        _explorer(harness, sent)
        await _ask(
            client, s, explore, question="mean wait, -1 missing",
            missing_values=[{"column": "minutes_waited", "values": ["-1"]}],
        )  # fmt: skip
        # the data Workspace rejects the issue: it reaches no cell any more
        (issue,) = (await client.get(f"{s.base}/{explore['id']}/explore/issues")).json()["data"]
        decided = await client.post(
            f"{s.base}/{data['id']}/requests/{issue['object_id']}/decision",
            json={"approve": False}, headers=s.headers,
        )  # fmt: skip
        after = (
            await client.get(f"{s.base}/{explore['id']}/explore/cells/{unhandled['id']}")
        ).json()["data"]

    shown = {c["id"]: c for c in cells}
    assert shown[handled["id"]]["issues_here"] == []
    (here,) = shown[unhandled["id"]]["issues_here"]
    assert here["column"] == "minutes_waited" and here["values"] == ["-1"]
    assert here["rows"] == CODED and here["text"]
    rules = sent[-1]["coding_rules"]
    assert "`minutes_waited`" in rules and 'treat the values "-1" as missing' in rules
    assert decided.status_code == 200, decided.text
    assert after["issues_here"] == []


async def test_a_newer_version_runs_the_cells_again_without_the_model_and_says_what_changed(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, data, explore, pinned, _ = await _setup(harness, client)
        _explorer(harness, sent)
        cell = (await _ask(client, s, explore)).json()["data"]
        advance = f"{s.base}/{explore['id']}/explore/inputs/{pinned['id']}/advance"
        current = await client.post(advance, headers=s.headers)
        await _publish_without_code(harness, client, s, data)
        asked = len(sent)
        moved = await client.post(advance, headers=s.headers)
        async with harness.factory() as db:
            inputs = await objects.active_inputs(db, UUID(explore["id"]))
        listed = (await client.get(f"{s.base}/{explore['id']}/explore/cells")).json()["data"]

    assert current.status_code == 409, current.text
    assert current.json()["error"]["code"] == "EXPLORE_INPUT_CURRENT"
    assert moved.status_code == 200, moved.text
    assert len(sent) == asked  # the model was not asked
    body = moved.json()["data"]
    assert body["version"] == 2 and body["skipped"] == []
    assert [str(i.id) for i in inputs] == [body["input_id"]]
    (again,) = body["cells"]
    assert again["id"] == cell["id"] and again["version"] == 2
    assert again["status"] == "ok", again
    assert again["replayed_from"]["dataset_version_id"] == cell["dataset_version_id"]
    assert again["dataset_version_id"] != cell["dataset_version_id"]
    change = again["diff"]
    dropped = [c for c in change["effects_change"] if c["kind"] == "rows_dropped"]
    assert dropped and dropped[0]["before"] == CODED and dropped[0]["after"] == 0
    assert change["data_changed"] is True and change["text"]
    # the list shows the cell once, at its newest version
    assert [(c["id"], c["version"]) for c in listed] == [(cell["id"], 2)]


async def test_a_dataset_no_longer_usable_is_refused_before_the_model_is_asked(
    harness: Harness,
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, _, explore, _, version = await _setup(harness, client)
        _explorer(harness, sent)
        async with harness.factory() as db:
            db.add(
                DatasetClassification(
                    dataset_id=UUID(version["dataset_id"]),
                    project_id=UUID(s.project["id"]),
                    level="restricted",
                    created_by_user_id=UUID(s.session["user"]["id"]),
                )
            )
            await db.commit()
        refused = await _ask(client, s, explore)

    assert refused.status_code == 403, refused.text
    assert refused.json()["error"]["code"] == "DATA_USE_DENIED"
    assert sent == []
