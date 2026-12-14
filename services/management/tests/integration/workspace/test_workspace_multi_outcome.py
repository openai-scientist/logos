"""A Workspace opened with one outcome declares a second one (``y2``, as ``data_confirm_role``
does): every path that builds its table again hides both, as the core does. The revision's hash,
the publication, its rebuild in a new process and the notebook keep ``y2`` from every step; the
API names both outcomes; the sandbox starts without ``y2``, the critic before the seal reads no
count of it, and ``data_load_outcome`` records a Look naming both."""

import io
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pandas as pd
from logos_data.objects import Look, Seal
from logos_dataset.rebuild import build_from_table, table_from_bytes

from management.datasets.models import DatasetVersion
from management.workspace.data import code as code_module
from management.workspace.data import critic as critic_module
from management.workspace.data import lifecycle, service
from management.workspace.data.jobs import jobs_of
from management.workspace.data.sandbox import FEATURES, data_sandbox
from management.workspace.data.tables import parent_table
from management.workspace.record import Actor, parse
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    add_step,
    approve_step,
    intake_of,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job

N = 400
COPIES = 20
DEDUP = "def step(df):\n    return df[~df.duplicated()]\n"
#: Drops the copies it sees and changes every age: a change even where it sees no copy.
OLDER = (
    "def step(df):\n"
    "    out = df[~df.duplicated()].copy()\n"
    "    out['age'] = out['age'] + 1\n"
    "    return out\n"
)
AGENT = Actor("agent", None, "assistant:test")


def two_outcomes() -> bytes:
    """``y`` and ``y2`` are outcomes; rows 200 to 219 copy rows 0 to 19 in every column but
    ``y2``: a step that sees ``y2`` finds no copy, one that does not finds twenty."""
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {
            "age": rng.integers(18, 80, N),
            "city": rng.choice(["hanoi", "hue", "danang"], N),
            "income": rng.gamma(2.0, 900.0, N).round(0).astype(int),
            "y": np.where(rng.random(N) < 0.3, "yes", "no"),
            "y2": rng.integers(0, 1000, N),
        }
    )
    half = N // 2
    for name in ("age", "city", "income", "y"):
        frame.loc[half : half + COPIES - 1, name] = frame.loc[: COPIES - 1, name].to_numpy()
    frame.loc[half : half + COPIES - 1, "y2"] = frame.loc[: COPIES - 1, "y2"].to_numpy() + 1
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


class Seeing:
    """Stands in for the sandbox: runs ``step(df)`` here and keeps the columns it saw."""

    def __init__(self) -> None:
        self.columns: list[set[str]] = []

    def __call__(self, table: pd.DataFrame, code: str, parts: list[list[int]]) -> list:
        self.columns.append(set(table.columns))
        space: dict = {}
        exec(code, space)  # noqa: S102 - the test's own code
        step = space["step"]
        return [step(table.copy()), *(step(table.loc[p].copy()) for p in parts)]


def _declare(column: str):
    """What ``data_confirm_role`` does with role outcome, on the core record."""

    def work(record):
        cleaning = service.cleaning(record)
        cleaning.declare_outcome(column)
        return service.rerun_after_roles(record, {}, force=True)

    return work


async def _two_outcome_workspace(harness, client, purpose: str, *, seal_before_checks=False):
    s = await study(harness, client)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    uploaded = await upload_dataset(
        client, s.session, s.project["id"], content=two_outcomes(), filename="two.csv"
    )
    assert uploaded.status_code == 201, uploaded.text
    version_id = await intake_of(client, s, uploaded.json()["data"])
    opened = await open_data(client, s, ws, version_id, outcome="y", purpose=purpose)
    assert opened["outcomes"] == ["y"]
    if seal_before_checks:
        sealed = await client.post(
            f"{base}/seal", json={"method": "random", "fraction": 0.2}, headers=s.headers
        )
        await _job(harness, client, base, sealed)
    # the checks read the outcome the Workspace was opened with, as a researcher's run does
    body = {"dataset_version_id": version_id, "outcome": "y"}
    await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                        headers=s.headers))  # fmt: skip
    await jobs_of(harness.app.state).run(harness.app.state, UUID(ws["id"]), _declare("y2"), AGENT)
    return s, ws, base, version_id


async def _parent(harness, version_id: str) -> bytes:
    async with harness.factory() as db:
        version = await db.get(DatasetVersion, UUID(version_id))
        return await parent_table(db, harness.app.state.file_store, version)


async def test_an_open_recipe_can_seal_before_the_first_checks(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        upload = await upload_dataset(
            client, s.session, s.project["id"], content=two_outcomes(), filename="two.csv"
        )
        version = await intake_of(client, s, upload.json()["data"])
        await open_data(client, s, ws, version, outcome="y", purpose="predict_or_test")
        seal = await client.post(
            f"{base}/seal", json={"method": "random", "fraction": 0.2}, headers=s.headers
        )
        await _job(harness, client, base, seal)
        checks = await client.post(
            f"{base}/checks",
            json={"dataset_version_id": version, "outcome": "y"},
            headers=s.headers,
        )
        await _job(harness, client, base, checks)
        core = [parse(r.payload["core"]) for r in await records(harness, ws["id"])
                if "core" in r.payload]  # fmt: skip
        seal = next(item for item in core if isinstance(item, Seal))
        looks = [item for item in core if isinstance(item, Look)]
        assert looks and all(core.index(item) > core.index(seal) for item in looks)
        assert all(item.seal == seal.id and item.rows_read <= N * 0.8 for item in looks)


def _hash_with(table: bytes, steps: list[dict], outcomes: list[str]) -> str:
    return build_from_table(table, lifecycle.recipe_of(steps), outcomes)[1]["output_sha256"]


async def test_a_step_on_the_second_outcome_is_built_published_and_rebuilt_with_both_hidden(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base, version_id = await _two_outcome_workspace(harness, client, "explore")
        added = await add_step(harness, client, s, ws, kind="cast", columns=["y2"],
                               params={"to": "text"}, reason="a code, not a number")  # fmt: skip
        assert added.status_code == 201, added.text
        proposed = added.json()["data"]
        assert proposed["outcomes"] == ["y", "y2"]
        (step,) = proposed["steps"]
        assert step["step_class"] == "outcome"
        approved = await approve_step(harness, client, s, ws, step["id"], "checked")
        assert approved.status_code == 200, approved.text
        revision = approved.json()["data"]
        assert revision["outcomes"] == ["y", "y2"]
        table = await _parent(harness, version_id)
        assert revision["output_sha256"] == _hash_with(table, revision["steps"], ["y", "y2"])

        await verify(harness, client, s, base)
        published = await client.post(
            f"{base}/revisions/{revision['number']}/publish", headers=s.headers
        )
        assert published.status_code == 201, published.text
        made = published.json()["data"]
        # the contract is a committed object another Workspace pins: a question Workspace here
        rows = await records(harness, ws["id"])
        (handoff,) = [r for r in rows if r.object_kind == "data.handoff"]
        assert handoff.status == "committed"
        question = await workspace(client, s, kind="question", name="Câu hỏi")
        pinned = await client.post(
            f"{s.base}/{question['id']}/inputs",
            json={"object_id": handoff.object_id, "version": 1}, headers=s.headers,
        )  # fmt: skip
        assert pinned.status_code == 201, pinned.text

    async with harness.factory() as db:
        version = await db.get(DatasetVersion, UUID(made["id"]))
        assert version.output_sha256 == revision["output_sha256"]
        assert version.source_details["outcomes"] == ["y", "y2"]
        # the research contract the next stages read is frozen with the version
        contract = version.source_details["research_contract"]
        assert contract["schema_version"] == "1.3" and contract["outcome"] == "y"
        assert {"constraints", "candidate_questions", "limitations", "dictionary"} <= set(contract)
        assert handoff.payload["data"]["research_contract"] == contract
        assert handoff.payload["data"]["dataset_version_id"] == made["id"]
        stored = b"".join([c async for c in harness.app.state.file_store.open(version.storage_key)])
    assert str(table_from_bytes(stored)["y2"].dtype) in ("object", "string")


async def test_a_code_step_sees_neither_outcome_in_the_revision_its_preview_or_notebook(
    harness: Harness, monkeypatch
):
    sandbox = Seeing()
    monkeypatch.setattr(code_module, "runner", lambda app_state, loop: sandbox)
    async with harness.client() as client:
        s, ws, base, version_id = await _two_outcome_workspace(harness, client, "explore")
        step = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(ws["id"]),
            lambda r: service.propose_code(r, by="agent:assistant", code=DEDUP, reason="copies"),
            AGENT,
        )
        assert step["step_class"] == "rows"
        approved = await approve_step(harness, client, s, ws, step["id"], "checked")
        assert approved.status_code == 200, approved.text
        revision = approved.json()["data"]
        number = revision["number"]
        await verify(harness, client, s, base)
        preview = await client.get(f"{s.base}/{ws['id']}/data/revisions/{number}/publish-preview")
        assert preview.status_code == 200, preview.text
        notebook = await client.get(f"{s.base}/{ws['id']}/data/revisions/{number}/notebook")
        assert notebook.status_code == 200, notebook.text

    assert sandbox.columns and all(not {"y", "y2"} & seen for seen in sandbox.columns)
    table = await _parent(harness, version_id)
    with_both = _hash_with(table, revision["steps"], ["y", "y2"])
    assert revision["output_sha256"] == with_both
    assert preview.json()["data"]["output_sha256"] == with_both
    assert preview.json()["data"]["integrity_errors"] == []
    cells = ["".join(c["source"]) for c in notebook.json()["cells"]]
    assert any("OUTCOMES = ['y', 'y2']" in c for c in cells)
    assert any(c.startswith("df = apply_step(") and c.endswith(", OUTCOMES)") for c in cells)
    assert any(with_both in c for c in cells)


async def test_the_sandbox_and_the_critic_read_no_second_outcome_before_the_seal(
    harness: Harness,
):
    async with harness.client() as client:
        s, ws, base, _ = await _two_outcome_workspace(harness, client, "predict_or_test")
        context = SimpleNamespace(
            app_state=harness.app.state,
            workspace_id=UUID(ws["id"]),
            user_id=UUID(s.session["user"]["id"]),
            role="assistant",
            model="scripted",
        )
        box = await data_sandbox(context)
        starting = table_from_bytes(box.files[FEATURES])
        assert {"age", "city", "income"} <= set(starting.columns)
        assert not {"y", "y2"} & set(starting.columns)

        critic = critic_module.WorkspaceContext(
            app_state=harness.app.state, workspace_id=UUID(ws["id"]),
            study_id=UUID(s.project["id"]), kind="data", user_id=None, role="critic",
            model="critic-model",
        )  # fmt: skip
        tools = critic_module._reading_tools(critic, Actor("agent", None, "critic:critic-model"))
        (columns,) = [t for t in tools if t.name == "critic_columns"]
        shown = (await columns.fn()).data["columns"]
        assert "age" in shown and not {"y", "y2"} & set(shown)
        looks = [r for r in await records(harness, ws["id"]) if r.object_kind == "data.look"]
        assert not [r for r in looks if r.payload["data"]["check"] == "critic_columns"]

        body = {"method": "tail_by_order", "fraction": 0.2}
        await _job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                            headers=s.headers))  # fmt: skip

        written: dict[str, bytes] = {}

        class Session:
            async def write(self, path, data) -> None:
                written[str(path)] = data.read()

        box = await data_sandbox(context)
        box.session = Session()
        loaded = await box._load_outcome().fn()
        rows = await records(harness, ws["id"])

    assert loaded.data["loaded"]["n"] == N - int(round(N * 0.2))
    (exploration,) = written.values()
    assert {"y", "y2"} <= set(pd.read_csv(io.BytesIO(exploration)).columns)
    (look,) = [
        r.payload["data"]
        for r in rows
        if r.object_kind == "data.look" and r.payload["data"]["check"] == "agent_sandbox"
    ]
    assert set(look["columns"]) == {"y", "y2"}


async def test_an_outcome_declared_after_a_code_step_builds_the_revision_again_without_it(
    harness: Harness, monkeypatch
):
    sandbox = Seeing()
    monkeypatch.setattr(code_module, "runner", lambda app_state, loop: sandbox)
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=two_outcomes(), filename="two.csv"
        )
        version_id = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, ws, version_id, outcome="y", purpose="explore")
        body = {"dataset_version_id": version_id}
        await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                            headers=s.headers))  # fmt: skip
        step = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(ws["id"]),
            lambda r: service.propose_code(r, by="agent:assistant", code=OLDER, reason="copies"),
            AGENT,
        )
        approved = await approve_step(harness, client, s, ws, step["id"], "checked")
        before = approved.json()["data"]
        seen = len(sandbox.columns)
        await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]), _declare("y2"), AGENT
        )
        rows = await records(harness, ws["id"])

    table = await _parent(harness, version_id)
    assert before["output_sha256"] == _hash_with(table, before["steps"], ["y"])
    (latest,) = [
        r for r in rows
        if r.object_kind == lifecycle.RECIPE and r.version == before["number"] + 1
    ]  # fmt: skip
    after = latest.payload["data"]
    assert after["steps"] == before["steps"] and after["outcome"] == "y"
    assert after["output_sha256"] == _hash_with(table, before["steps"], ["y", "y2"])
    assert after["output_sha256"] != before["output_sha256"]
    assert "y2" in latest.payload["summary"]
    assert len(sandbox.columns) > seen and not {"y", "y2"} & sandbox.columns[-1]
