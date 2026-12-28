"""An Explore Workspace asks questions of a published version: the explorer writes the code, the
sandbox runs it again on the pinned table, and the cell holds the numbers of that run, what the
code did to the data, the reading and the chart."""

from __future__ import annotations

import asyncio
import io
import json
import shlex
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import numpy as np
import pandas as pd
import pytest
from logos_dataset.dictionary import propose_meaning
from sqlalchemy import select

from management.configuration.agent_models import seed_profiles
from management.infra.model_leases import token_hash
from management.research.models import ModelLease
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS
from tests.helpers.python_here import run_script
from tests.integration.workspace.helpers import (
    intake_of,
    open_data,
    records,
    study,
    verify,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job

EXPLORER = "http://explorer.test"
AGENT = Actor("agent", None, "assistant:test")
ROWS = 300
MISSING = -1
CODE = (
    "import pandas as pd\n"
    "df = pd.read_parquet('data.parquet')\n"
    "waited = df[pd.to_numeric(df['minutes_waited']) != -1].copy()\n"
    "waited['minutes_waited'] = pd.to_numeric(waited['minutes_waited'])\n"
    "result_df = waited.groupby('clinic', as_index=False).agg(\n"
    "    mean_wait=('minutes_waited', 'mean'), n=('minutes_waited', 'size'))\n"
)
DIALOG = [{"role": "user", "content": "mean wait by clinic"}, {"role": "assistant", "content": "x"}]
WRONG_ROWS = [{"clinic": "north", "mean_wait": 999.0, "n": 1}]


def clinic_csv() -> bytes:
    """Patients (``patient_ref``) wait at three clinics; a wait not recorded is ``-1``."""
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        {
            "patient_ref": [f"p{i % 120:03d}" for i in range(ROWS)],
            "clinic": rng.choice(["north", "south", "east"], ROWS),
            "minutes_waited": rng.integers(0, 90, ROWS),
            "no_show": np.where(rng.random(ROWS) < 0.2, "yes", "no"),
        }
    )
    frame.loc[frame.index % 10 == 3, "minutes_waited"] = MISSING
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


def expected() -> pd.DataFrame:
    frame = pd.read_csv(io.BytesIO(clinic_csv()))
    kept = frame[frame["minutes_waited"] != MISSING]
    return kept.groupby("clinic").agg(mean_wait=("minutes_waited", "mean"), n=("clinic", "size"))


# ---- the sandbox stand-in: the same command, run by this Python in a folder of its own ----------


class _Session:
    state = None

    def __init__(self, root: Path, commands: list[str]) -> None:
        self.root, self.commands = root, commands

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def exec(self, cmd: str, timeout: float):
        self.commands.append(cmd)
        args = shlex.split(cmd)
        assert args[0] == "python3"
        done = await asyncio.to_thread(run_script, args[1:], self.root)
        return SimpleNamespace(
            exit_code=done.returncode, stdout=done.stdout.encode(), stderr=done.stderr.encode()
        )

    async def read(self, path: Path):
        return io.BytesIO((self.root / path).read_bytes())


class LocalSandbox:
    """Stands in for the data sandbox: writes the session's files to a temporary folder and runs
    its command there with this Python."""

    def __init__(self) -> None:
        self.commands: list[str] = []
        self.deleted = 0

    async def create(self, manifest, options):
        root = Path(tempfile.mkdtemp(prefix="explore_test_"))
        for name, entry in manifest.entries.items():
            (root / name).write_bytes(entry.content)
        return _Session(root, self.commands)

    async def delete(self, session: _Session) -> None:
        shutil.rmtree(session.root, ignore_errors=True)
        self.deleted += 1


# ---- the Study: a published version of the clinic data, an Explore Workspace pinning it --------


@pytest.fixture
async def agent_env(harness: Harness, monkeypatch):
    monkeypatch.setenv("LOGOS_AGENT_BASE_URL", "https://agent.test/v1")
    monkeypatch.setenv("LOGOS_AGENT_API_KEY", "agent-test-secret")
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "agent-model")
    for name in ("LOGOS_AGENT_API", "LOGOS_AGENT_REASONING_EFFORT", "LOGOS_AGENT_CRITIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    # the environment of a first start fills the Platform's model profiles
    await seed_profiles(harness.factory, harness.app.state.secret_box)


def _meanings(record):
    cleaning = service.cleaning(record)
    propose_meaning(
        cleaning, column="patient_ref", meaning="the patient", role="unit", by="agent:test"
    )
    propose_meaning(
        cleaning, column="minutes_waited", meaning="minutes from arrival to the visit",
        role="measure", unit="minutes", by="agent:test",
    )  # fmt: skip


async def _published_handoff(harness: Harness, client, s) -> str:
    """A data Workspace that published the clinic data; the id of its ``data.handoff``."""
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    up = await upload_dataset(
        client, s.session, s.project["id"], content=clinic_csv(), filename="clinic.csv"
    )
    assert up.status_code == 201, up.text
    version_id = await intake_of(client, s, up.json()["data"])
    await open_data(client, s, ws, version_id, outcome="no_show", purpose="explore")
    # the checks read the outcome the Workspace was opened with, as a researcher's run does
    body = {"dataset_version_id": version_id, "outcome": "no_show"}
    await _job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                        headers=s.headers))  # fmt: skip
    await jobs_of(harness.app.state).run(harness.app.state, UUID(ws["id"]), _meanings, AGENT)
    await verify(harness, client, s, base)
    published = await client.post(f"{base}/revisions/1/publish", headers=s.headers)
    assert published.status_code == 201, published.text
    (handoff,) = [r for r in await records(harness, ws["id"]) if r.object_kind == "data.handoff"]
    return handoff.object_id


async def _pin(client, s, ws: dict, object_id: str) -> dict:
    pinned = await client.post(
        f"{s.base}/{ws['id']}/inputs", json={"object_id": object_id, "version": 1},
        headers=s.headers,
    )  # fmt: skip
    assert pinned.status_code == 201, pinned.text
    return pinned.json()["data"]


async def _explore(harness: Harness, client, agent_env=None):
    s = await study(harness, client)

    async def build():
        handoff = await _published_handoff(harness, client, s)
        ws = await workspace(client, s, kind="explore", name="Explore")
        await _pin(client, s, ws, handoff)
        return ws

    ws = await harness.remembered(client, ("explored_clinic",), build)
    sandbox = LocalSandbox()
    harness.app.state.workspace_sandbox = lambda: (sandbox, None)
    harness.app.state.settings.explorer_url = EXPLORER
    return s, ws, sandbox


def _explorer(harness: Harness, sent: list[dict], answer=None):
    def app(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if callable(answer):
            return answer(request)
        return httpx.Response(
            200,
            json=answer
            or {
                "status": "ok",
                "code": CODE,
                "rows": WRONG_ROWS,  # the explorer's own numbers: never shown
                "row_count": 1,
                "chart": {"chart_type": "bar", "encodings": {"x": "clinic", "y": "mean_wait"}},
                "dialog": DIALOG,
                "output_variable": "result_df",
                "model_saw": {"calls": 2, "sample_rows": 10, "prompt_chars": 4000},
            },
        )

    harness.app.state.explorer_transport = httpx.MockTransport(app)


async def _ask(client, s, ws: dict, **body):
    return await client.post(
        f"{s.base}/{ws['id']}/explore/cells", json={"question": "mean wait by clinic", **body},
        headers=s.headers,
    )  # fmt: skip


def _without_text(value):
    """``value`` without the words ``present`` added (and the time, which SQLite stores without
    its zone): the keys and params alone."""
    if isinstance(value, dict):
        return {
            k: _without_text(v)
            for k, v in value.items()
            if k not in ("text", "error_text", "part_text", "created_at")
        }
    if isinstance(value, list):
        return [_without_text(v) for v in value]
    return value


# ---- the tests ----------------------------------------------------------------------------------


async def test_a_question_gives_a_cell_with_the_numbers_of_the_rerun_and_what_the_code_did(
    harness: Harness, agent_env
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, ws, sandbox = await _explore(harness, client)
        _explorer(harness, sent)
        asked = await _ask(client, s, ws)
        assert asked.status_code == 200, asked.text
        cell = asked.json()["data"]
        listed = (await client.get(f"{s.base}/{ws['id']}/explore/cells")).json()["data"]
        one = await client.get(f"{s.base}/{ws['id']}/explore/cells/{cell['id']}")

    assert cell["status"] == "ok", cell
    # the numbers come from the re-run, not from the explorer's rows
    truth = expected()
    shown = {r["clinic"]: r for r in cell["result"]["rows"]}
    assert cell["result"]["rows_total"] == len(truth) == 3
    for clinic, row in truth.iterrows():
        assert shown[clinic]["n"] == row["n"]
        assert shown[clinic]["mean_wait"] == pytest.approx(row["mean_wait"])
    assert cell["result"]["rows"] != WRONG_ROWS
    # what the code did: the rows dropped, marked by the value only they hold
    (dropped,) = [e for e in cell["effects"]["effects"] if e["kind"] == "rows_dropped"]
    assert dropped["dropped"] == ROWS // 10
    (mark,) = dropped["marks"]
    assert mark["column"] == "minutes_waited"
    assert [v["value"] for v in mark["values"]] == [str(MISSING)]
    assert dropped["sample"] and dropped["text"]
    assert cell["effects"]["support"]["agrees"] is True
    assert cell["reading"]["summary"]["key"] == "answer.extremes"
    assert cell["reading"]["summary"]["text"]
    assert cell["chart"] and cell["chart_problems"] == []
    assert cell["model_saw"]["sample_rows"] == 10 and "dialog" not in cell  # kept on the record
    assert cell["usage"] == {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    assert [c["id"] for c in listed] == [cell["id"]]
    assert one.status_code == 200 and one.json()["data"]["result"] == cell["result"]
    # the sandbox ran the one command and was deleted after
    (command,) = sandbox.commands
    assert command == (
        "python3 effects.py table.parquet code.py result_df result.parquet effects.json"
    )
    assert sandbox.deleted == 1

    # what the explorer was sent: the rules of the contract, the language, a lease since revoked
    (request,) = sent
    assert "`no_show`" in request["coding_rules"] and "`patient_ref`" in request["coding_rules"]
    assert "column named `n`" in request["coding_rules"]
    assert "Keep in English" in request["language_instruction"]
    assert request["gateway_base"].endswith("/model-gateway/explore")
    assert request["model"] == "agent-model" and "dialog" not in request
    async with harness.factory() as db:
        lease = await db.scalar(
            select(ModelLease).where(ModelLease.token_sha256 == token_hash(request["lease"]))
        )
    assert lease.workspace_id == UUID(ws["id"]) and lease.revoked_at is not None
    assert request["lease"] not in json.dumps(cell)
    rows = await records(harness, ws["id"])
    (made,) = [r for r in rows if r.object_kind == "explore.cell"]
    assert made.status == "committed" and made.based_on[0]["kind"] == "data.handoff"
    assert request["lease"] not in json.dumps(made.payload)


async def test_a_group_smaller_than_the_rule_of_the_data_record_is_named_and_not_shown(
    harness: Harness, agent_env
):
    truth = expected()
    rule = int(truth["n"].max())
    few = sorted(truth.index[truth["n"] < rule])
    assert few  # the clinics are not equally large
    async with harness.client() as client:
        s, ws, _ = await _explore(harness, client)
        _explorer(harness, [])
        spaces = (await client.get(s.base)).json()["data"]
        (data,) = [w for w in spaces if w["kind"] == "data"]
        raised = await client.post(
            f"{s.base}/{data['id']}/data/params",
            json={"field": "min_cell", "value": rule, "reason": "few people: wider cells"},
            headers=s.headers,
        )
        assert raised.status_code < 300, raised.text
        cell = (await _ask(client, s, ws)).json()["data"]
    assert sorted(cell["reading"]["small"]) == few
    assert {r["clinic"] for r in cell["result"]["rows"]} == set(truth.index) - set(few)
    assert not any(f'"{c}"' in json.dumps(cell["chart"]) for c in few)
    (note,) = [n for n in cell["reading"]["flag_notes"] if n["key"] == "flag.small_left_out"]
    assert all(c in note["text"] for c in few)


async def test_a_follow_up_sends_what_its_parent_was_and_nothing_named_personal_since(
    harness: Harness, agent_env
):
    sent: list[dict] = []
    async with harness.client() as client:
        s, ws, _ = await _explore(harness, client)

        async def follow(parent: dict, question: str) -> dict:
            asked = await _ask(client, s, ws, question=question, parent_cell_id=parent["id"])
            assert asked.status_code == 200, asked.text
            assert asked.json()["data"]["parent_cell_id"] == parent["id"]
            return asked.json()["data"]

        _explorer(harness, sent, answer={"status": "error", "message": "the model failed"})
        failed = (await _ask(client, s, ws, question="mean wait by clinic")).json()["data"]
        _explorer(harness, sent)
        assert failed["status"] == "error"
        assert (await follow(failed, "try the median"))["question"] == "try the median"
        # the explorer hears what was asked and failed
        assert "dialog" not in sent[-1] and "mean wait by clinic" in sent[-1]["question"]

        parent = (await _ask(client, s, ws)).json()["data"]
        assert "dialog" not in sent[-1]
        await follow(parent, "only north")
        assert sent[-1]["dialog"] == DIALOG
        assert sent[-1]["sample"] == parent["result"]["rows"][:10]
        assert (await _ask(client, s, ws, parent_cell_id="not-a-cell")).status_code == 404

        datasets = f"{PROJECTS}/{s.project['id']}/datasets"
        (dataset,) = (await client.get(datasets)).json()["data"]
        named = await client.put(
            f"{datasets}/{dataset['id']}/personal-columns",
            json={"columns": [{"column": "clinic", "personal": True}]}, headers=s.headers,
        )  # fmt: skip
        assert named.status_code == 200, named.text
        left = await follow(parent, "q?")
    assert "dialog" not in sent[-1] and "sample" not in sent[-1]
    assert left["parent_left_out"] is True
    assert "not sent to the model again" in left["part_text"]
