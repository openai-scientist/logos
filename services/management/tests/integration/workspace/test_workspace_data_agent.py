"""The data agent of a Workspace, with a scripted model: what reaches the model at each privacy
level, its code in Docker with no network and no outcome, findings that need evidence, and a
public dataset taken in only once the researcher chose it."""

import hashlib
import io
import json
import shutil
import subprocess
from types import SimpleNamespace
from uuid import UUID

import httpx
import numpy as np
import pandas as pd
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from sqlalchemy import select

from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.workspace.data import contract, service
from management.workspace.data.jobs import jobs_of
from management.workspace.models import AgentSession, Workspace
from management.workspace.record import Actor, append_record
from management.workspace.sandbox import image
from management.workspace.turns import make_runtime
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    at_phase,
    read_names,
    records,
    settle,
    study,
    turn,
    workspace,
    writes_in_run,
)

PUBLIC_IP = "93.184.216.34"


def ask(question: str, labels: list[str], kind: str = "fact", **more) -> dict:
    """The arguments of ``ask_researcher``: the first label recommended."""
    return {
        "question": question,
        "kind": kind,
        "context": {"seen": "the search and the package"},
        "options": [
            {"label": label, "consequence": f"{label} is used", "recommended": i == 0}
            for i, label in enumerate(labels)
        ],
        "scope": [],
        "blocks": [],
        **more,
    }


def table(n: int = 300, seed: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    city = rng.choice(["hanoi", "hue", "danang"], n).astype(object)
    city[7] = RAW_VALUE  # one row's own value: it must never leave the sandbox
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n),
            "city": city,
            "income": rng.gamma(2.0, 900.0, n).round(0).astype(int),
            "previous": np.where(rng.random(n) < 0.2, rng.integers(1, 4, n), 0),
            "y": rng.choice(["no", "yes"], n, p=[0.8, 0.2]),
        }
    )


def csv_bytes(frame: pd.DataFrame) -> bytes:
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return out.getvalue().encode()


def docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        import docker  # noqa: F401
    except ImportError:
        return False
    try:  # a hung Docker daemon must not hang the collection of every test importing this
        found = subprocess.run(
            ["docker", "image", "inspect", image()], capture_output=True, timeout=20
        )
    except subprocess.TimeoutExpired:
        return False
    return found.returncode == 0


needs_docker = pytest.mark.skipif(
    not docker_ready(), reason=f"sandbox_unavailable: no docker or no {image()} image"
)


def sent(model, call_id: str) -> str:
    """What the model received for ``call_id``."""
    for call in model.calls:
        for item in call.input:
            if isinstance(item, dict) and item.get("call_id") == call_id and "output" in item:
                return item["output"]
    raise AssertionError(f"the model never received {call_id}")


def told(model, call_id: str) -> dict:
    """What a tool answered, also where no data is read yet and it goes as one text."""
    got = json.loads(sent(model, call_id))
    return json.loads(got["result"]) if set(got) == {"result"} else got


async def job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    state = (await client.get(f"{base}/jobs/{answer.json()['data']['id']}")).json()["data"]
    assert state["status"] == "finished", state
    return state["result"]


async def ready(harness, client, steps, *, sandbox=None, data=True, level=None):
    """A data Workspace with its default tools, a checked dataset version and
    an agent session; ``sandbox`` replaces how the Docker client is made (None: no sandbox).
    ``level``: the dataset's classification (none: ``internal``, so the model may see the data;
    ``confidential`` keeps every result behind the disclosure checks)."""
    s = await study(harness, client, steps=steps)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = sandbox or (lambda: None)
    frame = table()

    async def build():
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        if data:
            up = await upload_dataset(
                client, s.session, s.project["id"], content=csv_bytes(frame), filename="bank.csv"
            )
            assert up.status_code == 201, up.text
            version = up.json()["data"]["latest_version"]["id"]
            if level is not None:
                dataset_id = up.json()["data"]["latest_version"]["dataset_id"]
                raised = await client.post(
                    f"/api/v1/projects/{s.project['id']}/datasets/{dataset_id}/classification",
                    json={"level": level}, headers=s.headers,
                )  # fmt: skip
                assert raised.status_code in (200, 201), raised.text
            await read_names(client, s, up.json()["data"]["id"])
            body = {"dataset_version_id": version, "outcome": "y", "positive": "yes"}
            await job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                               headers=s.headers))  # fmt: skip
        return ws, base, await agent_session(client, s, ws["id"])

    ws, base, session = await harness.remembered(
        client, ("ready", data, level, hash(csv_bytes(frame))), build)  # fmt: skip
    return SimpleNamespace(s=s, ws=ws, base=base, session=session, frame=frame)


def script(harness, w, steps) -> None:
    """The model answers with ``steps`` from now on (once the ids they name are known)."""
    w.s.model = ScriptedModel(steps)
    harness.app.state.workspace_models = lambda role: w.s.model


def kinds(rows) -> list[str]:
    return [r.kind for r in rows]


def objects_of(rows, kind: str) -> list[dict]:
    return [r.payload["data"] for r in rows if r.object_kind == kind]


def all_text(rows) -> str:
    return json.dumps([r.payload for r in rows], ensure_ascii=False, default=str)


# ---- what the model may see, and the ledger of what it saw ------------------------------------


@pytest.fixture(autouse=True)
def _no_contract(monkeypatch):
    """The scripted answers are the assistant's alone; the contract's call has its own test."""

    async def write(_context) -> str:
        return ""

    monkeypatch.setattr(contract, "write", write)


def _docker():
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    import docker

    return DockerSandboxClient(docker.from_env()), DockerSandboxClientOptions(
        image=image(), network_mode="none"
    )


async def _reads(harness, client, w, *calls) -> tuple[dict, list[dict]]:
    """A turn that makes ``calls``: the ledger of what reached the model, and the calls ended."""
    script(harness, w, [*([c] for c in calls), [assistant_message("read")]])
    await turn(harness, client, w.s, w.ws["id"], w.session["id"])
    ledger = await client.get(
        f"/api/v1/projects/{w.s.project['id']}/workspaces/{w.ws['id']}/exposures"
    )
    assert ledger.status_code == 200, ledger.text
    finished = [r.payload for r in await records(harness, w.ws["id"]) if r.kind == "tool.finished"]
    return ledger.json()["data"], finished


@pytest.mark.parametrize("role", ["assistant", "tutor"])
async def test_a_small_cell_is_judged_by_the_threshold_of_the_record(harness: Harness, role):
    """The study asked for 20 rows: a cell of 12 passed, on a default of 5 nobody had chosen."""
    async with harness.client() as client:
        w = await ready(harness, client, [], level="confidential")
        raised = await client.post(
            f"{w.s.base}/{w.ws['id']}/data/params", headers=w.s.headers,
            json={"field": "min_cell", "value": 20, "reason": "the ethics board asks for it"},
        )  # fmt: skip
        assert raised.status_code < 300, raised.text
        async with harness.factory() as db:
            workspace = await db.get(Workspace, UUID(w.ws["id"]))
            session = await db.get(AgentSession, UUID(w.session["id"]))
        session.role = role
        runtime = await make_runtime(harness.app.state, workspace, session, session.created_by)
    cell = {"n": 12, "mean": 3.5}
    assert runtime.disclosure.check(cell) == {"n": 12}


async def test_an_internal_dataset_reaches_the_model_and_the_ledger_holds_each_result(
    harness: Harness,
):
    """A step reads many objects, the findings, each column, a few rows and what the EDA engine
    found; one line of the ledger for each result, in the same order, with the same hash."""
    async with harness.client() as client:
        w = await ready(harness, client, [])
        one, two = [r for r in await records(harness, w.ws["id"])
                    if r.object_kind == "data.column"][:2]  # fmt: skip
        ledger, finished = await _reads(
            harness, client, w,
            function_call("read_input", {"object_id": one.object_id}, call_id="c"),
            function_call("read_input", {"object_id": one.object_id,
                          "also": [two.object_id, "study_record"]}, call_id="many"),
            function_call("data_findings", {}, call_id="f"),
            function_call("data_columns", {"levels": 3, "rows": 2}, call_id="columns"),
            function_call("data_eda", {}, call_id="eda"),
        )  # fmt: skip
    seen = ledger["exposures"]
    assert ledger["scope"] == "open"
    assert [(e["call_id"], e["sent_sha256"]) for e in seen] == [
        (f["call_id"], f["sent_sha256"]) for f in finished
    ]
    assert len(seen) == 5
    assert seen[0]["scope"] == "open" and seen[0]["part"] == "features"
    assert seen[0]["sent_bytes"] > 0 and seen[0]["refs"][0]["id"] == one.object_id
    column = json.loads(sent(w.s.model, "c"))
    assert column["name"] == one.payload["data"]["name"] and "storage_type" in column
    many = json.loads(sent(w.s.model, "many"))
    assert sorted(many["objects"]) == sorted([one.object_id, two.object_id])
    assert "not a kind" in many["refused"]["study_record"]
    found = json.loads(sent(w.s.model, "f"))
    assert found["findings"][0]["id"] and any(f["columns"] for f in found["findings"])
    got = json.loads(sent(w.s.model, "columns"))
    by = {c["name"]: c for c in got["columns"]}
    assert got["n_rows"] == len(w.frame) and list(by) == list(w.frame.columns)
    assert by["city"]["storage_type"] and len(by["city"]["levels"]) == 3
    assert by["city"]["levels_total"] == w.frame.city.nunique()
    assert by["age"]["quantiles"]["min"] == float(w.frame.age.min())
    # the outcome shows its name only: its values go through the seal's gate
    assert by["y"]["outcome"] is True and "levels" not in by["y"]
    assert len(got["sample"]) == 2 and all("y" not in row for row in got["sample"])
    assert seen[3]["rows_shown"] == 2 and seen[3]["scope"] == "open"
    # what the EDA engine found comes with its explanation, outside the survey phase too
    eda = json.loads(sent(w.s.model, "eda"))
    assert {x["layer"] for x in eda["layers"]} >= {"structure", "columns", "quality"}
    chart = next(c for c in eda["charts"] if c["layer"] == "columns")
    assert chart["explanation"]["see"] and chart["n"] > 0 and chart["summary"]


async def test_a_confidential_workspace_gives_the_agent_its_decisions_and_counts_only(
    harness: Harness,
):
    async with harness.client() as client:
        w = await ready(harness, client, [], level="confidential")
        column = next(r for r in await records(harness, w.ws["id"])
                      if r.object_kind == "data.column")  # fmt: skip
        ledger, finished = await _reads(
            harness, client, w,
            function_call("read_input", {"object_id": column.object_id}, call_id="c"),
            function_call("study_record", {}, call_id="record"),
            function_call("read_input", {"object_id": "study_record"}, call_id="kind"),
            function_call("data_columns", {"levels": 3, "rows": 2}, call_id="columns"),
            function_call("data_eda", {}, call_id="eda"),
        )  # fmt: skip
    assert sent(w.s.model, "c").startswith("withheld")
    assert ledger["scope"] == "strict" and ledger["n"] == len(finished) == 5
    assert {e["scope"] for e in ledger["exposures"]} == {"strict"}
    record = json.loads(json.loads(sent(w.s.model, "record"))["record"])
    assert {"data_version", "seal", "outcome", "researcher_answers", "phases"} <= set(record)
    refused = sent(w.s.model, "kind")
    assert "study_record" in refused and len(refused) < 700  # short: never trimmed
    # the data are kept from the model: counts of each column and how far its furthest value lies,
    # no level and no row
    columns = json.loads(sent(w.s.model, "columns"))
    assert set(columns) == {"columns"}
    assert set(columns["columns"]["age"]) <= {
        "n", "missing", "distinct", "middle_halves_from_median",
    }  # fmt: skip
    # each chart by its title with its n, each layer with how many charts: no text, no summary
    eda = json.loads(sent(w.s.model, "eda"))
    assert eda["charts"] and all(set(c) == {"n"} for c in eda["charts"].values())
    assert set(eda["layers"]) >= {"structure", "columns"}


async def test_only_what_the_researcher_wrote_is_quoted_as_theirs(harness: Harness):
    """Their words count wherever they broke the line and in whichever Workspace they said them.
    What nobody said, an answer nobody gave, and the agent's own words, with which the turn after
    an interrupted one is briefed, are refused with the reason."""
    said = "previous counts the earlier visits of the client; 0\nmeans none"
    own = "every zero is a mistake of the shop"
    async with harness.client() as client:
        w = await ready(harness, client, [])
        await at_phase(harness, w.ws["id"], "understand")
        other = await workspace(client, w.s)

        def heard(turn_id, **payload):
            return "turn.started", {"turn_id": turn_id, "role": "assistant", **payload}

        for where, (kind, payload) in (
            (w.ws, heard("before", text="clean it")),  # recorded before ``said`` was kept
            (w.ws, ("tool.started", {"turn_id": "before", "role": "assistant",
                                     "call_id": "c1", "tool": "data_profile",
                                     "title": "Profile", "why": own})),
            # as in the newcomer's trial of 2026-12-27: told in Design, and asked again
            (other, heard("there", text="", said="Well, a visit is a day in the shop.")),
            # 1229-083015-cd63: they picked an answer, and its own words were refused as unsaid
            (other, ("approval.decided", {"role": "assistant", "call_id": "picked",
                                          "response": "choose",
                                          "answer": "Yes, a zero is a first visit"})),
        ):  # fmt: skip
            async with writes_in_run(harness, where["id"]) as db:
                await append_record(
                    db, UUID(where["id"]), kind=kind, payload={"type": kind, **payload},
                    actor_kind="user", actor_user_id=None,
                )  # fmt: skip

        def meaning(call_id, quote, ref="message"):
            item = {
                "columns": ["previous"],
                "meaning": "earlier visits of the client",
                "role": "measure",
                "evidence": [{"ref": ref, "quote": quote}],
                "rests_on": "researcher",
            }
            return [function_call("data_describe_columns", {"items": [item]}, call_id=call_id)]

        script(harness, w, [
            meaning("unsaid", "previous is a typo"),
            meaning("unasked", "0 means none", ref="answer:call-4"),
            meaning("own", own),
            meaning("said", "0 means none"),
            meaning("elsewhere", "a visit is a day in the shop"),
            meaning("part", "a zero is a first visit"),
            meaning("picked", "Yes, a zero is a first visit"),
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"], text=said)
        rows = await records(harness, w.ws["id"])
    started = [r.payload for r in rows if r.kind == "turn.started"][-1]
    assert own in started["text"] and started["said"] == said  # the brief held the agent's words
    unsaid = sent(w.s.model, "unsaid")
    assert "word for word" in unsaid and "previous is a typo" in unsaid
    assert "word for word" in sent(w.s.model, "own")
    assert "word for word" in sent(w.s.model, "part")
    assert "their answers here: none" in sent(w.s.model, "unasked")
    for call in ("said", "elsewhere", "picked"):
        assert json.loads(sent(w.s.model, call))["columns"]["previous"]["sourced"] is True, call
    kept = [r.payload["data"] for r in rows if r.object_kind == "data.document"]
    theirs = [d["text"] for d in kept if d["source"] == "researcher_message"]
    assert any(said in text for text in theirs) and all(own not in text for text in theirs)
    assert not any("first visit" in text for text in theirs)  # the agent worded what they picked


# ---- the sandbox -------------------------------------------------------------------------------


def _python_call(code: str) -> dict:
    return {"cmd": f'python3 -c "{code}"'}


@pytest.mark.slow  # the container is what is tested
@needs_docker
async def test_code_runs_in_docker_without_network_or_outcome_and_no_row_leaves(
    harness: Harness, caplog
):
    head = "import pandas as pd, json; d = pd.read_parquet('features.parquet'); "
    steps = [
        [function_call("exec_command", _python_call(
            head + "print(json.dumps({'age': {'n': len(d), 'mean': float(d.age.mean())}}))"),
            call_id="mean")],
        [function_call("exec_command", _python_call(head + "d['y']"), call_id="outcome")],
        [function_call("exec_command", _python_call(
            "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)"),
            call_id="net")],
        [function_call("exec_command", _python_call(
            head + "print(json.dumps({'rows': d.iloc[5:9].to_dict('records')}))"),
            call_id="rows")],
        [function_call("data_load_outcome", {}, call_id="early")],
        # told to go on before the handoff, once in the phase
        *([assistant_message("checked")] for _ in range(2)),
        [function_call("data_load_outcome", {}, call_id="load")],
        [function_call("exec_command", _python_call(
            "import pandas as pd, json; e = pd.read_csv('exploration.csv'); "
            "s = float((e.y == 'yes').mean()); "
            "print(json.dumps({'y': {'n': len(e), 'positive_share': s}}))"),
            call_id="share")],
        *([assistant_message("done")] for _ in range(2)),
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps, sandbox=_docker, level="confidential")
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        model = w.s.model

        mean = json.loads(sent(model, "mean"))
        assert (mean["execution_status"], mean["output_status"]) == ("succeeded", "shown")
        assert abs(mean["output"]["age"]["mean"] - float(w.frame.age.mean())) < 1e-9
        outcome = json.loads(sent(model, "outcome"))
        assert outcome["execution_status"] == "failed"
        assert outcome["reason"] == "exit code 1, KeyError"
        net = json.loads(sent(model, "net"))
        assert net["execution_status"] == "failed"
        rows = json.loads(sent(model, "rows"))
        assert (rows["execution_status"], rows["output_status"]) == ("succeeded", "withheld")
        assert "output" not in rows
        # a look at the outcome before the seal is not refused: every row, recorded as a look
        assert "300" in sent(model, "early")

        body = {"method": "tail_by_order", "fraction": 0.2}
        await job(harness, client, w.base, await client.post(f"{w.base}/seal", json=body,
                                                             headers=w.s.headers))  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        share = json.loads(sent(model, "share"))
        assert share["output_status"] == "shown" and share["output"]["y"]["n"] == 240

        rows_ = await records(harness, w.ws["id"])
        runs = objects_of(rows_, "data.run")
        assert [(r["execution_status"], r["output_status"]) for r in runs] == [
            ("succeeded", "shown"),
            ("failed", "withheld"),
            ("failed", "withheld"),
            ("succeeded", "withheld"),
            ("succeeded", "shown"),
        ]
        assert all(r["image"] == image() and "features.parquet" in r["tables"] for r in runs)
        assert runs[-1]["reads_outcome"] and "exploration.csv" in runs[-1]["tables"]
        shells = [r for r in rows_ if r.kind == "tool.finished"
                  and r.payload.get("tool") == "exec_command"]  # fmt: skip
        assert len(shells) == len(runs)
        looks = [x for x in objects_of(rows_, "data.look") if x["check"] == "agent_sandbox"]
        assert [x["rows_read"] for x in looks] == [300, 240]  # every row before, then the part
        run_id = json.loads(sent(model, "mean"))["run_id"]
        shown = await client.get(f"{w.base}/runs/{run_id}")
        assert shown.status_code == 200 and shown.json()["data"]["output"] == mean["output"]

    everything = all_text(rows_) + json.dumps([c.input for c in model.calls], default=str)
    assert RAW_VALUE not in everything
    assert RAW_VALUE not in caplog.text


# ---- findings, rejections, restoration ---------------------------------------------------------


async def _record_run(harness, w, output: dict, version: str | None = "latest") -> str:
    """A run of the sandbox, recorded as ``on_run`` records one (Docker is not needed here)."""
    from logos_dataset.runs import add_run

    from management.workspace.record import object_id

    def work(record):
        vid = service.latest(record).id if version == "latest" else version
        return add_run(record, command="python3 x.py", image="img", status="ok",
                       version_id=vid, output=output)  # fmt: skip

    made = await jobs_of(harness.app.state).run(
        harness.app.state, UUID(w.ws["id"]), work, Actor("agent", None, "test")
    )
    return object_id(made.id, UUID(w.ws["id"]))


async def test_findings_need_evidence_a_rejection_is_kept_at_once_and_restored(
    harness: Harness,
):
    async with harness.client() as client:
        w = await ready(harness, client, [])
        await at_phase(harness, w.ws["id"], "diagnose")
        found = (await client.get(f"{w.base}/findings?source=library")).json()["data"]
        target = next(f for f in found if f["kind"] not in ("clear", "skipped"))
        good = await _record_run(harness, w, {"share": 0.4137, "n": 300})
        other = await _record_run(harness, w, {"share": 0.5, "n": 3}, version="datasetversion-x")
        script(
            harness,
            w,
            [
                [function_call("data_add_findings", {"items": [{
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [],
                    "reason": "none"}]}, call_id="bare")],
                [function_call("data_add_findings", {"items": [{
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [other],
                    "reason": "elsewhere"}]}, call_id="elsewhere")],
                [function_call("data_add_findings", {"items": [{
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [good],
                    "reason": "A share of 0.73."}]}, call_id="strange")],
                [function_call("data_add_findings", {"items": [{
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [good],
                    "reason": "A share of 0.41 over 300 rows."}]}, call_id="added")],
                [function_call("data_classify_findings", {"items": [{
                    "finding_ids": [target["id"]], "status": "false_alarm",
                    "reason": "It is mistaken."}]}, call_id="itself")],
                [function_call("data_classify_findings", {"items": [{
                    "finding_ids": [target["id"]], "status": "false_alarm",
                    "evidence": [{"ref": good}],
                    "reason": "Only 0.41 of rows, by the run."}]}, call_id="rejected")],
                [assistant_message("done")],
            ]
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        model = w.s.model
        assert "needs evidence" in sent(model, "bare")
        assert "itself mistaken" in sent(model, "itself")
        assert "another data version" in sent(model, "elsewhere")
        assert len(json.loads(sent(model, "strange"))["added"]) == 1  # kept, with a warning
        rows = await records(harness, w.ws["id"])
        (warning,) = objects_of(rows, "data.numberwarning")
        assert "0.73" in str(warning)
        runs = len(objects_of(rows, "data.run"))
        looks = len(objects_of(rows, "data.look"))
        ((mine,),) = [json.loads(sent(model, "added"))["added"]]
        assert mine["kind"] == "post_event" and mine["columns"] == ["age"]
        assert set(json.loads(sent(model, "rejected"))["classified"].values()) == {"false_alarm"}
        assert "approval.requested" not in kinds(rows)

        agent = (await client.get(f"{w.base}/findings?source=agent")).json()["data"]
        assert [f["attempts"] for f in agent] == [{"runs": runs, "looks": looks}] * 2
        rejected = (await client.get(f"{w.base}/findings?source=rejected")).json()["data"]
        (gone,) = rejected
        assert gone["attempts"] == {"runs": runs, "looks": looks}
        assert [v["source"] for v in gone["history"]] == ["library", "rejected"]
        assert gone["history"][0]["id"] == target["id"]  # the original is still readable
        assert "Only 0.41" in gone["reason"]

        back = await client.post(
            f"{w.base}/findings/{gone['id']}/restore",
            json={"reason": "zeros mean no contact"},
            headers=w.s.headers,
        )
        assert back.status_code == 200, back.text
        history = back.json()["data"]["history"]
        assert [v["source"] for v in history] == ["library", "rejected", "library"]
        assert "Only 0.41" in history[1]["reason"] and "no contact" in history[2]["reason"]
        again = (await client.get(f"{w.base}/findings?source=rejected")).json()["data"]
        assert again == []


# ---- the question ------------------------------------------------------------------------------


# ---- choosing and taking in a dataset ----------------------------------------------------------


def _openml(monkeypatch, versions: list[tuple[int, int]], target="y"):
    """openml's search and metadata, mocked: (dataset id, version) of datasets named ``bank``."""
    import openml

    def list_datasets(**kwargs):
        return pd.DataFrame(
            [
                {"did": did, "name": "bank", "version": v, "status": "active",
                 "NumberOfInstances": 300, "NumberOfFeatures": 5,
                 "NumberOfNumericFeatures": 3, "NumberOfSymbolicFeatures": 2}
                for did, v in versions
            ]
        )  # fmt: skip

    def get_dataset(dataset_id, **kwargs):
        version = dict(versions)[int(dataset_id)]
        return SimpleNamespace(
            dataset_id=int(dataset_id), name="bank", version=version, licence="CC0",
            default_target_attribute=target,
            url=f"https://www.openml.org/data/get_csv/{1000 + int(dataset_id)}",
        )  # fmt: skip

    monkeypatch.setattr(openml.datasets, "list_datasets", list_datasets)
    monkeypatch.setattr(openml.datasets, "get_dataset", get_dataset)


def _network(harness, routes: dict[str, httpx.Response], address: str = PUBLIC_IP) -> list[str]:
    asked: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        for prefix, response in routes.items():
            if str(request.url).startswith(prefix):
                return response
        if "archive.ics.uci.edu/api/datasets/list" in str(request.url):
            return httpx.Response(200, json={"status": 200, "data": []})
        return httpx.Response(404)

    async def resolve(host: str, port: int) -> list[str]:
        return [address]

    harness.app.state.workspace_data_transport = httpx.MockTransport(handle)
    harness.app.state.workspace_data_resolver = resolve
    return asked


async def _datasets(harness, project_id: str) -> list[PlatformVersion]:
    async with harness.factory() as db:
        return list(
            await db.scalars(
                select(PlatformVersion)
                .join(Dataset, Dataset.id == PlatformVersion.dataset_id)
                .where(Dataset.project_id == UUID(project_id))
            )
        )


async def _raw_with_intake(harness, project_id: str) -> PlatformVersion:
    """The one raw file taken in, and its Intake made by the Platform after it."""
    found = await _datasets(harness, project_id)
    (raw,) = [v for v in found if v.kind == "original"]
    (intake,) = [v for v in found if v.kind == "intake"]
    assert intake.parent_version_id == raw.id
    return raw


async def test_a_public_dataset_is_taken_in_once_the_researcher_chose_it(
    harness: Harness, monkeypatch
):
    _openml(monkeypatch, [(61, 1), (62, 2)])
    data = csv_bytes(table())
    reason = "300 rows and an open licence"
    steps = [
        [function_call("data_search", {"name": "bank"}, call_id="s")],
        [function_call("data_take_in", {"key": "openml:61", "reason": reason}, call_id="c")],
        [assistant_message("taken in")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        csv_url = "https://www.openml.org/data/get_csv/1061"
        _network(harness, {csv_url: httpx.Response(200, content=data)})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        found = told(w.s.model, "s")["candidates"]
        assert [(c["key"], c["rows"]) for c in found] == [("openml:61", 300), ("openml:62", 300)]
        (asked,) = [r.payload for r in await records(harness, w.ws["id"])
                    if r.kind == "approval.requested"]  # fmt: skip
        # the card names every candidate and what agreeing does; nothing is downloaded before it
        asks = " ".join(asked["preview"]["asks"])
        assert asks.count("300 rows, ") == 2 and asks.count("The one proposed") == 1
        assert "reason: 300 rows and an open licence" in asks and "openml:" not in asks
        assert "downloaded into the project" in asked["preview"]["agreeing"]
        assert await _datasets(harness, w.s.project["id"]) == []
        url = f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/approvals"
        decision = {"call_id": "c", "approve": True}
        done = await client.post(url, json={"decisions": [decision]}, headers=w.s.headers)
        assert done.status_code == 202, done.text
        await settle(harness)
        await jobs_of(harness.app.state).settle()
        (choice,) = objects_of(await records(harness, w.ws["id"]), "data.choice")
        assert choice["chosen"] == "openml:61" and choice["reason"] == reason
        assert [c["key"] for c in choice["candidates"]] == ["openml:61", "openml:62"]
        assert told(w.s.model, "c")["rows"] == 300
        version = await _raw_with_intake(harness, w.s.project["id"])
        details = version.source_details
        assert version.source_type == "public"
        assert details["file_url"] == csv_url
        assert details["license"] == "CC0" and details["fetched_at"].endswith("Z")
        assert details["sha256"] == hashlib.sha256(data).hexdigest()


async def _chosen(harness, client, w, call_id: str) -> None:
    """The researcher agrees to the dataset the card ``call_id`` proposes."""
    url = f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/approvals"
    body = {"decisions": [{"call_id": call_id, "approve": True}]}
    done = await client.post(url, json=body, headers=w.s.headers)
    assert done.status_code == 202, done.text
    await settle(harness)
    await jobs_of(harness.app.state).settle()


async def test_openml_intake_uses_the_sdk_url_and_keeps_the_original_arff(harness, monkeypatch):
    import openml
    from openml.datasets import OpenMLDataset

    _openml(monkeypatch, [(43978, 1)])
    dataset = OpenMLDataset(
        name="bank",
        description="Credit outcome",
        dataset_id=43978,
        version=1,
        licence="CC0",
        default_target_attribute="y",
        url="https://openml.org/data/v1/download/22103066/credit.arff",
    )
    assert not hasattr(dataset, "file_id")
    monkeypatch.setattr(openml.datasets, "get_dataset", lambda *a, **kw: dataset)
    raw = (
        b"@relation credit\n@attribute income numeric\n@attribute y {yes,no}\n@data\n"
        + b"100,yes\n200,no\n" * 150
    )
    steps = [
        [function_call("data_search", {"name": "bank"}, call_id="s")],
        [
            function_call(
                "data_take_in", {"key": "openml:43978", "reason": "it fits"}, call_id="taken"
            )
        ],
        [assistant_message("taken in")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        url = "https://www.openml.org/data/v1/download/22103066/credit.arff"
        _network(harness, {url: httpx.Response(200, content=raw)})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _chosen(harness, client, w, "taken")
        assert told(w.s.model, "taken")["rows"] == 300
        version = await _raw_with_intake(harness, w.s.project["id"])
        assert version.original_filename == "bank.arff"
        assert version.source_details["file_url"] == url
        assert version.sha256 == __import__("hashlib").sha256(raw).hexdigest()


async def test_an_http_download_through_the_tool_keeps_no_dataset(harness: Harness, monkeypatch):
    _openml(monkeypatch, [(61, 1)])
    import openml

    real = openml.datasets.get_dataset

    def plain(dataset_id, **kwargs):
        return SimpleNamespace(
            **{**vars(real(dataset_id)), "url": "http://www.openml.org/data/get_csv/1061"}
        )

    monkeypatch.setattr(openml.datasets, "get_dataset", plain)
    steps = [
        [function_call("data_search", {"name": "bank"}, call_id="s")],
        [function_call("data_take_in", {"key": "openml:61", "reason": "it fits"}, call_id="plain")],
        [assistant_message("refused")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        _network(harness, {})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await _chosen(harness, client, w, "plain")
        assert "only https" in sent(w.s.model, "plain")
        assert await _datasets(harness, w.s.project["id"]) == []
