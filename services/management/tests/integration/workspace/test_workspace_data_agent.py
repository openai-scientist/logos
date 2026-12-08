"""The data agent of a Workspace through the API, with a scripted model: its code runs in the SDK's
SandboxAgent on Docker with no network and no outcome column, every shell call is a Run, a row
never leaves; without Docker the shell says so and the quality card shows it. A finding of the
agent and a rejection need evidence on the data version; a rejection is kept at once and the
researcher restores it. A question is framed (context, options, explanation); handing it to the
system (``delegate``) writes four records. A public dataset is taken in only once the researcher
picked among same-named versions or tables, through HTTPS to an allowed host. A person outside
the project is refused."""

import io
import json
import shutil
import subprocess
import zipfile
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
from management.workspace.data import fetch
from management.workspace.data.jobs import jobs_of
from management.workspace.data.sandbox import NO_CODE_TEXT, image
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import (
    RAW_VALUE,
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)

PUBLIC_IP = "93.184.216.34"


def ask(
    question: str, labels: list[str], kind: str = "fact", items=("prediction",), **more
) -> dict:
    """The arguments of ``ask_researcher``: the first label recommended. ``items``: the open items
    of the researcher it serves (phase-guide-1: a question serves one)."""
    return {
        "question": question,
        "kind": kind,
        "context": {"seen": "the search and the package", "refs": []},
        # decision-rights-1: an option carries its value; a fact may be unknown
        "options": [
            {
                "label": label,
                "consequence": f"{label} is used",
                "recommended": i == 0,
                "value": label,
            }
            for i, label in enumerate(labels)
        ]
        + (
            [
                {
                    "label": "I do not know",
                    "consequence": "it stays open",
                    "recommended": False,
                    "value": "unknown",
                }
            ]
            if kind == "fact"
            else []
        ),
        "explanation": "only you know which one you meant",
        "safe_default": "the first one, flagged",
        "scope": [],
        "blocks": [],
        "items": list(items),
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
    found = subprocess.run(["docker", "image", "inspect", image()], capture_output=True)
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


async def job(harness, client, base: str, answer) -> dict:
    assert answer.status_code == 202, answer.text
    await jobs_of(harness.app.state).settle()
    state = (await client.get(f"{base}/jobs/{answer.json()['data']['id']}")).json()["data"]
    assert state["status"] == "finished", state
    return state["result"]


async def ready(harness, client, steps, *, sandbox=None, seal=False, data=True, mode="together"):
    """A data Workspace with its default tools, a checked dataset version (sealed if asked) and
    an agent session; ``sandbox`` replaces how the Docker client is made (None: no sandbox)."""
    s = await study(harness, client, steps=steps)
    harness.app.state.workspace_toolkits = None
    harness.app.state.workspace_sandbox = sandbox or (lambda: None)
    ws = await workspace(client, s)
    base = f"{s.base}/{ws['id']}/data"
    frame = table()
    if data:
        up = await upload_dataset(
            client, s.session, s.project["id"], content=csv_bytes(frame), filename="bank.csv"
        )
        assert up.status_code == 201, up.text
        version = up.json()["data"]["latest_version"]["id"]
        body = {"dataset_version_id": version, "outcome": "y", "positive": "yes"}
        await job(harness, client, base, await client.post(f"{base}/checks", json=body,
                                                           headers=s.headers))  # fmt: skip
        if seal:
            body = {"method": "tail_by_order", "fraction": 0.2}
            await job(harness, client, base, await client.post(f"{base}/seal", json=body,
                                                               headers=s.headers))  # fmt: skip
    session = await agent_session(client, s, ws["id"], mode=mode)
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


# ---- the sandbox -------------------------------------------------------------------------------


def _py(code: str) -> dict:
    return {"cmd": f'python3 -c "{code}"'}


@needs_docker
async def test_code_runs_in_docker_without_network_or_outcome_and_no_row_leaves(
    harness: Harness, caplog
):
    import docker
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    def sandbox():
        return DockerSandboxClient(docker.from_env()), DockerSandboxClientOptions(
            image=image(), network_mode="none"
        )

    head = "import pandas as pd, json; d = pd.read_parquet('features.parquet'); "
    steps = [
        [function_call("exec_command", _py(
            head + "print(json.dumps({'age': {'n': len(d), 'mean': float(d.age.mean())}}))"),
            call_id="mean")],
        [function_call("exec_command", _py(head + "d['y']"), call_id="outcome")],
        [function_call("exec_command", _py(
            "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)"),
            call_id="net")],
        [function_call("exec_command", _py(
            head + "print(json.dumps({'rows': d.iloc[5:9].to_dict('records')}))"),
            call_id="rows")],
        [function_call("data_load_outcome", {}, call_id="early")],
        [assistant_message("checked")],
        [function_call("data_load_outcome", {}, call_id="load")],
        [function_call("exec_command", _py(
            "import pandas as pd, json; e = pd.read_csv('exploration.csv'); "
            "s = float((e.y == 'yes').mean()); "
            "print(json.dumps({'y': {'n': len(e), 'positive_share': s}}))"),
            call_id="share")],
        [assistant_message("done")],
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps, sandbox=sandbox)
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
        assert sent(model, "early").startswith("refused")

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
        assert len(looks) == 1 and looks[0]["rows_read"] == 240
        run_id = json.loads(sent(model, "mean"))["run_id"]
        shown = await client.get(f"{w.base}/runs/{run_id}")
        assert shown.status_code == 200 and shown.json()["data"]["output"] == mean["output"]

    everything = all_text(rows_) + json.dumps([c.input for c in model.calls], default=str)
    assert RAW_VALUE not in everything
    assert RAW_VALUE not in caplog.text


async def test_without_docker_the_shell_answers_unavailable_and_the_card_lists_it(
    harness: Harness,
):
    steps = [
        [function_call("exec_command", {"cmd": "python3 -c 'print(1)'"}, call_id="c1")],
        [assistant_message("no sandbox")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, sandbox=lambda: None)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        answer = json.loads(sent(w.s.model, "c1"))
        assert answer == {"status": "sandbox_unavailable", "reason": NO_CODE_TEXT}
        rows = await records(harness, w.ws["id"])
        assert [
            (r["execution_status"], r["output_status"], r["reason_code"])
            for r in objects_of(rows, "data.run")
        ] == [("failed", "withheld", "sandbox_unavailable")]
        verified = await job(
            harness, client, w.base, await client.post(f"{w.base}/verify", json={},
                                                        headers=w.s.headers)
        )  # fmt: skip
        assert any(x.get("text") == NO_CODE_TEXT for x in verified["limitations"])


# ---- findings, rejections, restoration ---------------------------------------------------------


async def _record_run(harness, w, output: dict, version: str | None = "latest") -> str:
    """A run of the sandbox, recorded as ``on_run`` records one (Docker is not needed here)."""
    from logos_data.runs import add_run

    from management.workspace.data import service
    from management.workspace.data.store import Actor, object_id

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
        found = (await client.get(f"{w.base}/findings?source=library")).json()["data"]
        target = next(f for f in found if f["kind"] not in ("clear", "skipped"))
        good = await _record_run(harness, w, {"share": 0.4137, "n": 300})
        other = await _record_run(harness, w, {"share": 0.5, "n": 3}, version="datasetversion-x")
        script(
            harness,
            w,
            [
                [function_call("data_add_finding", {
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [],
                    "reason": "none"}, call_id="bare")],
                [function_call("data_add_finding", {
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [other],
                    "reason": "elsewhere"}, call_id="elsewhere")],
                [function_call("data_add_finding", {
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [good],
                    "reason": "A share of 0.73."}, call_id="strange")],
                [function_call("data_add_finding", {
                    "name": "a", "kind": "post_event", "columns": ["age"], "evidence": [good],
                    "reason": "A share of 0.41 over 300 rows."}, call_id="added")],
                [function_call("data_reject_finding", {
                    "finding_id": target["id"], "evidence": [], "reason": "no"},
                    call_id="unbacked")],
                [function_call("data_reject_finding", {
                    "finding_id": target["id"], "evidence": [good],
                    "reason": "Only 0.41 of rows, by the run."}, call_id="rejected")],
                [assistant_message("done")],
            ]
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        model = w.s.model
        assert "needs evidence" in sent(model, "bare")
        assert "another data version" in sent(model, "elsewhere")
        assert json.loads(sent(model, "strange"))["added"] == {"n": 1}  # kept, with a warning
        rows = await records(harness, w.ws["id"])
        (warning,) = objects_of(rows, "data.numberwarning")
        assert "0.73" in str(warning)
        runs = len(objects_of(rows, "data.run"))
        looks = len(objects_of(rows, "data.look"))
        assert json.loads(sent(model, "added")) == {
            "added": {"n": 1}, "runs": {"n": runs}, "looks": {"n": looks}
        }  # fmt: skip
        assert "needs evidence" in sent(model, "unbacked")
        assert json.loads(sent(model, "rejected"))["rejected"] == {"n": 1}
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


async def test_a_framed_question_never_waits_and_the_researcher_answers_it_in_the_list(
    harness: Harness,
):
    """decision-rights-1: a question never stops the turn, in guided mode too; it is kept open
    with its context and options, its item is provisional on the recommended option, and the
    researcher answers it in their list (an item with no default cannot be handed over)."""
    question = ask("What do you expect of y?", ["y rises with age", "no change"],
                   scope=["previous"])  # fmt: skip
    value = ask("Drop the copies?", ["yes", "no"], kind="value")
    value["options"][0]["recommended"] = False
    steps = [
        [function_call("ask_researcher", value, call_id="bad")],
        [function_call("ask_researcher", question, call_id="q1")],
        [assistant_message("noted")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, mode="guided", seal=True)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert json.loads(sent(w.s.model, "bad").removeprefix("refused: "))["code"] == (
            "needs_options"
        )
        rows = await records(harness, w.ws["id"])
        assert "approval.requested" not in kinds(rows)
        (asked,) = [r.payload for r in rows if r.kind == "ask.open"]
        assert asked["question"] == question["question"] and asked["items"] == ["prediction"]
        assert asked["chosen"] == "y rises with age" and len(asked["options"]) == 3
        assert json.loads(sent(w.s.model, "q1"))["response"] == "provisional"

        item = f"{w.base}/decisions/prediction"
        handed = await client.post(item, json={"response": "delegate"}, headers=w.s.headers)
        assert handed.status_code == 409 and "no default" in handed.text
        done = await client.post(
            item, json={"response": "decide", "value": "y rises with age"}, headers=w.s.headers
        )
        assert done.status_code == 200, done.text
        rows = await records(harness, w.ws["id"])
        (answered,) = [r.payload for r in rows if r.kind == "ask.answered"]
        listed = (await client.get(f"{w.base}/progress")).json()["data"]["decisions"]
    assert answered["item"] == "prediction" and answered["value"] == "y rises with age"
    assert "prediction" not in [i["id"] for i in listed]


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
            default_target_attribute=target, file_id=1000 + int(dataset_id),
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
    (raw,) = [v for v in found if v.kind == "raw"]
    (intake,) = [v for v in found if v.kind == "intake"]
    assert intake.parent_version_id == raw.id
    return raw


@pytest.mark.parametrize("mode", ["guided", "together", "auto"])
async def test_the_choice_of_a_dataset_scores_each_criterion_and_waits(
    harness: Harness, monkeypatch, mode
):
    _openml(monkeypatch, [(61, 1), (62, 2)])
    scores = {"openml:61": {"rows": 1, "licence": 1}, "openml:62": {"rows": 1, "licence": 0}}
    steps = [
        [function_call("data_search", {"name": "bank"}, call_id="s")],
        [function_call("data_choose", {
            "chosen": "openml:61", "criteria": ["rows", "licence"],
            "scores_json": json.dumps(scores), "reason": "open licence"}, call_id="c")],
        [assistant_message("chosen")],
    ]  # fmt: skip
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False, mode=mode)
        _network(harness, {})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        found = json.loads(sent(w.s.model, "s"))["candidates"]
        assert found["openml:61"] == {"n": 300, "count": 5, "label": "bank v1"}
        # decision-rights-1: in together and auto mode the choice is made at once, provisionally;
        # in guided mode it waits on its card for the researcher
        rows = await records(harness, w.ws["id"])
        if mode == "guided":
            (asked,) = [r.payload for r in rows if r.kind == "approval.requested"]
            assert asked["tool"] == "data_choose"
            url = f"{w.s.base}/{w.ws['id']}/sessions/{w.session['id']}/approvals"
            decision = {"call_id": "c", "approve": True, "prediction": "61 is chosen"}
            done = await client.post(url, json={"decisions": [decision]}, headers=w.s.headers)
            assert done.status_code == 202, done.text
            await settle(harness)
            rows = await records(harness, w.ws["id"])
        else:
            assert "approval.requested" not in kinds(rows)
        (choice,) = objects_of(rows, "data.choice")
        assert choice["chosen"] == "openml:61" and choice["scores"] == scores
        assert [c["key"] for c in choice["candidates"]] == ["openml:61", "openml:62"]


async def test_two_versions_of_a_name_are_asked_before_one_is_taken_in(
    harness: Harness, monkeypatch
):
    _openml(monkeypatch, [(61, 1), (62, 2)])
    data = csv_bytes(table())
    question = ask("Which version of bank?", ["openml:61", "openml:62"], items=["data_version"])
    steps = [
        [function_call("data_intake", {"key": "openml:61"}, call_id="early")],
        [function_call("ask_researcher", question, call_id="which")],
        [function_call("data_intake", {"key": "openml:61"}, call_id="taken")],
        [assistant_message("taken in")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        csv_url = "https://www.openml.org/data/get_csv/1061"
        _network(harness, {csv_url: httpx.Response(200, content=data)})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "ask the researcher which one" in sent(w.s.model, "early")
        # decision-rights-1: the question does not stop the turn; the recommended version is
        # taken in provisionally, and the researcher may change it in their list
        assert json.loads(sent(w.s.model, "which"))["value"] == "openml:61"
        await jobs_of(harness.app.state).settle()
        taken = json.loads(sent(w.s.model, "taken"))
        assert taken["taken_in"] == {"n": 1} and taken["rows"] == {"n": 300}
        version = await _raw_with_intake(harness, w.s.project["id"])
        details = version.source_details
        assert version.source_type == "public"
        assert details["file_url"] == "https://www.openml.org/data/get_csv/1061"
        assert details["license"] == "CC0" and details["fetched_at"].endswith("Z")
        assert details["sha256"] == __import__("hashlib").sha256(data).hexdigest()


async def test_a_package_of_two_tables_is_asked_before_one_is_taken_in(harness: Harness):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("bank/bank.csv", csv_bytes(table()))
        z.writestr("bank/bank-full.csv", csv_bytes(table(400)))
    meta = {
        "status": 200,
        "data": {"uci_id": 222, "name": "Bank Marketing", "num_instances": 300,
                 "num_features": 5, "license": "CC BY 4.0",
                 "data_url": "https://archive.ics.uci.edu/static/public/222/bank.zip",
                 "variables": [{"name": "y", "role": "Target", "type": "Binary"}]},
    }  # fmt: skip
    question = ask("Which table?", ["bank/bank.csv", "bank/bank-full.csv"], items=["data_version"])
    steps = [
        [function_call("data_intake", {"key": "uci:222", "table": "bank/bank.csv"}, call_id="e")],
        [function_call("ask_researcher", question, call_id="which")],
        [function_call("data_intake", {"key": "uci:222", "table": "bank/bank.csv"}, call_id="t")],
        [assistant_message("taken in")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        _network(
            harness,
            {
                "https://archive.ics.uci.edu/api/dataset?": httpx.Response(200, json=meta),
                "https://archive.ics.uci.edu/static/": httpx.Response(
                    200, content=archive.getvalue()
                ),
            },
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "several tables" in sent(w.s.model, "e")
        # decision-rights-1: the question does not stop the turn; the recommended table is taken
        # in provisionally
        assert json.loads(sent(w.s.model, "which"))["value"] == "bank/bank.csv"
        await jobs_of(harness.app.state).settle()
        assert json.loads(sent(w.s.model, "t"))["rows"] == {"n": 300}
        version = await _raw_with_intake(harness, w.s.project["id"])
        assert version.source_details["table"] == "bank/bank.csv"
        assert version.source_details["license"] == "CC BY 4.0"


@pytest.mark.parametrize(
    ("url", "routes", "address", "reason"),
    [
        ("https://evil.example.com/a.csv", {}, PUBLIC_IP, "not in the allowed list"),
        ("http://www.openml.org/a.csv", {}, PUBLIC_IP, "only https"),
        ("https://www.openml.org/a.csv", {}, "10.0.0.7", "not public"),
        (
            "https://www.openml.org/a.csv",
            {"https://www.openml.org/a.csv": httpx.Response(
                302, headers={"location": "https://archive.ics.uci.edu/a.csv"})},
            PUBLIC_IP,
            "redirect to another host",
        ),
        (
            "https://www.openml.org/a.csv",
            {"https://www.openml.org/a.csv": httpx.Response(200, content=b"x" * 2048)},
            PUBLIC_IP,
            "larger than the limit",
        ),
    ],
)  # fmt: skip
async def test_a_download_outside_the_rules_is_refused_and_nothing_is_kept(
    url, routes, address, reason
):
    asked: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        for prefix, response in routes.items():
            if str(request.url).startswith(prefix):
                return response
        return httpx.Response(200, content=b"a,b\n1,2\n")

    async def resolve(host: str, port: int) -> list[str]:
        return [address]

    getter = fetch.Fetcher(max_bytes=1024, transport=httpx.MockTransport(handle), resolver=resolve)
    with pytest.raises(fetch.FetchRefused, match=reason):
        await getter.get(url)
    # refused before a request, or after one whose bytes were dropped
    assert len(asked) <= 1


async def test_an_http_download_through_the_tool_keeps_no_dataset(harness: Harness, monkeypatch):
    _openml(monkeypatch, [(61, 1)])
    import openml

    real = openml.datasets.get_dataset

    def plain(dataset_id, **kwargs):
        return SimpleNamespace(**{**vars(real(dataset_id)), "file_id": 1061})

    monkeypatch.setattr(fetch, "OPENML_CSV", "http://www.openml.org/data/get_csv/{file_id}")
    monkeypatch.setattr(openml.datasets, "get_dataset", plain)
    steps = [
        [function_call("data_intake", {"key": "openml:61"}, call_id="plain")],
        [assistant_message("refused")],
    ]
    async with harness.client() as client:
        w = await ready(harness, client, steps, data=False)
        _network(harness, {})
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert "only https" in sent(w.s.model, "plain")
        assert await _datasets(harness, w.s.project["id"]) == []


# ---- the dictionary and the routes -------------------------------------------------------------


async def test_the_dictionary_shows_unsourced_columns_and_an_outsider_is_refused(
    harness: Harness,
):
    from logos_data.dictionary import add_document

    from management.workspace.data.store import Actor

    async with harness.client() as client, harness.client() as outsider:
        w = await ready(harness, client, [])
        text = "age: the age of the client, in years.\nprevious: contacts before this campaign"
        doc = await jobs_of(harness.app.state).run(
            harness.app.state,
            UUID(w.ws["id"]),
            lambda r: add_document(r, "names.txt", text, "upload"),
            Actor("user", None, None),
        )
        script(
            harness,
            w,
            [
                [function_call("data_propose_meaning", {"items": [{
                    "column": "age", "meaning": "Age of the client", "role": "measure",
                    "unit": "years", "document": doc.sha256,
                    "quote": "The AGE of the client,   in years"}]}, call_id="good")],
                [function_call("data_propose_meaning", {"items": [{
                    "column": "previous", "meaning": "Earlier contacts", "role": "measure",
                    "document": doc.sha256, "quote": "number of contacts performed before"}]},
                    call_id="bad")],
                [assistant_message("done")],
            ]
        )  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        assert json.loads(sent(w.s.model, "good")) == {"sourced": {"n": 1}}
        assert json.loads(sent(w.s.model, "bad")) == {"unsourced": {"n": 1}}
        book = (await client.get(f"{w.base}/dictionary")).json()["data"]
        labels = {c["column"]: c["label"] for c in book["columns"]}
        assert labels == {"age": "có nguồn", "previous": "chưa có nguồn"}
        assert book["documents"][0]["sha256"] == doc.sha256
        confirmed = await client.post(
            f"{w.base}/dictionary/age/confirm", json={"role": "measure"}, headers=w.s.headers
        )
        assert confirmed.status_code == 200 and confirmed.json()["data"]["confirmed_by"]

        await login(harness, outsider, uid="outsider", email="outsider@example.com")
        for path in ("dictionary", "findings?source=rejected", "runs/run-x~00000000"):
            answer = await outsider.get(f"{w.base}/{path}")
            assert answer.status_code in (403, 404), path
        restore = await outsider.post(f"{w.base}/findings/f-1/restore", json={"reason": "x"})
        assert restore.status_code in (403, 404)
