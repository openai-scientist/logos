"""An Execution Workspace through the API, from a family Experimental Design locked to the research
package: a published, sealed table; two hypotheses of one input designed as one family, dry-run
and locked; the family handed on; the link approved by the manager and accepted; the designs run
in parallel on the development rows; the sealed rows opened once and every confirmation scored on
them; the family read together (Holm across it); the researcher's conclusions; the package with
its checksums, by hash, downloaded. Then what is refused: a seal opened before the runs, a read
before every result, a conclusion before the reading, a family not locked, a run twice.

The sandbox is this Python in a folder (``LocalSandbox``): the same harness, scorer and run
function as in Docker, run as the sandbox runs them."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import httpx
import openai
import pandas as pd
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_design.brief import final_check
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol
from logos_execution.cleanings import CHANGES, CLEANINGS
from logos_execution.page import answers_told
from sqlalchemy import select

from management.core.errors import APIError
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.personal_columns import decide
from management.workspace import continuity, objects, phases, sandbox
from management.workspace import links as linking
from management.workspace.data import service as data_service
from management.workspace.data.tables import ParentUnreadable
from management.workspace.design import run as design_run
from management.workspace.design.run import design_jobs
from management.workspace.design.service import KIND
from management.workspace.execution import cleanings, initiative
from management.workspace.execution import service as execution
from management.workspace.execution.tools import execution_toolkit
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from tests.helpers import python_here
from tests.helpers.harness import Harness
from tests.integration.workspace import test_workspace_design as design_tests
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
    writes_in_run,
)
from tests.integration.workspace.test_dataset_lifecycle import (
    bank,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_design import (
    _base,
    _design,
    _design_input,
    _published_data,
    _two_hypotheses,
)
from tests.integration.workspace.test_writing_workspace import written_from


async def _design_run(client, s, design_ws: dict) -> dict:
    """The design Workspace's open Run (``_family`` started it)."""
    runs = (await client.get(f"{s.base}/{design_ws['id']}/runs")).json()["data"]
    return next(r for r in runs if r["status"] == "running")


async def _finish(client, s, ws: dict, run: dict, status="completed") -> None:
    done = await client.post(
        f"{s.base}/{ws['id']}/runs/{run['id']}/finish", json={"status": status, "reason": "Test"},
        headers=s.headers,
    )  # fmt: skip
    assert done.status_code == 200, done.text


async def _linked(client, s, design_ws, design_run, exec_ws, items=()) -> dict:
    """A link from a finished design Run: the locks approved it, so Execution has it at once."""
    links = f"{s.base[: -len('/workspaces')]}/links"
    asked = await client.post(
        links, headers=s.headers,
        json={"source_workspace_id": design_ws["id"], "target_workspace_id": exec_ws["id"],
              "run_id": design_run["id"], "message": "Run the locked family as planned",
              "items": list(items)},
    )  # fmt: skip
    assert asked.status_code == 201, asked.text
    link = asked.json()["data"]
    assert (link["status"], link["version"]) == ("accepted", 3)
    assert link["decision"]["with_lock"] is True
    return link


async def _start(client, s, ws: dict, **body) -> dict:
    """A Run of ``ws``: all work there is a Run's."""
    made = await client.post(
        f"{s.base}/{ws['id']}/runs", json={"title": "Run", **body}, headers=s.headers
    )
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _lock(harness: Harness, design_ws: dict, view: dict, user_id, agreed=None) -> None:
    """The Project Manager's lock, as ``approve_design`` writes it: the Protocol the researcher
    submitted, committed with its hash. (Submission and approval are tested with the Design
    Workspace.) ``agreed``: the final check its page put to them; None: an older lock."""
    protocol = Protocol.model_validate(view["protocol"])
    async with writes_in_run(harness, design_ws["id"]) as db:  # as the route binds it
        held = await db.get(Workspace, UUID(design_ws["id"]), with_for_update=True)
        await objects.create_object(
            db, held, object_kind=KIND, object_id=view["id"], status="committed",
            actor_kind="user", actor_user_id=UUID(user_id),
            data={"protocol": protocol.model_dump(mode="json"), "lock_hash": lock_hash(protocol),
                  "approved_version": 1, **({"final_check": agreed} if agreed else {})},
        )  # fmt: skip


@pytest.fixture
def confirmable(monkeypatch):
    """The data stage's handoff reaches confirmation. Its conditions (a confirmatory seal before
    any look, the unit known, timing answered, leakage checked) are the Dataset Workspace's and
    tested there; here the bank table stands for a version that met them."""

    handoff = data_service.handoff

    def confirmed(record, *args, **kwargs):
        document = handoff(record, *args, **kwargs)
        document["readiness"] = {**document["readiness"], "level": "confirmation"}
        return document

    monkeypatch.setattr(data_service, "handoff", confirmed)

    # Design does nothing by itself here (its own tests hold that): on the one SQLite connection
    # these tests share, what it does beside a request rolls back or joins that request's writes
    monkeypatch.setattr(
        "management.workspace.design.initiative._schedule", lambda *_args, **_kw: None
    )


ROWS = 2000


#: the assistant's code: the share of the positive class on the sealed rows, with a normal
#: interval; the n of an item is its rows
ANALYSIS = """
share, n = float(y.mean()), len(table)
se = (share * (1 - share) / n) ** 0.5
save([{"label": "share positive", "estimate": share, "low": share - 1.96 * se,
       "high": share + 1.96 * se, "n": n}], "share positive")
"""
ONE_ROW = """
import json
json.dump({"items": [{"label": "one", "estimate": 1.0, "n": 1}]}, open("result.json", "w"))
"""


async def _unpacked(harness, exec_ws: dict, archive: zipfile.ZipFile, to: Path) -> Path:
    """The package as a reader holds it, its table the very one the platform reads."""
    async with study_reads(harness.app.state, UUID(exec_ws["id"])) as db:
        family = await execution.family_of(db, await db.get(Workspace, UUID(exec_ws["id"])))
    member = family.members[0]
    whole, _ = await execution._rows(
        harness.app.state, family.protocols[member["design_id"]],
        UUID(member["data_workspace_id"]), Actor("user", None, "execution"),
    )  # fmt: skip
    archive.extractall(to)
    enclosed = pd.read_parquet(to / "research-package" / "data" / "clean.parquet")
    pd.testing.assert_frame_equal(enclosed, whole.reset_index(drop=True))
    return to / "research-package"


def _checked(archive: zipfile.ZipFile, to: Path):
    """The package verified, then run again from itself alone."""
    archive.extractall(to)
    package = to / "research-package"
    checked = python_here.run_script(["verify.py"], package)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    with pytest.MonkeyPatch.context() as here:
        here.setattr(subprocess, "run", python_here.run)
        return python_here.run_script(["rerun.py"], package)


async def _family(
    harness, client, s, monkeypatch, basis="sealed_part"
) -> tuple[dict, dict, str, list[dict]]:
    # enough sealed rows that the planned interval is narrower than the smallest effect
    monkeypatch.setattr(design_tests, "bank", lambda: bank(ROWS))
    harness.app.state.workspace_sandbox = lambda: (LocalSandbox(), None)

    async def build():
        data_ws = await _published_data(harness, client, s)
        design_ws = await workspace(client, s, kind="design", name="Design")
        await _start(client, s, design_ws)  # the designs and the hand-on are this Run's
        first = (await _design(client, s, design_ws, data_ws)).json()["data"]
        stored = next(
            r for r in await records(harness, design_ws["id"]) if r.object_id == first["id"]
        )
        data = stored.payload["data"]["data"]
        doc = _two_hypotheses(data_ws["id"], data["clean_version_id"], data["clean_sha256"])
        second = doc["hypotheses"][1]
        second["statement"] = "Clients in Hanoi say yes more often."
        second["prediction"] = "A larger share of clients in Hanoi say yes."
        second["contrast"] = {
            "kind": "groups",
            "groups": {
                "a": [{"column": "city", "op": "==", "value": "hanoi"}],
                "b": [{"column": "city", "op": "!=", "value": "hanoi"}],
                "a_label": "Hanoi",
                "b_label": "Elsewhere",
            },
            "text": "Hanoi against the other cities",
        }
        doc["data"]["rows"] = ROWS
        made = await client.post(
            f"{_base(s, design_ws)}/from-input/family", json={"title": "Campaign", "input": doc},
            headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        body = made.json()["data"]
        views = []
        for created in body["created"]:
            url = f"{_base(s, design_ws)}/{created['id']}"
            view = (await client.get(url)).json()["data"]
            put = await client.put(
                f"{url}/decisions",
                json={
                    "decisions": {**view["decisions"], "sesoi": 0.15, "level": "confirmation"},
                    "base_seq": view["base_seq"],
                },
                headers=s.headers,
            )
            assert put.status_code == 200, put.text
            started = await client.post(f"{url}/dry-run", headers=s.headers)
            assert started.status_code == 202, started.text
            await design_jobs(harness.app.state).settle()
            view = (await client.get(url)).json()["data"]
            assert view["protocol"]["dry_run"]["status"] == "passed", view["protocol"]["dry_run"]
            assert view["protocol"]["ceiling"]["basis"] == basis, view["protocol"]["ceiling"]
            views.append(view)
        return data_ws, design_ws, body["family"], views

    return await harness.remembered(client, ("designed_family", basis), build)


async def _withdrawn(*_args, **_kwargs) -> None:
    raise APIError(409, "VERSION_WITHDRAWN", "This data version was withdrawn")


async def _phases_alone(app_state, workspace_id, user_id) -> None:
    """The platform moves the phases as the record holds, and starts no work."""
    workspace, state = await initiative._state(app_state, workspace_id)
    if state.family is not None:
        await phases.advance(app_state, workspace)


async def test_a_family_runs_confirms_once_is_read_together_and_packed(
    harness: Harness, confirmable, monkeypatch, tmp_path: Path
):
    # the request to Data is read in its stream: its assistant's turn is ``continuity``'s test
    monkeypatch.setattr("management.workspace.execution.tools.deliver", lambda *_: None)
    async with harness.client() as client:
        s = await study(harness, client)
        user = s.session["user"]["id"]
        data_ws, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        assert [v["protocol"]["level"] for v in views] == ["confirmation", "confirmation"]
        hand = f"{s.base}/{design_ws['id']}/design/families/{key}/hand-on"
        early = await client.post(hand, headers=s.headers)
        assert early.status_code == 409 and early.json()["error"]["code"] == "NOT_LOCKED"
        await _lock(harness, design_ws, views[0], user)
        # the first member locked does not hold the sealed rows from the second: one family
        # confirms on them once, together (Holm across it)
        second = (await client.get(f"{_base(s, design_ws)}/{views[1]['id']}")).json()["data"]
        assert second["protocol"]["ceiling"]["basis"] == "sealed_part", second["protocol"][
            "ceiling"
        ]
        await _lock(harness, design_ws, views[1], user)
        handed = await client.post(hand, headers=s.headers)
        assert handed.status_code == 201, handed.text
        family = handed.json()["data"]
        assert [m["member"] for m in family["members"]] == ["H1", "H2"]
        assert family["combine"] == "holm"

        runs = (await client.get(f"{s.base}/{design_ws['id']}/runs")).json()["data"]
        run = next(r for r in runs if r["status"] == "running")
        done = await client.post(
            f"{s.base}/{design_ws['id']}/runs/{run['id']}/finish", json={"status": "completed"},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 200, done.text
        exec_ws = await workspace(client, s, kind="execution", name="Execution")
        # here every step is asked for by hand; what the platform does by itself has its own
        # test below
        monkeypatch.setattr(initiative, "_step", _phases_alone)
        link = await _linked(client, s, design_ws, run, exec_ws)
        (item,) = link["items"]
        assert item["kind"] == "design.handed"
        assert [m["member"] for m in item["preview"]["members"]] == ["H1", "H2"]
        await _start(client, s, exec_ws, handoff_link_id=link["id"])
        await execution.settle()

        base = f"{s.base}/{exec_ws['id']}/execution"
        state = (await client.get(base)).json()["data"]
        assert state["family"]["key"] == key and state["data_readable"] is True
        assert state["family"]["confirms"] and len(state["family"]["members"]) == 2
        phases = (await client.get(f"{s.base}/{exec_ws['id']}/phases")).json()["data"]
        assert [p["key"] for p in phases["phases"]] == [
            "receive", "run", "confirm", "read", "package"]  # fmt: skip
        assert phases["current"] == "run"  # the locks and the data hold: nobody proposes a move

        not_yet = await client.post(f"{base}/seal", json={"reason": "Confirm the family now."},
                                    headers=s.headers)  # fmt: skip
        assert not_yet.status_code == 409 and not_yet.json()["error"]["code"] == "NOT_READY"
        too_early = await client.post(f"{base}/read", headers=s.headers)
        assert too_early.status_code == 409 and too_early.json()["error"]["code"] == "RUNS_OPEN"

        # a run another worker holds is running until its deadline; past it, it is interrupted
        # and can run again (a restart, a worker that stopped)
        first = views[0]["id"]
        family_ref = {k: state["family"][k] for k in ("object_id", "version")}

        async def other_worker(job_id: str, deadline: datetime) -> list[str]:
            async with writes_in_run(harness, exec_ws["id"]) as db:
                await append_record(
                    db, UUID(exec_ws["id"]), kind=execution.STARTED, actor_kind="system",
                    actor_user_id=None,
                    payload={"family": family_ref, "design": first, "part": "development",
                             "job_id": job_id, "worker": "another-worker",
                             "deadline": deadline.isoformat()},
                )  # fmt: skip
            return [r["status"] for r in (await client.get(base)).json()["data"]["runs"]]

        now = datetime.now(UTC)
        assert await other_worker("elsewhere", now + timedelta(hours=1)) == ["running"]
        assert await other_worker("before-the-restart", now - timedelta(seconds=1)) == [
            "interrupted"
        ]
        started = await client.post(f"{base}/runs", json={"part": "development"},
                                    headers=s.headers)  # fmt: skip
        assert started.status_code == 202, started.text
        assert len(started.json()["data"]["started"]) == 2  # the two designs, in parallel
        await execution.settle()
        state = (await client.get(base)).json()["data"]
        dev = [r for r in state["runs"] if r["part"] == "development" and not r.get("fork")]
        assert [r["status"] for r in dev] == ["done", "done"], dev
        assert all(r["failure"] is None for r in dev), [r["failure"] for r in dev]
        assert all(r["check"]["status"] == "passed" for r in dev), [r["check"] for r in dev]
        again = await client.post(f"{base}/runs", json={"part": "development"}, headers=s.headers)
        assert again.json()["data"]["started"] == []  # a frozen result is never run again

        # a person may stop here: their words are kept with what the development rows say, as
        # exploration; the family is still unread, the seal unspent, and no sealed row is reached
        stopped = await client.post(f"{base}/conclusions",
                                    json={"member": "H1", "text": "Older clients seem to."},
                                    headers=s.headers)  # fmt: skip
        assert stopped.status_code == 201, stopped.text
        assert stopped.json()["data"]["level"] == "exploration"
        kept = (await client.get(base)).json()["data"]
        (said,) = kept["initial"]["H1"]["readings"]
        assert said["part"] == "development" and said["level"] == "exploration"
        assert said["decision"]["estimate"] is not None
        # the page the study can end with from here: that answer, its level, the person's words
        (run,) = (await client.get(f"{s.base}/{exec_ws['id']}/runs")).json()["data"]
        page = (await client.get(f"{s.base}/{exec_ws['id']}/runs/{run['id']}/closing")).json()
        page = page["data"]
        assert page["answered"] and page["level"] is None and page["kept"] is False  # two answers
        assert page["answer"].count("A first answer, not confirmed.") == 2
        assert said["decision"]["estimate"] in [n["estimate"] for n in page["numbers"]]
        assert all(n["source"]["where"]["result"] for n in page["numbers"])
        assert {"what": "conclusion", "text": "Older clients seem to."} in page["person_says"]
        assert any("not checked on data it has not seen" in x for x in page["not_done"])
        # a result is kept by design, under no id of its own: the assistant can still show it, and
        # a number no run gave is marked beside it
        from management.workspace import show

        def reason(number):
            return {"says": f"The gap is {number}", "source": "first result",
                    "ref": said["design"]}  # fmt: skip

        space = UUID(base.rsplit("/", 2)[-2])
        true = reason(round(said["decision"]["estimate"], 4))
        card = await show.marked(harness.app.state, space, [true, reason(77.123)])
        assert [e.get("not_found") for e in card] == [None, ["77.123"]]
        assert kept["reading"] is None and kept["seal"] is None and not kept["conclusions"]
        # live: a newcomer kept the rows closed, as advised, and was refused what they had
        # another family's plan on the same data takes another outcome, and knows of a column
        # measured after it
        plan = json.loads(json.dumps(views[0]["protocol"]))
        late, other = [c for c in plan["data"]["columns"] if c["name"] != "y"][:2]
        late["forbidden"], plan["decisions"]["outcome"] = True, other["name"]
        beside = UUID((await workspace(client, s, kind="design", name="Beside"))["id"])
        async with study_writes(harness.app.state, beside) as db:
            await objects.create_object(
                db, await db.get(Workspace, beside), object_kind=KIND,
                status="committed", actor_kind="user", actor_user_id=UUID(user),
                data={"protocol": plan},
            )  # fmt: skip
        # with masking off the package still names the personal columns, and keeps their values
        settings = f"{s.base[: -len('/workspaces')]}/settings/data"
        off = await client.patch(
            settings, json={"version": 0, "values": {"mask": False}}, headers=s.headers
        )
        assert off.status_code == 200, off.text
        named = next(c["name"] for c in plan["data"]["columns"]
                     if c["name"] not in ("y", late["name"], other["name"]))  # fmt: skip
        async with harness.factory() as db:
            (dataset,) = await db.scalars(select(Dataset))
            await decide(db, dataset.id, {named: True}, UUID(user))
            await db.commit()
        # a Run's own contents can be read before it has a package
        now = (await client.get(f"{s.base}/{exec_ws['id']}/runs")).json()["data"][-1]["id"]
        mine = await client.get(f"{base}/package/contents?run_id={now}")
        assert mine.status_code == 200, mine.text
        assert mine.json()["data"]["assembled"] is False and mine.json()["data"]["results"]
        early = await client.post(f"{base}/package", json={"title": "First answer"},
                                  headers=s.headers)  # fmt: skip
        assert early.status_code == 201, early.text
        held = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/package.zip")).content))
        told = held.read("research-package/report.md").decode()
        assert "Not independently reviewed" in told
        assert told.index("not confirmed") < 200 and "Older clients seem to." in told
        # the rows still closed are there, their outcome blank, and the first page says so
        table = pd.read_parquet(io.BytesIO(held.read("research-package/data/clean.parquet")))
        about = json.loads(held.read("research-package/contents.json"))["data"]["table"]
        hidden = about["blank"]["columns"]
        assert set(hidden) == {"y", late["name"], other["name"]} < set(table.columns)
        assert len(table) == about["rows"] and about["blank"]["rows"] > 0
        assert about["personal"] == [named] and len(table.columns) == about["columns"]
        assert table[named].notna().any()
        assert f"Columns that hold personal data: `{named}`." in told
        assert set(table[hidden].isna().sum()) == {about["blank"]["rows"]}
        assert table[table["y"].isna()].drop(columns=hidden).notna().any().all()
        assert f"are left blank: {', '.join(f'`{c}`' for c in hidden)}." in told
        # a package that is not recorded leaves no table behind
        kept_files = set(Path(harness.settings.storage_local_root).rglob("packages/*"))
        with monkeypatch.context() as broken:
            broken.setattr(objects, "create_object", None)
            lost = await client.post(f"{base}/package", json={"title": "x"}, headers=s.headers)
        assert lost.status_code == 500 and kept_files
        assert set(Path(harness.settings.storage_local_root).rglob("packages/*")) == kept_files
        assert "This package holds every row of the cleaned table" in told
        alone = _checked(held, tmp_path / "first")
        assert alone.stdout.count("the same numbers") == 2, alone.stdout + alone.stderr
        after = (await client.get(base)).json()["data"]
        assert after["seal"] is None and after["reading"] is None and after["package"]["unopened"]

        with monkeypatch.context() as withdrawn:
            withdrawn.setattr(execution, "ensure_data", _withdrawn)
            refused = await client.post(f"{base}/seal", json={"reason": "Confirm the family."},
                                        headers=s.headers)  # fmt: skip
        assert refused.status_code == 409, refused.text
        assert (await client.get(base)).json()["data"]["seal"] is None  # the opening is not spent
        opened = await client.post(
            f"{base}/seal", json={"reason": "Both plans ran; confirm the family once."},
            headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 200, opened.text
        assert opened.json()["data"]["opened_before"] is False
        await execution.settle()
        state = (await client.get(base)).json()["data"]
        sealed = [r for r in state["runs"] if r["part"] == "sealed" and not r.get("fork")]
        assert [r["status"] for r in sealed] == ["done", "done"], sealed
        assert all(r["failure"] is None for r in sealed), [r["failure"] for r in sealed]
        assert all(r["result"]["items"][0]["kind"] == "estimate" for r in sealed)
        # the opening is seen by every Workspace of the project: the seal is spent for others
        kinds = [r.kind for r in await records(harness, exec_ws["id"])]
        assert kinds.count("execution.seal_opened") == 1

        # a later design on the same data sees the seal spent: it can only explore
        handed = state["family"]["data"]
        doc = _design_input(data_ws["id"], handed["clean_version_id"], handed["clean_sha256"],
                            id="H3")  # fmt: skip
        later = await client.post(
            f"{_base(s, design_ws)}/from-input",
            json={"title": "Later", "hypothesis_id": "H3", "input": doc}, headers=s.headers,
        )  # fmt: skip
        assert later.status_code == 201, later.text
        later = later.json()["data"]
        assert later["protocol"]["ceiling"]["level"] == "exploration"
        # lowered to what the data allow, never recorded as the researcher's choice
        assert (later["protocol"]["level_asked"], later["protocol"]["level"]) == (
            "confirmation", "exploration")  # fmt: skip
        level = next(c for c in later["protocol"]["choices"] if c["field"] == "level")
        assert level["set_by"] == "platform" and "the confirmation stays open" in level["why"]
        assert "already opened" in " ".join(later["protocol"]["ceiling"]["reasons"])
        unknown = await client.post(
            f"{base}/deviations",
            json={"design": "nope", "what": "Nothing at all", "why": "A design that is not here.",
                  "changes_test": False}, headers=s.headers,
        )  # fmt: skip
        assert unknown.status_code == 404
        deviated = await client.post(
            f"{base}/deviations",
            json={"design": first, "what": "Read the bootstrap seed from the standard",
                  "why": "The platform's seed was recorded after the run, not before it.",
                  "changes_test": False}, headers=s.headers,
        )  # fmt: skip
        assert deviated.status_code == 201, deviated.text
        assert deviated.json()["data"]["after_results"] is True  # read from the record

        no_words = await client.post(f"{base}/conclusions",
                                     json={"member": "H1", "text": "Older clients say yes."},
                                     headers=s.headers)  # fmt: skip
        assert no_words.status_code == 409 and no_words.json()["error"]["code"] == "NOT_READ"
        read = await client.post(f"{base}/read", headers=s.headers)
        assert read.status_code == 200, read.text
        readings = read.json()["data"]["readings"]
        confirmed = [r for r in readings if r["level"] == "confirmation"]
        assert {r["member"] for r in confirmed} == {"H1", "H2"}
        assert all(r["part"] == "sealed" for r in confirmed)
        assert {r["decision"]["adjusted_by"] for r in confirmed} == {"holm"}
        leads = [r for r in readings if r["part"] == "development"]
        assert leads and {r["level"] for r in leads} == {"exploration"}
        # one answer per hypothesis, read from the sealed rows
        said = {a["member"]: a for a in (await client.get(base)).json()["data"]["answers"]}
        assert set(said) == {"H1", "H2"} and {a["part"] for a in said.values()} == {"sealed"}
        assert {a["level"] for a in said.values()} == {"confirmation"}
        # the draft of a second round waits for the researcher; with no draft, nothing to approve
        for member, a in said.items():
            agreed = await client.post(
                f"{base}/round-two", json={"member": member, "note": "Go on."}, headers=s.headers
            )
            assert agreed.status_code == (201 if a["round_two"] else 404), agreed.text
            view = (await client.get(base)).json()["data"]
            now = {x["member"]: x for x in view["answers"]}[member]
            assert now["round_two_approved"] is bool(a["round_two"])

        # the assistant reads the family and its reading and explains; a deviation it proposes
        # waits for the researcher, and is recorded only once approved
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        await _quiet(harness)
        async with writes_in_run(harness, exec_ws["id"]) as db:
            # asked in the same words for an earlier family: this one lists it too
            earlier = await objects.create_request(
                db, await db.get(Workspace, UUID(exec_ws["id"])),
                await db.get(Workspace, UUID(data_ws["id"])),
                kind="data_request", message="A unit column for the split", based_on=[],
                actor_user_id=UUID(s.session["user"]["id"]),
            )  # fmt: skip
            await append_record(
                db, UUID(exec_ws["id"]), kind="execution.request", actor_kind="agent",
                actor_user_id=None, payload={"family": {}, "request_id": earlier.object_id,
                                             "to": "data",
                                             "what": "A unit column for the split"},
            )  # fmt: skip
        sess = await agent_session(client, s, exec_ws["id"])
        s.model.extend([
            [function_call("execution_read", {}, call_id="st")],
            [function_call("execution_read", {"part": "reading"}, call_id="rd")],
            # a locked analysis that would repeat the main one runs as a look beside the plan
            [function_call("execution_analyse",
                           {"design": first, "part": "sealed", "purpose": "Robust errors",
                            "fork": "robust_standard_errors", "code": ANALYSIS},
                           call_id="same")],
            # the assistant looks beside the plan, writing the code itself
            [function_call("execution_analyse",
                           {"design": first, "part": "sealed", "purpose": "HC3 errors",
                            "fork": "", "code": ANALYSIS},
                           call_id="an")],
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "purpose": "one row",
                            "fork": "", "code": ONE_ROW}, call_id="small")],
            [function_call("execution_draft_conclusion",
                           {"member": "H1", "text": "The locked rule concluded at the confirmation "
                            "level, with the interval shown; the forks agree."},
                           call_id="dr")],
            [function_call("execution_request",
                           {"to": "data", "what": "A unit column for the split",
                            "reason": "Rows may repeat a person; a grouped split needs the unit."},
                           call_id="rq")],
            [function_call("execution_propose_deviation",
                           {"design": first, "what": "Report the calibration slope too",
                            "reason": "The team asked for calibration beside discrimination.",
                            "changes_test": False}, call_id="dv")],
            [assistant_message("The family is read; one change waits for you.")],
        ])  # fmt: skip
        await turn(harness, client, s, exec_ws["id"], sess["id"], "What do these results mean?")
        raw = {
            item["call_id"]: item["output"]
            for call in s.model.calls for item in call.input
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        }  # fmt: skip
        outputs = {k: json.loads(json.loads(v)["execution"]) for k, v in raw.items()}
        assert "already does not rely on equal spread" in outputs["same"]["next"]
        assert outputs["st"]["family"]["members"][0]["reads"]["outcome"]
        assert outputs["st"]["next"].startswith("The researcher writes a conclusion")
        assert outputs["st"]["sealed_looks_beside_the_plan"][first] == 0
        forks = {x["id"]: x for x in outputs["st"]["family"]["members"][0]["forks"]}
        # the main analysis already is this one: it is not run, and nobody waits for it
        assert "not at all" in forks["robust_standard_errors"]["runs"]
        assert outputs["an"]["failure"] is None and outputs["an"]["reproduced"] is True
        assert outputs["an"]["level"] == "exploration"
        # a failed analysis says what the code could read, so it can be written again
        assert outputs["small"]["columns"] and "outcome" in outputs["small"]["plan_keys"]
        # an item over too few rows never leaves the sandbox
        assert outputs["small"]["result"] is None and "fewer than" in outputs["small"]["failure"]
        # a rule held it back: the code itself ended well
        assert (outputs["small"]["stopped_by"], outputs["small"]["exit_code"]) == ("refusal", 0)
        assert (outputs["an"]["stopped_by"], outputs["an"]["exit_code"]) == (None, 0)
        assert {r["member"] for r in outputs["rd"]["readings"]} == {"H1", "H2"}
        assert all(r["rule"] for r in outputs["rd"]["readings"])
        assert all(" " in a["answer"] and a["hypothesis"] for a in outputs["rd"]["answers"])
        rows = await records(harness, exec_ws["id"])
        asked = next(
            r for r in rows if r.kind == "approval.requested" and r.payload["call_id"] == "dv"
        )
        # the researcher sees what the deviation touches before deciding
        brief = asked.payload["preview"]["brief"]
        assert "No test changes" in brief["if_you_agree"]
        assert brief["if_you_do_not"].startswith("The plan stays as it was locked")
        view = (await client.get(base)).json()["data"]
        assert view["drafts"]["H1"]["text"].startswith("The locked rule")
        (listed,) = view["requests"]
        assert (listed["to"], listed["request_id"]) == ("data", earlier.object_id)
        # and it is in Data's own stream, for its assistant to answer
        sent = next(r for r in rows if r.kind == "request.sent")
        (data_ws,) = [r["id"] for r in sent.refs if r["kind"] == "workspace"]
        assert [r for r in await records(harness, data_ws) if r.object_kind == "data_request"]
        assert view["conclusions"] == {}  # a draft is never the researcher's conclusion
        assert "leave open" in view["try_first"]  # a learner may try before they write theirs
        before = len((await client.get(base)).json()["data"]["deviations"])
        approved = await client.post(
            f"{s.base}/{exec_ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "dv", "approve": True,
                                 "prediction": "The slope is reported beside the AUC."}]},
            headers=s.headers,
        )  # fmt: skip
        assert approved.status_code == 202, approved.text
        await settle(harness)
        after = (await client.get(base)).json()["data"]["deviations"]
        assert len(after) == before + 1 and after[-1]["after_results"] is True
        assert after[-1]["why"].startswith("The team asked")

        for member in ("H1", "H2"):
            wrote = await client.post(
                f"{base}/conclusions",
                json={"member": member, "text": f"My reading of {member}, in my own words."},
                headers=s.headers,
            )  # fmt: skip
            assert wrote.status_code == 201, wrote.text
        # an independent reviewer reads the work once before the package; its point is a limit
        reviewer = ScriptedModel([
            # it answers without reading: not a review, so the next package asks again
            [assistant_message("All good.")],
            [function_call("review_read", {}, call_id="rv")],
            [function_call("review_point", {"where": "H1", "text": "The answer leans on one fork.",
                                            "harm": "It reads as surer than it is.",
                                            "level": "minor", "evidence": ["forks"]},
                           call_id="pt")],
            [assistant_message("One point.")],
        ])  # fmt: skip
        reviewer.model = "independent-execution-reviewer"
        harness.app.state.workspace_models = lambda role: (
            reviewer if role == Role.CRITIC else s.model
        )
        # the contents can be read before any package: what the Workspaces hold so far, as data
        draft = await client.get(f"{base}/package/contents")
        assert draft.status_code == 200, draft.text
        draft = draft.json()["data"]
        assert draft["assembled"] is False and draft["results"]
        # the data version was never published: what the plan read is there, and the data
        # Workspace's own hand-off is said to be missing, never read again as it is now
        assert draft["data"]["state"] == "delivered"
        assert draft["data"]["rows"] and draft["data"]["columns"]
        coverage = draft["coverage"]["runs"]
        assert {(r["member"], r["part"]) for r in coverage} == {
            (member, part) for member in ("H1", "H2") for part in ("development", "sealed")
        }
        assert all(r["status"] == "finished" and r["code_check"] == "passed" for r in coverage)
        assert all(r["scope_rows"] == r[f"{r['part']}_rows"] < r["version_rows"] for r in coverage)
        for x in draft["figures"] + draft["tables"]:
            assert x["state"] == "delivered" or x["why"], x
        flows = [x for x in draft["figures"] if x["key"] == "flow"]
        assert flows and all(x["state"] == "delivered" for x in flows), flows
        assert {p["kind"] for p in draft["promises"]} >= {"figure", "table", "fork"}
        unread = await client.post(f"{base}/package", json={"title": "Campaign family"},
                                   headers=s.headers)  # fmt: skip
        assert unread.status_code == 201, unread.text
        unread = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/package.zip")).content))
        assert "Not independently reviewed: the review ended with no reading" in (
            unread.read("research-package/report.md").decode()
        )
        packed = await client.post(f"{base}/package", json={"title": "Campaign family"},
                                   headers=s.headers)  # fmt: skip
        assert packed.status_code == 201, packed.text
        rows = {r.id: r for r in await records(harness, exec_ws["id"])}
        first, *reviews = [r for r in rows.values() if r.kind == "execution.critique"]
        # the first answer was packed before a second model was there: its report says so
        assert first.payload["state"] == "not_independent"
        assert [r.payload["state"] for r in reviews] == ["failed", "done"]
        # each review hangs on the reviewer's turn it ends
        assert all(rows[r.causation_id].kind == "turn.finished" for r in reviews)
        assert all(rows[r.causation_id].payload["role"] == "critic" for r in reviews)
        # and each of those turns on the start of the review that asked for it
        asked = [rows[r.causation_id].kind for r in rows.values()
                 if r.kind == "turn.started" and r.payload["role"] == "critic"]  # fmt: skip
        assert asked == ["final_review.started"] * 2
        files = set(packed.json()["data"]["files"])
        assert {"report.md", "ro-crate-metadata.json", "SHA256SUMS", "products.json"} <= files
        assert {f"protocols/{v['id']}.json" for v in views} <= files
        # each run's plan, so it can be done again from the data
        assert {f"plans/{v['id']}-{part}.json" for v in views for part in ("development",
                "sealed")} <= files  # fmt: skip

        got = await client.get(f"{base}/package.zip")
        assert got.status_code == 200
        archive = zipfile.ZipFile(io.BytesIO(got.content))
        report = archive.read("research-package/report.md").decode()
        assert "## 3. Results, read by the rules" in report and "STROBE" in report
        assert "Rows in this part" in report and "Whole data version" in report
        assert "(the researcher's own words)" in report
        assert "| H1 on the sealed rows |" in report and "H1: H1:" not in report
        assert "Read the bootstrap seed from the standard" in report
        # a locked analysis the main one already is says so, and nobody is asked for it
        assert "### The other analyses locked beside the main one" in report
        assert "already does not rely on equal spread" in report
        assert "### Analyses beside the plan (exploration)" in report
        # what was tried and failed is said; every locked fork was carried out, by code
        assert "Analyses the assistant tried that gave no result:" in report
        assert "one row: an item over fewer than" in report
        assert "**Not carried out**" not in report
        # the rival's check moves a result close to its limit: the answer says so
        assert "held equal too" in report
        # the reader runs the package again with nothing else and gets the same numbers
        assert "`python rerun.py`" in report and "are left blank" not in report
        package = await _unpacked(harness, exec_ws, archive, tmp_path)
        with monkeypatch.context() as here:
            here.setattr(subprocess, "run", python_here.run)  # the scripts it starts, too
            again = python_here.run_script(["rerun.py"], package)
        assert again.returncode == 0, again.stdout + again.stderr
        beside = json.loads((package / "splits.json").read_text("utf-8"))["forks"]
        assert len(beside) == len(list((package / "forks").iterdir())) > 0
        assert again.stdout.count("the same numbers") == 4 + len(beside), again.stdout
        # untouched, it passes its own check, each plan and result held to its hash in the record
        untouched = python_here.run_script(["verify.py"], package)
        assert untouched.returncode == 0, untouched.stdout + untouched.stderr
        assert "the one frozen, by its hash" in untouched.stdout
        # a frozen number that is not what the data give is found, here in processes of their own
        one = next((package / "results").glob("*-sealed.json"))
        wrong = json.loads(one.read_text("utf-8"))
        wrong["items"][0]["evidence"]["estimate"] += 0.01
        one.write_text(json.dumps(wrong), "utf-8")
        again = subprocess.run(
            [sys.executable, "rerun.py", one.stem],
            cwd=package, capture_output=True, text=True,
        )  # fmt: skip
        assert again.returncode == 1 and "DIFFERENT" in again.stdout
        limits = archive.read("research-package/limitations.md").decode()
        assert "Asked of the data Workspace and not part of this result" in limits
        assert "- On H1: The answer leans on one fork." in limits
        assert "research-package/analyses/" in "".join(archive.namelist())
        assert "research-package/code/platform/analysis_prelude.py" in archive.namelist()
        products = json.loads(archive.read("research-package/products.json"))
        assert {p["stage"] for p in products} >= {"data", "design", "execution"}
        crate = json.loads(archive.read("research-package/ro-crate-metadata.json"))
        actions = [e for e in crate["@graph"] if e["@type"] == "CreateAction"]
        assert len(actions) == 4  # two designs, two parts each
        # the rows are in the one table; a CSV holds a figure's or a table's aggregates
        assert [n for n in archive.namelist() if n.endswith(".parquet")] == [
            "research-package/data/clean.parquet"]  # fmt: skip
        assert all(n.split("/")[1] in ("figures", "tables", "promises.csv", "reporting.csv")
                   for n in archive.namelist() if n.endswith(".csv"))  # fmt: skip
        stored = json.loads(archive.read("research-package/contents.json"))
        assert stored["schema"] == "logos.research-package.contents/1"
        assert [r["covers_current_work"] for r in stored["reviews"]] == [False] * 2 + [True]
        frozen = (await client.get(f"{base}/package/contents")).json()["data"]
        assert frozen["assembled"] is True and frozen["results"] == stored["results"]
        assert frozen["coverage"] == stored["coverage"] == draft["coverage"]

        phases = (await client.get(f"{s.base}/{exec_ws['id']}/phases")).json()["data"]
        by_key = {p["key"]: p for p in phases["phases"]}
        assert by_key["run"]["decision"] == "complete", by_key["run"]
        assert by_key["confirm"]["decision"] == "complete", by_key["confirm"]
        # the reviewer's point is minor: it waits for nobody
        read = {e["key"]: e for e in by_key["read"]["exit"]}
        assert by_key["read"]["ready"] and by_key["read"]["decision"] == "complete"
        assert all(e["met"] for e in read.values()), read
        assert all(read[k]["evidence"]["records"] for k in ("read", "reviewed", "concluded"))

        # what the Workspace adds up to: the answer first, every analysis drawable or saying
        # why it is empty, every file made from it, the assembled package among them
        url = f"{s.base}/{exec_ws['id']}/results"
        made = (await client.get(url)).json()["data"]
        o = made["overview"]
        assert [p["key"] for p in made["phases"]] == ["receive", "run", "confirm", "read",
                                                       "package"]  # fmt: skip
        assert made["first_screen"]["answer"], made["first_screen"]
        # every answer carries its level, and what the runs hold is read whatever the plan drew
        assert all(a["level"] for a in made["first_screen"]["answer"])
        assert made["first_screen"]["level"] == o["headline"]["level"]
        assert 1 <= len(made["first_screen"]["most_important"]) <= 5
        keys = {a["key"]: a for a in o["analyses"]}
        assert {"answers", "effect", "sealed", "coverage", "reviews", "promises"} <= set(keys)
        assert keys["sealed"]["rows"] and all(r["opened"] for r in keys["sealed"]["rows"])
        # the runs are read whatever the plan drew: the outcome of the rows each run used
        assert keys["groups"]["rows"] or keys["describe"]["rows"], keys["describe"]["empty"]
        assert not o["failed"], o["failed"]
        for f in o["take_away"]:
            got = await client.get(f"{url}/files/{f['name']}")
            assert got.status_code == 200 and got.content, (f["name"], got.text)
        # the project's own zip carries the same package, its table with it
        whole = await client.get(f"{s.base[: -len('/workspaces')]}/research/files/research.zip")
        assert whole.status_code == 200, whole.text
        with zipfile.ZipFile(io.BytesIO(whole.content)) as z:
            inner = zipfile.ZipFile(io.BytesIO(z.read("workspaces/execution/research-package.zip")))
        assert "research-package/data/clean.parquet" in inner.namelist()
        await execution.settle()  # the step after the package ends in this test's loop

        # a paper is written from that very package, and the four Workspaces stay as they were
        runs = (await client.get(f"{s.base}/{exec_ws['id']}/runs")).json()["data"]
        run = next(r for r in runs if r["status"] == "running")
        done = await client.post(f"{s.base}/{exec_ws['id']}/runs/{run['id']}/finish",
                                 json={"status": "completed"}, headers=s.headers)  # fmt: skip
        assert done.status_code == 200, done.text
        await execution.settle()

        others = [UUID(w["id"]) for w in (await client.get(s.base)).json()["data"]]
        assert len(others) >= 3

        async def as_it_is() -> list:
            async with harness.factory() as db:
                kept = await db.scalars(
                    select(StudyRecord)
                    .where(StudyRecord.workspace_id.in_(
                        others))
                    .order_by(StudyRecord.id))  # fmt: skip
                return [(r.id, r.status, r.payload) for r in kept if r.object_kind != linking.LINK]

        before = await as_it_is()
        view, tex = await written_from(harness, client, s, exec_ws, run)
        assert view["failed"] is None and view["paper"]["version"] == 1, view["failed"]
        assert {c["id"] for c in view["paper"]["cards"]} == {"H1", "H2"}
        assert r"\begin{tikzpicture}" in tex and r"\end{document}" in tex
        assert await as_it_is() == before
        ended = (await client.get(f"{s.base}/{exec_ws['id']}/runs")).json()["data"][-1]["id"]
        kept = await client.get(f"{base}/package/contents?run_id={ended}")
        assert kept.json()["data"] == frozen


async def _received(harness, client, s, design_ws, key, exec_ws=None) -> str:
    """The locked family handed on and a Run started on it: the Execution Workspace's base
    route."""
    hand = f"{s.base}/{design_ws['id']}/design/families/{key}/hand-on"
    handed = await client.post(hand, headers=s.headers)
    assert handed.status_code == 201, handed.text
    runs = (await client.get(f"{s.base}/{design_ws['id']}/runs")).json()["data"]
    run = next(r for r in runs if r["status"] == "running")
    await client.post(f"{s.base}/{design_ws['id']}/runs/{run['id']}/finish",
                      json={"status": "completed"}, headers=s.headers)  # fmt: skip
    exec_ws = exec_ws or await workspace(client, s, kind="execution", name="Execution")
    link = await _linked(client, s, design_ws, run, exec_ws)
    await _start(client, s, exec_ws, handoff_link_id=link["id"])
    return f"{s.base}/{exec_ws['id']}"


def _provider_down():
    request = httpx.Request("POST", "http://router.test/v1/responses")
    return openai.InternalServerError(
        "Service Unavailable", response=httpx.Response(503, request=request), body=None
    )


async def _quiet(harness: Harness) -> None:
    """Until nothing goes on by itself: runs, steps and turns start one another."""
    for _ in range(50):
        await execution.settle()
        await settle(harness)
        if not (execution._tasks or initiative.tasks):
            return
    raise AssertionError("the Workspace kept going")


CURVE = """
t = table.assign(y=y, half=np.arange(len(table)) * 4 // len(table))
g = t.groupby("half").agg(share=("y", "mean"), n=("y", "size")).reset_index()
low, high = interval(lambda r: r.y.mean(), t)
save([{"label": "share positive", "estimate": t.y.mean(), "low": low, "high": high, "n": len(t)}],
     tables=[{"title": "Share positive along the table", "rows": g, "x": "half", "y": "share"}])
"""


PREDICTIONS = """
p = folds(plan["configs"][0]["id"] if plan.get("configs") else "none")
"""


async def test_the_final_check_starts_only_when_the_assistant_starts_it(
    harness: Harness, confirmable, monkeypatch
):
    """A Stop during the first look, a cut turn, an assistant that only says it will stop, a
    partial first look, a change proposed beside the start and a message that comes after it each
    leave the rows closed, with the plan's approval on record."""
    monkeypatch.setattr(continuity, "DELAYS", (0.0,) * 3)  # the cut turn goes on at once
    async with harness.client() as client:
        s = await study(harness, client)
        user = s.session["user"]["id"]
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            said = final_check(Protocol.model_validate(view["protocol"]))
            await _lock(harness, design_ws, view, user,
                        {"said": said, "by": user, "name": "Ana", "at": "now"})  # fmt: skip
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        execute, stopped = execution._execute, asyncio.Event()

        async def held(*args):
            await stopped.wait()
            await execute(*args)

        monkeypatch.setattr(execution, "_execute", held)
        root = await _received(harness, client, s, design_ws, key)
        exec_id = root.rsplit("/", 1)[1]
        async with writes_in_run(harness, exec_id) as db:
            await append_record(
                db, UUID(exec_id), kind="turn.finished", actor_kind="agent", actor_user_id=None,
                payload={"role": "assistant", "status": "cancelled"},
            )  # fmt: skip
        stopped.set()

        async def now() -> dict:
            await _quiet(harness)
            return (await client.get(f"{root}/execution")).json()["data"]

        state = await now()
        assert [r["status"] for r in state["runs"]] == ["done", "done"]
        assert state["seal"] is None and state["asked"] == []

        sess = await agent_session(client, s, exec_id)
        start = function_call("execution_final_check", {}, call_id="start")
        s.model.extend([[assistant_message("I will stop there.")], _provider_down()])
        await turn(harness, client, s, exec_id, sess["id"], "Dừng ở câu trả lời đầu tiên nhé.")
        state = await now()  # the turn of the first look was cut
        assert state["seal"] is None and [a["moment"] for a in state["asked"]] == ["developed"]
        asked = str(s.model.calls[-1].input)
        assert "Dừng ở câu trả lời đầu tiên nhé." in asked and "They pressed Stop" in asked

        real = execution.state_of

        async def partial(db, workspace):
            found = await real(db, workspace)
            for run in found.done.values():
                run["result"] = {**run["result"], "not_computed": ["one fold gave no score"]}
            return found

        with monkeypatch.context() as patched:
            patched.setattr(execution, "state_of", partial)
            s.model.extend([[start], [assistant_message("It waits for you.")]])
            await turn(harness, client, s, exec_id, sess["id"], "Go on.")
            assert (await now())["seal"] is None
        assert "did not end as planned" in str(s.model.calls[-1].input)

        together = function_call("run_together", {"calls": [
            {"tool": "execution_final_check", "arguments": "{}", "why": "It is due."},
        ]}, call_id="both")  # fmt: skip
        change = function_call("execution_propose_deviation", {
            "design": views[0]["id"], "what": "Another size", "reason": "The spread is wide.",
            "changes_test": True}, call_id="change")  # fmt: skip
        s.model.extend([[together, change], [assistant_message("As you say.")]])
        await turn(harness, client, s, exec_id, sess["id"], "Go on.")
        assert (await now())["seal"] is None
        declined = await client.post(
            f"{root}/sessions/{sess['id']}/approvals", headers=s.headers,
            json={"decisions": [{"call_id": "change", "approve": False}]},
        )  # fmt: skip
        assert declined.status_code == 202, declined.text
        await settle(harness)
        assert (await now())["seal"] is None

        stream = s.model.stream_response

        async def starts_then(kind, payload, where):
            """The assistant starts the check; the word comes while it writes its last answer."""
            said = iter([None, (kind, payload)])

            async def model(*args, **kwargs):
                if found := next(said, None):
                    async with study_writes(harness.app.state, UUID(where)) as db:
                        await append_record(db, UUID(where), kind=found[0], payload=found[1],
                                            actor_kind="agent", actor_user_id=None)  # fmt: skip
                async for event in stream(*args, **kwargs):
                    yield event

            with monkeypatch.context() as patched:
                patched.setattr(s.model, "stream_response", model)
                await turn(harness, client, s, exec_id, sess["id"], "Go on.")
                return await now()

        # in this step the assistant hears it; in another one the platform asks it again, once
        s.model.extend([[start], [assistant_message("It starts.")]])
        state = await starts_then("user.message.delivered", {"role": "assistant"}, exec_id)
        assert state["seal"] is None and [a["moment"] for a in state["asked"]] == ["developed"]
        s.model.extend([[start], *[[assistant_message("It waits.")]] * 2])
        word = {"role": "assistant", "said": "Khoan đã."}
        state = await starts_then("turn.started", word, design_ws["id"])
        assert state["seal"] is None
        assert [a["moment"] for a in state["asked"]] == ["developed", "held"]
        assert "Khoan đã." in str(s.model.calls[-1].input)
        async with harness.factory() as db:
            at = await db.get(Workspace, UUID(exec_id))
            line = await initiative.stands(harness.app.state, db, at)
        assert "you wrote or decided something after the assistant started it" in line.what

        # the database is lost once between the opening and its runs: the step is done again
        begin, lost = execution.start_runs, []

        async def lost_once(app_state, workspace, part, *args, **kwargs):
            if part == "sealed" and not lost:
                lost.append(part)
                raise OSError("the connection was lost")
            return await begin(app_state, workspace, part, *args, **kwargs)

        monkeypatch.setattr(execution, "start_runs", lost_once)
        monkeypatch.setattr(initiative, "DATABASE_LOST", (0.0,))
        # what they ask a tutor is no word to this step
        s.model.extend([[start], *[[assistant_message("Done.")]] * 6])
        await starts_then("turn.started", {"role": "tutor", "said": "Why?"}, design_ws["id"])
        state = await now()
        assert state["reading"] is not None, state["runs"]
        (opened,) = [r for r in await records(harness, exec_id)
                     if r.kind == "execution.seal_opened"]  # fmt: skip
        assert lost and opened.actor_kind == "agent" and "with the plan" in opened.payload["reason"]
        # the one opening, and each run on it, names the call that asked for it
        held = {r.id: r for r in await records(harness, exec_id)}
        runs = [r for r in held.values()
                if r.kind == "execution.run_started" and r.payload["part"] == "sealed"]  # fmt: skip
        assert runs and {held[r.causation_id].payload["tool"] if r.causation_id else None
                         for r in (opened, *runs)} == {"execution_final_check"}  # fmt: skip
        # what follows them was not asked for by that call
        last = max(x.seq for x in runs)
        follows = ("execution.run_done", "execution.turn_asked", "turn.started")
        later = [r for r in held.values() if r.seq > last and r.kind in follows]
        assert {r.kind for r in later} >= {"execution.run_done", "turn.started"}
        assert not {r.causation_id for r in later} & {opened.causation_id}
        made = (await client.get(f"{root}/execution/package/contents")).json()["data"]["seal"]
        assert [(a["design"], a["name"]) for a in made["approved"]] == [
            (v["id"], "Ana") for v in views
        ]


async def test_the_workspace_goes_on_by_itself_up_to_what_is_the_researchers(
    harness: Harness, confirmable, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client)
        user = s.session["user"]["id"]
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, user)
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        reviewer = ScriptedModel([
            [function_call("review_read", {}, call_id="r1")],
            [function_call("review_point", {"where": "H1", "text": "It leaves out the time.",
                                            "harm": "It reads as true at any time.",
                                            "level": "important", "evidence": ["conclusions"]},
                           call_id="p1")],
            # the model provider goes away mid-review: the point stands and the review goes on
            _provider_down(),
            [assistant_message("One point.")],
        ])  # fmt: skip
        reviewer.model = "independent-execution-reviewer"
        harness.app.state.workspace_models = lambda role: (
            reviewer if role == Role.CRITIC else s.model
        )
        first = views[0]["id"]
        s.model.extend([
            # asked once the development runs are in
            [function_call("execution_read", {"part": "study"}, call_id="study")],
            # a part is read by its name too: 45 reads of 74 bench runs were refused for it
            [function_call("execution_read", {"part": "study", "name": "data"}, call_id="data")],
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "code": CURVE,
                            "purpose": "Does the outcome drift along the table?"},
                           call_id="curve")],
            # the runs' out-of-fold predictions are their result: reading them sees it
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "code": PREDICTIONS,
                            "purpose": "How do the predictions fall?"}, call_id="seen")],
            [function_call("execution_read", {"part": "overview"}, call_id="overview")],
            # an older plan: its approval did not cover the final check
            [function_call("execution_final_check", {}, call_id="refused")],
            [assistant_message("It is steady.")],
            # asked once the family is read
            [function_call("execution_draft_conclusion",
                           {"member": "H1", "text": "Older clients agree more often.",
                            "papers": [{"paper": "paper 9", "relation": "agrees", "why": "x"}]},
                           call_id="unread_paper")],
            [function_call("execution_draft_conclusion",
                           {"member": member, "text": "Older clients agree more often."},
                           call_id=f"draft-{member}") for member in ("H1", "H2")],
            [assistant_message("The drafts are written.")],
        ])  # fmt: skip

        ask = initiative._ask

        async def scripted(app_state, workspace, user_id, moment, family):
            if moment.key == "reviewed":  # the assistant takes up the point by the id it is given
                point = moment.text.rsplit("\n- ", 1)[1].split(",", 1)[0]
                s.model.extend([
                    [function_call("execution_draft_conclusion",
                                   {"member": "H1", "text": "In this period, older clients agree."},
                                   call_id="second")],
                    [function_call("answer_review",
                                   {"answers": [{"point": point, "answer": "fixed",
                                                 "reason": "The draft now says the period."}]},
                                   call_id="answered")],
                    [assistant_message("The draft now says the period.")],
                ])  # fmt: skip
            await ask(app_state, workspace, user_id, moment, family)

        monkeypatch.setattr(initiative, "_ask", scripted)
        root = await _received(harness, client, s, design_ws, key)
        base = f"{root}/execution"
        await _quiet(harness)

        state = (await client.get(base)).json()["data"]
        assert [r["status"] for r in state["runs"]] == ["done", "done"], state["runs"]
        assert [a["moment"] for a in state["asked"]] == ["developed"]
        made, _ = state["analyses"]
        assert made["failure"] is None and made["reproduced"] is True, made
        # the questions, the data and the curve were blind; the predictions were the first result
        rows = await records(harness, root.rsplit("/", 1)[1])
        (seen,) = [r for r in rows if r.kind == "execution.results_seen"]
        assert seen.payload["tool"] == "execution_analyse" and seen.seq > made["seq"]
        explored = (await client.get(f"{base}/package/contents")).json()["data"]["explorations"]
        assert [a["after_the_reading"] for a in explored["analyses"]] == [False, True]
        (curve,) = made["result"]["tables"]
        assert (curve["x"], curve["y"]) == ("half", "share") and len(curve["rows"]) == 4
        (item,) = made["result"]["items"]
        assert item["low"] < item["estimate"] < item["high"]
        # it stops where the step is the researcher's: the sealed rows are still closed
        assert state["seal"] is None and state["reading"] is None
        assert (await client.get(f"{root}/phases")).json()["data"]["current"] == "confirm"

        opened = await client.post(
            f"{base}/seal", json={"reason": "Both plans ran; confirm the family once."},
            headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 200, opened.text
        await _quiet(harness)
        state = (await client.get(base)).json()["data"]
        assert state["reading"] is not None
        # the drafts are reviewed and answered before the researcher is asked for a conclusion
        assert [a["moment"] for a in state["asked"]] == ["developed", "read", "reviewed"]
        assert len(state["reviews"]) == 1 and state["conclusions"] == {}
        assert "Older clients agree more often." in str([c.input for c in reviewer.calls])
        # the answer the rule gives goes with both, so nobody judges it a second time
        found = (await client.get(f"{base}/package/contents")).json()["data"]
        given = answers_told(found)
        asked = {x["content"] for c in s.model.calls for x in c.input
                 if isinstance(x, dict) and x.get("role") == "user"}  # fmt: skip
        assert len(given.splitlines()) >= 2 and sum(given in x for x in asked) == 2
        assert (await client.get(f"{root}/phases")).json()["data"]["current"] == "read"
        said = [
            item for call in s.model.calls for item in call.input
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]  # fmt: skip
        assert any("paper 9 is not a paper the question kept" in str(x["output"]) for x in said)
        assert not any("nothing named" in str(x["output"]) for x in said)
        assert any("does not show that you saw this check" in str(x["output"]) for x in said)

        # they approve one draft as it is and write the other in their own words, once each
        s.model.extend([[assistant_message("Yes, you can.")]])  # what they ask there is answered
        own = "My own words. Can I tell the others?"
        for member, text in (("H1", state["drafts"]["H1"]["text"]), ("H2", own)):
            wrote = await client.post(
                f"{base}/conclusions", headers=s.headers, json={"member": member, "text": text},
            )  # fmt: skip
            assert wrote.status_code == 201, wrote.text
        await _quiet(harness)
        state = (await client.get(base)).json()["data"]
        (review,) = state["reviews"]
        (point,) = review["points"]
        # its author's word: only the reviewer closes a point
        assert point["answer"] == "fixed" and point["closed"] is None and not point["asks"]
        assert state["conclusions"]["H1"]["text"].startswith("In this period")
        assert state["conclusions"]["H2"]["text"] == own
        assert [a["moment"] for a in state["asked"]][3:] == ["concluded"]
        assert any(own in str(x) for x in s.model.calls[-1].input)
        packed = await client.post(f"{base}/package", json={"title": "Campaign family"},
                                   headers=s.headers)  # fmt: skip
        assert packed.status_code == 201, packed.text
        await _quiet(harness)
        assert f"analyses/{made['seq']}-1.csv" in packed.json()["data"]["files"]
        state = (await client.get(base)).json()["data"]
        # packing asked for no second review and no more turns: the main part did not change
        assert len(state["reviews"]) == 1
        assert len(state["asked"]) == 4
        assert (await client.get(f"{root}/phases")).json()["data"]["current"] == "package"
        rows = await records(harness, root.rsplit("/", 1)[1])
        by = {r.kind: r.actor_kind for r in rows}
        assert by["execution.read"] == "platform" and by["execution.conclusion"] == "user"


async def _unasked(*_args, **_kwargs) -> None:
    """No assistant takes part: what is tested is what the platform does alone."""


async def _on_the_published_table(harness, client, s, monkeypatch) -> tuple[dict, str, list[dict]]:
    """The family of ``_family``, locked on the published version of its table, whose recipe
    reads one age as missing on nobody's word: a choice of cleaning the plan's groups turn on."""

    async def afresh(_client, _key, build):
        return await build()  # this table is no other test's

    step = design_tests._step

    async def of_the_age(client, s, ws, number, **asked):
        asked |= {"columns": ["age"], "params": {"values": [50], "reason": "unknown"}}
        return await step(client, s, ws, number, **asked)

    monkeypatch.setattr(harness, "remembered", afresh)
    monkeypatch.setattr(design_tests, "_step", of_the_age)
    data_ws, design_ws, key, views = await _family(harness, client, s, monkeypatch)
    async with study_reads(harness.app.state, UUID(data_ws["id"])) as db:
        version = await db.scalar(
            select(DatasetVersion).where(DatasetVersion.kind == "published")
        )  # fmt: skip
        assert version.source_details["workspace_id"] == data_ws["id"]
    for view in views:
        view["protocol"]["data"] |= {"publication_id": str(version.id),
                                     "clean_version_id": str(version.id),
                                     "clean_sha256": version.sha256}  # fmt: skip
        await _lock(harness, design_ws, view, s.session["user"]["id"])
    return design_ws, key, views


@pytest.mark.slow
@pytest.mark.parametrize("docker", [False, True])
async def test_the_locked_answer_is_set_beside_the_other_cleanings_after_it_is_in(
    harness: Harness, confirmable, monkeypatch, docker
):
    """Nothing before the sealed rows gave the main number, asked for or not; then the same code
    on every way of cleaning left open, its own table made again first, the same rows sealed; and
    the reading, which a person may ask for without it, says what it found."""
    async with harness.client() as client:
        s = await study(harness, client)
        app, user = harness.app.state, UUID(s.session["user"]["id"])
        design_ws, key, views = await _on_the_published_table(harness, client, s, monkeypatch)
        if docker:  # the runs of the plan and of every cleaning in the image of the product
            app.workspace_sandbox = None
            if sandbox.client_and_options(app) is None:
                pytest.skip(f"no Docker sandbox: Docker or the image {sandbox.image()} is missing")
        monkeypatch.setattr(initiative, "_ask", _unasked)
        compared = cleanings._compared

        async def one_stops(app_state, family, design, *rest):
            if design != views[0]["id"]:
                raise OSError("the disk is full")
            return await compared(app_state, family, design, *rest)

        monkeypatch.setattr(cleanings, "_compared", one_stops)
        root = await _received(harness, client, s, design_ws, key)
        await _quiet(harness)
        base, here = f"{root}/execution", UUID(root.rsplit("/", 1)[1])
        first = views[0]["id"]

        async def held() -> execution.State:
            async with study_reads(app, here) as db:
                return await execution.state_of(db, await db.get(Workspace, here))

        # the development runs are in and the plan is locked: still nothing to compare with
        state = await held()
        assert {part for _, part in state.done} == {"development"}
        assert state.cleanings == {} and state.cleanings_needed() == []
        async with study_reads(app, here) as db:
            workspace_ = await db.get(Workspace, here)
        with pytest.raises(APIError, match="Open the sealed rows first"):
            await execution.start_runs(
                app, workspace_, "sealed", None, user_id=user, cleanings=True
            )
        assert [] == await execution.start_runs(
            app, workspace_, "development", None, user_id=user, cleanings=True
        )
        # and the job itself, started too early, writes why it was refused and no number
        written = []

        async def keep(_app, _workspace, _kind, payload, _user):
            written.append(payload)

        with monkeypatch.context() as here_only:
            here_only.setattr(execution, "_write", keep)
            await cleanings.compare_cleanings(app, here, state.family, first, "sealed", "x", user)
        (early,) = written
        assert "read after it" in early["failure"] and "cleanings" not in early

        opened = await client.post(f"{base}/seal", json={"reason": "Confirm the family once."},
                                   headers=s.headers)  # fmt: skip
        assert opened.status_code == 200, opened.text
        await _quiet(harness)
        state = await held()
        assert set(state.cleanings) == {(v["id"], "sealed", CLEANINGS) for v in views}
        rows = await records(harness, str(here))
        seq = lambda kind, **has: [  # noqa: E731
            r.seq for r in rows if r.kind == kind and has.items() <= r.payload.items()
        ]  # fmt: skip
        for v in views:  # the designs run side by side: each waits for its own main number
            (begun,) = seq(execution.STARTED, fork=CLEANINGS, design=v["id"])
            (main_in,) = [r.seq for r in rows if r.kind == execution.DONE and "result" in r.payload
                          and r.payload["design"] == v["id"] and r.payload["part"] == "sealed"
                          and not r.payload.get("fork")]  # fmt: skip
            assert main_in < begun < seq("execution.read")[0]

        body = state.cleanings[first, "sealed", CLEANINGS]
        assert "failure" not in body, body["failure"]
        found, ways = body["cleanings"], body["ways"]
        # the age read as missing or not, by the rows that repeat another taken out or not
        assert (found["possible"], found["run"], found["not_run"], found["failed"]) == (4, 4, 0, [])
        (told,) = found["results"]
        assert told["with_a_number"] == 4 and told["lowest"] < told["estimate"]
        assert told["same_answer"] + len(told["other_answer"]) == 4
        # the shares of the two groups as they stand, and without the rows of each doubt left open
        beside = found["doubts"]
        assert [x["reading"] for x in beside["readings"]] == ["by their shares"]
        assert beside["without"] and all("estimate" in x or "why" in x for x in beside["without"])
        main = state.done[first, "sealed"]
        assert len({w["table_sha256"] for w in ways} | {main["data"]["table_sha256"]}) == 4
        # the same people are kept aside, whatever the cleaning: a way may only lose some
        alone = ways[0]
        assert alone["changed"] == {"0": "age: values read as missing, not done"}
        for part in ("sealed_rows", "development_rows"):
            assert alone[part] == main["data"][part] > ways[1][part] > 0
        # a platform whose scorer changed since the main run compares nothing: two things differ
        written.clear()
        with monkeypatch.context() as here_only:
            here_only.setattr(execution, "_write", keep)
            files = cleanings.check.sandbox_files()
            here_only.setattr(cleanings.check, "sandbox_files",
                              lambda: files | {"score.py": b"# another"})  # fmt: skip
            await cleanings.compare_cleanings(app, here, state.family, first, "sealed", "x", user)
        assert "score.py changed since the main run" in written[0]["failure"]
        # the locked answer is the one read; the design whose comparison stopped says so
        reading = next(r for r in state.reading["readings"]
                       if r["design"] == first and r["part"] == "sealed")  # fmt: skip
        assert reading["decision"]["estimate"] == found["results"][0]["estimate"]
        assert "OSError" in state.cleanings[views[1]["id"], "sealed", CLEANINGS]["failure"]
        contents = (await client.get(f"{base}/package/contents")).json()["data"]
        assert contents["cleanings"][first]["possible"] == 4
        # a changed answer is a limitation of the report, never another answer
        moved = [x for x in contents["limitations"] if x.get("kind") == CHANGES]
        assert len(moved) == bool(told["other_answer"]) and all(x["member"] == "H1" for x in moved)
        assert "OSError" in contents["cleanings"][views[1]["id"]]["why_not"]
        shown = (await client.get(base)).json()["data"]
        assert shown["cleanings"][first]["run"] == 4
        assert CLEANINGS not in {r.get("fork") for r in shown["runs"]}
        packed = await client.post(f"{base}/package", json={"title": "Campaign family"},
                                   headers=s.headers)  # fmt: skip
        assert packed.status_code == 201, packed.text
        archive = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/package.zip")).content))
        kept = json.loads(archive.read(f"research-package/cleanings/{first}-sealed.json"))
        assert [w["table_sha256"] for w in kept["ways"]] == [w["table_sha256"] for w in ways]
        report = archive.read("research-package/report.md").decode()
        assert "Of 4 ways of cleaning the record leaves open" in report
        assert "the answer stays the one above" in report and "OSError" in report
        assert "without the rows of each doubt left open" in report


@pytest.fixture
def nothing_kept(monkeypatch):
    """Data with no rows kept aside, on which nobody looked at the relation before the plan."""
    monkeypatch.setattr("management.workspace.design.facts._sealed", lambda *_: None)
    monkeypatch.setattr("management.workspace.design.facts._looks", lambda *_, **_k: [])


async def test_a_run_on_every_row_is_a_look_for_every_plan_of_that_outcome(
    harness: Harness, confirmable, nothing_kept, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client)
        user = UUID(s.session["user"]["id"])
        data_ws, design_ws, key, (first, second) = await _family(
            harness, client, s, monkeypatch, basis="blind_all_rows"
        )
        urls = [f"{_base(s, design_ws)}/{v['id']}" for v in (first, second)]

        async def plan(url: str) -> dict:
            return (await client.get(url)).json()["data"]["protocol"]

        # H1 is locked and handed on; H2, to confirm on the same rows, waits for the manager
        await _lock(harness, design_ws, first, str(user))
        async with writes_in_run(harness, design_ws["id"]) as db:
            await append_record(
                db, UUID(design_ws["id"]), kind=execution.DONE, actor_kind="platform",
                actor_user_id=user,
                payload={"design": first["id"], "failure": "No sandbox.", "data": {}},
            )  # fmt: skip
        assert (await plan(urls[1]))["level"] == "confirmation"  # a failed run read nothing out
        async with writes_in_run(harness, design_ws["id"]) as db:
            await objects.create_object(
                db, await db.get(Workspace, UUID(design_ws["id"])), object_kind=KIND,
                object_id=second["id"], status="proposed", actor_kind="user", actor_user_id=user,
                data={"protocol": second["protocol"], "warnings": []},
            )  # fmt: skip
        root = await _received(harness, client, s, design_ws, key)
        await _quiet(harness)
        state = (await client.get(f"{root}/execution")).json()["data"]
        assert {r["status"] for r in state["runs"]} == {"done"}, state["runs"]
        # the Run handed on takes no more: its other member is locked in no way now
        voted = await client.post(f"{urls[1]}/approve", json={"version": 1}, headers=s.headers)
        assert voted.status_code in (404, 409), voted.text
        # a new plan of that outcome, in a Run of its own, only explores
        await _start(client, s, design_ws)
        fresh = (await _design(client, s, design_ws, data_ws)).json()["data"]
        put = await client.put(
            f"{_base(s, design_ws)}/{fresh['id']}/decisions", headers=s.headers,
            json={"decisions": {**first["decisions"], "sesoi": 0.2}, "base_seq": fresh["base_seq"]},
        )  # fmt: skip
        assert put.status_code == 200, put.text
        assert put.json()["data"]["protocol"]["level"] == "exploration"


async def test_a_run_is_stopped_at_the_platforms_limit(harness: Harness, confirmable, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        user = s.session["user"]["id"]
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, user)
        # the Platform's limit, not the design's estimate, is when a run is stopped
        from management.configuration import resolve

        async with harness.factory() as db:
            await resolve.publish(
                db, "platform", "platform", parent_version=0,
                set_={"execution.run_minutes_limit": 10}, unset=[], user_id=None,
            )  # fmt: skip
            await db.commit()
        root = await _received(harness, client, s, design_ws, key)
        exec_id = root.rsplit("/", 1)[1]
        await _quiet(harness)
        started = [r for r in await records(harness, exec_id) if r.kind == execution.STARTED]
        assert started
        for row in started:
            began = row.created_at.replace(tzinfo=UTC)
            allowed = datetime.fromisoformat(row.payload["deadline"]) - began
            assert allowed.total_seconds() <= 10 * 60 * 2 + execution.GRACE_SECONDS, allowed
        state = (await client.get(f"{root}/execution")).json()["data"]
        assert [r["status"] for r in state["runs"]] == ["done", "done"], state["runs"]

        # the data are withdrawn once the rows are open: said, and what did run is still read
        async def gone(*_args):
            raise ParentUnreadable("publication_unavailable", "This data version was withdrawn.")

        rows = execution._rows
        monkeypatch.setattr(execution, "_rows", gone)
        s.model.extend([[assistant_message("The data were withdrawn.")]] * 4)
        opened = await client.post(f"{root}/execution/seal", json={"reason": "Confirm them."},
                                   headers=s.headers)  # fmt: skip
        assert opened.status_code == 200, opened.text
        await _quiet(harness)
        state = (await client.get(f"{root}/execution")).json()["data"]
        failed = [r["failure"] for r in state["runs"]
                  if r["part"] == "sealed" and not r.get("fork")]  # fmt: skip
        assert len(failed) == 2 and all("was withdrawn" in x for x in failed)
        assert state["reading"]["readings"] and state["reading"]["not_computed"]

        # a run that failed may be started again: the data are back
        monkeypatch.setattr(execution, "_rows", rows)
        s.model.extend([[assistant_message("They ran.")]] * 4)
        again = await client.post(f"{root}/execution/runs", json={"part": "sealed"},
                                  headers=s.headers)  # fmt: skip
        assert again.is_success, again.text
        await _quiet(harness)
        state = (await client.get(f"{root}/execution")).json()["data"]
        sealed = [r for r in state["runs"] if r["part"] == "sealed" and not r.get("fork")]
        assert [r["failure"] for r in sealed] == [None, None]  # one that failed is "done" too


async def test_runs_a_restart_cut_off_start_again_by_themselves(
    harness: Harness, confirmable, monkeypatch
):
    """They read as running until a deadline four hours away: nobody could start them."""
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Read.")]] * 30)
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, s.session["user"]["id"])
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        real, died = execution._execute, asyncio.Event()

        async def dies(*_args, **_kwargs):
            await died.wait()

        monkeypatch.setattr(execution, "_execute", dies)
        root = await _received(harness, client, s, design_ws, key)
        while initiative._running:
            await asyncio.sleep(0.01)
        old = dict(execution._tasks)
        assert len(old) == 2
        execution._tasks.clear()  # the process is gone, another one starts
        monkeypatch.setattr(execution, "WORKER", "the-next-process")
        monkeypatch.setattr(execution, "_execute", real)
        await continuity.recover(harness.app.state)
        await _quiet(harness)
        state = (await client.get(f"{root}/execution")).json()["data"]
        found = [r for r in state["runs"] if r["part"] == "development"]
        assert found and {r["status"] for r in found} == {"done"}
        monkeypatch.setattr(initiative, "go_on", lambda *_: None)
        died.set()
        await asyncio.gather(*old.values())


async def test_a_study_a_person_stopped_does_not_start_itself_again(
    harness: Harness, confirmable, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Read.")]] * 30)
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, s.session["user"]["id"])
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        real, goes = design_run._sandbox, asyncio.Event()

        async def slow(*args, **kwargs):
            await goes.wait()
            return await real(*args, **kwargs)

        monkeypatch.setattr(design_run, "_sandbox", slow)
        root = await _received(harness, client, s, design_ws, key)
        while not execution._tasks:
            await asyncio.sleep(0.01)
        (run,) = (await client.get(f"{root}/runs")).json()["data"]
        stopped = await client.post(f"{root}/runs/{run['id']}/finish", headers=s.headers,
                                    json={"status": "stopped", "reason": "enough"})  # fmt: skip
        assert stopped.status_code == 200, stopped.text
        goes.set()  # its runs end after it
        await _quiet(harness)
        found = (await client.get(f"{root}/runs")).json()["data"]
        assert [x["status"] for x in found] == ["stopped"]
        rows = await records(harness, root.rsplit("/", 1)[1])
        assert not [r for r in rows if r.kind == "turn.started"]


async def test_each_family_has_its_own_run_and_the_seal_opens_once(
    harness: Harness, confirmable, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, s.session["user"]["id"])
        exec_ws = await workspace(client, s, kind="execution", name="Execution")
        root = f"{s.base}/{exec_ws['id']}"
        base = f"{root}/execution"
        design_run = await _design_run(client, s, design_ws)
        hand = f"{s.base}/{design_ws['id']}/design/families/{key}/hand-on"
        made = await client.post(hand, headers=s.headers)
        assert made.status_code == 201, made.text
        # a second family: one more hypothesis, designed alone, handed on in the same Run
        data = views[0]["protocol"]["data"]
        doc = _design_input(data_ws["id"], data["clean_version_id"], data["clean_sha256"], id="H3")
        third = await client.post(
            f"{_base(s, design_ws)}/from-input",
            json={"title": "Later", "hypothesis_id": "H3", "input": doc}, headers=s.headers,
        )  # fmt: skip
        assert third.status_code == 201, third.text
        alone = third.json()["data"]
        url = f"{_base(s, design_ws)}/{alone['id']}"
        put = await client.put(
            f"{url}/decisions",
            json={"decisions": {**views[0]["decisions"], "sesoi": 0.15, "level": "exploration"},
                  "base_seq": alone["base_seq"]},
            headers=s.headers,
        )  # fmt: skip
        assert put.status_code == 200, put.text
        started = await client.post(f"{url}/dry-run", headers=s.headers)
        assert started.status_code == 202, started.text
        await design_jobs(harness.app.state).settle()
        view = (await client.get(url)).json()["data"]
        await _lock(harness, design_ws, view, s.session["user"]["id"])
        other = await client.post(
            f"{s.base}/{design_ws['id']}/design/families/{alone['id']}/hand-on", headers=s.headers
        )
        assert other.status_code == 201, other.text
        items = [{"object_id": x.json()["data"]["id"], "version": 1} for x in (made, other)]
        await _finish(client, s, design_ws, design_run)
        link = await _linked(client, s, design_ws, design_run, exec_ws, items[:1])
        await _quiet(harness)
        # accepting only pins: outside a Run nothing starts and nothing is written
        kinds = [r.kind for r in await records(harness, exec_ws["id"])]
        assert not [k for k in kinds if k.startswith("execution.")], kinds
        refused = await client.post(f"{base}/runs", json={}, headers=s.headers)
        assert refused.json()["error"]["code"] == "RUN_ID_REQUIRED"
        noted = await client.post(
            f"{base}/deviations",
            json={"design": views[0]["id"], "what": "Nothing at all",
                  "why": "A change written outside any Run.", "changes_test": False},
            headers=s.headers,
        )  # fmt: skip
        assert noted.json()["error"]["code"] == "RUN_ID_REQUIRED"

        one = await _start(client, s, exec_ws, handoff_link_id=link["id"])
        assert one["lineage"]["link"]["id"] == link["id"]
        await _quiet(harness)
        state = (await client.get(f"{base}?run_id={one['id']}")).json()["data"]
        assert [r["status"] for r in state["runs"]] == ["done", "done"], state["runs"]
        again = await client.post(
            f"{root}/runs", json={"title": "Twice", "handoff_link_id": link["id"]},
            headers=s.headers,
        )  # fmt: skip
        assert again.json()["error"]["code"] == "FAMILY_HAS_RUN", again.text
        opened = await client.post(
            f"{base}/seal?run_id={one['id']}",
            json={"reason": "Both plans ran; confirm the family once."}, headers=s.headers,
        )  # fmt: skip
        assert opened.json()["data"]["opened_before"] is False, opened.text
        await _quiet(harness)

        # the Run given up, the family may have another: it starts empty, and the seal is spent
        await _finish(client, s, exec_ws, one, status="stopped")
        two = await _start(client, s, exec_ws, handoff_link_id=link["id"])
        await _quiet(harness)
        later = (await client.get(f"{base}?run_id={two['id']}")).json()["data"]
        assert later["seal"] is None and later["reading"] is None
        assert [r["part"] for r in later["runs"]] == ["development", "development"]
        earlier = (await client.get(f"{base}?run_id={one['id']}")).json()["data"]
        planned = [r for r in earlier["runs"] if not r.get("fork")]  # a rival's rerun is a fork
        assert earlier["seal"] is not None and len(planned) == 4
        # the second family has its own Run beside the first family's, and sees only its own
        aside = await _linked(client, s, design_ws, design_run, exec_ws, items[1:])
        three = await _start(client, s, exec_ws, handoff_link_id=aside["id"])
        await _quiet(harness)
        own = (await client.get(f"{base}?run_id={three['id']}")).json()["data"]
        assert own["family"]["key"] == alone["id"] and own["family"]["object_id"] == items[1][
            "object_id"]  # fmt: skip
        assert {r["design"] for r in own["runs"]} == {alone["id"]} and own["seal"] is None
        assert own["drafts"] == {} and own["reading"] is None or own["reading"]["readings"]
        assert {r["member"] for r in (own["reading"] or {}).get("readings", [])} <= {
            m["member"] for m in own["family"]["members"]
        }
        still = (await client.get(f"{base}?run_id={two['id']}")).json()["data"]
        assert still["family"]["key"] == key
        assert alone["id"] not in {r["design"] for r in still["runs"]}
        unnamed = await client.get(base)  # two open Runs: the screen names one
        assert unnamed.json()["error"]["code"] == "RUN_ID_REQUIRED"
        spent = await client.post(
            f"{base}/seal?run_id={two['id']}",
            json={"reason": "Open the same rows from another Run."}, headers=s.headers,
        )  # fmt: skip
        assert spent.json()["data"]["opened_before"] is True, spent.text
        await _quiet(harness)
