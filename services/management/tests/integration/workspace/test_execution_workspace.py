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

import base64
import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import numpy as np
import openai
import pandas as pd
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_dataset.dictionary import propose_meaning
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol
from logos_execution.family import few_units

from management.workspace import objects
from management.workspace.data import service as data_service
from management.workspace.data.jobs import jobs_of
from management.workspace.design.routes import settle_reviews
from management.workspace.design.run import design_jobs
from management.workspace.design.service import KIND
from management.workspace.execution import initiative
from management.workspace.execution import service as execution
from management.workspace.execution.tools import execution_toolkit
from management.workspace.models import Workspace
from management.workspace.ready import READY
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.run_scope import requested_run, selected_run_id
from management.workspace.sandbox import client_and_options
from management.workspace.sandbox import image as sandbox_image
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import add_member
from tests.integration.workspace import test_workspace_design as design_tests
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_dataset_lifecycle import (
    _intake,
    _job,
    _opened,
    _published,
    _upload,
    bank,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_design import (
    FAST,
    _base,
    _design,
    _design_input,
    _published_data,
    _two_hypotheses,
)


async def _lock(harness: Harness, design_ws: dict, view: dict, user_id) -> None:
    """The Project Manager's lock, as ``approve_design`` writes it: the Protocol the researcher
    submitted, committed with its hash. (Submission and approval are tested with ED.)"""
    protocol = Protocol.model_validate(view["protocol"])
    async with study_reads(harness.app.state, UUID(design_ws["id"])) as db:
        run_id = await selected_run_id(db, UUID(design_ws["id"]))
    token = requested_run.set((UUID(design_ws["id"]), run_id or ""))  # as the route binds it
    try:
        async with study_writes(harness.app.state, UUID(design_ws["id"])) as db:
            held = await db.get(Workspace, UUID(design_ws["id"]), with_for_update=True)
            await objects.create_object(
                db, held, object_kind=KIND, object_id=view["id"], status="committed",
                actor_kind="user", actor_user_id=UUID(user_id),
                data={"protocol": protocol.model_dump(mode="json"),
                      "lock_hash": lock_hash(protocol), "approved_version": 1},
            )  # fmt: skip
    finally:
        requested_run.reset(token)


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
    """The package as a reader holds it, with the clean table the platform keeps beside it."""
    async with study_reads(harness.app.state, UUID(exec_ws["id"])) as db:
        family = await execution.family_of(db, await db.get(Workspace, UUID(exec_ws["id"])))
    member = family.members[0]
    whole, _ = await execution._rows(
        harness.app.state, family.protocols[member["design_id"]],
        UUID(member["data_workspace_id"]), Actor("user", None, "execution"),
    )  # fmt: skip
    archive.extractall(to)
    whole.to_parquet(to / "clean.parquet")
    return to / "research-package"


async def _start(client, s, ws: dict, **body) -> dict:
    """A Run of ``ws``: all work there is a Run's."""
    made = await client.post(
        f"{s.base}/{ws['id']}/runs", json={"title": "Run", **body}, headers=s.headers
    )
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def _finish(client, s, ws: dict, run: dict, status="completed") -> None:
    done = await client.post(
        f"{s.base}/{ws['id']}/runs/{run['id']}/finish", json={"status": status, "reason": "Test"},
        headers=s.headers,
    )  # fmt: skip
    assert done.status_code == 200, done.text


async def _design_run(client, s, design_ws: dict) -> dict:
    """The design Workspace's open Run (``_family`` started it)."""
    runs = (await client.get(f"{s.base}/{design_ws['id']}/runs")).json()["data"]
    return next(r for r in runs if r["status"] == "running")


async def _linked(client, s, design_ws, design_run, exec_ws, items=()) -> dict:
    """A link from a finished design Run, approved and accepted."""
    links = f"{s.base[: -len('/workspaces')]}/links"
    link = (await client.post(
        links, headers=s.headers,
        json={"source_workspace_id": design_ws["id"], "target_workspace_id": exec_ws["id"],
              "run_id": design_run["id"], "message": "Run the locked family as planned",
              "items": list(items)},
    )).json()["data"]  # fmt: skip
    await client.post(f"{links}/{link['id']}/decision",
                      json={"version": 1, "decision": "approve"}, headers=s.headers)  # fmt: skip
    accepted = await client.post(
        f"{links}/{link['id']}/response", json={"accept": True}, headers=s.headers
    )
    assert accepted.status_code == 200, accepted.text
    return accepted.json()["data"]


async def _family(harness, client, s, monkeypatch) -> tuple[dict, dict, str, list[dict]]:
    # enough sealed rows that the planned interval is narrower than the smallest effect
    monkeypatch.setattr(design_tests, "bank", lambda: bank(ROWS))
    data_ws = await _published_data(harness, client, s)
    design_ws = await workspace(client, s, kind="design", name="Design")
    await _start(client, s, design_ws)  # the designs and the hand-on are this Run's
    first = (await _design(client, s, design_ws, data_ws)).json()["data"]
    stored = next(r for r in await records(harness, design_ws["id"]) if r.object_id == first["id"])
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
    harness.app.state.workspace_sandbox = lambda: (LocalSandbox(), None)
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
        assert view["protocol"]["ceiling"]["basis"] == "sealed_part", view["protocol"]["ceiling"]
        views.append(view)
    return data_ws, design_ws, body["family"], views


async def test_a_family_runs_confirms_once_is_read_together_and_packed(
    harness: Harness, confirmable, monkeypatch, tmp_path: Path
):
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

        run = await _design_run(client, s, design_ws)
        await _finish(client, s, design_ws, run)
        exec_ws = await workspace(client, s, kind="execution", name="Execution")
        # guided: every step is asked for by hand; what the platform does by itself has its own
        # test below
        guided = await client.patch(
            f"{s.base}/{exec_ws['id']}/configuration",
            json={"version": 0, "set": {"agent.mode": "guided"}}, headers=s.headers,
        )  # fmt: skip
        assert guided.status_code == 200, guided.text
        projects = s.base[: -len("/workspaces")]
        asked = await client.post(
            f"{projects}/links",
            json={"source_workspace_id": design_ws["id"], "target_workspace_id": exec_ws["id"],
                  "run_id": run["id"], "message": "Run the locked family as planned"},
            headers=s.headers,
        )  # fmt: skip
        assert asked.status_code == 201, asked.text
        link = asked.json()["data"]
        (item,) = link["items"]
        assert item["kind"] == "design.handed"
        assert [m["member"] for m in item["preview"]["members"]] == ["H1", "H2"]
        decided = await client.post(
            f"{projects}/links/{link['id']}/decision",
            json={"version": 1, "decision": "approve"}, headers=s.headers,
        )  # fmt: skip
        assert decided.status_code == 200, decided.text
        accepted = await client.post(
            f"{projects}/links/{link['id']}/response", json={"accept": True}, headers=s.headers
        )
        assert accepted.status_code == 200, accepted.text
        exec_run = await _start(client, s, exec_ws, handoff_link_id=link["id"])
        assert exec_run["lineage"]["link"]["id"] == link["id"]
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
            token = requested_run.set((UUID(exec_ws["id"]), exec_run["id"]))
            async with study_writes(harness.app.state, UUID(exec_ws["id"])) as db:
                await append_record(
                    db, UUID(exec_ws["id"]), kind=execution.STARTED, actor_kind="system",
                    actor_user_id=None,
                    payload={"family": family_ref, "design": first, "part": "development",
                             "job_id": job_id, "worker": "another-worker",
                             "deadline": deadline.isoformat()},
                )  # fmt: skip
            requested_run.reset(token)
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
        dev = [r for r in state["runs"] if r["part"] == "development"]
        assert [r["status"] for r in dev] == ["done", "done"], dev
        assert all(r["failure"] is None for r in dev), [r["failure"] for r in dev]
        assert all(r["failure"] is None for r in dev), [r["failure"] for r in dev]
        assert all(r["check"]["status"] == "passed" for r in dev), [r["check"] for r in dev]
        again = await client.post(f"{base}/runs", json={"part": "development"}, headers=s.headers)
        assert again.json()["data"]["started"] == []  # a frozen result is never run again

        opened = await client.post(
            f"{base}/seal", json={"reason": "Both plans ran; confirm the family once."},
            headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 200, opened.text
        assert opened.json()["data"]["opened_before"] is False
        await execution.settle()
        state = (await client.get(base)).json()["data"]
        sealed = [r for r in state["runs"] if r["part"] == "sealed"]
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
        assert "EX-ED-07" in " ".join(later["protocol"]["ceiling"]["reasons"])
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

        # the assistant reads the family and its reading and explains; a deviation it proposes
        # waits for the researcher, and is recorded only once approved
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        await _quiet(harness)
        sess = await agent_session(client, s, exec_ws["id"])
        s.model.extend([
            [function_call("execution_status", {}, call_id="st")],
            [function_call("execution_reading", {"key": ""}, call_id="rd")],
            # a locked analysis that would repeat the main one is left to nobody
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
        assert "already does not rely on equal spread" in raw.pop("same")
        outputs = {k: json.loads(json.loads(v)["execution"]) for k, v in raw.items()}
        assert outputs["st"]["family"]["members"][0]["reads"]["outcome"]
        assert outputs["st"]["next"].startswith("The researcher writes a conclusion")
        assert outputs["st"]["sealed_looks_left"][first] == 5
        forks = {x["id"]: x for x in outputs["st"]["family"]["members"][0]["forks"]}
        assert forks["robust_standard_errors"]["by"] != "assistant"
        assert outputs["an"]["failure"] is None and outputs["an"]["reproduced"] is True
        assert outputs["an"]["level"] == "exploration"
        # a failed analysis says what the code could read, so it can be written again
        assert outputs["small"]["columns"] and "outcome" in outputs["small"]["plan_keys"]
        # an item over too few rows never leaves the sandbox
        assert outputs["small"]["result"] is None and "fewer than" in outputs["small"]["failure"]
        assert {r["member"] for r in outputs["rd"]["readings"]} == {"H1", "H2"}
        assert all(r["rule"] for r in outputs["rd"]["readings"])
        rows = await records(harness, exec_ws["id"])
        asked = next(
            r for r in rows if r.kind == "approval.requested" and r.payload["call_id"] == "dv"
        )
        # the researcher sees what the deviation touches before deciding
        impact = json.loads(asked.payload["preview"]["execution"])
        assert impact["after_results"] is True and impact["effect"].startswith("reported only")
        view = (await client.get(base)).json()["data"]
        assert view["drafts"]["H1"]["text"].startswith("The locked rule")
        assert view["requests"][0]["to"] == "data"
        assert view["conclusions"] == {}  # a draft is never the researcher's conclusion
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
            [function_call("review_point", {"on": "H1", "text": "The draft leans on one fork.",
                                            "evidence": ["forks"]}, call_id="pt")],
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
        assert draft["data"]["state"] == "not_delivered" and draft["data"]["why"] == "not_published"
        assert draft["data"]["rows"] and draft["data"]["columns"]
        assert draft["question"]["state"] in ("delivered", "not_delivered")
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
        reviews = [r for r in await records(harness, exec_ws["id"])
                   if r.kind == "execution.critique"]  # fmt: skip
        assert [r.payload["state"] for r in reviews] == ["failed", "done"]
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
        assert "(the researcher's own words)" in report
        assert "| H1 on the sealed rows |" in report and "H1: H1:" not in report
        assert "Read the bootstrap seed from the standard" in report
        # a locked analysis the main one already is says so, and nobody is asked for it
        assert "### The other analyses locked beside the main one" in report
        assert "already does not rely on equal spread" in report
        assert "### Analyses beside the plan (exploration)" in report
        # what was tried and failed, and a locked fork nobody ran, are said
        assert "Analyses the assistant tried that gave no result:" in report
        assert "one row: an item over fewer than" in report
        assert "**Not carried out**" in report
        # a reader with the clean table runs the package again and gets the same numbers
        assert "`python rerun.py <clean table>`" in report
        package = await _unpacked(harness, exec_ws, archive, tmp_path)
        again = subprocess.run(
            [sys.executable, "rerun.py", str(tmp_path / "clean.parquet")],
            cwd=package, capture_output=True, text=True,
        )  # fmt: skip
        assert again.returncode == 0, again.stdout + again.stderr
        assert again.stdout.count("the same numbers") == 4
        # a frozen number that is not what the data give is found
        one = next((package / "results").glob("*-sealed.json"))
        wrong = json.loads(one.read_text("utf-8"))
        wrong["items"][0]["evidence"]["estimate"] += 0.01
        one.write_text(json.dumps(wrong), "utf-8")
        again = subprocess.run(
            [sys.executable, "rerun.py", str(tmp_path / "clean.parquet"), one.stem],
            cwd=package, capture_output=True, text=True,
        )  # fmt: skip
        assert again.returncode == 1 and "DIFFERENT" in again.stdout
        assert "Asked of the data Workspace and not part of this result" in report
        assert "An independent reviewer (independent-execution-reviewer) noted, on H1" in report
        assert "research-package/analyses/" in "".join(archive.namelist())
        assert "research-package/code/platform/analysis_prelude.py" in archive.namelist()
        products = json.loads(archive.read("research-package/products.json"))
        assert {p["stage"] for p in products} >= {"data", "design", "execution"}
        crate = json.loads(archive.read("research-package/ro-crate-metadata.json"))
        actions = [e for e in crate["@graph"] if e["@type"] == "CreateAction"]
        assert len(actions) == 4  # two designs, two parts each
        # no row of data is in the package: the data are named by their hash; a CSV holds a
        # figure's or a table's aggregates
        assert all(not name.endswith(".parquet") for name in archive.namelist())
        assert all(n.split("/")[1] in ("figures", "tables", "promises.csv", "reporting.csv")
                   for n in archive.namelist() if n.endswith(".csv"))  # fmt: skip
        stored = json.loads(archive.read("research-package/contents.json"))
        assert stored["schema"] == "logos.research-package.contents/1"
        frozen = (await client.get(f"{base}/package/contents")).json()["data"]
        assert frozen["assembled"] is True and frozen["results"] == stored["results"]

        phases = (await client.get(f"{s.base}/{exec_ws['id']}/phases")).json()["data"]
        by_key = {p["key"]: p for p in phases["phases"]}
        assert by_key["run"]["decision"] == "complete", by_key["run"]
        assert by_key["confirm"]["decision"] == "complete", by_key["confirm"]
        # nobody carried the other fork out or took the reviewer's point up: said, not blocking
        read = {e["key"]: e for e in by_key["read"]["exit"]}
        assert by_key["read"]["ready"] and by_key["read"]["decision"] == "open"
        assert {k for k, e in read.items() if not e["met"]} == {"planned", "answered"}, read
        assert all(read[k]["evidence"]["records"] for k in ("read", "reviewed", "concluded"))
        assert by_key["package"]["decision"] in ("complete", "open")
        await execution.settle()  # the step after the package ends in this test's loop


async def _received(harness, client, s, design_ws, key, mode=None) -> str:
    """The locked family handed on, its link accepted and a Run started on it: the Execution
    Workspace's base route."""
    design_run = await _design_run(client, s, design_ws)
    hand = f"{s.base}/{design_ws['id']}/design/families/{key}/hand-on"
    handed = await client.post(hand, headers=s.headers)
    assert handed.status_code == 201, handed.text
    await _finish(client, s, design_ws, design_run)
    exec_ws = await workspace(client, s, kind="execution", name="Execution")
    if mode is not None:
        done = await client.patch(
            f"{s.base}/{exec_ws['id']}/configuration",
            json={"version": 0, "set": {"agent.mode": mode}}, headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 200, done.text
    link = await _linked(client, s, design_ws, design_run, exec_ws)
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
            [function_call("review_point", {"on": "H1", "text": "The draft leaves out the time.",
                                            "evidence": ["drafts"]}, call_id="p1")],
            # the model provider goes away mid-review: the point stands and the review goes on
            _provider_down(),
            [assistant_message("One point.")],
            [function_call("review_read", {}, call_id="r2")],
            [assistant_message("No point left.")],
        ])  # fmt: skip
        reviewer.model = "independent-execution-reviewer"
        harness.app.state.workspace_models = lambda role: (
            reviewer if role == Role.CRITIC else s.model
        )
        first = views[0]["id"]
        s.model.extend([
            # asked once the development runs are in
            [function_call("execution_study", {}, call_id="study")],
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "code": CURVE,
                            "purpose": "Does the outcome drift along the table?"},
                           call_id="curve")],
            [assistant_message("It is steady.")],
            # asked once the family is read
            [function_call("execution_draft_conclusion",
                           {"member": "H1", "text": "Older clients agree more often.",
                            "papers": [{"paper": "paper 9", "relation": "agrees", "why": "x"}]},
                           call_id="unread_paper")],
            [function_call("execution_draft_conclusion",
                           {"member": "H1", "text": "Older clients agree more often."},
                           call_id="draft")],
            [assistant_message("A draft waits for you.")],
        ])  # fmt: skip

        ask = initiative._ask

        async def scripted(app_state, workspace, user_id, moment, family):
            if moment.key == "reviewed":  # the assistant takes up the point by the id it is given
                point = moment.text.rsplit("\n- ", 1)[1].split(",", 1)[0]
                s.model.extend([
                    [function_call("execution_draft_conclusion",
                                   {"member": "H1", "text": "In this period, older clients agree.",
                                    "answers": [point]}, call_id="second")],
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
        (made,) = state["analyses"]
        assert made["failure"] is None and made["reproduced"] is True, made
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
        assert [a["moment"] for a in state["asked"]] == ["developed", "read", "reviewed"]
        (review,) = state["reviews"]
        assert review["stage"] == "drafts"
        assert review["points"][0]["taken_up_by"] == [{"kind": "draft", "ref": "H1"}]
        assert state["drafts"]["H1"]["text"].startswith("In this period")
        assert state["conclusions"] == {}
        assert (await client.get(f"{root}/phases")).json()["data"]["current"] == "read"
        said = [
            item for call in s.model.calls for item in call.input
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]  # fmt: skip
        assert any("paper 9 is not a paper the question kept" in str(x["output"]) for x in said)

        for member in ("H1", "H2"):
            wrote = await client.post(
                f"{base}/conclusions", headers=s.headers,
                json={"member": member, "text": f"My reading of {member}, in my own words."},
            )  # fmt: skip
            assert wrote.status_code == 201, wrote.text
        await _quiet(harness)
        packed = await client.post(f"{base}/package", json={"title": "Campaign family"},
                                   headers=s.headers)  # fmt: skip
        assert packed.status_code == 201, packed.text
        await _quiet(harness)
        assert f"analyses/{made['seq']}-1.csv" in packed.json()["data"]["files"]
        state = (await client.get(base)).json()["data"]
        # the second review read the conclusions; packing asked for no third, and no more turns
        assert [r["stage"] for r in state["reviews"]] == ["drafts", "conclusions"]
        assert len(state["asked"]) == 3
        assert (await client.get(f"{root}/phases")).json()["data"]["current"] == "package"
        rows = await records(harness, root.rsplit("/", 1)[1])
        by = {r.kind: r.actor_kind for r in rows}
        assert by["execution.read"] == "platform" and by["execution.conclusion"] == "user"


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
        assert earlier["seal"] is not None and len(earlier["runs"]) == 4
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


# ---- live: the bench tables in the Docker sandbox ----------------------------------------------
#
# Bank Marketing (``uci_bank``) and Breast Cancer Wisconsin (``bcw_diag``) of the 60 public bench
# cases, designed as a comparison of methods (class weighting against none, average precision),
# confirmed once on their sealed rows by a paired bootstrap of the two arms; and the same tables
# with an effect added whose answer is known (``ed_execution_answers.json``, set before any run).
# The design goes the way a researcher takes it: the agents read it, the critic reviews it, it is
# submitted and another Project Manager approves it. Run by hand with ``LOGOS_LIVE_EXECUTION=1``:
# it needs Docker with the data sandbox image, the bench files (``task bench:s1 -- fetch``) and
# the models of the environment. ``LOGOS_LIVE_SEED`` draws another planted table.

#: the repository holding the bench cache (a worktree reads its main checkout's)
ROOT = next((p for p in Path(__file__).parents if (p / ".cache" / "bench").is_dir()), Path("."))
P60 = ROOT / ".cache" / "bench" / "s1" / "raw" / "p60"
#: where the research packages of a live run are kept for a reader (and a blind grader)
OUT = Path(os.environ.get("LOGOS_LIVE_OUT", ROOT / ".cache" / "live" / "execution"))


def _bank() -> tuple[bytes, str, str]:
    # duration is known only after the call ends: a model of whether a call succeeds may not
    # read it (the bench case's own rule), so the table handed on leaves it out
    text = (P60 / "uci_bank" / "uci_bank.csv").read_text("utf-8").splitlines()
    header = text[0].split(",")
    keep = [i for i, c in enumerate(header) if c != "duration"]
    rows = [",".join(line.split(",")[i] for i in keep) for line in text]
    return "\n".join(rows).encode(), "y", "yes"


def _bcw() -> tuple[bytes, str, str]:
    # col0 is the patient's id: an identifier, never a predictor
    text = (P60 / "bcw_diag" / "bcw_diag.csv").read_text("utf-8").splitlines()
    rows = [",".join(line.split(",")[1:]) for line in text]
    return "\n".join(rows).encode(), "col1", "M"


TABLES = {"bank": _bank, "bcw": _bcw}
#: what names the unit of a row, as the researcher confirms it: the calls of one month share one
#: state of the economy (26 values along the file), so a month is kept whole on one side
UNITS = {"bank": ["cons.conf.idx", "cons.price.idx", "nr.employed"], "bcw": []}

ANSWERS = json.loads((Path(__file__).parent / "ed_execution_answers.json").read_text("utf-8"))[
    "cases"
]
SEED = int(os.environ.get("LOGOS_LIVE_SEED", "1"))


def _planted(case: str) -> tuple[bytes, str, str, pd.Series]:
    """The table of ``case`` with its effect added, its outcome and positive class, and the
    outcome each row had before (what the true difference is worked out from)."""
    spec = ANSWERS[case]
    plant = spec["plant"]
    content, outcome, positive = TABLES[spec["table"]]()
    table = pd.read_csv(io.BytesIO(content), keep_default_na=False)
    before = table[outcome] == positive
    rng = np.random.default_rng([SEED, *case.encode()])
    if plant["kind"] == "groups":
        a = rng.random(len(table)) < 0.5
        table.insert(0, "offer", np.where(a, "A", "B"))
        turned = a & ~before.to_numpy() & (rng.random(len(table)) < plant["lift"])
        table.loc[turned, outcome] = positive
    else:
        size = np.abs(rng.normal(size=(len(table), 2))) + 0.05
        agree = rng.random(len(table)) < plant["agree"]
        sign = np.where(rng.random(len(table)) < 0.5, 1.0, -1.0)
        other = np.where(before.to_numpy() == agree, sign, -sign)
        table.insert(0, "signal_2", (size[:, 1] * other).round(4))
        table.insert(0, "signal_1", (size[:, 0] * sign).round(4))
    return table.to_csv(index=False).encode(), outcome, positive, before


def _asked(case: str, outcome: str) -> tuple[dict, dict]:
    """The question and the decisions the researcher brings for ``case``."""
    said = {
        "level": "confirmation",
        "outcome": outcome,
        "known_before": "Only the public description of the dataset; no result on it.",
        "sesoi_basis": "practical",
    }
    plant = ANSWERS.get(case, {}).get("plant")
    if plant and plant["kind"] == "groups":
        return (
            {"question_type": "compare_groups", "looked": "before",
             "text": "Is the positive outcome more frequent with offer A than with offer B?"},
            {**said, "primary_metric": "risk_difference", "sesoi": ANSWERS[case]["sesoi"],
             "sesoi_source": "A smaller difference would not change which offer is made.",
             "population": "The cases of this table",
             "groups": {"a": [{"column": "offer", "op": "==", "value": "A"}],
                        "b": [{"column": "offer", "op": "==", "value": "B"}],
                        "a_label": "Offer A", "b_label": "Offer B"}},
        )  # fmt: skip
    arms = (
        ["model:logistic_regression", "model:random_forest"]
        if plant
        else ["imbalance:none", "imbalance:class_weight"]
    )
    text = (
        "Does a random forest beat a logistic regression on average precision?"
        if plant
        else "Does class weighting beat no handling on average precision?"
    )
    return (
        {"question_type": "compare_methods", "looked": "before", "text": text},
        {**said, "primary_metric": "average_precision", "sesoi": 0.02, "arms": arms,
         "sesoi_source": "A gain under 0.02 average precision changes no decision."},
    )  # fmt: skip


async def _designed(harness, client, s, design_ws: dict, url: str, trace: dict) -> dict:
    """From the decisions to the lock, by the routes a researcher and a Project Manager use, the
    agents on the models of the environment. The researcher's answers are set here beforehand:
    each item is stated as a limit, and an item the critic says breaks a level 1 rule stops."""
    # the Project Manager joins first: adding a member asks the lead to confirm it is them
    # again once the sign-in is older than the reauth window, and the agents take longer
    async with harness.client() as other:
        await login(harness, other, uid="pm2", email="pm2@example.com")
        await add_member(client, s.session, s.project["id"], "pm2@example.com", "project_manager")
    started = await client.post(f"{url}/steps/plan/review", headers=s.headers)
    assert started.status_code == 200, started.text
    await settle_reviews(harness.app.state)
    view = (await client.get(url)).json()["data"]
    trace["review"] = view["reviews"].get("plan")
    assert trace["review"] is not None, "the agents did not finish reading the plan"
    reviewed = await client.post(f"{url}/critique", headers=s.headers)
    assert reviewed.status_code == 200, reviewed.text
    view = reviewed.json()["data"]
    critique = trace["critique"] = view["protocol"]["critique"]
    assert critique["independent"] is True, critique
    stops = [i for i in critique["items"] if i["blocking"] and i["resolution"] is None]
    assert not stops, f"the critique stops this plan: {json.dumps(stops)[:2000]}"
    for item in critique["items"]:
        if item["resolution"] is not None or item["verdict"] == "pass":
            continue
        done = await client.put(
            f"{url}/critique/{item['id']}",
            json={"resolution": "limit", "base_seq": view["base_seq"],
                  "reason": "Accepted and stated in the limitations of the study."},
            headers=s.headers,
        )  # fmt: skip
        assert done.status_code == 200, done.text
        view = done.json()["data"]
    metric = view["protocol"]["analysis"]["primary_metric"].replace("_", " ")
    sesoi = view["protocol"]["analysis"]["rule"]["sesoi"]
    said = await client.put(
        f"{url}/statement",
        json={"base_seq": view["base_seq"],
              "statement": f"I will conclude there is a gain only if the whole interval of the "
              f"{metric} difference lies above {sesoi}; within {sesoi} of zero I will call the "
              "two equivalent; otherwise I will report it as inconclusive."},
        headers=s.headers,
    )  # fmt: skip
    assert said.status_code == 200, said.text
    assert said.json()["data"]["submit_blockers"] == [], said.json()["data"]["submit_blockers"]
    submitted = await client.post(f"{url}/submit", headers=s.headers)
    assert submitted.status_code == 200, submitted.text
    async with harness.client() as other:
        pm = await login(harness, other, uid="pm2", email="pm2@example.com")
        approved = await other.post(f"{url}/approve", headers=mutation_headers(pm["csrf_token"]))
    assert approved.status_code == 200, approved.text
    locked = approved.json()["data"]
    assert locked["status"] == "committed" and locked["versions"][-1]["self_approved"] is False
    return locked


def _true_difference(case: str, before: pd.Series, splits: dict) -> float | None:
    """The difference the planting gives on the sealed rows, worked out from the outcomes before
    it: the platform's estimate is not read."""
    plant = ANSWERS[case]["plant"]
    if plant["kind"] != "groups":
        return None
    mask = np.unpackbits(np.frombuffer(base64.b64decode(splits["sealed"]), np.uint8))
    sealed = mask[: splits["rows"]].astype(bool)
    assert len(before) == splits["rows"], "the clean table dropped rows: the answer moves"
    return float(plant["lift"] * (1 - before.to_numpy()[sealed].mean()))


@pytest.fixture
def docker_sandbox(harness: Harness):
    found = client_and_options(SimpleNamespace())
    if found is None:
        pytest.skip("no Docker or no data sandbox image")
    harness.app.state.workspace_sandbox = lambda: found


async def _data(harness, client, s, name: str) -> dict:
    content, outcome, positive = TABLES[name]()
    dataset = await _upload(client, s, content, name, filename=f"{name}.csv")
    intake = await _intake(client, s, dataset)
    ws = await _opened(client, s, intake["id"], "predict_or_test", outcome=outcome, name=name)
    seen = await _job(harness, client, s, ws, "checks", {"dataset_version_id": intake["id"]})
    user = s.session["user"]["id"]
    for column in UNITS[name]:
        # a meaning first, as the data stage's assistant proposes one, then the role confirmed
        await jobs_of(harness.app.state).run(
            harness.app.state, UUID(ws["id"]),
            lambda r, c=column: propose_meaning(
                data_service.cleaning(r), column=c, meaning=f"the month's {c}", role="unit",
                by=user,
            ),
            Actor("user", UUID(user), None),
        )  # fmt: skip
        said = await client.post(f"{s.base}/{ws['id']}/data/dictionary/{column}/confirm",
                                 json={"role": "unit"}, headers=s.headers)  # fmt: skip
        assert said.status_code == 200, said.text
    if UNITS[name]:
        seen = await _job(harness, client, s, ws, "checks", {"dataset_version_id": intake["id"]})
    advice = seen["recommendation"]  # the seal the data stage recommends, as a careful user takes
    print("SEAL", name, advice)
    assert (advice["method"] == "by_group") == bool(UNITS[name]), advice
    await _job(harness, client, s, ws, "seal",
               {"method": advice["method"], "fraction": advice["fraction"] or 0.2,
                "columns": advice["columns"]})  # fmt: skip
    await _job(
        harness,
        client,
        s,
        ws,
        "checks",
        {"dataset_version_id": intake["id"], "outcome": outcome, "positive": positive},
    )
    base = f"{s.base}/{ws['id']}/data"
    # answered from the description of the data, with no look at the outcome
    columns = pd.read_csv(io.BytesIO(content), nrows=1).columns
    for column in [c for c in columns if c != outcome]:
        told = await client.post(
            f"{base}/handoff/answers",
            json={"column": column, "known_before": True,
                  "reason": "The description of the dataset: measured before the outcome."},
            headers=s.headers,
        )  # fmt: skip
        assert told.status_code == 201, told.text
    await _published(harness, client, s, ws, 1)
    ready = (await client.get(f"{base}/handoff")).json()["data"]["readiness"]
    unmet = [c for level in ready["levels"] for c in level["conditions"] if not c["holds"]]
    assert ready["level"] == "confirmation", unmet  # reached, never set by the test
    return ws


async def test_in_guided_mode_each_step_waits_for_the_researcher(
    harness: Harness, confirmable, monkeypatch
):
    async with harness.client() as client:
        s = await study(harness, client)
        user = s.session["user"]["id"]
        _, design_ws, key, views = await _family(harness, client, s, monkeypatch)
        for view in views:
            await _lock(harness, design_ws, view, user)
        root = await _received(harness, client, s, design_ws, key, mode="guided")
        exec_id = root.rsplit("/", 1)[1]
        (running,) = (await client.get(f"{root}/runs")).json()["data"]

        def look() -> None:  # as a route of the Run would
            token = requested_run.set((UUID(exec_id), running["id"]))
            initiative.go_on(harness.app.state, UUID(exec_id), UUID(user))
            requested_run.reset(token)

        async def ready() -> list[str]:
            rows = await records(harness, exec_id)
            return [r.payload["key"] for r in rows if r.kind == READY]

        # nothing started by itself: the step is said once, however often the Workspace looks
        look()
        await _quiet(harness)
        look()
        await _quiet(harness)
        assert (await client.get(f"{root}/execution")).json()["data"]["runs"] == []
        (held,) = await ready()
        assert held.startswith("execution:runs:development:")
        assert list((await client.get(f"{root}/ready")).json()["data"]) == [held]

        # the Platform's limit, not the design's estimate, is when a run is stopped
        from management.configuration import resolve

        async with harness.factory() as db:
            await resolve.publish(
                db, "platform", "platform", parent_version=0,
                set_={"execution.run_minutes_limit": 10}, unset=[], user_id=None,
            )  # fmt: skip
            await db.commit()
        went = await client.post(f"{root}/continue", json={"key": held}, headers=s.headers)
        assert went.status_code == 202, went.text
        await _quiet(harness)
        started = [r for r in await records(harness, exec_id) if r.kind == execution.STARTED]
        for row in started:
            began = row.created_at.replace(tzinfo=UTC)
            allowed = datetime.fromisoformat(row.payload["deadline"]) - began
            assert allowed.total_seconds() <= 10 * 60 * 2 + execution.GRACE_SECONDS, allowed
        state = (await client.get(f"{root}/execution")).json()["data"]
        assert [r["status"] for r in state["runs"]] == ["done", "done"], state["runs"]
        # the next step waits in its turn: the assistant is not asked until the researcher says
        assert state["asked"] == []
        assert (await ready())[-1].startswith("execution:ask:developed:")


@pytest.mark.live
@pytest.mark.skipif(not os.environ.get("LOGOS_LIVE_EXECUTION"), reason="LOGOS_LIVE_EXECUTION=1")
@pytest.mark.usefixtures("docker_sandbox")
@pytest.mark.parametrize("name", ["bank", "bcw", *ANSWERS])
async def test_a_bench_table_goes_from_design_to_package_with_the_right_answer(
    harness: Harness, name: str, tmp_path: Path, monkeypatch
):
    known = ANSWERS.get(name)
    if known:
        content, *named, before = _planted(name)
        monkeypatch.setitem(TABLES, name, lambda: (content, *named))
        monkeypatch.setitem(UNITS, name, UNITS[known["table"]])
    trace: dict = {"case": name, "seed": SEED}
    async with harness.client() as client:
        s = await study(harness, client)
        data_ws = await _data(harness, client, s, name)
        design_ws = await workspace(client, s, kind="design", name="Design")
        _, outcome, _ = TABLES[name]()
        question, decisions = _asked(name, outcome)
        made = await _design(client, s, design_ws, data_ws, external=question)
        assert made.status_code == 201, made.text
        url = f"{_base(s, design_ws)}/{made.json()['data']['id']}"
        view = (await client.get(url)).json()["data"]
        put = await client.put(f"{url}/decisions",
                               json={"decisions": decisions, "base_seq": view["base_seq"]},
                               headers=s.headers)  # fmt: skip
        assert put.status_code == 200, put.text
        seq = put.json()["data"]["base_seq"]
        if question["question_type"] == "compare_methods":
            dev = await client.put(
                f"{url}/deviations",
                json={"deviations": FAST, "base_seq": seq}, headers=s.headers,
            )  # fmt: skip
            assert dev.status_code == 200, dev.text
        started = await client.post(f"{url}/dry-run", headers=s.headers)
        assert started.status_code == 202, started.text
        await design_jobs(harness.app.state).settle()
        view = (await client.get(url)).json()["data"]
        tried = view["protocol"]["dry_run"]
        assert tried["status"] == "passed", json.dumps(tried["problems"])[:1500]
        assert view["protocol"]["ceiling"]["basis"] == "sealed_part", view["protocol"]["ceiling"]
        # the models of the environment from here on, not the harness's scripted one
        harness.app.state.workspace_models = None
        view = await _designed(harness, client, s, design_ws, url, trace)

        handed = await client.post(
            f"{s.base}/{design_ws['id']}/design/families/{view['id']}/hand-on", headers=s.headers
        )
        assert handed.status_code == 201, handed.text
        runs = (await client.get(f"{s.base}/{design_ws['id']}/runs")).json()["data"]
        run = next(r for r in runs if r["status"] == "running")
        await client.post(f"{s.base}/{design_ws['id']}/runs/{run['id']}/finish",
                          json={"status": "completed"}, headers=s.headers)  # fmt: skip
        harness.app.state.workspace_toolkits = {"execution": execution_toolkit}
        exec_ws = await workspace(client, s, kind="execution", name="Execution")
        projects = s.base[: -len("/workspaces")]
        link = (await client.post(
            f"{projects}/links",
            json={"source_workspace_id": design_ws["id"], "target_workspace_id": exec_ws["id"],
                  "run_id": run["id"], "message": "Run the locked design"}, headers=s.headers,
        )).json()["data"]  # fmt: skip
        await client.post(
            f"{projects}/links/{link['id']}/decision",
            json={"version": 1, "decision": "approve"},
            headers=s.headers,
        )
        accepted = await client.post(f"{projects}/links/{link['id']}/response",
                                     json={"accept": True}, headers=s.headers)  # fmt: skip
        assert accepted.status_code == 200, accepted.text

        base = f"{s.base}/{exec_ws['id']}/execution"
        # the Workspace goes on by itself; only the researcher's own steps are taken here
        await _quiet(harness)
        opened = await client.post(
            f"{base}/seal", json={"reason": "The plan ran on the development rows; confirm it."},
            headers=s.headers,
        )  # fmt: skip
        assert opened.status_code == 200, opened.text
        await _quiet(harness)
        state = (await client.get(base)).json()["data"]
        OUT.mkdir(parents=True, exist_ok=True)
        # what the assistant did and said, in order, for a reader to judge: kept before the
        # checks, so a failed run leaves its record
        walked = [{"seq": r.seq, "kind": r.kind, "by": r.actor_kind, "payload": r.payload}
                  for r in await records(harness, exec_ws["id"])]  # fmt: skip
        (OUT / f"agent-{name}-{SEED}.json").write_text(
            json.dumps(walked, indent=2, default=str), encoding="utf-8"
        )
        (OUT / f"state-{name}-{SEED}.json").write_text(
            json.dumps(state, indent=2, default=str), encoding="utf-8"
        )
        for r in state["runs"]:
            assert r["status"] == "done" and r["failure"] is None, r
            assert r["check"]["status"] == "passed", r["check"]
        readings = state["reading"]["readings"]
        sealed = [r for r in readings if r["part"] == "sealed"]
        # a confirmation, unless too few whole units were sealed: then a lead that says so
        few = [few_units(r["units"], 0.05) if r["units"] else None for r in sealed]
        assert sealed and all(
            r["level"] == "confirmation"
            if why is None
            else r["level"] == "exploration" and why in r["reasons"]
            for r, why in zip(sealed, few, strict=True)
        ), [  # fmt: skip
            (r["item"], r["level"], r.get("reasons")) for r in sealed
        ]
        models = question["question_type"] == "compare_methods"
        if models:
            forks = state["reading"]["forks"]
            recheck = [f for f in forks if f["fork"] == "unseen_seeds_recheck"]
            assert recheck and all(f["decision"] for f in recheck), forks
        assert [a["moment"] for a in state["asked"]][:2] == ["developed", "read"], state["asked"]
        assert any(a["result"] for a in state["analyses"]), state["analyses"]
        assert state["drafts"], "the assistant drafted no conclusion"
        assert state["reviews"] and state["reviews"][0]["state"] == "done", state["reviews"]
        await client.post(
            f"{base}/conclusions",
            json={"member": readings[0]["member"],
                  "text": " ".join(
                      f"{r['item']}: {r['decision']['text']}, {r['decision']['estimate']:.4f} "
                      f"[{r['decision']['interval'][0]:.4f}, {r['decision']['interval'][1]:.4f}]."
                      for r in sealed)},
            headers=s.headers,
        )  # fmt: skip
        await _quiet(harness)
        packed = await client.post(f"{base}/package", json={"title": question["text"]},
                                   headers=s.headers)  # fmt: skip
        assert packed.status_code == 201, packed.text
        got = await client.get(f"{base}/package.zip")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"execution-{name}-{SEED}.zip").write_bytes(got.content)
        archive = zipfile.ZipFile(io.BytesIO(got.content))
        names = archive.namelist()
        assert not any(n.endswith(".parquet") for n in names)
        assert any(n.endswith("seal.json") for n in names)
        assert any(n.endswith("code/platform/harness.py") for n in names)
        methods = {
            n.rsplit("-", 1)[1][:-5]: {i["evidence"]["method"]
                                       for i in json.loads(archive.read(n))["items"]}
            for n in names if "results/" in n
        }  # fmt: skip
        # rows in order are read over a few origins, whose spread decides nothing
        lead = {"bank": "corrected_resampled_t", "bcw": "spread"}[(known or {}).get("table", name)]
        if models:
            assert methods == {"sealed": {"paired_bootstrap"}, "development": {lead}}, methods
        # run again from the clean table, in the image the platform ran it in
        package = await _unpacked(harness, exec_ws, archive, tmp_path)
        again = subprocess.run(
            ["docker", "run", "--rm", "--network", "none", "--user", "root",
             "-v", f"{tmp_path}:/p", "-w", "/p/research-package", sandbox_image(),
             "python3", "rerun.py", "/p/clean.parquet"],
            capture_output=True, text=True,
        )  # fmt: skip
        assert package.is_dir() and again.returncode == 0, again.stdout + again.stderr
        # no row of the table left in the package: an id or a full row of the uploaded file
        body = b"".join(archive.read(n) for n in names)
        content, _, _ = TABLES[name]()
        for line in content.splitlines()[1:200:37]:
            assert line not in body
        if known:
            splits = json.loads(archive.read("research-package/splits.json"))
            truth = _true_difference(name, before, splits)
            trace["answer"] = [
                {"item": r["item"], "conclusion": r["decision"]["conclusion"],
                 "right": r["decision"]["conclusion"] in known["accept"],
                 "estimate": r["decision"]["estimate"], "interval": r["decision"]["interval"],
                 "truth": truth}
                for r in sealed
            ]  # fmt: skip
        events = [r.kind for r in await records(harness, exec_ws["id"])]
        (OUT / f"execution-{name}-{SEED}.json").write_text(
            json.dumps(
                {
                    "state": state,
                    "readings": readings,
                    "events": events,
                    "trace": trace,
                },
                indent=2,
            ),  # fmt: skip
            encoding="utf-8",
        )
        await _quiet(harness)
        assert not known or all(a["right"] for a in trace["answer"]), trace["answer"]
