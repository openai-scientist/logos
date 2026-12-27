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
import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role
from logos_design.lifecycle import lock_hash
from logos_design.model import Protocol

from management.workspace import objects, phases
from management.workspace.data import service as data_service
from management.workspace.design.run import design_jobs
from management.workspace.design.service import KIND
from management.workspace.execution import initiative
from management.workspace.execution import service as execution
from management.workspace.execution.tools import execution_toolkit
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.run_scope import requested_run, selected_run_id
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


async def _lock(harness: Harness, design_ws: dict, view: dict, user_id) -> None:
    """The Project Manager's lock, as ``approve_design`` writes it: the Protocol the researcher
    submitted, committed with its hash. (Submission and approval are tested with the Design
    Workspace.)"""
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


async def _phases_alone(app_state, workspace_id, user_id) -> None:
    """The platform moves the phases as the record holds, and starts no work."""
    workspace, state, _ = await initiative._state(app_state, workspace_id)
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

        run = await _design_run(client, s, design_ws)
        await _finish(client, s, design_ws, run)
        exec_ws = await workspace(client, s, kind="execution", name="Execution")
        # here every step is asked for by hand; what the platform does by itself has its own
        # test below
        monkeypatch.setattr(initiative, "_step", _phases_alone)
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
        stages: dict[str, list[str]] = {}

        class Told(dict):
            def __setitem__(self, job, stage):
                stages.setdefault(job, []).append(stage)
                super().__setitem__(job, stage)

        monkeypatch.setattr(execution, "_stages", Told())
        started = await client.post(f"{base}/runs", json={"part": "development"},
                                    headers=s.headers)  # fmt: skip
        assert started.status_code == 202, started.text
        assert len(started.json()["data"]["started"]) == 2  # the two designs, in parallel
        await execution.settle()
        # each says where it is while it works, and nothing of it is left once it ended
        assert set(stages) == {r["job_id"] for r in started.json()["data"]["started"]}
        assert all(x == ["rows", "sandbox", "harness", "scorer"] for x in stages.values()), stages
        assert not execution._stages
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
        # a result is kept by design, under no id of its own: the assistant can still show it, and
        # a number no run gave is still sent back
        from management.workspace import show

        def reason(number):
            return {"says": f"The gap is {number}", "source": "first result",
                    "ref": said["design"]}  # fmt: skip

        space = UUID(base.rsplit("/", 2)[-2])
        true = reason(round(said["decision"]["estimate"], 4))
        assert await show.evidence_problem(harness.app.state, space, true) is None
        assert await show.evidence_problem(harness.app.state, space, reason(77.123)) is not None
        assert kept["reading"] is None and kept["seal"] is None and not kept["conclusions"]
        # live: a newcomer kept the rows closed, as advised, and was refused what they had
        early = await client.post(f"{base}/package", json={"title": "First answer"},
                                  headers=s.headers)  # fmt: skip
        assert early.status_code == 201, early.text
        held = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/package.zip")).content))
        told = held.read("research-package/report.md").decode()
        assert "Not independently reviewed" in told
        assert told.index("not confirmed") < 200 and "Older clients seem to." in told
        after = (await client.get(base)).json()["data"]
        assert after["seal"] is None and after["reading"] is None and after["package"]["unopened"]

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

        # the plan that was tested on them says so itself: for it they were unseen
        own = await client.get(
            f"{_base(s, design_ws)}/{sealed[0]['design']}", params={"run_id": run["id"]}
        )
        assert own.status_code == 200, own.text
        assert own.json()["data"]["data"]["sealed_spent"] is True
        assert own.json()["data"]["data"]["sealed_opened_here"] is True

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
        assert later["data"]["sealed_spent"] and not later["data"]["sealed_opened_here"]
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
            print("ANSWER", member, a["answer"], a["causes"])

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
        # and it is in Data's own stream, for its assistant to answer
        sent = next(r for r in rows if r.kind == "request.sent")
        (data_ws,) = [r["id"] for r in sent.refs if r["kind"] == "workspace"]
        assert [r for r in await records(harness, data_ws) if r.object_kind == "data_request"]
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

        # H1 keeps the assistant's draft as it is, H2 is written by the researcher
        said = {"H1": view["drafts"]["H1"]["text"], "H2": "My reading of H2, in my own words."}
        for member in ("H1", "H2"):
            wrote = await client.post(
                f"{base}/conclusions",
                json={"member": member, "text": said[member]},
                headers=s.headers,
            )  # fmt: skip
            assert wrote.status_code == 201, wrote.text
        # an independent reviewer reads the work once before the package; its point is a limit
        reviewer = ScriptedModel([
            # it answers without reading: not a review, so the next package asks again
            [assistant_message("All good.")],
            [function_call("review_read", {}, call_id="rv")],
            [function_call("review_point", {"on": "H1", "short": "It rests on one extra check.",
                                            "text": "The draft leans on one fork.",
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
        # and each of those turns on the package that asked for it
        asked = [rows[r.causation_id].kind for r in rows.values()
                 if r.kind == "turn.started" and r.payload["role"] == "critic"]  # fmt: skip
        assert asked == ["execution.review_asked"] * 2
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
        assert "**H1** (the assistant's draft, accepted by the researcher unchanged): " in report
        assert "**H2** (the researcher's own words): " in report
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
        assert "fragile, as another locked analysis differs (Other explanation 1" in report
        # a reader with the clean table runs the package again and gets the same numbers
        assert "`python rerun.py <clean table>`" in report
        package = await _unpacked(harness, exec_ws, archive, tmp_path)
        with monkeypatch.context() as here:
            here.setattr(subprocess, "run", python_here.run)  # the scripts it starts, too
            again = python_here.run_script(["rerun.py", str(tmp_path / "clean.parquet")], package)
        assert again.returncode == 0, again.stdout + again.stderr
        assert again.stdout.count("the same numbers") == 4
        # a frozen number that is not what the data give is found, here in processes of their own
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
        assert [r["covers_current_work"] for r in stored["reviews"]] == [False] * 2 + [True]
        frozen = (await client.get(f"{base}/package/contents")).json()["data"]
        assert frozen["assembled"] is True and frozen["results"] == stored["results"]
        assert frozen["coverage"] == stored["coverage"] == draft["coverage"]

        phases = (await client.get(f"{s.base}/{exec_ws['id']}/phases")).json()["data"]
        by_key = {p["key"]: p for p in phases["phases"]}
        assert by_key["run"]["decision"] == "complete", by_key["run"]
        assert by_key["confirm"]["decision"] == "complete", by_key["confirm"]
        # nobody took the reviewer's point up: said, not blocking
        read = {e["key"]: e for e in by_key["read"]["exit"]}
        assert by_key["read"]["ready"] and by_key["read"]["decision"] == "open"
        assert {k for k, e in read.items() if not e["met"]} == {"answered"}, read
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
        importance = [t["importance"] for t in o["takeaways"]]
        assert importance == sorted(importance, reverse=True)
        assert all(a["rows"] or a["empty"] for a in o["analyses"])
        keys = {a["key"]: a for a in o["analyses"]}
        assert {"answers", "effect", "sealed", "coverage", "reviews", "promises"} <= set(keys)
        assert keys["sealed"]["rows"] and all(r["opened"] for r in keys["sealed"]["rows"])
        # the runs are read whatever the plan drew: the outcome of the rows each run used
        assert keys["groups"]["rows"] or keys["describe"]["rows"], keys["describe"]["empty"]
        assert not o["failed"], o["failed"]
        assert all(not a["empty"] or a["empty"].startswith(
                       ("not ", "no ", "nothing", "the ", "every"))
                   for a in o["analyses"])  # fmt: skip
        one = await client.get(f"{url}/analyses/effect")
        assert one.status_code == 200 and one.json()["data"]["rows"], one.text
        for f in o["take_away"]:
            got = await client.get(f"{url}/files/{f['name']}")
            assert got.status_code == 200 and got.content, (f["name"], got.text)
        await execution.settle()  # the step after the package ends in this test's loop


async def _received(harness, client, s, design_ws, key) -> str:
    """The locked family handed on, its link accepted and a Run started on it: the Execution
    Workspace's base route."""
    design_run = await _design_run(client, s, design_ws)
    hand = f"{s.base}/{design_ws['id']}/design/families/{key}/hand-on"
    handed = await client.post(hand, headers=s.headers)
    assert handed.status_code == 201, handed.text
    await _finish(client, s, design_ws, design_run)
    exec_ws = await workspace(client, s, kind="execution", name="Execution")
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


PREDICTIONS = """
p = folds(plan["configs"][0]["id"] if plan.get("configs") else "none")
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
            [function_call("review_point", {"on": "H1", "short": "The time is not named.",
                                            "text": "The draft leaves out the time.",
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
            [function_call("execution_study", {"part": "data"}, call_id="data")],
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "code": CURVE,
                            "purpose": "Does the outcome drift along the table?"},
                           call_id="curve")],
            # the runs' out-of-fold predictions are their result: reading them sees it
            [function_call("execution_analyse",
                           {"design": first, "part": "development", "code": PREDICTIONS,
                            "purpose": "How do the predictions fall?"}, call_id="seen")],
            [function_call("execution_overview", {}, call_id="overview")],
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
