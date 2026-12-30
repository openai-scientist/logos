"""One study by the platform's own links, Data to Question to Design to Execution to Writing, done
twice on the same data: with a paper and without one. What the four Workspaces hold is the same."""

from __future__ import annotations

import re
from uuid import UUID

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_agent import Role

from management.workspace.design.run import design_jobs
from management.workspace.execution import initiative
from management.workspace.execution import service as execution
from tests.helpers.harness import open_harness
from tests.integration.workspace.helpers import open_run, records
from tests.integration.workspace.test_execution_workspace import (
    _lock,
    _phases_alone,
    _quiet,
    _received,
)
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_runs import _designed_from_handoff
from tests.integration.workspace.test_writing_workspace import written_from

#: what differs between two runs of one study: ids, digests, times and how long each step took
_OWN = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b[0-9a-f]{12,64}\b|"
    r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:\d\d)?"
)
_TOOK = re.compile(r"(^|_)(seconds|ms)$")


def _facts(value, at: str = "") -> list[str]:
    """Each value with its place, what differs between two runs of one study left out."""
    if isinstance(value, dict):
        return sorted(x for k, v in value.items() if not _TOOK.search(k)
                      for x in _facts(v, f"{at}/{_OWN.sub('<own>', k)}"))  # fmt: skip
    if isinstance(value, list | tuple):
        return [x for i, v in enumerate(value) for x in _facts(v, f"{at}/{i}")]
    return [f"{at}: {_OWN.sub('<own>', str(value))}"]


async def _study(harness, client, *, paper: bool) -> tuple[dict, dict | None]:
    harness.app.state.workspace_sandbox = lambda: (LocalSandbox(), None)
    made = await _designed_from_handoff(harness, client)
    s, user = made.s, made.s.session["user"]["id"]
    await open_run(client, s, made.design["id"])  # the design is locked and handed on in one

    async def send(method, url, body=None):
        done = await client.request(method, url, json=body, headers=s.headers)
        assert done.is_success, f"{url}: {done.text}"
        return done.json()["data"]

    await _quiet(harness)
    plan = made.linked_plan
    url = f"{s.base}/{made.design['id']}/design/designs/{plan['id']}"
    view = await send("GET", url)
    await send("PUT", f"{url}/decisions", {
        "decisions": {**view["decisions"], "primary_metric": "mean_difference",
                      "sesoi": 100, "level": "exploration", "population": "Bank clients"},
        "base_seq": view["base_seq"]})  # fmt: skip
    await send("POST", f"{url}/dry-run")
    await design_jobs(harness.app.state).settle()
    view = await send("GET", url)
    await _lock(harness, made.design, view, user)
    key = (view.get("family") or {}).get("key") or plan["id"]
    root = await _received(harness, client, s, made.design, key)
    await execution.settle()
    base = f"{root}/execution"
    await send("POST", f"{base}/runs", {"part": "development"})
    await execution.settle()
    await send("POST", f"{base}/read")
    member = (await send("GET", base))["family"]["members"][0]["member"]
    await send("POST", f"{base}/conclusions", {"member": member, "text": "My own words."})
    reviewer = ScriptedModel([[function_call("review_read", {}, call_id="r1")],
                              [assistant_message("Nothing to say.")]])  # fmt: skip
    reviewer.model = "independent-reviewer"
    harness.app.state.workspace_models = lambda role: reviewer if role == Role.CRITIC else s.model
    await send("POST", f"{base}/package", {"title": "Regional income"})
    await execution.settle()
    (run,) = [r for r in await send("GET", f"{root}/runs") if r["status"] == "running"]
    await send("POST", f"{root}/runs/{run['id']}/finish", {"status": "completed"})
    await execution.settle()
    # a project opens with an empty Workspace of each kind: the ones worked in were made after
    four = list({w["kind"]: w for w in await send("GET", s.base)}.values())
    view = None
    if paper:
        view, _ = await written_from(harness, client, s, {"id": root.rsplit("/", 1)[1]}, run)
        assert view["paper"], view["failed"]
    held = {"contents": await send("GET", f"{base}/package/contents"),
            "state": await send("GET", base)}  # fmt: skip
    for w in four:
        rows = await records(harness, UUID(w["id"]))
        # a link asked for is written in the Workspace it leaves from: the one to Writing is new
        new = {r.object_id for r in rows if paper and r.object_kind == "link.request"
               and w["kind"] == "execution"}  # fmt: skip
        assert len(new) == (paper and w["kind"] == "execution")
        rows = [r for r in rows if r.object_id not in new]
        held[w["kind"]] = {
            "records": [(r.kind, r.object_kind, r.status, r.actor_kind) for r in rows],
            "phases": await send("GET", f"{s.base}/{w['id']}/phases"),
        }
    return held, view


@pytest.mark.slow
async def test_a_study_is_the_same_with_a_paper_and_without_one(tmp_path, monkeypatch):
    # every step is asked for by hand: what Design and Execution do by themselves has its own tests
    monkeypatch.setattr(initiative, "_step", _phases_alone)
    monkeypatch.setattr(
        "management.workspace.design.initiative._schedule", lambda *_args, **_kw: None
    )
    held = {}
    for paper in (True, False):
        async with open_harness(tmp_path / str(paper)) as harness, harness.client() as client:
            held[paper], view = await _study(harness, client, paper=paper)
            if paper:  # the question and the paper it kept travelled by the links alone
                (h,) = [h for h in held[paper]["contents"]["question"]["hypotheses"]
                        if h["statement"] == "Income differs by city."]  # fmt: skip
                assert h and view["paper"]["cards"][0]["hypothesis"]
    assert {"data", "question", "design", "execution"} <= set(held[True])
    for part in held[False]:
        assert _facts(held[True][part]) == _facts(held[False][part]), part
