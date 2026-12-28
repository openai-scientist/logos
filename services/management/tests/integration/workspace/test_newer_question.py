"""A question corrected after Design accepted it: the plan stays valid on the version it accepted,
says that a newer one exists, and goes on with it once the researcher accepts it."""

from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from agents.testing import ScriptedModel, function_call
from logos_design.critique import NEWER, OPEN_AGAIN
from logos_design.model import Protocol
from logos_question.handoff import document_hash

from management.workspace import links
from management.workspace.data.jobs import jobs_of
from management.workspace.design import initiative
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes, work_of
from tests.helpers.harness import Harness
from tests.helpers.identity import mutation_headers
from tests.integration.workspace.helpers import (
    agent_session,
    data_toolkit,
    records,
    settle,
)
from tests.integration.workspace.test_execution_workspace import _lock
from tests.integration.workspace.test_workspace_design_agent import _approve as _approve_call
from tests.integration.workspace.test_workspace_design_agent import _say
from tests.integration.workspace.test_workspace_runs import (
    _designed_from_handoff,
    _publish_new_revision,
)


async def _committed(db, workspace_id, kind: str, data: dict) -> str:
    object_id = str(uuid4())
    await append_record(
        db, workspace_id, kind="object.committed", payload={"summary": "", "data": data},
        actor_kind="user", actor_user_id=None, object_id=object_id, object_kind=kind, version=1,
        status="committed",
    )  # fmt: skip
    return object_id


async def _plan(harness: Harness, client) -> SimpleNamespace:
    """A plan made from an accepted question, decided and at rest: built once for the whole file."""
    harness.app.state.workspace_sandbox = lambda: None  # a rehearsal is not what is tested here

    async def build() -> dict:
        made = await _designed_from_handoff(harness, client)
        await _quiet(harness)
        url = f"{made.s.base}/{made.design['id']}/design/designs/{made.linked_plan['id']}"
        now = (await client.get(url)).json()["data"]
        chosen = {"primary_metric": "mean_difference", "sesoi": 100, "level": "exploration",
                  "population": "Bank clients"}  # fmt: skip
        answer = await client.put(
            f"{url}/decisions", headers=made.s.headers,
            json={"decisions": {**now["decisions"], **chosen}, "base_seq": now["base_seq"]},
        )  # fmt: skip
        assert answer.status_code == 200, answer.text
        await _quiet(harness)
        kept = ("data_ws", "design", "question_url", "hypothesis", "published", "accepted",
                "fields", "linked_plan")  # fmt: skip
        return {"url": url, "session": made.s.session, "project": made.s.project,
                "base": made.s.base, **{k: getattr(made, k) for k in kept}}  # fmt: skip

    made = SimpleNamespace(**await harness.remembered(client, ("plan_of_a_question",), build))
    made.s = SimpleNamespace(
        session=made.session, project=made.project, base=made.base, model=ScriptedModel([]),
        headers=mutation_headers(made.session["csrf_token"]),
    )  # fmt: skip
    harness.app.state.workspace_models = lambda role: made.s.model
    harness.app.state.workspace_toolkits = {"data": data_toolkit([])}
    made.source = UUID(made.question_url.split("/")[-2])
    made.user = UUID(made.session["user"]["id"])

    async def view() -> dict:
        return (await client.get(made.url)).json()["data"]

    made.view = view
    return made


async def _quiet(harness: Harness) -> None:
    """Nothing runs beside: SQLite has no row lock, so what a plan or a publication starts by
    itself would write the same record, or the same link of the audit chain, as the test."""
    jobs = jobs_of(harness.app.state)
    await settle(harness)
    # one that ends may start a turn, and that another
    while beside := [*jobs.tasks.values(), *(
        t for t in asyncio.all_tasks() if t.get_name().startswith(work_of(""))
    )]:  # fmt: skip
        await asyncio.gather(*beside, return_exceptions=True)
        await settle(harness)


async def _hand_on_again(harness: Harness, made, change, drop: str = "", **pins) -> tuple:
    """The question published again with ``change`` made to its main hypothesis and its question."""
    await _quiet(harness)
    document = copy.deepcopy(made.published["document"])
    main = document["hypotheses"][0]
    before = main["id"]
    change(main, document["question"])
    document["hypotheses"] = [h for h in document["hypotheses"] if h["id"] != drop]
    main["id"] = f"hypothesis-{uuid4().hex[:16]}"
    snapshot = {**made.published, **pins, "id": "", "document": document,
                "document_sha256": document_hash(document)}  # fmt: skip
    async with study_writes(harness.app.state, made.source) as db:
        await _committed(db, made.source, "question.hypothesis",
                         {"id": main["id"], "based_on": [before]})  # fmt: skip
        object_id = await _committed(db, made.source, "question.handed", snapshot)
    return object_id, snapshot["document_sha256"], main["id"]


async def _accept(harness: Harness, made, handed: tuple) -> None:
    object_id, sha256, _ = handed
    await _quiet(harness)
    item = {"object_id": object_id, "version": 1, "kind": "question.handed"}
    data = {k: v for k, v in made.accepted.items()
            if k not in ("id", "version", "status", "status_text")}  # fmt: skip
    data |= {"items": [{**item, "preview": {"document_sha256": sha256}}],
             "decision": {**data["decision"], "approved_items": [item]}}  # fmt: skip
    design = UUID(made.design["id"])
    async with study_writes(harness.app.state, made.source) as db:
        source = await db.get(Workspace, made.source)
        await links._write(db, source, design, str(uuid4()), 1, links.ACCEPTED, data,
                           actor_user_id=made.user, summary="Accepted.")  # fmt: skip
    initiative.received(harness.app.state, design, made.user)
    await settle(harness)


async def _plans(harness: Harness, made) -> set[str]:
    return {r.object_id for r in await records(harness, made.design["id"])
            if r.object_kind == "design.protocol"}  # fmt: skip


async def _pin(harness: Harness, made) -> dict:
    """The data version Data handed on last, as a question pins it."""
    (*_, row) = [r for r in await records(harness, made.data_ws["id"])
                 if r.object_kind == "data.handoff" and r.kind == "object.committed"]  # fmt: skip
    return {"workspace_id": made.data_ws["id"], "object_id": row.object_id,
            "version": row.version, "product_sha256": row.payload["product"]["sha256"]}  # fmt: skip


def _words(main, question):
    main["statement"] = "Income is not the same in every city."


def _outcome(main, question):
    main["columns"] = {**main["columns"], "measure": ["age"]}


def _reversed(main, question):
    main["statement"] = "Income is lower in Hanoi than in Hue."


async def test_every_choice_opens_again_and_one_card_confirms_them_all(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        s, view, plans = made.s, await made.view(), await _plans(harness, made)
        written = await client.put(f"{made.url}/statement", headers=s.headers, json={
            "statement": "I will say which city earns more.",
            "base_seq": view["base_seq"]})  # fmt: skip
        before = written.json()["data"]
        async with study_writes(harness.app.state, UUID(made.design["id"])) as db:
            await append_record(
                db, UUID(made.design["id"]), kind="design.researcher_answered", actor_kind="user",
                actor_user_id=made.user, payload={"reads_as": "wait", "answer": "Not now."},
            )  # fmt: skip
        handed = await _hand_on_again(harness, made, _reversed)
        await _accept(harness, made, handed)
        after = await made.view()
        # a question the person accepts starts the assistant, after a last wait too
        rows = await records(harness, made.design["id"])
        moved = next(i for i, r in enumerate(rows) if r.kind == "design.refreshed")
        assert [r for r in rows[moved:] if r.kind == initiative.ASKED]
        heard = str([r.payload for r in rows[moved + 1 :]])
        assert "Question package arrived" in heard and "What changed: wording" in heard
        assert after["handoff"]["document_sha256"] == handed[1]
        assert await _plans(harness, made) == plans  # the same plan, not a second one
        # what is compared, in the newer question's words: no tool could replace a placeholder
        compared = after["question"]["hypothesis"]["contrast"]["text"]
        assert compared == after["question"]["text"]
        opened = {x["field"]: x for x in after["opened_again"]}
        for field in ("sesoi", "primary_metric", "groups", "known_before", "outcome", "level"):
            assert opened[field]["was"] == before["decisions"][field]
        assert opened["sesoi"]["by"] == "the researcher"
        assert opened["outcome"]["by"] == "the platform"  # filled in from the question
        assert after["decisions"]["sesoi"] is None and after["decisions"]["groups"] is None
        told = [r.payload["summary"] for r in rows if r.kind == "design.refreshed"]
        assert "wording" in told[-1] and "Every choice is open again" in told[-1]
        (said,) = [x for x in after["limits"] if x.startswith(OPEN_AGAIN)]
        assert "100 (the researcher)" in told[-1] and OPEN_AGAIN in str(after["brief"])

        # the assistant proposes them in one call: nothing is closed before the person's word
        harness.app.state.workspace_toolkits = None
        session = await agent_session(client, s, made.design["id"])
        # the size and the groups, which it does not name again, are not emptied
        fields = {"primary_metric": "mean_difference",
                  "statement": "I will say how much the cities differ."}  # fmt: skip
        await _say(harness, client, s, made.design, session, function_call("design_decide", {
            "design_id": before["id"], "why_text": "It still fits.",
            "fields": [{"field": f, "value_json": json.dumps(v)} for f, v in fields.items()],
        }, call_id="again"))  # fmt: skip
        assert (await made.view())["opened_again"] == after["opened_again"]
        (asked,) = [
            r.payload
            for r in await records(harness, made.design["id"])
            if r.kind == "approval.requested" and r.payload["call_id"] == "again"
        ]
        card = asked["preview"]["card"]
        assert card["title"].startswith("The question changed")
        assert len(card["changes"]) == len(opened)
        (words,) = [c for c in card["changes"] if c["to"] == fields["statement"]]
        assert words["from"] == "I will say which city earns more. (the researcher)"
        size = next(c for c in card["changes"] if c["from"].startswith("100"))
        assert size["from"] == "100 (the researcher)" and size["to"] == "100"
        await _approve_call(harness, client, s, made.design, session, "again")
        done = await made.view()
        assert done["opened_again"] == [] and done["decisions"]["sesoi"] == 100
        assert done["decisions"]["groups"] == before["decisions"]["groups"]
        assert done["statement"] == fields["statement"]


async def test_a_question_on_a_new_data_version_takes_its_plan_there(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        before = await made.view()
        await _publish_new_revision(harness, client, made.s, made.data_ws)
        pin = await _pin(harness, made)
        handed = await _hand_on_again(harness, made, _words, data_handoff=pin)
        said = [x for x in (await made.view())["limits"] if x.startswith(NEWER)]
        assert "data version" in said[0]
        await _accept(harness, made, handed)
        after = await made.view()
        assert after["data"]["clean_version_id"] != before["data"]["clean_version_id"]
        assert after["handoff"]["data"]["version"] == pin["version"]
        assert after["opened_again"]
        assert after["stale"] == {"question": False, "data": False}


async def test_a_locked_plan_stays_and_its_next_version_goes_on_with_the_rows_still_opened(
    harness: Harness, monkeypatch: pytest.MonkeyPatch,
):  # fmt: skip
    from management.workspace.design import facts
    from management.workspace.execution import service as execution

    async with harness.client() as client:
        made = await _plan(harness, client)
        now = await made.view()
        await _lock(harness, made.design, now, str(made.user))
        family = execution.Family(
            object_id="f", version=1, source_workspace_id=made.design["id"], key="f",
            combine=None, data={}, protocols={"d": Protocol.model_validate(now["protocol"])},
            members=[{"design_id": "d", "member": "H1", "version": 1}],
        )  # fmt: skip

        async def ours(*_):
            return family

        monkeypatch.setattr(execution, "family_of", ours)
        handed = await _hand_on_again(harness, made, _outcome)
        async with study_reads(harness.app.state, UUID(made.design["id"])) as db:
            home = await db.get(Workspace, UUID(made.design["id"]))
            state = await execution.state_of(db, home)
        # the report of the plan that ran says it
        assert [x for x in execution.work(state).limits if x["text"].startswith(NEWER)]
        real = facts.with_current_exposure

        async def run_already(*args):  # its Execution opened the kept rows
            data = await real(*args)
            spent = data.sealed and data.sealed.model_copy(update={"spent": True})
            return data.model_copy(update={"sealed": spent})

        monkeypatch.setattr(facts, "with_current_exposure", run_already)
        plans = await _plans(harness, made)
        await _accept(harness, made, handed)
        after = await made.view()
        assert [v["status"] for v in after["versions"]] == ["draft", "committed", "draft"]
        assert after["data"]["outcome"] == "age" and after["data"]["sealed_spent"] is True
        assert await _plans(harness, made) == plans
        rows = await records(harness, made.design["id"])
        (locked,) = [r for r in rows if r.status == "committed" and r.kind == "object.committed"
                     and r.object_id == made.linked_plan["id"]]  # fmt: skip
        assert locked.payload["data"]["protocol"] == now["protocol"]


async def test_a_withdrawn_question_still_stops_the_plan_and_says_how_to_go_on(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        async with study_writes(harness.app.state, made.source) as db:
            await _committed(db, made.source, "question.decision", {
                "stop": "hypothesis_withdrawn", "subject": made.hypothesis["id"],
                "reason": "it repeats another",
            })  # fmt: skip
        answer = (await client.post(f"{made.url}/submit", headers=made.s.headers)).json()
        assert answer["error"]["code"] == "QUESTION_WITHDRAWN", answer
        assert "it repeats another" in answer["message"] and "accept its link" in answer["message"]
