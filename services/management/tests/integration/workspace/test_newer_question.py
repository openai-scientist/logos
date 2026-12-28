"""A question corrected after Design accepted it: the plan stays valid on the version it accepted,
says that a newer one exists, and goes on with it once the researcher accepts it."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from agents.testing import assistant_message, function_call
from logos_agent import Role
from logos_design.critique import NEWER, OPEN_AGAIN
from logos_design.model import Protocol
from logos_question.handoff import document_hash

from management.workspace import links, objects
from management.workspace.data.jobs import jobs_of
from management.workspace.design import initiative, prepare
from management.workspace.design.run import design_jobs
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes
from management.workspace.turns import WorkspaceContext
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, hand_on, records, settle
from tests.integration.workspace.test_execution_workspace import _lock
from tests.integration.workspace.test_workspace_design_agent import _approve as _approve_call
from tests.integration.workspace.test_workspace_design_agent import _say
from tests.integration.workspace.test_workspace_runs import (
    _critic,
    _designed_from_handoff,
    _publish_new_revision,
    _start,
    _transfer,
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
    made = await _designed_from_handoff(harness, client)
    await settle(harness)
    made.url = f"{made.s.base}/{made.design['id']}/design/designs/{made.linked_plan['id']}"
    made.source = UUID(made.question_url.split("/")[-2])
    made.user = UUID(made.s.session["user"]["id"])

    async def view() -> dict:
        return (await client.get(made.url)).json()["data"]

    async def decide(**changes) -> dict:
        now = await view()
        answer = await client.put(
            f"{made.url}/decisions", headers=made.s.headers,
            json={"decisions": {**now["decisions"], **changes}, "base_seq": now["base_seq"]},
        )  # fmt: skip
        assert answer.status_code == 200, answer.text
        return answer.json()["data"]

    made.view = view
    await decide(primary_metric="mean_difference", sesoi=100, level="exploration",
                 population="Bank clients")  # fmt: skip
    return made


async def _quiet(harness: Harness) -> None:
    """Nothing runs beside: the jobs of a plan share the one connection these records go through."""
    jobs, rehearsals = jobs_of(harness.app.state), design_jobs(harness.app.state)
    await settle(harness)
    while jobs.tasks or rehearsals.tasks:  # one that ends may start a turn, and that another
        await jobs.settle()
        await rehearsals.settle()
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


async def _create(harness: Harness, made, hypothesis_id: str) -> dict:
    """What the assistant's call for a plan of ``hypothesis_id`` gives."""
    context = WorkspaceContext(
        app_state=harness.app.state, workspace_id=UUID(made.design["id"]),
        study_id=UUID(made.s.project["id"]), kind="design", user_id=made.user, role="assistant",
        model="test",
    )  # fmt: skip
    create = next(x.fn for x in prepare.toolkit(context) if x.name == "design_create")
    contrast = made.fields["hypotheses"][0]["contrast"]
    return (await create(
        title="Age by city", question_type="compare_groups", claim="exploratory",
        hypothesis_id=hypothesis_id, contrast=prepare.Compared(**contrast),
    )).data  # fmt: skip


async def _submitted(harness: Harness, made, view: dict) -> None:
    async with study_writes(harness.app.state, UUID(made.design["id"])) as db:
        await objects.create_object(
            db, await db.get(Workspace, UUID(made.design["id"])), object_kind="design.protocol",
            object_id=view["id"], status="proposed", actor_kind="user", actor_user_id=made.user,
            data={"protocol": view["protocol"], "warnings": []},
        )  # fmt: skip


def _words(main, question):
    main["statement"] = "Income is not the same in every city."


def _outcome(main, question):
    main["columns"] = {**main["columns"], "measure": ["age"]}


async def test_a_plan_stays_valid_on_the_question_it_accepted_and_says_a_newer_one_exists(
    harness: Harness,
):
    async with harness.client() as client:
        made = await _plan(harness, client)
        await _hand_on_again(harness, made, _outcome)
        view = await made.view()
        (said,) = [x for x in view["limits"] if x.startswith(NEWER)]
        assert "What changed: outcome" in said and view["stale"]["question"] is True
        assert view["question"]["text"] == made.hypothesis["statement"]
        answer = (await client.post(f"{made.url}/submit", headers=made.s.headers)).json()
        assert answer["error"]["code"] == "DESIGN_BLOCKED", answer  # its own work, not the question


async def test_the_person_corrects_the_question_and_accepts_it_as_the_app_does(harness: Harness):
    """Edited, chosen, stated, reviewed, published, linked, approved and accepted by its routes."""
    async with harness.client() as client:
        made = await _plan(harness, client)
        s, plans, url = made.s, await _plans(harness, made), made.question_url
        s.model.extend([[assistant_message("Noted.")]] * 30)
        critic = _critic(reviews=2)
        harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else s.model
        run = await _start(client, s, {"id": str(made.source)}, title="Correct the outcome")
        await settle(harness)
        columns = {"group": ["city"], "measure": ["age"]}
        old = made.published["document"]["question"]["id"]
        edited = await client.patch(
            f"{url}/questions/{old}", headers=s.headers,
            json={"text": "Does age differ between cities?", "targets": columns},
        )  # fmt: skip
        assert edited.status_code == 201, edited.text
        question = edited.json()["data"]["id"]
        await made.send(f"{url}/questions/{question}/choose", {"reason": "The outcome was wrong"})
        await settle(harness)
        chosen = await client.get(f"{url}/handoff")
        assert chosen.status_code == 200, chosen.text
        question = chosen.json()["data"]["question"]["id"]
        for rival in (False, True):
            await made.send(f"{url}/hypotheses", {
                "question_id": question, "form": "effect", "prediction": "!= 0",
                "statement": "Age differs by city" + (" only through income." if rival else "."),
                "columns": columns, "chain": made.hypothesis["chain"],
                **({"rival": True, "rival_prediction": "no gap at one income"} if rival else {}),
            })  # fmt: skip
        handed = await hand_on(harness, client, s, str(made.source), run["id"])
        await settle(harness)
        assert [x for x in (await made.view())["limits"] if x.startswith(NEWER)]
        await _transfer(client, s, {"id": str(made.source)}, made.design, run)
        await settle(harness)
        after = await made.view()
        assert after["handoff"]["document_sha256"] == handed["document_sha256"]
        assert after["question"]["text"] == "Age differs by city."
        assert after["decisions"]["outcome"] == "age" and after["decisions"]["sesoi"] is None
        assert "sesoi" in {x["field"] for x in after["opened_again"]}
        assert await _plans(harness, made) == plans


def _reversed(main, question):
    main["statement"] = "Income is lower in Hanoi than in Hue."


def _no_difference(main, question):
    main["prediction"] = "≈ 0"


@pytest.mark.parametrize(
    ("change", "why"),
    [(_outcome, "outcome"), (_reversed, "wording"), (_no_difference, "direction")],
)
async def test_every_choice_opens_again_and_one_card_confirms_them_all(
    harness: Harness, change, why
):  # fmt: skip
    async with harness.client() as client:
        made = await _plan(harness, client)
        s, view, plans = made.s, await made.view(), await _plans(harness, made)
        written = await client.put(f"{made.url}/statement", headers=s.headers, json={
            "statement": "I will say which city earns more.",
            "base_seq": view["base_seq"]})  # fmt: skip
        before = written.json()["data"]
        handed = await _hand_on_again(harness, made, change)
        await _accept(harness, made, handed)
        after = await made.view()
        assert after["handoff"]["document_sha256"] == handed[1]
        assert await _plans(harness, made) == plans  # the same plan, not a second one
        opened = {x["field"]: x for x in after["opened_again"]}
        for field in ("sesoi", "primary_metric", "groups", "known_before", "outcome", "level"):
            assert opened[field]["was"] == before["decisions"][field]
        assert opened["sesoi"]["by"] == "the researcher"
        assert opened["outcome"]["by"] == "the platform"  # filled in from the question
        assert after["decisions"]["sesoi"] is None and after["decisions"]["groups"] is None
        told = [r.payload["summary"] for r in await records(harness, made.design["id"])
                if r.kind == "design.refreshed"]  # fmt: skip
        assert why in told[-1] and "Every choice is open again" in told[-1]
        (said,) = [x for x in after["limits"] if x.startswith(OPEN_AGAIN)]
        assert "100 (the researcher)" in told[-1] and OPEN_AGAIN in str(after["brief"])

        # the assistant proposes them in one call: nothing is closed before the person's word
        harness.app.state.workspace_toolkits = None
        session = await agent_session(client, s, made.design["id"])
        fields = {"sesoi": 100, "primary_metric": "mean_difference",
                  "groups": before["decisions"]["groups"],
                  "statement": "I will say how much the cities differ."}  # fmt: skip
        await _say(harness, client, s, made.design, session, function_call("design_decide", {
            "design_id": before["id"], "why_text": "It still fits.",
            "fields": [{"field": f, "value_json": json.dumps(v)} for f, v in fields.items()],
        }, call_id="again"))  # fmt: skip
        assert (await made.view())["opened_again"] == after["opened_again"]
        (asked,) = [r.payload for r in await records(harness, made.design["id"])
                    if r.kind == "approval.requested" and r.payload["call_id"] == "again"]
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
        assert done["statement"] == fields["statement"]


async def test_a_question_the_person_accepts_starts_the_assistant_after_a_last_wait(
    harness: Harness,
):
    async with harness.client() as client:
        made = await _plan(harness, client)
        async with study_writes(harness.app.state, UUID(made.design["id"])) as db:
            await append_record(
                db, UUID(made.design["id"]), kind="design.researcher_answered", actor_kind="user",
                actor_user_id=made.user, payload={"reads_as": "wait", "answer": "Not now."},
            )  # fmt: skip
        await _accept(harness, made, await _hand_on_again(harness, made, _outcome))
        rows = await records(harness, made.design["id"])
        moved = next(i for i, r in enumerate(rows) if r.kind == "design.refreshed")
        assert [r for r in rows[moved:] if r.kind == initiative.ASKED]
        told = str([r.payload for r in rows[moved + 1 :]])
        assert "Question package arrived" in told and "What changed: outcome" in told


async def test_a_submitted_second_draft_is_not_closed_by_a_newer_question(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        first = [r for r in await records(harness, made.design["id"])
                 if r.object_id == made.linked_plan["id"]]  # fmt: skip
        other = str(uuid4())
        async with study_writes(harness.app.state, UUID(made.design["id"])) as db:
            await append_record(
                db, UUID(made.design["id"]), kind=first[0].kind, payload=first[0].payload,
                actor_kind="user", actor_user_id=made.user, object_id=other,
                object_kind="design.protocol", version=1, status="draft",
            )  # fmt: skip
            (*_, chosen) = [r for r in first if r.kind == "design.decided"]
            await append_record(
                db, UUID(made.design["id"]), kind="design.decided", object_id=other,
                object_kind="design.protocol", actor_kind="user", actor_user_id=made.user,
                payload=chosen.payload,
            )  # fmt: skip
        url = made.url.replace(made.linked_plan["id"], other)
        await _submitted(harness, made, (await client.get(url)).json()["data"])
        handed = await _hand_on_again(harness, made, _outcome)
        await _accept(harness, made, handed)
        waits = (await client.get(url)).json()["data"]
        assert waits["status"] == "proposed"
        assert not [x for x in waits["limits"] if "Closed" in x]
        back = await client.post(f"{url}/return", headers=made.s.headers,
                                 json={"reason": "Take the newer one", "version": 2})  # fmt: skip
        assert back.status_code == 200, back.text
        for view in (back.json()["data"], await made.view()):
            assert view["handoff"]["document_sha256"] == handed[1]


async def test_a_question_on_a_new_data_version_takes_its_plan_there(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        before = await made.view()
        await _publish_new_revision(harness, client, made.s, made.data_ws)
        await settle(harness)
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


async def test_a_submitted_plan_says_it_to_the_manager_and_moves_once_returned(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        now = await made.view()
        await _submitted(harness, made, now)
        handed = await _hand_on_again(harness, made, _outcome)
        await _accept(harness, made, handed)
        waits = await made.view()
        assert waits["status"] == "proposed" and waits["data"]["outcome"] == "income"
        assert [x for x in waits["protocol"]["limits"] if x.startswith(NEWER)]
        assert NEWER in str(waits["brief"])
        # nor does the assistant start a second one meanwhile
        told = await _create(harness, made, handed[2])
        assert told["already_exists"] == made.linked_plan["id"]
        returned = await client.post(f"{made.url}/return", headers=made.s.headers,
                                     json={"reason": "It moved", "version": 2})  # fmt: skip
        assert returned.status_code == 200, returned.text
        assert returned.json()["data"]["data"]["outcome"] == "age"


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

        async def run_already(db, project_id, data):  # its Execution opened the kept rows
            data = await real(db, project_id, data)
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


async def test_the_plans_of_one_question_move_together_or_not_at_all(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        main, rival = made.published["document"]["hypotheses"]
        other = (await _create(harness, made, rival["id"]))["created"]
        other_url = made.url.replace(made.linked_plan["id"], other)
        key = made.published["document_sha256"][:16]
        rule = await client.put(f"{made.url.rsplit('/designs/')[0]}/families/{key}",
                                json={"combine": "separate", "reason": "Two questions"},
                                headers=made.s.headers)  # fmt: skip
        assert rule.status_code == 200, rule.text
        second = (await client.get(other_url)).json()["data"]
        await _submitted(harness, made, second)
        handed = await _hand_on_again(harness, made, _outcome)
        await _accept(harness, made, handed)
        assert (await made.view())["data"]["outcome"] == "income"  # it waits for the other
        assert (await _create(harness, made, handed[2]))["already_exists"] == made.linked_plan["id"]
        back = await client.post(f"{other_url}/return", json={"reason": "It moved", "version": 2},
                                 headers=made.s.headers)  # fmt: skip
        assert back.status_code == 200, back.text
        for view in (await made.view(), back.json()["data"]):
            assert view["handoff"]["document_sha256"] == handed[1]
            opened = {x["field"]: x["was"] for x in view["opened_again"]}
            assert opened["family"] == "separate"


async def test_a_plan_no_longer_asked_is_closed_and_the_others_move(harness: Harness):
    async with harness.client() as client:
        made = await _plan(harness, client)
        _, rival = made.published["document"]["hypotheses"]
        other = (await _create(harness, made, rival["id"]))["created"]
        handed = await _hand_on_again(harness, made, _outcome, drop=rival["id"])
        await _accept(harness, made, handed)
        assert (await made.view())["handoff"]["document_sha256"] == handed[1]
        listed = await client.get(f"{made.url.rsplit('/', 1)[0]}", headers=made.s.headers)
        closed = {d["id"]: d["closed"] for d in listed.json()["data"]}
        assert closed[other] is True and closed[made.linked_plan["id"]] is False
        view = (await client.get(made.url.replace(made.linked_plan["id"], other))).json()["data"]
        assert [x for x in view["limits"] if "Closed: the newer question" in x]
        assert (await _create(harness, made, handed[2]))["already_exists"] == made.linked_plan["id"]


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
