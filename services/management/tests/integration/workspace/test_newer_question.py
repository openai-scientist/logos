"""A question corrected after Design accepted it: the plan stays valid on the version it accepted,
says that a newer one exists, and goes on with it once the researcher accepts it."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from logos_design.critique import NEWER, OPEN_AGAIN, STAYS
from logos_design.model import ColumnFact, Protocol
from logos_question.handoff import document_hash

from management.workspace import links
from management.workspace.design import facts, initiative, service
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.run_scope import requested_run, selected_run_id
from management.workspace.statements import state
from tests.helpers.harness import Harness
from tests.helpers.identity import mutation_headers
from tests.integration.workspace.helpers import (
    agent_session,
    data_toolkit,
    open_run,
    quiet,
    records,
    settle,
    workspace,
    writes_in_run,
)
from tests.integration.workspace.test_execution_workspace import _lock
from tests.integration.workspace.test_workspace_design_agent import _approve as _approve_call
from tests.integration.workspace.test_workspace_design_agent import _say
from tests.integration.workspace.test_workspace_runs import (
    _another_data_run,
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
        await open_run(client, made.s, made.design["id"])  # the plan and what comes to it
        await quiet(harness)
        url = f"{made.s.base}/{made.design['id']}/design/designs/{made.linked_plan['id']}"
        now = (await client.get(url)).json()["data"]
        chosen = {"primary_metric": "mean_difference", "sesoi": 100, "level": "exploration",
                  "population": "Bank clients"}  # fmt: skip
        answer = await client.put(
            f"{url}/decisions", headers=made.s.headers,
            json={"decisions": {**now["decisions"], **chosen}, "base_seq": now["base_seq"]},
        )  # fmt: skip
        assert answer.status_code == 200, answer.text
        await quiet(harness)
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


async def test_design_begins_when_its_run_does_if_the_question_came_before_one(harness: Harness):
    """Live run 0102-081802-a144: the question was accepted 0.3 seconds before the Run opened, and
    Design never began."""
    async with harness.client() as client:
        made = await _designed_from_handoff(harness, client)
        design, s = made.design["id"], made.s
        await quiet(harness)  # what the acceptance started has looked, and found no Run
        before = [r.kind for r in await records(harness, design)]
        started = await client.post(
            f"{s.base}/{design}/runs", json={"title": "Design"}, headers=s.headers
        )
        assert started.status_code == 201, started.text
        await quiet(harness)
        found = await records(harness, design)
    assert initiative.ASKED not in before
    assert next(r for r in found if r.kind == initiative.ASKED).payload["summary"] == (
        "Question package received."
    )
    assert "turn.started" in [r.kind for r in found]


async def _hand_on_again(harness: Harness, made, change, drop: str = "", **pins) -> tuple:
    """The question published again with ``change`` made to its main hypothesis and its question."""
    await quiet(harness)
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


async def _in_its_run(harness: Harness, workspace_id: str, call, user) -> None:
    """``call`` as a request of the open Run of the Workspace makes it."""
    at = UUID(workspace_id)
    async with harness.factory() as db:
        scope = requested_run.set((at, await selected_run_id(db, at)))
    call(harness.app.state, at, user)
    requested_run.reset(scope)


async def _accept(harness: Harness, made, handed: tuple) -> None:
    object_id, sha256, _ = handed
    await quiet(harness)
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
    await _in_its_run(harness, str(design), initiative.received, made.user)
    await settle(harness)


async def _plans(harness: Harness, made) -> set[str]:
    return {r.object_id for r in await records(harness, made.design["id"])
            if r.object_kind == "design.protocol"}  # fmt: skip


async def _corrected_data(harness: Harness, client, made) -> None:
    """The data published again, in a Run of their own."""
    runs_url = f"{made.s.base}/{made.data_ws['id']}/runs"
    before = (await client.get(runs_url)).json()["data"][0]
    before = (await client.get(f"{runs_url}/{before['id']}")).json()["data"]
    await _another_data_run(harness, client, made.s, made.data_ws, before)
    await _publish_new_revision(harness, client, made.s, made.data_ws)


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
        async with writes_in_run(harness, made.design["id"]) as db:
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
        await _corrected_data(harness, client, made)
        pin = await _pin(harness, made)
        handed = await _hand_on_again(harness, made, _words, data_handoff=pin)
        said = [x for x in (await made.view())["limits"] if x.startswith(NEWER)]
        assert "data version" in said[0]
        await _accept(harness, made, handed)
        after = await made.view()
        assert after["data"]["clean_version_id"] != before["data"]["clean_version_id"]
        assert after["handoff"]["data"]["version"] == pin["version"]
        assert after["opened_again"]
        assert after["stale"] == {"question": False, "data": False, "movable": False}


@pytest.mark.parametrize("said_since", [True, False])
async def test_a_corrected_table_keeps_a_late_column_out(harness: Harness, said_since: bool):
    """The plan read a column's time from the copy it was made with: one the person has said
    since comes after the outcome stayed free to use. One typed as late into the input, of which
    the project never heard, stays out too."""
    async with harness.client() as client:
        made = await _plan(harness, client)

        async def late() -> tuple:
            data = (await made.view())["data"]
            held = {c["name"]: c["measured_after_outcome"] for c in data["columns"]}
            assert held["age"] == held.get("age__a__b", held["age"])  # made from it
            return data["clean_version_id"], held["age"]

        source, design = UUID(made.data_ws["id"]), UUID(made.design["id"])
        async with writes_in_run(harness, str(design)) as db:
            plan = await service.design_of(db, design, made.linked_plan["id"], for_update=True)
            held = copy.deepcopy(plan.input)  # as it was said when the plan was made
            held["data"]["dictionary"].append({
                "name": "age", "meaning": "Age", "kind": "numeric", "role": "covariate",
                **({"measured": "before_time_zero", "timing": {
                    "value": "before_groups", "status": "said", "words": "First.", "source": "r"}}
                   if said_since else {"measured": "at_outcome"}),
            })  # fmt: skip
            await service.change(
                db, await db.get(Workspace, design), plan, "design.refreshed",
                {"summary": "", "input": held, "data": plan.data.model_copy(update={"columns": [
                    *plan.data.columns, ColumnFact(name="age__a__b")]}).model_dump(mode="json")},
                Actor("user", made.user),
            )  # fmt: skip
        before, _ = await late()
        sent = Protocol.model_validate((await made.view())["protocol"])
        if said_since:
            async with study_writes(harness.app.state, source) as db:
                await state(db, source, Actor("user", made.user), "age", "timing",
                            "after_outcome", because="It was asked afterwards.")  # fmt: skip
            assert await late() == (before, True)  # an open plan hears it at once
            async with study_reads(harness.app.state, design) as db:
                heard = await service.design_of(db, design, made.linked_plan["id"])
            assert not service.lock_stops(heard, sent)  # it does not read the column
            sent = sent.model_copy(update={"adjust_for": ["age__a__b"]})
            (stop,) = [p for p in service.lock_stops(heard, sent) if p.code == "COLUMN_LATE"]
            assert "age__a__b" in stop.message
            assert "COLUMN_LATE" not in {p.code for p in service.filled(heard).problems}
        await _accept(harness, made, await _hand_on_again(harness, made, _words))
        assert (await made.view())["opened_again"] and (await late())[1]


async def test_a_newer_question_on_the_same_outcome_keeps_the_event_the_plan_counts(
    harness: Harness,
):
    """The event is the plan's, not the question's: it fell away with each correction of the
    words, and the plan went on to compare averages of a yes or no."""
    async with harness.client() as client:
        made = await _plan(harness, client)
        design = UUID(made.design["id"])
        async with writes_in_run(harness, str(design)) as db:
            plan = await service.design_of(db, design, made.linked_plan["id"], for_update=True)
            whole, _ = await facts.publication_rows(harness.app.state, db, plan.data)
            event = str(whole[plan.data.outcome].iloc[0])
            data = plan.data.model_copy(update={"outcome_kind": "binary", "positive_class": event})
            await service.change(
                db, await db.get(Workspace, design), plan, "design.refreshed",
                {"summary": "", "data": data.model_dump(mode="json")}, Actor("user", made.user),
            )  # fmt: skip
        await _accept(harness, made, await _hand_on_again(harness, made, _words))
        after = await made.view()
        assert after["opened_again"]
        async with study_reads(harness.app.state, design) as db:
            plan = await service.design_of(db, design, made.linked_plan["id"])
        assert (plan.data.outcome_kind, plan.data.positive_class) == ("binary", event)
        assert all("p_a" in x for x in plan.aggregates.values())  # none counted as an average


async def test_a_locked_plan_stays_and_its_next_version_goes_on_with_the_rows_still_opened(
    harness: Harness, monkeypatch: pytest.MonkeyPatch,
):  # fmt: skip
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
        kinds = [x["kind"] for x in execution.work(state).limits]
        state.data = "superseded"  # and so of a table corrected since
        assert [x["kind"] for x in execution.work(state).limits] == [*kinds, "newer_data"]
        family.protocols["d"].limits.append(f"{STAYS} Data published another one before it.")
        assert [x["kind"] for x in execution.work(state).limits] == kinds  # the plan says it
        family.protocols["d"].limits.pop()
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


async def test_a_plan_is_started_from_the_name_of_its_hypothesis_and_is_not_given_up_at_once(
    harness: Harness,
):
    """One assistant copied the 64 letters of the snapshot with three left out, was refused, and
    ended its turn: nothing called it again and the study stood still with no plan (87c7)."""
    async with harness.client() as client:
        made = await _plan(harness, client)
        made.design = fresh = await workspace(client, made.s, kind="design")
        await open_run(client, made.s, fresh["id"])
        made.accepted = {
            **made.accepted,
            "target": {**made.accepted["target"], "workspace_id": fresh["id"]},
        }
        harness.app.state.workspace_toolkits = None
        ended = [assistant_message("The question was not recognised.")]
        _, _, named = handed = await _hand_on_again(harness, made, _words)
        create = function_call("design_create", {
            "title": "Income of two cities", "question_type": "compare_groups",
            "claim": "associational", "hypothesis_id": named,
            "contrast": made.fields["hypotheses"][0]["contrast"],
        }, call_id="create")  # fmt: skip
        made.s.model.extend([ended, ended, [create], *[ended] * 12])
        await _accept(harness, made, handed)
        await quiet(harness)
        for _ in range(3):  # the plan stays open, and nothing else moves
            await _in_its_run(harness, fresh["id"], initiative.said, made.user)
            await quiet(harness)
        journal = await records(harness, fresh["id"])
    refused = [r.payload.get("refusal") for r in journal if r.payload.get("status") == "refused"]
    assert len(await _plans(harness, made)) == 1, refused
    # called again; then, the plan still open, asked to put what stands in the way to the person;
    # then at rest
    asked = [(r.payload["nudge"], "stuck" in r.payload) for r in journal
             if r.kind == initiative.ASKED]  # fmt: skip
    assert asked == [(False, False), (True, False), (True, True)]
