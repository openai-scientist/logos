"""The researcher's tutor in a Workspace: its own session beside the agent at work, the tools that
write nothing, no plan or Run, and the turns of each kept apart."""

from uuid import UUID

from agents.testing import assistant_message, function_call
from logos_agent import Result, tool

from management.workspace.record import append_record, study_writes
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)


def tutor_kit(ran: list[str]):
    """A data Workspace with one tool a tutor may use and one it may not."""

    def kit(ctx):
        @tool(reads_outcome=False, changes_data=False, decision=False)
        def data_eda() -> dict:
            """Describe the table."""
            ran.append("eda")
            return {"rows": {"n": 120}}

        @tool(reads_outcome=False, changes_data=False, decision=False, words={"saved"})
        async def data_add_finding(text: str) -> Result:
            """Write a finding."""
            ran.append("finding")
            made = await ctx.create_object(object_kind="finding", data={"n": 1})
            return Result({"saved": {"n": 1}}, refs=[made])

        return [data_eda, data_add_finding]

    return kit


async def ask(client, s, workspace_id: str, text="Why keep the unknown rows?", screen=None):
    response = await client.post(
        f"{s.base}/{workspace_id}/ask",
        json={"text": text, **({"screen": screen} if screen else {})},
        headers=s.headers,
    )
    return response


async def test_the_tutor_reads_with_its_own_tools_and_writes_nothing_of_the_work(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("data_eda", {}, call_id="c1")],
                [assistant_message("Keep them: 288 rows, the options change little.")],
                [assistant_message("Again.")],
            ],
        )
        ran: list[str] = []
        harness.app.state.workspace_toolkits = {"data": tutor_kit(ran)}
        ws = await workspace(client, s)
        screen = {
            "stage": "diagnose",
            "focus": {"kind": "finding", "label": "F-04 job = unknown", "text": "288 rows"},
        }
        response = await ask(client, s, ws["id"], screen=screen)
        assert response.status_code == 202, response.text
        await settle(harness)
        first = response.json()["data"]
        again = await ask(client, s, ws["id"], text="And default?")
        assert again.status_code == 202, again.text
        await settle(harness)
        assert again.json()["data"]["session_id"] == first["session_id"]

    call = s.model.calls[0]
    names = {t.name for t in call.tools}
    # its readers and the Skills it may read; no writer, no plan, no question card
    assert names == {"read_input", "data_eda", "read_review", "list_skills", "read_skill"}
    assert "researcher's tutor" in call.system_instructions
    asked = str(call.input)
    assert asked.index("Why keep the unknown rows?") < asked.index("<screen>")
    assert "F-04 job = unknown" in asked
    assert ran == ["eda"]

    rows = await records(harness, ws["id"])
    kinds = [r.kind for r in rows]
    assert "run.started" not in kinds and "plan.updated" not in kinds
    assert not [k for k in kinds if k.startswith("object.")]
    agent = [r for r in rows if r.actor_kind == "agent"]
    assert {r.payload["role"] for r in agent} == {"tutor"}
    assert {r.payload.get("session_id") for r in agent} == {first["session_id"]}


async def test_the_tutor_is_asked_only_from_the_ask_and_only_where_a_kind_offers_one(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("hi")]])
        ws = await workspace(client, s)
        made = await ask(client, s, ws["id"])
        assert made.status_code == 202, made.text
        await settle(harness)
        tutor_id = made.json()["data"]["session_id"]
        refused = await client.post(
            f"{s.base}/{ws['id']}/sessions/{tutor_id}/turns",
            json={"text": "go"},
            headers=s.headers,
        )
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "USE_WORKSPACE_ASK"
        design = await workspace(client, s, kind="design", name="ED")
        explore = await workspace(client, s, kind="explore", name="EX")
        assert (await ask(client, s, design["id"])).json()["error"]["code"] == "USE_DESIGN_ASK"
        assert (await ask(client, s, explore["id"])).json()["error"]["code"] == "NO_TUTOR"


async def interrupted(harness: Harness, workspace_id: str, payload: dict) -> None:
    """A turn that started and never finished: its process died."""
    async with study_writes(harness.app.state) as db:
        await append_record(
            db,
            UUID(workspace_id),
            kind="turn.started",
            payload={"type": "turn.started", "model": "m", **payload},
            actor_kind="agent",
            actor_user_id=None,
        )


async def test_an_unfinished_turn_goes_on_only_in_its_own_session(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness, client, steps=[[assistant_message("tutor")], [assistant_message("work")]]
        )
        ws = await workspace(client, s)
        await interrupted(
            harness, ws["id"], {"turn_id": "w-old", "role": "assistant", "text": "clean it"}
        )
        made = await ask(client, s, ws["id"])
        assert made.status_code == 202, made.text
        await settle(harness)
        tutor_id = made.json()["data"]["session_id"]
        await interrupted(
            harness,
            ws["id"],
            {"turn_id": "t-old", "role": "tutor", "session_id": tutor_id, "text": "explain"},
        )
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"], text="go on")

    tutor_input, work_input = (str(c.input) for c in s.model.calls)
    assert "The turn before" not in tutor_input  # the agent at work's turn is not the tutor's
    assert "clean it" in work_input and "explain" not in work_input


async def test_the_tutor_sees_the_call_the_agent_at_work_waits_on(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="c1")],
                [assistant_message("It asks to drop the 3 rows with a negative age.")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        made = await ask(client, s, ws["id"], text="What does it want me to approve?")
        assert made.status_code == 202, made.text
        await settle(harness)

    asked = str(s.model.calls[-1].input)
    assert "waits for the researcher on" in asked and "age<0" in asked
    assert s.ran == []  # asking the tutor approves nothing


async def test_a_question_while_the_tutor_answers_is_refused(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness, client, steps=[[function_call("data_eda", {"group": "a"}, call_id="c1")]]
        )
        harness.app.state.workspace_toolkits["data"] = _with_slow(
            harness.app.state.workspace_toolkits["data"]
        )
        ws = await workspace(client, s)
        first = await ask(client, s, ws["id"])
        assert first.status_code == 202, first.text
        await s.gate["started"].wait()
        busy = await ask(client, s, ws["id"], text="And now?")
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "SESSION_BUSY"
        s.model.extend([[assistant_message("done")]])
        s.gate["release"].set()
        await settle(harness)


def _with_slow(kit):
    """The test toolkit, its slow count named as a tool a tutor may use."""

    def renamed(ctx):
        from dataclasses import replace

        return [replace(t, name="data_eda") if t.name == "slow" else t for t in kit(ctx)]

    return renamed


async def test_the_tutor_sees_only_the_calls_not_decided_yet(harness: Harness):
    async with harness.client() as client:
        s = await study(
            harness,
            client,
            steps=[
                [function_call("drop_rows", {"dataset": "d1", "rule": "age<0"}, call_id="c1")],
                [function_call("drop_rows", {"dataset": "d1", "rule": "income<0"}, call_id="c2")],
                [assistant_message("Asked.")],
            ],
        )
        ws = await workspace(client, s)
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        decided = await client.post(
            f"{s.base}/{ws['id']}/sessions/{sess['id']}/approvals",
            json={"decisions": [{"call_id": "c1", "approve": True}]},
            headers=s.headers,
        )
        assert decided.status_code == 202, decided.text
        await settle(harness)
        made = await ask(client, s, ws["id"], text="What is it waiting for?")
        assert made.status_code == 202, made.text
        await settle(harness)

    asked = str(s.model.calls[-1].input)
    assert "income<0" in asked and "age<0" not in asked


async def test_a_tutor_session_is_made_only_through_ask(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
        made = await client.post(
            f"{s.base}/{ws['id']}/sessions", json={"role": "tutor"}, headers=s.headers
        )
        assert made.status_code == 409
        assert made.json()["error"]["code"] == "USE_WORKSPACE_ASK"


async def test_a_waiting_tutor_neither_holds_the_run_nor_counts_in_its_metrics(harness: Harness):
    from sqlalchemy import select

    from management.workspace import runs
    from management.workspace.models import AgentSession, Workspace

    async with harness.client() as client:
        s = await study(harness, client, steps=[[assistant_message("Because.")]])
        ws = await workspace(client, s)
        started = await client.post(
            f"{s.base}/{ws['id']}/runs", json={"title": "Clean"}, headers=s.headers
        )
        assert started.status_code in (200, 201), started.text
        assert (await ask(client, s, ws["id"])).status_code == 202
        await settle(harness)
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        held = await db.get(Workspace, UUID(ws["id"]))
        (tutor,) = (
            await db.scalars(
                select(AgentSession).where(
                    AgentSession.workspace_id == held.id, AgentSession.role == "tutor"
                )
            )
        ).all()
        await db.execute(
            AgentSession.__table__.update()
            .where(AgentSession.id == tutor.id)
            .values(status="waiting_approval")
        )
        rows = await records(harness, ws["id"])
        metrics = await runs.metrics_of(db, rows, rows[0].created_at, None)
        assert metrics["turns"] == 0
        run = await runs.open_run(db, held.id)
        await runs.ensure_finishable(db, held, run)  # a tutor waiting holds nothing
