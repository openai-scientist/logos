"""The researcher's tutor in a Workspace: its own session beside the agent at work, the tools that
write nothing, no plan or Run, and the turns of each kept apart."""

from agents.testing import assistant_message, function_call
from logos_agent import Result, tool

from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import add_member
from tests.integration.workspace.helpers import (
    agent_session,
    open_run,
    records,
    settle,
    study,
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
        async def data_add_findings(text: str) -> Result:
            """Write a finding."""
            ran.append("finding")
            made = await ctx.create_object(object_kind="finding", data={"n": 1})
            return Result({"saved": {"n": 1}}, refs=[made])

        return [data_eda, data_add_findings]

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
    async with harness.client() as client, harness.client() as other:
        s = await study(harness, client, steps=[[assistant_message("hi")]])
        ws = await workspace(client, s)
        await open_run(client, s, ws["id"])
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
        # another researcher of the study is not shown the conversation
        await login(harness, other, uid="member", email="member@example.com")
        await add_member(client, s.session, s.project["id"], "member@example.com", "researcher")
        work = await agent_session(client, s, ws["id"])
        await agent_session(client, s, (await workspace(client, s, name="Other"))["id"])
        listed = await other.get(f"{s.base}/{ws['id']}/sessions")
        assert [x["id"] for x in listed.json()["data"]] == [work["id"]]
        hidden = await other.get(f"{s.base}/{ws['id']}/sessions/{tutor_id}")
        assert hidden.status_code == 404
        made = await client.post(
            f"{s.base}/{ws['id']}/sessions", json={"role": "tutor"}, headers=s.headers
        )
        assert made.status_code == 409
        assert made.json()["error"]["code"] == "USE_WORKSPACE_ASK"
        explore = await workspace(client, s, kind="explore", name="Explore")
        assert (await ask(client, s, explore["id"])).json()["error"]["code"] == "NO_TUTOR"
