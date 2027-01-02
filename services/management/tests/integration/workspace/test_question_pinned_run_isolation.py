"""Pinned reads stay on their approved source when another Data run is active."""

from types import SimpleNamespace
from uuid import UUID

import pytest
from logos_agent import Refused
from logos_question import data_view
from logos_question.objects import Critique, Objection, Resolution

from management.workspace.models import Workspace
from management.workspace.question import critic, store
from management.workspace.question.agent import question_toolkit
from management.workspace.record import Actor, study_writes
from management.workspace.run_scope import requested_run, studio_read
from management.workspace.turns import WorkspaceContext
from tests.integration.workspace.helpers import records
from tests.integration.workspace.test_explore_workspace import LocalSandbox
from tests.integration.workspace.test_workspace_run_contract import _done, _runs
from tests.integration.workspace.test_workspace_runs import _post, _published_run


async def test_pinned_analysis_uses_its_run_with_another_run_active(harness):
    async with harness.client() as client:
        s, data, question, source_run = await _published_run(harness, client, sealed=True)
        project = s.base.removesuffix("/workspaces")
        link = await _post(
            client,
            f"{project}/links",
            {
                "source_workspace_id": data["id"],
                "target_workspace_id": question["id"],
                "run_id": source_run["id"],
                "message": "Use the verified snapshot",
            },
            s.headers,
        )
        assert link.status_code == 201, link.text
        url = f"{project}/links/{link.json()['data']['id']}"
        decision = await _post(
            client, f"{url}/decision", {"version": 1, "decision": "approve"}, s.headers
        )
        assert decision.status_code == 200, decision.text
        accepted = await _post(client, f"{url}/response", {"accept": True}, s.headers)
        assert accepted.status_code == 200, accepted.text
        user = accepted.json()["data"]["response"].get("accepted_by") or source_run["started_by"]
        new = await client.post(
            _runs(s, data),
            headers=s.headers,
            json={
                "title": "Other run",
                "aim": "explore",
                "inputs": [{"dataset_version_id": source_run["datasets"][0]["version_id"]}],
            },
        )
        assert new.status_code == 201, new.text
        await _done(harness)
        before = len(await records(harness, data["id"]))
        context = WorkspaceContext(
            app_state=harness.app.state,
            workspace_id=UUID(question["id"]),
            study_id=UUID(s.project["id"]),
            kind="question",
            user_id=UUID(user),
            role="assistant",
            model="test",
        )
        tools = {spec.name: spec.fn for spec in question_toolkit(context)}
        prior_run, prior_studio = requested_run.get(), studio_read.get()
        result = await tools["question_run_code"](["city"], method="subgroups")
        assert result.data["method"] == "subgroups" and result.data["run"]
        sandbox = LocalSandbox()
        harness.app.state.workspace_sandbox = lambda: (sandbox, None)
        result = await tools["question_run_code"](
            ["city"],
            "import json, pandas as pd\nt = pd.read_parquet('exploration.parquet')\n"
            "print(json.dumps({'n': len(t)}))\n",
            1,
            "pilot",
            method="subgroups",  # named beside code, it does not take the place of the code
        )
        assert result.data["execution_status"] == "succeeded"
        assert result.data["rows"] == 320
        assert requested_run.get() == prior_run and studio_read.get() == prior_studio
        assert len(await records(harness, data["id"])) == before

        # a point of the review is answered on what the data stage handed on, as it was told of
        actor = Actor("agent", context.user_id, "assistant:test")
        async with study_writes(harness.app.state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            record = await store.load(db, workspace)
            # from the package as it was published, whose dictionary says no kind of a column
            assert "age" in data_view.amounts(record) and "city" not in data_view.amounts(record)
            finding = min(i for i in data_view.package_ids(record) if i.startswith("finding-"))
            record.append(
                Critique(
                    state="done",
                    model="reviewer",
                    on=[result.data["run_id"]],
                    objections=[
                        Objection(
                            subject=result.data["run_id"],
                            check="other",
                            text="A stronger relation was left aside",
                            harm="They would act on the weaker one",
                            clear_when="Say why",
                            evidence=[finding],
                        )
                    ],
                )
            )
            await store.flush(db, workspace, record, actor)
        given = SimpleNamespace(point="0", answer="limit", reason="Not asked", evidence=[finding])
        await critic.answer(context, actor, workspace, given, "")
        given.evidence = ["record:data:999999"]
        with pytest.raises(Refused, match="not found"):
            await critic.answer(context, actor, workspace, given, "")
        async with study_writes(harness.app.state, context.workspace_id) as db:
            record = await store.load(db, await db.get(Workspace, context.workspace_id))
        (answered,) = record.items(Resolution)
        assert answered.evidence == [finding]
