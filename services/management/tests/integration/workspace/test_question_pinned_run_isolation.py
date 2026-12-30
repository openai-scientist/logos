"""Pinned reads stay on their approved source when another Data run is active."""

from uuid import UUID

from management.workspace.question.agent import question_toolkit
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
        )
        assert result.data["execution_status"] == "succeeded"
        assert result.data["rows"] == 320
        assert requested_run.get() == prior_run and studio_read.get() == prior_studio
        assert len(await records(harness, data["id"])) == before
