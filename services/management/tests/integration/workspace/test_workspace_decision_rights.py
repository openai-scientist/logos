"""A Workspace opened with no outcome goes on: it is checked, explored and sealed, and the outcome
chart asks which column the outcome is."""

from agents.testing import function_call

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    at_phase,
    intake_of,
    open_data,
    records,
    study,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table
from tests.integration.workspace.test_workspace_prepare import (
    _finished,
    _received,
    _say,
)


async def test_a_workspace_opened_with_no_outcome_checks_explores_and_asks_for_the_outcome(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        up = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="bank.csv"
        )
        version = await intake_of(client, s, up.json()["data"])
        revision = await open_data(client, s, ws, version, outcome=None, purpose="explore")
        assert revision["outcome"] is None
        checked = await _job(harness, client, base, await client.post(
            f"{base}/checks", json={"dataset_version_id": version}, headers=s.headers))  # fmt: skip
        assert checked["findings"] > 0
        story = await _job(harness, client, base,
                           await client.post(f"{base}/eda", headers=s.headers))  # fmt: skip
        assert story
        sess = await agent_session(client, s, ws["id"])
        await _say(
            harness,
            client,
            s,
            ws,
            sess,
            function_call(
                "data_seal", {"method": "tail_by_order", "fraction": 0.2}, call_id="seal"
            ),
        )
        # auto mode: the agent decides the seal itself, code checks it
        await at_phase(harness, ws["id"], "treat")
        await _say(
            harness, client, s, ws, sess,
            function_call("data_findings", {}, call_id="f1"),
            function_call("data_propose_feature", {"kind": "ratio", "name": "income_per_age",
                          "columns": ["income", "age"], "reason": "income by age"},
                          call_id="ft"),
            function_call("data_outcome_chart", {"prediction": "pdays"}, call_id="o1"),
        )  # fmt: skip
        rows = await records(harness, ws["id"])
        finished = _finished(rows)
        for call in ("seal", "f1", "ft"):
            assert finished[call]["status"] == "ran", (call, _received(s, call))
        assert "ask the researcher which column" in _received(s, "o1")
