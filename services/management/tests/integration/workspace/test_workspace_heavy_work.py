"""A turn of twenty tool calls does the heavy work of a data version once: its Intake is built
from the raw file, and its table read, at most once. Counted, not timed, so the result is the
same on every machine."""

from agents.testing import assistant_message, function_call
from logos_agent import Role

from management.datasets import intake as intakes
from management.workspace.data import tables
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    at_phase,
    change,
    intake_of,
    open_data,
    records,
    study,
    to_missing,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table

CALLS = 20


def _calls() -> list:
    """Twenty calls of tools that read the Workspace's record, and some that add to it."""
    ratio = change("feature", formula="ratio", name="income_per_age", columns=["income", "age"])
    named = [("data_findings", {}), ("study_record", {})] * 9
    named += [("data_propose", {"items": [x]})
              for x in (ratio, to_missing("pdays", 999, "not_applicable"))]  # fmt: skip
    return [[function_call(name, given, call_id=f"c{i}")] for i, (name, given) in enumerate(named)]


async def test_a_turn_builds_each_data_version_once(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(), filename="calls.csv"
        )
        version = await intake_of(client, s, uploaded.json()["data"])
        await open_data(client, s, ws, version, outcome="y")
        await _job(
            harness,
            client,
            base,
            await client.post(
                f"{base}/checks",
                json={"dataset_version_id": version, "outcome": "y", "positive": "yes"},
                headers=s.headers,
            ),
        )
        session = await agent_session(client, s, ws["id"])

        built: list[int] = []
        read: list[str] = []
        build, parent = intakes.build_intake, tables.parent_table

        def counted_build(data, name, **kwargs):
            built.append(len(data))
            return build(data, name, **kwargs)

        async def counted_parent(db, store, found):
            read.append(str(found.id))
            return await parent(db, store, found)

        monkeypatch.setattr(intakes, "build_intake", counted_build)
        monkeypatch.setattr(tables, "parent_table", counted_parent)
        tables.cache_of(harness.app.state).facts.clear()  # as after a restart of the service

        await at_phase(harness, ws["id"], "treat")
        s.model.extend([*_calls(), [assistant_message("done")]])
        await turn(harness, client, s, ws["id"], session["id"])
        finished = [
            r.payload for r in await records(harness, ws["id"]) if r.kind == "tool.finished"
        ]

    assert len(finished) == CALLS
    assert [c for c in finished if c.get("status") != "ran"] == []
    assert len(built) <= 1, f"the Intake was built {len(built)} times"
    assert len(read) == len(set(read)), f"a version's table was read {len(read)} times"
