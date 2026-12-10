"""A turn of twenty tool calls does the heavy work of a data version once: its Intake is built
from the raw file, and its table read, at most once. Counted, not timed, so the result is the
same on every machine. The time of each tool on a synthetic table of 40 000 rows is printed and
kept in ``.cache/tool-times.json``; no limit is set on it."""

import json
from pathlib import Path

from agents.testing import assistant_message, function_call
from logos_agent import Role

from management.datasets import intake as intakes
from management.workspace.data import tables
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import (
    agent_session,
    at_phase,
    intake_of,
    open_data,
    records,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_data import _job, table

ROWS = 40_000
CALLS = 20
TIMES = Path(__file__).parents[5] / ".cache" / "tool-times.json"


def _calls() -> list:
    """Twenty calls of tools that read the Workspace's record, and some that add to it."""
    feature = {"kind": "ratio", "name": "income_per_age", "columns": ["income", "age"],
               "reason": "income for each year of age"}  # fmt: skip
    step = {"kind": "to_missing", "columns": ["pdays"],
            "params_json": json.dumps({"values": [999], "reason": "not_applicable"}),
            "reason": "999 is no number of days", "alternative": "keep 999",
            "why_not": "it is no number of days"}  # fmt: skip
    named = [("data_findings", {}), ("data_coverage", {})] * 9
    named += [("data_propose_feature", feature), ("data_propose_step", step)]
    return [[function_call(name, given, call_id=f"c{i}")] for i, (name, given) in enumerate(named)]


async def test_a_turn_builds_each_data_version_once(harness: Harness, monkeypatch):
    async with harness.client() as client:
        s = await study(harness, client)
        harness.app.state.workspace_toolkits = None  # the platform's own tools
        harness.app.state.workspace_models = lambda role: None if role == Role.CRITIC else s.model
        ws = await workspace(client, s)
        base = f"{s.base}/{ws['id']}/data"
        uploaded = await upload_dataset(
            client, s.session, s.project["id"], content=table(n=ROWS), filename="big.csv"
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
        session = await agent_session(client, s, ws["id"], mode="auto")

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
    times: dict[str, list[int]] = {}
    for call in finished:
        times.setdefault(call["tool"], []).append(call.get("duration_ms"))
    TIMES.parent.mkdir(exist_ok=True)
    TIMES.write_text(json.dumps({"rows": ROWS, "duration_ms": times}, indent=1))
    print(f"\ntool times on {ROWS} rows (ms): {times}")

    assert len(built) <= 1, f"the Intake was built {len(built)} times"
    assert len(read) == len(set(read)), f"a version's table was read {len(read)} times"
