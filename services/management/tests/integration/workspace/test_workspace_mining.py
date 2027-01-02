"""The agent mines the clean version with the data core's methods: clusters, components and
rules read no outcome; subgroups read it through the seal with a look that counts every group
tested. Each result reaches the model as cells, names its run, and a pattern rests on that run."""

import json

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call
from logos_dataset import mining

from management.workspace.data.jobs import jobs_of
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import at_phase, records, turn
from tests.integration.workspace.test_workspace_data_agent import job, script, sent
from tests.integration.workspace.test_workspace_documents import checked


def planted(n: int = 1200) -> pd.DataFrame:
    rng = np.random.default_rng(8)
    which = rng.integers(0, 3, n)
    centres = np.array([[0.0, 0.0], [7.0, 0.0], [0.0, 7.0]])
    xy = centres[which] + rng.normal(0, 1, (n, 2))
    region = rng.choice(["north", "south", "east"], n)
    plan = np.where((region == "north") & (rng.random(n) < 0.7), "gold", rng.choice(
        ["basic", "gold"], n, p=[0.85, 0.15]))  # fmt: skip
    hot = (region == "north") & (plan == "gold")
    y = np.where(rng.random(n) < np.where(hot, 0.6, 0.15), "yes", "no")
    return pd.DataFrame({"spend": xy[:, 0], "visits": xy[:, 1], "region": region, "plan": plan,
                         "y": y})  # fmt: skip


async def test_the_agent_mines_and_a_pattern_rests_on_the_run(harness: Harness, monkeypatch):
    # the core's own tests use these: 19 tables with no structure let p reach 0.05
    settings = mining.MiningParams
    monkeypatch.setattr(mining, "MiningParams", lambda: settings(nulls=19, resamples=10, k_max=4))
    async with harness.client() as client:
        w = await checked(harness, client, planted())
        await at_phase(harness, w.ws["id"], "explore")
        first = [
            [function_call("data_mine", {"method": "clusters", "columns": ["spend", "visits"]},
                           call_id="clusters")],
            [function_call("data_mine", {"method": "rules", "columns": ["region", "plan"]},
                           call_id="rules")],
            [function_call("data_mine", {"method": "clusters", "columns": ["y", "spend"]},
                           call_id="outcome")],
            [function_call("data_look_at_outcome", {"look": {
                "look": "subgroups", "columns": ["region", "plan"]}}, call_id="early")],
            [assistant_message("mined")],
        ]  # fmt: skip
        script(harness, w, first)
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        model = w.s.model

        found = json.loads(sent(model, "clusters"))
        assert found["structure"]["label"] == "structure" and len(found["clusters"]) == 3
        assert all(c["label"] == "stable" for c in found["clusters"].values())
        run_id = found["run"]["label"]
        rules = json.loads(sent(model, "rules"))
        assert "region=north -> plan=gold" in rules["rules"] and rules["found"]["n"] >= 1
        # the outcome is never a column clusters or rules read
        assert "not a column of the clean version" in sent(model, "outcome")
        # a look before the seal is not refused: it reads every row and is recorded as unsealed
        early = json.loads(sent(model, "early"))
        assert early["rows"]["n"] == 1200
        before = [r.payload["data"] for r in await records(harness, w.ws["id"])
                  if r.object_kind == "data.look"]  # fmt: skip
        assert [k["seal"] for k in before if k["check"] == "mining_subgroups"] == ["unsealed"]
        # the ledger says which columns a call that read the outcome named
        seen = {r.payload["call_id"]: r.payload for r in await records(harness, w.ws["id"])
                if r.kind == "exposure"}  # fmt: skip
        assert seen["early"]["reads_outcome"] is True
        assert {"region", "plan"} <= set(seen["early"]["columns"])
        assert seen["early"]["columns_basis"] == "named in the call or its result"
        assert "columns" not in seen["clusters"]  # it reads no outcome
        sealed = await client.post(
            f"{w.base}/seal", json={"method": "random", "fraction": 0.2}, headers=w.s.headers
        )
        await job(harness, client, w.base, sealed)
        script(harness, w, [
            [function_call("data_look_at_outcome", {"look": {
                "look": "subgroups", "columns": ["region", "plan"]}}, call_id="subgroups")],
            [assistant_message("mined")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        groups = json.loads(sent(w.s.model, "subgroups"))
        assert next(iter(groups["subgroups"])) == "region=north & plan=gold"
        rows = await records(harness, w.ws["id"])
        looks = [r.payload["data"] for r in rows if r.object_kind == "data.look"]
        mined = [k for k in looks if k["check"] == "mining_subgroups"]
        assert mined and mined[-1]["comparisons"] == groups["tested"]["n"] >= 2
        # each run of a method can be made again: its seed, parameters and the rows it read
        runs = [r.payload["data"] for r in rows if r.object_kind == "data.run"
                and r.payload["data"].get("image") == "logos_dataset"]  # fmt: skip
        assert runs
        for x in runs:
            assert "seed=" in x["command"] and "MiningParams(" in x["command"]
            assert len(x["tables"]["exploration_rows"]) == 64

        script(harness, w, [
            [function_call("data_pattern", {"record": {
                "description": "three groups of customers by spend and visits", "run_id": run_id,
                "columns": ["spend", "visits"], "size": found["rows"]["n"],
                "question": "Do the three groups differ in what they buy?"},
                "p_values_run": "run-none"}, call_id="pattern")],
            [function_call("data_pattern", {"pattern_id": "pattern-1", "record": {
                "description": "a second one", "run_id": run_id, "columns": ["visits"],
                "size": found["rows"]["n"]}}, call_id="both")],
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        # the pattern comes back with its id, corrected already when its run gave p values
        said = json.loads(sent(w.s.model, "pattern"))
        rows = await records(harness, w.ws["id"])
        held = [r.payload["data"] for r in rows if r.object_kind == "data.pattern"
                and "data" in r.payload][-1]  # fmt: skip
        assert said["id"] == held["id"] and said["claim"]
        assert "run-none" in said["refused"]["correction"]  # beside what was saved
        # record beside pattern_id is refused before anything is written
        assert "not both" in sent(w.s.model, "both") and held["columns"] == ["spend", "visits"]
        handoff = (await client.get(f"{w.base}/handoff")).json()["data"]
        (question,) = handoff["candidate_questions"]
        assert question["text"] == "Do the three groups differ in what they buy?"


async def test_a_value_nobody_can_say_is_real_is_recorded_through_the_look(harness: Harness):
    table = planted(300).assign(y=np.random.default_rng(1).normal(40, 4, 300).round(2))
    table.loc[:20, "y"] = 41.25
    async with harness.client() as client:
        w = await checked(harness, client, table)
        await at_phase(harness, w.ws["id"], "explore")
        script(harness, w, [
            [function_call("data_look_at_outcome", {"look": {
                "look": "range", "low": 0, "high": 99, "reason": "nobody knows",
                "doubted": [41.25]}}, call_id="doubt")],
            [assistant_message("kept")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        (doubted,) = [r.payload["data"] for r in await records(harness, w.ws["id"])
                      if r.object_kind == "data.finding"
                      and r.payload["data"].get("check") == "agent:doubted_value"]  # fmt: skip
        assert (doubted["status"], doubted["statistics"]["value"]) == ("unknown", 41.25)
        # what they answered is recorded as theirs, so the question of the unit is not put again
        assert "reasoning" in [
            r.payload["data"]["statistics"]["range_source"]["kind"]
            for r in await records(harness, w.ws["id"]) if r.object_kind == "data.finding"
            and r.payload["data"].get("check") == "agent:valid_range"]  # fmt: skip
