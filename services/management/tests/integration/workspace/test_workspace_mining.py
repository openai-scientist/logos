"""The agent mines the clean version with the data core's methods: clusters, components and
rules read no outcome; subgroups read it through the seal with a look that counts every group
tested. Each result reaches the model as cells, names its run, and a pattern rests on that run."""

import json

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call

from management.workspace.data.jobs import jobs_of
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import records, turn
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


async def test_the_agent_mines_and_a_pattern_rests_on_the_run(harness: Harness):
    async with harness.client() as client:
        w = await checked(harness, client, planted())
        first = [
            [function_call("data_mine", {"method": "clusters", "columns": ["spend", "visits"]},
                           call_id="clusters")],
            [function_call("data_mine", {"method": "rules", "columns": ["region", "plan"]},
                           call_id="rules")],
            [function_call("data_mine", {"method": "clusters", "columns": ["y", "spend"]},
                           call_id="outcome")],
            [function_call("data_mine_subgroups", {"columns": ["region", "plan"]},
                           call_id="early")],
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
        # the outcome is read only after the seal: the researcher decides it, then it is read
        assert "the seal must be decided" in sent(model, "early")
        sealed = await client.post(
            f"{w.base}/seal", json={"method": "random", "fraction": 0.2}, headers=w.s.headers
        )
        await job(harness, client, w.base, sealed)
        script(harness, w, [
            [function_call("data_mine_subgroups", {"columns": ["region", "plan"]},
                           call_id="subgroups")],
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

        script(harness, w, [
            [function_call("data_add_pattern", {
                "description": "three groups of customers by spend and visits", "run_id": run_id,
                "columns": ["spend", "visits"], "size": found["rows"]["n"],
                "question": "Do the three groups differ in what they buy?"}, call_id="pattern")],
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        assert json.loads(sent(w.s.model, "pattern"))["recorded"] == {"n": 1}
        handoff = (await client.get(f"{w.base}/handoff")).json()["data"]
        (question,) = handoff["candidate_questions"]
        assert question["text"] == "Do the three groups differ in what they buy?"


async def test_the_options_of_a_finding_reach_the_model_side_by_side(harness: Harness):
    from tests.integration.workspace.test_workspace_documents import bank

    async with harness.client() as client:
        w = await checked(harness, client, bank())
        found = (await client.get(f"{w.base}/findings")).json()["data"]
        code = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        script(harness, w, [
            [function_call("data_findings", {}, call_id="list")],
            [function_call("data_treatment_options", {"finding_id": code["id"]}, call_id="opt")],
            [assistant_message("weighed")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        listed = json.loads(sent(w.s.model, "list"))
        assert listed["findings"][code["id"]]["label"] == "end_code"
        options = json.loads(sent(w.s.model, "opt"))
        assert set(options["options"]) == {"keep", "to_missing"}
        assert options["change"]["keep"]["count"] == 0
        made_missing = options["columns"]["to_missing"]["pdays"]["missing"]
        assert made_missing == options["change"]["to_missing"]["missing"] > 0
