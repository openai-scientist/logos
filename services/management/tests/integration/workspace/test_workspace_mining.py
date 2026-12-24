"""The agent mines the clean version with the data core's methods: clusters, components and
rules read no outcome; subgroups read it through the seal with a look that counts every group
tested. Each result reaches the model as cells, names its run, and a pattern rests on that run."""

import json

import numpy as np
import pandas as pd
from agents.testing import assistant_message, function_call
from logos_dataset import mining
from logos_dataset.steps import StepRefused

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
    # 39 tables with no structure still give a p value under 0.05; production draws 199
    settings = mining.MiningParams
    monkeypatch.setattr(mining, "MiningParams", lambda: settings(nulls=39))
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
        # each run of a method can be made again: its seed, parameters and the rows it read
        runs = [r.payload["data"] for r in rows if r.object_kind == "data.run"
                and r.payload["data"].get("image") == "logos_dataset"]  # fmt: skip
        assert runs
        for x in runs:
            assert "seed=" in x["command"] and "MiningParams(" in x["command"]
            assert len(x["tables"]["exploration_rows"]) == 64

        script(harness, w, [
            [function_call("data_add_pattern", {
                "description": "three groups of customers by spend and visits", "run_id": run_id,
                "columns": ["spend", "visits"], "size": found["rows"]["n"],
                "question": "Do the three groups differ in what they buy?"}, call_id="pattern")],
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        # the pattern comes back with its id, corrected already when its run gave p values
        said = json.loads(sent(w.s.model, "pattern"))
        rows = await records(harness, w.ws["id"])
        held = [r.payload["data"] for r in rows if r.object_kind == "data.pattern"
                and "data" in r.payload][-1]  # fmt: skip
        assert said["recorded"] == {"n": 1, "label": held["id"]}
        assert ("checked" in said) == (held["claim"] == "corrected")
        handoff = (await client.get(f"{w.base}/handoff")).json()["data"]
        (question,) = handoff["candidate_questions"]
        assert question["text"] == "Do the three groups differ in what they buy?"


async def test_the_options_of_several_findings_come_side_by_side_in_one_call(harness: Harness):
    from tests.integration.workspace.test_workspace_documents import bank

    async with harness.client() as client:
        frame = bank()
        w = await checked(harness, client, pd.concat([frame, frame.head(12)], ignore_index=True))
        await at_phase(harness, w.ws["id"], "diagnose")
        found = (await client.get(f"{w.base}/findings")).json()["data"]
        code = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        dup = next(f for f in found if f["kind"] == "exact_duplicates")
        outliers = [f["id"] for f in found if f["kind"] == "multivariate_outlier"]
        script(harness, w, [
            [function_call("data_findings", {}, call_id="list")],
            [function_call("data_treatment_options", {"finding_ids": [code["id"], dup["id"]]},
                           call_id="opt")],
            [function_call("data_classify_finding", {"items": [
                {"finding_id": code["id"], "status": "error", "reason": "999 is a code",
                 "evidence_json": json.dumps([{"ref": "column:pdays"}])},
                {"finding_id": code["id"], "status": "signal", "reason": "no evidence",
                 "evidence_json": "[]"},
                # one reason and one evidence decide two findings of one kind alike
                {"finding_id": outliers[0], "status": "error", "reason": "apart from the rest",
                 "evidence_json": json.dumps([{"ref": "column:age"}]), "also": outliers[1:]},
            ]}, call_id="classify")],
            [assistant_message("weighed")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        listed = json.loads(sent(w.s.model, "list"))
        assert listed["findings"][code["id"]]["label"] == "end_code"
        options = json.loads(sent(w.s.model, "opt"))
        keep, missing = f"{code['id']}:keep", f"{code['id']}:to_missing"
        # two findings weighed in one call, each with its own options
        assert set(options["options"]) == {keep, missing, f"{dup['id']}:keep",
                                           f"{dup['id']}:drop_duplicates"}  # fmt: skip
        assert options["change"][keep]["count"] == 0
        assert options["change"][f"{dup['id']}:drop_duplicates"]["statistic"] > 0
        classified = json.loads(sent(w.s.model, "classify"))
        assert len(outliers) == 2
        assert classified["classified"] == {"n": 3} and classified["error"] == {"n": 3}
        assert classified["refused"] == {"n": 1} and "evidence" in classified["why_refused"][0]
        made_missing = options["columns"][missing]["pdays"]["missing"]
        assert made_missing == options["change"][missing]["missing"] > 0


class HereRunner:
    """The sandbox's runner, run in this process; it keeps the tables it was given."""

    def __init__(self) -> None:
        self.tables: list[pd.DataFrame] = []

    def __call__(self, table, code, parts):
        self.tables.append(table)
        space: dict = {}
        exec(compile(code, "step.py", "exec"), space)  # noqa: S102 - the test's own code
        try:
            return [space["step"](table.copy()),
                    *(space["step"](table.loc[p].copy()) for p in parts)]  # fmt: skip
        except KeyError as failed:  # as the sandbox says it: the name of the error only
            raise StepRefused("code_failed", "the code failed: exit code 1, KeyError") from failed


CORRELATION = "def mine(df):\n    return {'r': abs(df['spend'].corr(df['visits']))}\n"


async def test_any_mining_code_of_the_agent_is_checked_and_a_pattern_rests_on_it(
    harness: Harness, monkeypatch
):
    from management.workspace.data import code as code_module

    here = HereRunner()
    monkeypatch.setattr(code_module, "runner", lambda app_state, loop: here)
    async with harness.client() as client:
        w = await checked(harness, client, planted())
        script(harness, w, [
            [function_call("data_check_pattern", {"code": CORRELATION, "null": "shuffle_columns"},
                           call_id="check")],
            [assistant_message("checked")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        checked_now = json.loads(sent(w.s.model, "check"))
        r = checked_now["numbers"]["r"]
        # the three planted groups make spend and visits move apart: more than chance
        assert r["p_value"] <= 0.05 and r["estimate"] > r["statistic"]
        assert "y" not in here.tables[0].columns  # the outcome never reaches the code
        rows = await records(harness, w.ws["id"])
        (run,) = [r.payload["data"] for r in rows if r.object_kind == "data.run"
                  and r.payload["data"].get("image") == "logos_dataset.mining.harness"]  # fmt: skip
        assert run["command"] == CORRELATION and run["output"]["tests"]

        # a pattern on that run is corrected by code and can be placed at once; code that reads
        # the outcome is told it is not there and what to run instead
        script(harness, w, [
            [function_call("data_add_pattern", {
                "description": "spend and visits move apart",
                "run_id": checked_now["run"]["label"], "columns": ["spend", "visits"],
                "size": checked_now["run"]["n"]}, call_id="pattern"),
             function_call("data_check_pattern", {
                "code": "def mine(df):\n    return {'n': float((df['y'] == 'yes').sum())}\n",
                "null": "shuffle_columns"}, call_id="blind")],
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        said = json.loads(sent(w.s.model, "pattern"))
        assert said["checked"] == {"n": 1} and said["recorded"]["label"].startswith("pattern-")
        assert "df holds no y" in sent(w.s.model, "blind")
        assert "data_load_outcome" in sent(w.s.model, "blind")
