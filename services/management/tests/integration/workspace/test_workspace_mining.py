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


async def test_the_options_of_several_findings_come_side_by_side_in_one_call(harness: Harness):
    from tests.integration.workspace.test_workspace_documents import bank

    async with harness.client() as client:
        frame = bank().assign(city=["hue", "unknown", "hanoi"] * 100)
        frame.loc[::9, "job"] = "unknown"
        w = await checked(harness, client, pd.concat([frame, frame.head(12)], ignore_index=True))
        await at_phase(harness, w.ws["id"], "diagnose")
        found = (await client.get(f"{w.base}/findings")).json()["data"]
        code = next(f for f in found if f["kind"] == "end_code" and f["columns"] == ["pdays"])
        dup = next(f for f in found if f["kind"] == "exact_duplicates")
        words = [f["id"] for f in found if f["kind"] == "missing_word"]
        script(harness, w, [
            [function_call("data_findings", {}, call_id="list")],
            [function_call("data_findings", {"finding_ids": [code["id"], dup["id"]]},
                           call_id="opt")],
            [function_call("data_classify_findings", {"items": [
                {"finding_ids": [code["id"]], "status": "error", "reason": "999 is a code",
                 "evidence": [{"ref": "column:pdays"}]},
                {"finding_ids": ["finding-none"], "status": "signal", "reason": "no such one"},
                # one reason and one evidence decide two findings of one kind alike
                {"finding_ids": words, "status": "error", "reason": "unknown is no answer",
                 "evidence": [{"ref": "column:job"}]},
            ]}, call_id="classify")],
            [assistant_message("weighed")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        listed = json.loads(sent(w.s.model, "list"))
        assert (code["id"], "end_code") in [(f["id"], f["kind"]) for f in listed["findings"]]
        weighed = json.loads(sent(w.s.model, "opt"))["findings"]
        by = {i: {o["option"]: o for o in f["options"]} for i, f in weighed.items()}
        # two findings weighed in one call, each with its own options, the step ready to propose
        assert set(by) == {code["id"], dup["id"]}
        assert set(by[code["id"]]) == {"keep", "to_missing"}
        assert set(by[dup["id"]]) == {"keep", "drop_duplicates"}
        assert by[code["id"]]["to_missing"]["step"] == {
            "kind": "to_missing", "columns": ["pdays"], "values": [999],
            "means": by[code["id"]]["to_missing"]["step"]["means"],
        }  # fmt: skip
        classified = json.loads(sent(w.s.model, "classify"))
        assert len(words) == 2 and set(classified["classified"]) == {code["id"], *words}
        assert list(classified["refused"]) == ["finding-none"]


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
            [function_call("data_mine", {"method": "code", "code": CORRELATION},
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
            [function_call("data_pattern", {"record": {
                "description": "spend and visits move apart",
                "run_id": checked_now["run"]["label"], "columns": ["spend", "visits"],
                "size": checked_now["run"]["n"]}}, call_id="pattern"),
             function_call("data_mine", {"method": "code",
                "code": "def mine(df):\n    return {'n': float((df['y'] == 'yes').sum())}\n"},
                call_id="blind")],
            [assistant_message("recorded")],
        ])  # fmt: skip
        await turn(harness, client, w.s, w.ws["id"], w.session["id"])
        await jobs_of(harness.app.state).settle()
        said = json.loads(sent(w.s.model, "pattern"))
        assert said["claim"] == "corrected" and said["id"].startswith("pattern-")
        assert "df holds no y" in sent(w.s.model, "blind")
        assert "data_load_outcome" in sent(w.s.model, "blind")
