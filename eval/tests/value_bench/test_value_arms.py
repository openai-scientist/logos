"""The two agent arms against a recorded platform and a scripted model: no network, no model."""

from __future__ import annotations

import json

import httpx
import numpy as np
import pandas as pd
import pytest
from agents.testing import ScriptedModel, assistant_message
from conftest import GOOD

from logos_eval.s1 import mapping, person
from logos_eval.s1.key import BenchError
from logos_eval.s1.meter import AdapterError
from logos_eval.value_bench import arms, run

CONNECTION = {"url": "http://platform.test", "token": "secret"}
CENTRE = (
    "def step(df):\n"
    "    n = df['n0'].astype('float64')\n"
    "    df['n0'] = n - n.mean()\n"
    "    return df\n"
)


def entry(step, kind, columns, step_class="value", **params):
    return {
        "step": step,
        "kind": kind,
        "step_class": step_class,
        "columns": columns,
        "params": params,
    }


RECIPE = [
    entry("s1", "to_missing", ["f2"], values=[-999]),
    entry("s2", "fill_mean", ["f3"]),
    entry("s3", "code", ["n0"], code=CENTRE),
    entry("s4", "normalize_text", ["seg_b"], "format", case="lower"),
    entry("s5", "drop_duplicates", ["f0", "f1", "spend", "zip"], "rows"),
    entry("s6", "map_values", ["y"], "outcome", mapping={"1": "yes", "0": "no"}),
]
FEATURES = [
    {"name": "spend_per_visit", "kind": "ratio", "columns": ["spend", "visits"],
     "state": "approved"},
    {"name": "zip_share", "kind": "frequency", "columns": ["zip"], "state": "approved"},
    {"name": "zip_rate", "kind": "target_mean", "columns": ["zip"], "state": "rejected"},
]  # fmt: skip


def handed(forbidden):
    constraints = [
        {"kind": "learn_in_fold", "columns": ["f3"], "based_on": ["s2"]},
        {"kind": "learn_in_fold", "columns": ["n0"], "based_on": ["s3"]},
    ]
    constraints += [{"kind": "forbidden_column", "columns": [c], "based_on": []} for c in forbidden]
    return {"clean_version": {"id": "v1"}, "positive_class": "1", "constraints": constraints}


class Platform:
    """The public API of a Workspace whose agent asks one fact, runs out of one turn and records
    one pattern."""

    def __init__(self):
        self.decisions, self.turns, self.answers, self.opened = [], [], [], None
        self.uploaded = b""

    def __call__(self, request):
        path = request.url.path
        if path.endswith("/events"):
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=self.events(len(self.turns) + 1),
            )
        if path.endswith("/csrf-token"):
            return self.ok({"csrf_token": "csrf"})
        if path.endswith("/datasets"):
            self.uploaded = request.read()
        if path.endswith("/versions") and "/datasets/" in path:
            return self.ok([{"id": "intake-1"}])
        if path.endswith("/data/open"):
            self.opened = json.loads(request.content)
        if path.endswith(("/data/checks", "/data/verify")):
            return self.ok({"id": "job", "status": "finished"})
        if path.endswith("/turns"):
            self.turns.append(json.loads(request.content)["text"])
            return self.ok({"turn_id": f"t{len(self.turns)}"})
        if path.endswith("/approvals"):
            self.decisions += json.loads(request.content)["decisions"]
        if path.endswith("/handoff/questions"):
            return self.ok([{"column": "followup_score", "answer": None}, {"column": "f0"}])
        if path.endswith("/handoff/answers"):
            self.answers.append(json.loads(request.content))
        if path.endswith("/data/handoff"):
            return self.ok(handed([a["column"] for a in self.answers]))
        if path.endswith("/data/versions"):
            return self.ok([{"id": "v0", "recipe": []}, {"id": "v1", "recipe": RECIPE}])
        if path.endswith("/data/features"):
            return self.ok(FEATURES)
        if path.endswith("/data/progress"):
            return self.ok({"critique": "done"})
        if path.endswith("/data/patterns"):
            return self.ok([{"description": "Nhóm này gia hạn nhiều hơn [seg_a=north, +]"}])
        return self.ok({"id": "id-1"})

    @staticmethod
    def ok(data):
        return httpx.Response(200, json={"success": True, "data": data})

    async def events(self, turn):  # the stream opens just before its turn is posted
        def sse(kind, **event):
            body = {"payload": {"type": kind, "turn_id": f"t{turn}", "model": "m-1", **event}}
            return f"event: record\ndata: {json.dumps(body)}\n\n".encode()

        if turn == 1:
            question = {"kind": "fact", "question": "followup_score đo khi nào?"}
            yield sse("approval.requested", call_id="q", tool="ask_researcher", arguments=question)
            yield sse("turn.finished", status="waiting_approval")
        yield sse("usage", input_tokens=100, output_tokens=10)
        yield sse("turn.finished", status="failed" if turn == 2 else "done", error="max turns")


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")


def test_logos_turns_the_handoff_into_a_recipe_the_locked_procedure_runs(small):
    _, root, manifest, _ = small
    platform = Platform()
    submitted = {}

    def arm(folder):
        submitted.update(arms.logos(folder, CONNECTION, transport=httpx.MockTransport(platform)))
        return submitted

    spec = manifest["datasets"]["t_renewal"]
    row = run.run_dataset("logos", arm, root, "t_renewal", spec, 1)

    assert row["failed"] == [] and row["rerun_same_table"]
    assert row["preparation"]["hidden_feature"]["found"] is True
    assert row["preparation"]["post_event_removed"] == {"removed": 1, "of": 1}
    assert submitted["drop"] == ["followup_score"] and submitted["cv"] == "random"
    assert row["patterns"]["found"] == 1
    assert {"zip_share", "spend_per_visit"} <= set(row["new_columns"])
    assert "zip_rate" not in row["columns"]  # a rejected feature is not applied
    assert row["cleaning"]["fixed"]["count"] > 0

    assert platform.opened["purpose"] == "predict_or_test"
    assert len(platform.turns) == len(arms.LOGOS_TURNS)  # a turn that failed does not stop it
    assert b"_row" not in platform.uploaded
    (asked,) = platform.decisions
    assert "after the outcome is known" in asked["answer"]
    (answered,) = platform.answers
    assert answered["column"] == "followup_score" and answered["known_before"] is False
    assert row["cost"]["input_tokens"] == 400 and row["cost"]["usd"] > 0
    assert row["cost"]["performance"]["errors"] == 1
    assert row["model"] == "m-1"
    assert not any(name.startswith("value:") for name in person.SCRIPT)


def test_critic_off_refuses_a_platform_that_ran_its_critic(small):
    _, root, _, _ = small
    transport = httpx.MockTransport(Platform())
    with pytest.raises(AdapterError, match="no LOGOS_AGENT_CRITIC_MODEL"):
        arms.logos(root / "arm" / "t_renewal", CONNECTION, transport=transport, critic=False)


def frame(n0, f3):
    rows = len(n0)
    return pd.DataFrame(
        {"_row": range(rows), "n0": n0, "f3": f3, "zip": ["a"] * rows, "y": [0, 1] * (rows // 2)}
    )


def test_a_step_to_learn_in_the_fold_learns_from_what_fit_is_given():
    plan = {
        "outcome": "y",
        "positive": "1",
        "steps": [
            {**entry("s2", "fill_mean", ["f3"]), "learned": True},
            {**entry("s3", "code", ["n0"], code=CENTRE), "learned": True},
        ],
        "features": [{"name": "rate", "kind": "target_mean", "columns": ["zip"]}],
    }
    fit, transform = arms.handoff_functions(plan)
    low = frame([0.0] * 400, [1.0] * 400)
    high = frame([10.0] * 400, [5.0] * 400)
    asked = frame([100.0, 100.0], [np.nan, np.nan]).drop(columns=["y"])
    after_low = transform(asked, fit(low))
    after_high = transform(asked, fit(high))
    assert after_low["f3"].tolist() == [1.0, 1.0] and after_high["f3"].tolist() == [5.0, 5.0]
    # the mean of the code step is of the 400 rows of fit and the few asked with them (here 2)
    assert after_low["n0"].iloc[0] == pytest.approx(100 - 200 / 402)
    assert after_high["n0"].iloc[0] == pytest.approx(100 - 4200 / 402)
    assert after_low["rate"].iloc[0] == pytest.approx(0.5)


def test_the_split_follows_the_constraints_of_the_handoff():
    group = {"kind": "split_by_group", "columns": ["zip"]}
    order = {"kind": "keep_row_order", "columns": []}
    assert arms.split_of([group, order]) == "group:zip"
    assert arms.split_of([order]) == "order:_row"
    assert arms.split_of([]) == "random"


def test_the_plain_agent_submits_two_functions_the_locked_procedure_runs(small):
    _, root, manifest, _ = small
    answer = {"recipe": GOOD, "drop": ["followup_score"], "cv": "random", "flags": [["x"]]}
    model = ScriptedModel([[assistant_message(f"Done:\n{json.dumps(answer)}")]] * 2)

    def arm(folder):
        return arms.plain_agent(folder, model=model)

    spec = manifest["datasets"]["t_renewal"]
    row = run.run_dataset("plain_agent", arm, root, "t_renewal", spec, 1)
    assert row["failed"] == []
    assert row["preparation"]["hidden_feature"]["found"] is True
    assert row["cost"]["usd"] is not None
    assert all(kind in arms.PLAIN_PROMPT for kind in mapping.VOCABULARY)

    head = run.stamp(manifest, "h")
    assert len(head["plain_prompt_sha256"]) == 64 and len(head["script_sha256"]) == 64


def test_an_answer_with_no_recipe_fails_with_what_it_spent(small):
    _, root, _, _ = small
    model = ScriptedModel([[assistant_message("I could not do it.")]])
    with pytest.raises(AdapterError, match="no JSON object with a recipe.*spent"):
        arms.plain_agent(root / "arm" / "t_renewal", model=model)


def test_an_agent_arm_does_not_start_without_prices_or_a_platform(small, monkeypatch):
    _, root, _, _ = small
    with pytest.raises(BenchError, match="BENCH_PLATFORM_URL"):
        arms.logos(root / "arm" / "t_renewal", {})
    monkeypatch.delenv("BENCH_USD_PER_MTOK_INPUT")
    for arm in (arms.logos, arms.plain_agent):
        with pytest.raises(BenchError, match="BENCH_USD_PER_MTOK_INPUT"):
            arm(root / "arm" / "t_renewal")
