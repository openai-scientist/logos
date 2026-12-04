"""Each tool refuses what it must, with a reason that says what to do next, and writes its object
when the call is sound."""

import copy
import dataclasses
import json

import pytest
from logos_contract import AnalysisPlan
from logos_contract.handoff import content_hash

from logos_execution import handoff, prelude, tree
from logos_execution.data import lockcheck
from logos_execution.tools.look import read_object_tool
from logos_execution.workspace import put
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("tools"))


@pytest.fixture
def sealed(w):
    return world.prepared(w)


@pytest.fixture
def unsealed(w):
    ctx, ws = world.prepared(w)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


SEALED = "results are sealed until request_unseal succeeds"


def test_read_object_returns_planned_comparisons_from_a_long_plan(sealed):
    ctx, ws = sealed
    plan = ws.get("plan")
    long_plan = {"design_diagnosis": None, **plan}
    long_plan["design_diagnosis"] = "x" * 15_000
    put(ws, "plan", long_plan)
    read = read_object_tool(ws)
    assert read.run(ctx, read.args(name="plan"))["truncated"]

    shown = read.run(ctx, read.args(name="plan", key="robustness"))
    assert json.loads(shown["value"]) == plan["robustness"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("post_hoc", {"hypothesis_id": "H1", "reason": "x", "covariates": []}),
    ],
)
def test_post_hoc_refuses_while_the_results_are_sealed(sealed, tool, args):
    ctx, ws = sealed
    assert world.call(ctx, ws, tool, **args) == {"error": SEALED}


@pytest.mark.parametrize("reply", [("researcher", "not_now"), ("agent", "approve")])
def test_request_unseal_sends_nothing_without_the_researchers_approval(sealed, reply):
    ctx, ws = sealed
    ctx.reply = reply
    refused = world.call(ctx, ws, "request_unseal")
    assert "error" in refused
    assert ctx.platform.requests == [] and ws.get("unseal") is None
    assert ctx.platform.unsealed is None


@pytest.mark.parametrize(
    ("options", "asked"),
    [
        ([], True),  # an open question still holds two answers
        ([{"id": "dont_know", "label": "x", "does": "does something here"}], False),
    ],
)
def test_ask_researcher_puts_an_open_question_and_refuses_a_duplicate_id(sealed, options, asked):
    ctx, ws = sealed
    ctx.reply = ("researcher", "leave_to_agent")
    result = world.call(
        ctx,
        ws,
        "ask_researcher",
        question="Which of the two outcomes is the one you care about?",
        header="Outcome",
        options=options,
        why_researcher="only you know which outcome the study is for",
    )
    assert bool(ctx.asked) is asked and ("error" in result) is (not asked)


def test_request_unseal_writes_the_unseal_the_results_and_everything_judged(unsealed):
    ctx, ws = unsealed
    assert ws.get("unseal")["approved_by"] == "user"
    assert ctx.platform.requests[0].approval_gate_id == "ask_user-1"
    assert set(ws.get("results")) == set(ctx.platform.entries)
    assert {
        v["hypothesis_id"] for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    } == {
        "H1",
        "H2",
    }
    assert set(ws.get("grades")) >= {"H1-main", "H2-main"}
    assert ws.get("evalues")["H1"]["point"] > 1 and ws.get("evalues")["H2"]["point"] > 1
    assert ws.get("replicator")["all_equal"] is True
    assert ws.get("replication")["H1"]["result"]["kind"] == "validation"
    assert [e["kind"] for e in ws.get("envelope_log")].count("unseal") == 1


def test_a_released_result_that_is_not_its_receipt_is_not_used(w):
    ctx, ws = world.prepared(w)
    entry = ctx.platform.entries["H2-main"]
    from logos_contract.envelope import result_sha256

    # the released result is not the one that was posted

    ctx.platform.entries["H2-main"] = entry.model_copy(
        update={
            "result": {**entry.result, "n_used": 1},
            "result_sha256": result_sha256({**entry.result, "n_used": 1}),
        }
    )
    assert world.call(ctx, ws, "request_unseal")["ok"]
    assert "H2-main" not in ws.get("results")
    verdict = next(v for v in ws.get("verdicts") if v["experiment_id"] == "H2-main")
    assert verdict["verdict"] == "not_computed"
    assert any("does not match the receipt" in d["why"] for d in ws.get("deviations"))


def test_a_deviation_or_post_hoc_reason_holds_no_number_outside_an_identifier(unsealed):
    ctx, ws = unsealed
    refused = world.call(
        ctx, ws, "deviate", what="three more covariates", why="a gain of 12 percent"
    )
    assert "number 12 is not taken from a computed value" in refused["error"]
    assert "numbers come from code" in refused["error"]
    assert ws.get("deviations") == []
    assert world.call(ctx, ws, "deviate", what="H1-fork-1 uses a rank test", why="skew in H1")["ok"]
    refused = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="a 20 percent drop", covariates=[]
    )
    assert "numbers come from code" in refused["error"] and not ws.get("post_hoc")
    done = world.call(
        ctx, ws, "post_hoc", hypothesis_id="H1", reason="H1 without covariates", covariates=[]
    )
    assert done["label"] == "post hoc"
    put(ws, tree.KEY, {"nodes": [{"node_id": "n01"}]})
    ok = world.call(ctx, ws, "deviate", what="n01 and R2 both test H1", why="n01 is the plan, R1")
    assert ok["ok"]
    for text in ("n02 is better", "a gain in 2 nodes", "R2 = 0.4"):
        refused = world.call(ctx, ws, "deviate", what=text, why="skew")
        assert "is not taken from a computed value" in refused["error"], text
    # a number inside the name of a dictionary column names it; one beside it is still a result
    snapshot = ws.get("snapshot")
    put(ws, "snapshot", {**snapshot, "dictionary": [*snapshot["dictionary"], {"column": "G3"}]})
    assert world.call(ctx, ws, "deviate", what="G3 is read as it stands", why="skew in G3")["ok"]
    refused = world.call(ctx, ws, "deviate", what="G3 gained 7 points", why="skew")
    assert "number 7 is not taken from a computed value" in refused["error"]


def _relocked(w, mutate):
    """The world with its plan changed and locked again, so the plan is the locked plan."""
    plan = copy.deepcopy(w.plan)
    mutate(plan)
    held = AnalysisPlan.model_validate(plan)
    lock = {
        **w.lock,
        "pinned": {held.id: content_hash(held)},
        "spec_hash": content_hash(held),
        "program_hash": lockcheck.program_hash(held),
        "golden_outputs_hash": lockcheck.golden_hash(held),
    }
    return dataclasses.replace(w, plan=plan, lock=lock)


def _unclean_golden(plan):
    plan["design_diagnosis"]["hypotheses"]["H1"]["golden"]["sha256"] = "0" * 64


def _no_alpha(plan):
    plan["hypotheses"][1]["decision_rule"].pop("alpha")


@pytest.mark.parametrize(("returns", "ends"), [(None, False), (1, True)])
def test_an_unclean_rehearsal_is_a_gap_unless_a_return_to_design_is_allowed(
    tmp_path, returns, ends
):
    settings = None if returns is None else {"blind_end_returns": returns}
    _, ws = world.prepared(_relocked(world.build(tmp_path), _unclean_golden), settings=settings)
    assert not ws.get("lock_check")  # positive control: the plan is the locked plan
    assert any(not e["golden_equal"] for e in ws.get("rehearsal"))
    assert bool(ws.get("blind_end")) is ends
    if not ends:
        assert any("rehearsal is not clean" in p for p in ws.get("blind_warnings"))
        assert any("rehearsal is not clean" in g for g in prelude.blind_gaps(ws))


def test_a_hypothesis_without_a_test_level_is_unsealed_and_not_judged_with_the_reason(tmp_path):
    ctx, ws = world.prepared(_relocked(world.build(tmp_path), _no_alpha))
    assert not ws.get("lock_check")
    assert world.call(ctx, ws, "request_unseal")["ok"]
    verdicts = {
        v["hypothesis_id"]: v for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    }
    assert verdicts["H2"]["verdict"] == "inconclusive" and verdicts["H2"]["alpha"] is None
    assert "no test level (alpha)" in verdicts["H2"]["reason"]
    assert verdicts["H2"]["p"] is not None  # the number is still reported
    assert verdicts["H1"]["verdict"] == "supported" and verdicts["H1"]["alpha"] == 0.05
    published = {
        v["hypothesis_id"]: v
        for v in handoff.build_bundle(ws).verdicts
        if v["experiment_id"].endswith("main")
    }
    assert published["H2"]["assessment"]["value"] == "inconclusive"
    assert "no test level (alpha)" in published["H2"]["assessment"]["reason"]
    assert published["H1"]["assessment"]["value"] != "inconclusive"


def test_the_approaches_offered_are_this_stages_requests_and_those_an_earlier_stage_left_open(
    sealed,
):
    from logos_engine.harness import Actor, requests

    from logos_execution import search

    _, ws = sealed

    def line(rid: str, state: str) -> dict:
        return {
            "id": f"request:experiment_design:{rid}",
            "kind": "open_question",
            "subject": f"request:{rid}",
            "source": "student",
            "state": "none",
            "by": "researcher",
            "quote": f"words of {rid}",
            "request_state": state,
        }

    ws.put("research_ledger", [line("Q1", "open"), line("Q2", "declined")], Actor.code)
    requests.add(ws, ["try a ridge fit"], "execution")
    offered = {a["text"]: a["subject"] for a in search.researcher_approaches(ws)}
    # the open one of the earlier stage and this stage's own; the declined one is not offered
    assert offered == {
        "words of Q1": "request:experiment_design:Q1",
        "try a ridge fit": "Q1",
    }


def test_the_engineer_reads_the_research_ledger_an_earlier_stage_carried(sealed):
    import json
    from types import SimpleNamespace

    from logos_engine.harness import Actor
    from logos_engine.harness.loop import _agent_value

    from logos_execution.workspace import AGENT_VIEWS

    _, ws = sealed
    carried = [
        {
            "id": "request:experiment_design:Q1",
            "kind": "open_question",
            "subject": "request:Q1",
            "source": "student",
            "state": "none",
            "by": "researcher",
            "quote": "try a ridge fit",
            "request_state": "open",
        }
    ]
    ws.put("research_ledger", carried, Actor.code)
    spec = SimpleNamespace(hidden=frozenset(), views_only=True, agent_views=AGENT_VIEWS)
    assert json.loads(json.dumps(_agent_value(spec, ws, "research_ledger"))) == carried
