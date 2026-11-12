"""A verdict whose claim earlier runs on this dataset file already unsealed carries their count and
run ids, in the bundle and in the report, and loses one grade point. A first run shows nothing, and
no verdict or next step changes."""

import json

import pytest
from logos_contract import PriorUnseal

from logos_execution import handoff
from logos_execution.workspace import mapping, plan_of
from tests.support import world


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("fresh"))


def prior(key: str, *run_ids: str, scope: str = "a1b2c3d4e5f6") -> PriorUnseal:
    return PriorUnseal(claim_key=key, claim_scope=scope, run_ids=list(run_ids), count=len(run_ids))


def unsealed(w, prior_unseals=None):
    ctx, ws = world.prepared(w, prior_unseals=prior_unseals)
    assert world.call(ctx, ws, "request_unseal")["ok"]
    return ctx, ws


def mains(ws) -> dict:
    return {
        v["hypothesis_id"]: v for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    }


def shows_estimate(value, ws) -> bool:
    """True when the text of ``value`` holds the estimate of any released result."""
    text = json.dumps(value, default=str)
    estimates = [
        r["estimate"]["value"] for r in mapping(ws, "results").values() if r.get("estimate")
    ]
    return any(str(e) in text for e in estimates)


def judgement(ws) -> dict:
    return {
        # the label acts on the claim assessment, as it acts on the grade
        hid: {
            k: v
            for k, v in verdict.items()
            if k not in ("not_fresh", "certainty_cell", "assessment")
        }
        for hid, verdict in mains(ws).items()
    } | {"grades": ws.get("grades")}


def test_a_first_run_shows_no_label_anywhere(w):
    _, ws = unsealed(w)
    assert all("not_fresh" not in v for v in ws.get("verdicts"))
    assert "Not fresh" not in handoff.build_results_md(ws)


def test_the_verdict_of_a_claim_tested_before_carries_the_runs_and_the_report_says_so(w):
    _, first = unsealed(w)
    key = plan_of(first).hypotheses[0]["claim_key"]
    ctx, ws = unsealed(
        w, [prior(key, "run-a", "run-b"), prior(key, "run-b", "run-c", scope="ffffffffffff")]
    )
    verdicts = mains(ws)
    label = verdicts["H1"]["not_fresh"]
    assert label == {"claim_key": key, "earlier_runs": 3, "run_ids": ["run-a", "run-b", "run-c"]}
    assert "not_fresh" not in verdicts["H2"]
    assert "Not fresh: 3 earlier run(s)" in handoff.build_results_md(ws)
    assert ws.get("verdicts") == handoff.listing(ws, "verdicts")


def test_the_label_changes_no_verdict_or_next_step_and_costs_the_claim_one_point(w):
    from logos_execution.report.grade import NOT_FRESH_REASON, lose_not_fresh_point

    _, first = unsealed(w)
    key = plan_of(first).hypotheses[0]["claim_key"]
    _, labelled = unsealed(w, [prior(key, "run-a")])
    before, after = judgement(first), judgement(labelled)
    before_grades, after_grades = before.pop("grades"), after.pop("grades")
    assert after == before
    assert after_grades["H1-main"]["points"] == before_grades["H1-main"]["points"] - 1
    assert after_grades["H1-main"]["reasons"][-1] == NOT_FRESH_REASON
    # the word cell follows the grade, so only the labelled claim changes its cell
    cells = {
        hid: (mains(first)[hid]["certainty_cell"], mains(labelled)[hid]["certainty_cell"])
        for hid in ("H1", "H2")
    }
    assert cells["H1"][0] != cells["H1"][1] and cells["H2"][0] == cells["H2"][1]
    # a claim no earlier run saw keeps its grade
    assert after_grades["H2-main"] == before_grades["H2-main"]
    # the point is lost once, however often the label step runs
    assert lose_not_fresh_point(after_grades["H1-main"]) == after_grades["H1-main"]


def test_a_run_whose_plan_could_not_be_read_is_said_on_every_main_verdict(w):
    _, ws = unsealed(w, [prior("", "run-x")])
    for verdict in mains(ws).values():
        assert verdict["not_fresh"] == {"unreadable_run_ids": ["run-x"]}
    assert "could not be read (run-x)" in handoff.build_results_md(ws)


def test_the_label_holds_no_estimate_and_the_matcher_finds_one_when_it_is_there(w):
    _, first = unsealed(w)
    key = plan_of(first).hypotheses[0]["claim_key"]
    _, ws = unsealed(w, [prior(key, "run-a")])
    label = mains(ws)["H1"]["not_fresh"]
    estimate = mapping(ws, "results")["H1-main"]["estimate"]["value"]
    assert not shows_estimate(label, ws)
    assert shows_estimate({**label, "leaked": estimate}, ws)


def test_every_verdict_carries_the_claim_key_and_an_id_that_two_runs_of_the_claim_share(w):
    _, first = unsealed(w)
    _, second = unsealed(w)
    for hid, verdict in mains(first).items():
        hypothesis = next(h for h in plan_of(first).hypotheses if h["id"] == hid)
        assert verdict["claim_key"] == hypothesis["claim_key"]
        assert verdict["claim_id"].startswith(f"{verdict['claim_key']}#")
        assert verdict["claim_id"] == mains(second)[hid]["claim_id"]
    assert len({v["claim_id"] for v in mains(first).values()}) == len(mains(first))


def test_the_primary_file_records_a_content_hash_next_to_its_sha256(w):
    _, ws = world.prepared(w)
    (record,) = [r for r in mapping(ws, "files").values() if r.get("role") == "primary"]
    assert len(record["sha256"]) == 64 and len(record["content_sha256"]) == 64
