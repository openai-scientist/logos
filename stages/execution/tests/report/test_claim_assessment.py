"""The three layers of a result: the run status of a program, the verdict of its test and the
assessment of its claim. Each row of the rule table of the assessment has a test; the timing of a
column and the flags act on the assessment only, never on the verdict."""

import pytest
from logos_contract.artifacts import EvidenceRecord
from logos_contract.handoff import AnalysisPlan

from logos_execution import judging
from logos_execution.report.assessment import (
    assess,
    execution_status,
    needs_margin,
    second_path_differs,
    with_layers,
)
from logos_execution.report.judge import judge
from logos_execution.report.records import WIRE_VERDICT, evidence_records
from tests.report import support as s

COMPUTED = {"state": "computed", "code": None, "reason": None}
TIMING = "The timing of tenure is not confirmed"


def status(state, code=None, reason="why"):
    return {"state": state, "code": code, "reason": reason}


# -- the rule table, one test per row -----------------------------------------------------------


@pytest.mark.parametrize("state", ["blind_end", "control_failed"])
def test_a_run_that_ended_blind_or_a_failed_control_makes_the_claim_invalid(state):
    found = assess(status(state), "supported")
    assert (found["value"], found["codes"]) == ("invalid", [state])
    # positive control: the same verdict on a computed program stands
    assert assess(COMPUTED, "supported")["value"] == "supported"


def test_a_broken_validity_condition_makes_a_supported_claim_invalid():
    found = assess(COMPUTED, "supported", broken={"timing": TIMING})
    assert (found["value"], found["codes"], found["reason"]) == ("invalid", ["timing"], TIMING)


def test_a_validity_condition_without_a_code_is_refused():
    with pytest.raises(ValueError, match="not a code of a validity condition"):
        assess(COMPUTED, "supported", broken={"sample_size": "too small"})


@pytest.mark.parametrize("verdict", ["not_computed", "contradicted", "equivalent", "supported"])
def test_a_program_that_did_not_compute_is_inconclusive_and_never_unsupported(verdict):
    found = assess(status("not_computed", "separation", "separation"), verdict)
    assert (found["value"], found["codes"]) == ("inconclusive", ["not_computed"])
    assert "separation" in found["reason"]


@pytest.mark.parametrize("verdict", ["supported", "contradicted", "inconclusive"])
def test_a_result_computed_once_is_inconclusive_whatever_the_verdict(verdict):
    why = "the family kruskal is not covered by the second computation"
    found = assess(COMPUTED, verdict, unproven=why)
    assert (found["value"], found["codes"]) == ("inconclusive", ["not_computed"])
    assert found["reason"] == f"computed once: {why}"
    # a broken validity condition and a program that did not compute keep their own rows
    assert assess(COMPUTED, verdict, unproven=why, broken={"timing": TIMING})["value"] == "invalid"
    assert (
        "no estimate" in assess(status("not_computed", "levels"), verdict, unproven=why)["reason"]
    )


@pytest.mark.parametrize("verdict", ["supported", "contradicted", "inconclusive"])
def test_two_computations_that_differ_are_inconclusive_whatever_the_verdict(verdict):
    why = "the estimates differ beyond the tolerance"
    found = assess(COMPUTED, verdict, differs=why)
    assert (found["value"], found["codes"]) == ("inconclusive", ["not_computed"])
    assert found["reason"] == f"the two computations differ: {why}"
    # positive control: the same verdict with two equal computations keeps its own row
    assert assess(COMPUTED, verdict)["reason"] != found["reason"]


def test_a_differing_second_computation_of_a_result_is_read_from_its_record():
    result = {"estimate": 0.4, "second_path": {"status": "differs", "reason": "0.4 against 0.9"}}
    assert second_path_differs(result) == "0.4 against 0.9"
    assert second_path_differs({**result, "second_path": {"status": "equal"}}) is None
    assert second_path_differs({"estimate": None, "second_path": result["second_path"]}) is None


def test_a_supported_verdict_with_every_condition_holding_is_a_supported_claim():
    found = assess(COMPUTED, "supported")
    assert (found["value"], found["codes"], found["rule_id"]) == ("supported", [], "assessment/3")


def test_a_flag_that_lowers_the_grade_stays_supported_with_its_code():
    found = assess(COMPUTED, "supported", flags=["not_robust", "fallback_used"])
    # fallback_used costs no grade point, so it adds no code
    assert (found["value"], found["codes"]) == ("supported", ["not_robust"])


def test_a_claim_earlier_runs_saw_stays_supported_and_says_not_fresh():
    found = assess(COMPUTED, "supported", not_fresh=True)
    assert (found["value"], found["codes"]) == ("supported", ["not_fresh"])
    # the reason says what "supported" means here instead of taking the word back
    assert "second look at seen rows" in found["reason"]
    assert "no confirmatory evidence" not in found["reason"]


@pytest.mark.parametrize("verdict", ["contradicted", "equivalent"])
def test_a_contradicted_or_equivalent_verdict_is_an_unsupported_claim(verdict):
    found = assess(COMPUTED, verdict)
    assert (found["value"], found["codes"]) == ("unsupported", [])


@pytest.mark.parametrize("verdict", ["trivial", "inconclusive"])
def test_a_trivial_or_inconclusive_verdict_is_an_inconclusive_claim(verdict):
    found = assess(COMPUTED, verdict)
    assert (found["value"], found["codes"]) == ("inconclusive", [verdict])


def test_a_trivial_verdict_on_a_claim_that_needs_the_margin_is_unsupported():
    found = assess(COMPUTED, "trivial", needs_margin=True)
    assert (found["value"], found["codes"]) == ("unsupported", ["trivial"])
    assert "smaller than the margin that matters" in found["reason"]
    # positive control: an unsettled verdict stays inconclusive on the same claim
    assert assess(COMPUTED, "inconclusive", needs_margin=True)["value"] == "inconclusive"


@pytest.mark.parametrize(
    ("direction", "sesoi", "needs"),
    [("> 0", 1.0, True), ("< 0", 0.5, True), ("> 0", None, False), ("≈ 0", 1.0, False)],
)
def test_a_claim_needs_the_margin_when_it_predicts_a_sign_and_the_plan_set_one(
    direction, sesoi, needs
):
    hypothesis = {"decision_rule": {"direction": direction, "sesoi": sesoi}}
    assert needs_margin(hypothesis) is needs


def _rival(statement, handled, kind="confounder", columns=("x",)):
    return {"statement": statement, "kind": kind, "columns": list(columns), "handled": handled}


EVALUE = {"point": 2.58, "interval": 2.51, "measure": "or", "contrast": "one standard deviation"}


def test_one_rival_the_design_leaves_open_keeps_the_claim_open_and_is_named():
    sex = _rival("sex shapes both", True)
    mediator = _rival("occupation carries it", False, "mediator", ["occupation"])
    unmeasured = _rival("a cause no column measures", False, columns=())
    found = assess(COMPUTED, "supported", rivals=[sex, mediator, unmeasured], evalue=EVALUE)
    assert (found["value"], found["codes"]) == ("supported", ["rivals_open"])
    assert "occupation carries it (a step on the way)" in found["reason"]
    assert "a risk ratio of at least 2.58" in found["reason"]
    assert "sex shapes both" not in found["reason"]
    # positive control: every rival handled by the design, or none named, leaves no code
    assert assess(COMPUTED, "supported", rivals=[sex])["codes"] == []
    assert assess(COMPUTED, "supported", rivals=None)["codes"] == []


def test_an_unmeasured_cause_without_an_e_value_is_still_named_open():
    unmeasured = _rival("a cause no column measures", False, columns=())
    for evalue in (None, {"gap": "a prediction has no exposure"}):
        found = assess(COMPUTED, "supported", rivals=[unmeasured], evalue=evalue)
        assert found["codes"] == ["rivals_open"] and "risk ratio" not in found["reason"]
        assert "a cause no column measures (a common cause)" in found["reason"]


def test_a_deviated_program_keeps_its_value_and_says_deviated():
    found = assess(
        status("deviated", reason="rerun of H1-main: a technical failure"), "contradicted"
    )
    assert (found["value"], found["codes"]) == ("unsupported", ["deviated"])


# -- the run status -----------------------------------------------------------------------------


def test_the_run_status_of_a_program():
    computed = s.result("H1-main", "H1", s.SUPPORTED)
    assert execution_status("H1-main", computed, [], [])["state"] == "computed"
    failed = s.result("H1-main", "H1", None, not_computed="separation")
    assert execution_status("H1-main", failed, [], [])["code"] == "separation"
    twice = s.result("H1-main", "H1", None, not_computed="the computation failed twice: x")
    assert execution_status("H1-main", twice, [], [])["code"] == "error"
    assert execution_status("H1-main", None, [], [])["code"] == "not_posted"
    assert execution_status("H1-main", computed, [], ["the lock check failed"]) == {
        "state": "blind_end",
        "code": None,
        "reason": "the lock check failed",
    }


def by_code(what, why="why"):
    return {"what": what, "why": why, "actor": "code"}


def test_a_released_result_that_does_not_match_its_receipt_is_a_failed_control():
    dropped = by_code("result of H1-main", "the released result does not match")
    assert execution_status("H1-main", None, [dropped], [])["state"] == "control_failed"
    # positive control: the deviation of another program leaves this one as it is
    other = by_code("result of H1-main-x", "the released result does not match")
    assert execution_status("H1-main", None, [other], [])["state"] == "not_computed"


def test_a_deviation_that_names_a_computed_program_marks_it_deviated():
    rerun = by_code("rerun of H1-main", "rerun after a technical failure")
    result = s.result("H1-main", "H1", s.SUPPORTED)
    assert execution_status("H1-main", result, [rerun], [])["state"] == "deviated"
    assert execution_status("H2-main", result, [rerun], [])["state"] == "computed"


@pytest.mark.parametrize("what", ["result of H1-main", "rerun of H1-main", "H1-main: rows dropped"])
def test_a_deviation_the_agent_wrote_changes_no_layer(what):
    result = s.result("H1-main", "H1", s.SUPPORTED)
    for entry in ({"what": what, "why": "why", "actor": "agent"}, {"what": what, "why": "why"}):
        assert execution_status("H1-main", result, [entry], [])["state"] == "computed"
    # positive control: the same words recorded by code change the status
    assert execution_status("H1-main", result, [by_code(what)], [])["state"] != "computed"


# -- through the judging ------------------------------------------------------------------------

FORK_ID = "H1-fork-timing_unconfirmed_set"


class Stored(dict):
    """The objects ``judging`` saved, read back as a workspace would."""


@pytest.fixture(autouse=True)
def _fit_snapshot(monkeypatch):
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: s.snapshot())


def timing_plan():
    raw = s.plan_json()
    main = next(h for h in raw["hypotheses"] if h["id"] == "H1")["program"]
    fork = {
        "name": "timing_unconfirmed_set",
        "change": "adds the unconfirmed columns",
        "comparison": "unconfirmed_timing",
        "program": {**main, "experiment_id": FORK_ID},
    }
    raw["robustness"] = {"H1": {"timing_unconfirmed": ["tenure"], "forks": [fork]}}
    return AnalysisPlan.model_validate(raw)


def assessed(monkeypatch, plan, results, deviations=()):
    ws = Stored(deviations=list(deviations))
    monkeypatch.setattr(judging, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: ws.update({name: value}))
    judging.judge_results(ws)
    layered = with_layers(plan, ws["verdicts"], results, ws["deviations"], [])
    return {v["experiment_id"]: v for v in layered}, ws


def mains(fork):
    found = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED),
        "H2-main": s.result("H2-main", "H2", None, not_computed="separation"),
        "H3-main": s.result("H3-main", "H3", None),
    }
    if fork is not None:
        found[FORK_ID] = s.result(FORK_ID, "H1", fork, kind="fork")
    return found


def test_the_timing_fork_keeps_the_plan_verdict_and_assesses_the_claim_invalid(monkeypatch):
    verdicts, _ = assessed(monkeypatch, timing_plan(), mains(s.INCONCLUSIVE))
    main = verdicts["H1-main"]
    assert main["verdict"] == "supported" and "planned_verdict" not in main
    assert main["timing_withheld"] == "inconclusive"
    assert main["assessment"]["value"] == "invalid"
    assert main["assessment"]["codes"] == ["timing"]
    assert "tenure" in main["assessment"]["reason"]
    assert main["next_step"] != "write_paper" and "unconfirmed timing" in main["next_step_note"]
    # positive control: a timing fork that agrees leaves the claim supported
    agreeing, _ = assessed(monkeypatch, timing_plan(), mains(s.SUPPORTED))
    assert agreeing["H1-main"]["assessment"]["value"] == "supported"
    assert "timing_withheld" not in agreeing["H1-main"]


def test_a_main_result_whose_second_computation_did_not_run_is_not_a_supported_claim(monkeypatch):
    plan = AnalysisPlan.model_validate(s.plan_json())
    once = mains(None)
    once["H1-main"]["second_path"] = {"status": "unproven", "reason": "no file was sent"}
    verdicts, _ = assessed(monkeypatch, plan, once)
    main = verdicts["H1-main"]
    # the verdict is the one of the estimate; only the assessment reads the second computation
    assert main["verdict"] == "supported"
    assert main["assessment"]["value"] == "inconclusive"
    assert main["assessment"]["codes"] == ["not_computed"]
    assert main["assessment"]["reason"] == "computed once: no file was sent"
    # positive control: the same planted result with an equal second computation stays supported
    twice = mains(None)
    stands, _ = assessed(monkeypatch, plan, twice)
    assert twice["H1-main"]["second_path"]["status"] == "equal"
    assert stands["H1-main"]["verdict"] == "supported"
    assert stands["H1-main"]["assessment"]["value"] == "supported"
    assert stands["H1-main"]["assessment"]["codes"] == []


def test_a_main_result_with_an_estimate_and_no_second_computation_counts_as_computed_once(
    monkeypatch,
):
    plan = AnalysisPlan.model_validate(s.plan_json())
    stored = mains(None)
    stored["H1-main"].pop("second_path")
    main = assessed(monkeypatch, plan, stored)[0]["H1-main"]
    assert main["verdict"] == "supported"
    assert (main["assessment"]["value"], main["assessment"]["codes"]) == (
        "inconclusive",
        ["not_computed"],
    )
    assert main["assessment"]["reason"] == (
        "computed once: the second computation did not run for this result"
    )
    # a result with no estimate keeps the row of a program that did not compute
    assert assessed(monkeypatch, plan, stored)[0]["H2-main"]["assessment"]["reason"].startswith(
        "no estimate"
    )
    # the bundle names the gap of such a result
    from logos_execution.report.bundle import _second_path_gaps

    assert [(g["experiment_id"], g["status"]) for g in _second_path_gaps(stored)] == [
        ("H1-main", "unproven")
    ]
    assert _second_path_gaps(mains(None)) == []


def test_a_flag_never_changes_the_verdict(monkeypatch):
    raw = s.plan_json()
    fork_id = raw["robustness"]["H1"]["forks"][0]["program"]["experiment_id"]
    results = mains(None)
    results["H1-main"]["diagnostics"] = [{"check": "vif_above_10", "bad": True}]
    results[fork_id] = s.result(fork_id, "H1", s.INCONCLUSIVE, kind="fork")
    plan = AnalysisPlan.model_validate(raw)
    verdicts, _ = assessed(monkeypatch, plan, results)
    main = verdicts["H1-main"]
    # the flags are raised, so the test can see an effect if they had one
    assert {"not_robust", "bad_diagnostic"} <= set(main["flags"])
    alone = next(v for v in judge(plan, results) if v["experiment_id"] == "H1-main")
    assert (main["verdict"], main["row"], main["statement"]) == (
        alone["verdict"],
        alone["row"],
        alone["statement"],
    )
    assert main["assessment"]["value"] == "supported"
    assert {"not_robust", "bad_diagnostic"} <= set(main["assessment"]["codes"])


def test_every_verdict_has_its_run_status_and_only_the_main_ones_an_assessment(monkeypatch):
    verdicts, _ = assessed(monkeypatch, timing_plan(), mains(s.SUPPORTED))
    assert verdicts[FORK_ID]["execution_status"]["state"] == "computed"
    assert "assessment" not in verdicts[FORK_ID]
    h2 = verdicts["H2-main"]
    assert h2["execution_status"] == {
        "state": "not_computed",
        "code": "separation",
        "reason": "separation",
    }
    assert h2["verdict"] == "not_computed"
    assert h2["assessment"]["value"] == "inconclusive"


def test_the_wire_records_carry_the_layers_and_not_tested_copies_layer_one(monkeypatch):
    plan = timing_plan()
    results = mains(s.INCONCLUSIVE)
    verdicts, ws = assessed(monkeypatch, plan, results)
    grades = ws["grades"]
    records = evidence_records(
        "run-1", plan, list(verdicts.values()), results, grades, s.lock(), [], "snap", {}, 1, None
    ).records
    by_id = {r.analysis_id: r for r in records}
    main, fork, h2 = by_id["H1-main"], by_id[FORK_ID], by_id["H2-main"]
    assert main.verdict == "supported"
    assert main.assessment.value == "invalid" and main.assessment.codes == ["timing"]
    assert fork.execution_status.state == "computed" and fork.assessment is None
    assert h2.verdict == WIRE_VERDICT["not_computed"] == "not_tested"
    assert h2.execution_status.state == "not_computed"
    assert h2.assessment.value == "inconclusive"
    # the fields round-trip through the wire model
    again = EvidenceRecord.model_validate(main.model_dump(mode="json"))
    assert again.assessment == main.assessment


def test_the_timing_note_reads_as_advice_in_the_report(monkeypatch):
    from logos_execution.report.render import results_md
    from tests.report import scenario

    judged, _ = assessed(monkeypatch, timing_plan(), mains(s.INCONCLUSIVE))
    withheld = judged["H1-main"]
    assert withheld["gate"] == "primary"
    parts = scenario.parts()
    verdicts = [withheld if v["experiment_id"] == "H1-main" else v for v in parts["verdicts"]]
    bundle, p = scenario.bundle(verdicts=verdicts)
    text = results_md(bundle, p["plan"])
    line = next(x for x in text.splitlines() if x.startswith("- Next step:"))
    assert "The table alone would say to write the paper, but the timing of tenure is not " in line
    assert ".." not in line and withheld["next_step"] not in line and "next step was" not in line


def rival_plan(handled: bool):
    raw = s.plan_json()
    raw["hypotheses"][0]["rivals"] = [
        {
            "statement": "severity drives both",
            "kind": "confounder",
            "columns": ["severity"],
            "handled": handled,
        },
        {
            "statement": "the outcome came first",
            "kind": "reverse_order",
            "columns": [],
            "handled": False,
        },
    ]
    return AnalysisPlan.model_validate(raw)


def test_the_rivals_of_the_plan_reach_the_assessment_of_its_claim(monkeypatch):
    open_, _ = assessed(monkeypatch, rival_plan(False), mains(None))
    found = open_["H1-main"]["assessment"]
    assert found["value"] == "supported" and "rivals_open" in found["codes"]
    assert "severity drives both" in found["reason"]
    # a handled confounder does not close the rival of the order of time: the claim stays open
    handled, _ = assessed(monkeypatch, rival_plan(True), mains(None))
    reason = handled["H1-main"]["assessment"]["reason"]
    assert "rivals_open" in handled["H1-main"]["assessment"]["codes"]
    assert "the outcome came first (the reverse order)" in reason
    assert "severity drives both" not in reason
    # positive control: a plan whose rivals the design all handles carries no such code
    raw = s.plan_json()
    raw["hypotheses"][0]["rivals"] = [rival_plan(True).hypotheses[0]["rivals"][0]]
    closed, _ = assessed(monkeypatch, AnalysisPlan.model_validate(raw), mains(None))
    assert "rivals_open" not in closed["H1-main"]["assessment"]["codes"]
