"""The three layers of a result: the run status of a program, the verdict of its test and the
assessment of its claim. Each row of the rule table of the assessment has a test; the timing of a
column and the flags act on the assessment only, never on the verdict."""

from types import SimpleNamespace

import pytest
from logos_analysis.finding import exposure_of
from logos_contract import PriorUnseal
from logos_contract.artifacts import EvidenceRecord
from logos_contract.handoff import AnalysisPlan
from logos_contract.runs import Inputs

from logos_execution import judging
from logos_execution.report.assessment import assess, execution_status, with_layers
from logos_execution.report.evidence import evidence_of
from logos_execution.report.judge import forks_crossing_zero, judge
from logos_execution.report.records import WIRE_VERDICT, evidence_records
from tests.report import support as s

COMPUTED = {"state": "computed", "code": None, "reason": None}


def status(state, code=None, reason="why"):
    return {"state": state, "code": code, "reason": reason}


# -- the rule table, one test per row -----------------------------------------------------------


@pytest.mark.parametrize("state", ["blind_end", "control_failed"])
def test_a_run_that_ended_blind_or_a_failed_control_makes_the_claim_invalid(state):
    found = assess(status(state), "supported")
    assert (found["value"], found["codes"]) == ("invalid", [state])
    # positive control: the same verdict on a computed program stands
    assert assess(COMPUTED, "supported")["value"] == "supported"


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
    # a program that did not compute keeps its own row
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


def test_a_supported_verdict_with_every_condition_holding_is_a_supported_claim():
    found = assess(COMPUTED, "supported")
    assert (found["value"], found["codes"], found["rule_id"]) == ("supported", [], "assessment/12")


@pytest.mark.parametrize(
    ("verdict", "all_rows", "value", "coded"),
    [
        ("supported", True, "exploratory", True),
        ("supported", False, "supported", False),  # control: a split run keeps its verdict
        # the ceiling holds both ways: a negative verdict on every row keeps its value and carries
        # the code and the words, never a refutation that nobody tested
        ("contradicted", True, "unsupported", True),
        ("contradicted", False, "unsupported", False),
    ],
)
def test_a_verdict_on_every_row_is_an_exploratory_claim_and_never_a_confirmed_one(
    verdict, all_rows, value, coded
):
    found = assess(COMPUTED, verdict, all_rows=all_rows)
    assert found["value"] == value
    assert ("exploratory_all" in found["codes"]) is coded
    assert ("not a confirmed refutation" in found["reason"]) is (coded and verdict != "supported")


@pytest.mark.parametrize(
    ("given", "code"),
    [
        ({"weak": "The researcher looked at this data before the lock"}, "weak_confirmation"),
        ({"not_fresh": True}, "not_fresh"),
        ({"claim": {"margin": False}}, "no_margin"),
    ],
)
def test_a_negative_verdict_under_any_ceiling_of_a_supported_one_carries_its_code(given, code):
    found = assess(COMPUTED, "contradicted", **given)
    assert (found["value"], found["codes"]) == ("unsupported", [code])
    assert assess(COMPUTED, "contradicted")["codes"] == []  # control: no ceiling, no code


def test_a_supported_verdict_with_no_margin_is_a_supported_direction_with_its_code():
    found = assess(COMPUTED, "supported", claim={"margin": False})
    assert (found["value"], found["codes"]) == ("supported", ["no_margin"])
    # the other ceilings still hold: with no margin a result on every row is not confirmed
    held = assess(COMPUTED, "supported", claim={"margin": False}, all_rows=True)
    assert (held["value"], held["codes"]) == ("exploratory", ["exploratory_all", "no_margin"])


def test_a_flag_that_lowers_the_grade_stays_supported_with_its_code():
    found = assess(COMPUTED, "supported", flags=["not_robust", "fallback_used"])
    # fallback_used costs no grade point, so it adds no code
    assert (found["value"], found["codes"]) == ("supported", ["not_robust"])


@pytest.mark.parametrize("verdict", ["contradicted", "equivalent"])
def test_a_contradicted_or_equivalent_verdict_is_an_unsupported_claim(verdict):
    found = assess(COMPUTED, verdict)
    assert (found["value"], found["codes"]) == ("unsupported", [])


def test_the_answer_whose_set_follows_a_stated_order_leads_over_the_planned_set():
    # the planned set leaves soil out; the researcher dated soil before the exposure
    comparison = {
        "kind": "unconfirmed_timing_column",
        "columns": ["soil"],
        "verdict": "equivalent",
        "experiment_id": "H1-fork-soil",
        "covariates": ["soil"],
        "second_path": "equal",
    }
    claim = {
        "comparisons": [comparison],
        "premises": {"soil": "confirmed"},
        "orders": {"soil": "before"},
        "main_covariates": [],
        "experiment_id": "H1-main",
    }
    found = assess(COMPUTED, "supported", claim=claim)
    assert (found["value"], found["led_by"]) == ("unsupported", "H1-fork-soil")
    # the answer that leads needs two computations as the main program does: computed once, it
    # allows no claim
    once = {**claim, "comparisons": [{**comparison, "second_path": "unproven"}]}
    found = assess(COMPUTED, "supported", claim=once)
    assert (found["value"], found["codes"], found["led_by"]) == (
        "inconclusive",
        ["not_computed"],
        "H1-fork-soil",
    )
    # positive control: a planned set that already holds soil keeps its own verdict
    held = assess(COMPUTED, "supported", claim={**claim, "main_covariates": ["soil"]})
    assert held["value"] == "supported" and "led_by" not in held


def test_an_inconclusive_verdict_is_an_inconclusive_claim():
    found = assess(COMPUTED, "inconclusive")
    assert (found["value"], found["codes"]) == ("inconclusive", ["inconclusive"])


def test_a_trivial_verdict_is_unsupported_whatever_direction_the_claim_predicts():
    found = assess(COMPUTED, "trivial")
    assert (found["value"], found["codes"]) == ("unsupported", ["trivial"])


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


def test_the_timing_fork_keeps_the_plan_verdict_and_makes_the_claim_conditional(monkeypatch):
    verdicts, _ = assessed(monkeypatch, timing_plan(), mains(s.INCONCLUSIVE))
    main = verdicts["H1-main"]
    assert main["verdict"] == "supported" and "planned_verdict" not in main
    assessment = main["assessment"]
    assert (assessment["value"], assessment["codes"]) == ("conditional", ["timing"])
    conditional = assessment["conditional"]
    assert (conditional["columns"], conditional["owner"]) == (["tenure"], "researcher")
    assert [(a["experiment_id"], a["verdict"]) for a in conditional["answers"]] == [
        ("H1-main", "supported"),
        (FORK_ID, "inconclusive"),
    ]
    assert main["next_step"] == "confirm_order"
    # positive control: a timing fork that agrees leaves the claim supported
    agreeing, _ = assessed(monkeypatch, timing_plan(), mains(s.SUPPORTED))
    assert agreeing["H1-main"]["assessment"]["value"] == "supported"
    assert "conditional" not in agreeing["H1-main"]["assessment"]
    assert agreeing["H1-main"]["next_step"] != "confirm_order"


@pytest.mark.parametrize(
    ("fork_verdict", "role", "lead", "voting", "shown"),
    [
        # positive control: answers that agree let the main program lead
        ("supported", None, "H1-main", ["H1-main", FORK_ID], []),
        # S6: answers that disagree under an open order let no verdict lead
        ("inconclusive", None, None, ["H1-main", FORK_ID], []),
        # a contested column's answer is shown, never counted, and still blocks agreement
        ("inconclusive", "contested", None, ["H1-main"], [FORK_ID]),
        # an expectation from a bare role word leads nothing: it is no ground to adjust
        ("inconclusive", "common_cause", None, ["H1-main", FORK_ID], []),
        # positive control: an expectation on stated parts leads, as a conditional claim
        ("inconclusive", "parts", FORK_ID, ["H1-main", FORK_ID], []),
    ],
)
def test_no_verdict_leads_a_finding_whose_locked_answers_disagree(
    fork_verdict, role, lead, voting, shown
):
    from logos_analysis.finding import across_of
    from logos_contract.handoff_decisions import (
        COVARIATE_ROLE,
        Decision,
        RoleParts,
        role_subject,
    )
    from logos_contract.handoff_finding import AnswerCombination, FindingAnswer

    raw = timing_plan().model_dump(mode="json")
    main = next(h for h in raw["hypotheses"] if h["id"] == "H1")["program"]
    fork = raw["robustness"]["H1"]["forks"][0]["program"]
    fork["covariates"] = [*main.get("covariates", []), "tenure"]
    answers = [
        FindingAnswer(
            premise="plan",
            experiment_id="H1-main",
            verdict="supported",
            claim="supported",
            estimate=2.0,
            ci_low=1.0,
            ci_high=3.0,
        ),
        FindingAnswer(
            premise="tenure before",
            columns=["tenure"],
            experiment_id=FORK_ID,
            verdict=fork_verdict,
            claim=fork_verdict,
            estimate=0.5,
            ci_low=-1.0,
            ci_high=2.0,
        ),
    ]
    part = {"sentence": "It is set before the exposure."}
    parts = RoleParts.model_validate(
        {
            "exposure_changes_it": {**part, "answer": "no"},
            "outcome_changes_it": {**part, "answer": "no"},
            "it_changes_exposure": {**part, "answer": "yes"},
            "it_changes_outcome": {**part, "answer": "yes"},
            "fixed": {**part, "answer": "before"},
        }
    )
    records = []
    if role is not None:
        records.append(
            Decision(
                id="r1",
                kind=COVARIATE_ROLE,
                subject=role_subject(main["exposure"][0], main["outcome"][0], "tenure"),
                value="common_cause" if role == "parts" else role,
                by="agent",
                status="proposed",
                stage="hypothesis",
                at="2026-01-01T00:00:00Z",
                **({"parts": parts} if role == "parts" else {}),
            )
        )
    # the agent's expectation: tenure before the exposure, which selects the fork
    expected = [AnswerCombination(order={"tenure": "before"}, selects=FORK_ID, expected=True)]
    across = across_of(raw, "H1", answers, records, ["tenure"], expected)
    assert (across.lead, across.voting, across.shown_only) == (lead, voting, shown)
    if role is None and lead is None:
        assert across.separates == ["tenure"]
        # the range of every voting answer, never one size
        assert (across.estimate_low, across.estimate_high) == (0.5, 2.0)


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


def test_an_earlier_unseal_of_another_question_on_the_same_file_is_a_second_look(monkeypatch):
    plan = AnalysisPlan.model_validate(s.plan_json())
    results = mains(None)

    def main_with(unseals):
        _, ws = assessed(monkeypatch, plan, results)
        ctx = SimpleNamespace(request=SimpleNamespace(inputs=Inputs(prior_unseals=unseals)))
        monkeypatch.setattr(judging, "listing", lambda _ws, name: ws[name])
        judging.label_not_fresh(ctx, ws)
        layered = with_layers(plan, ws["verdicts"], results, ws["deviations"], [])
        return next(v for v in layered if v["experiment_id"] == "H1-main")

    other = PriorUnseal(claim_key="another|claim|>0", claim_scope="x", run_ids=["r1"], count=1)
    second = main_with([other])
    seen = exposure_of(second, [], "H1")
    assert (seen.rows, seen.same_question, seen.run_ids) == ("second_look", False, ["r1"])
    assert "not_fresh" in second["assessment"]["codes"]
    # positive control: no earlier unseal leaves the rows fresh and the claim without the code
    fresh = main_with([])
    new = exposure_of(fresh, [], "H1")
    assert (new.rows, new.same_question) == ("fresh", None)
    assert "not_fresh" not in fresh["assessment"]["codes"]


def test_rows_dropped_for_an_unseen_level_are_a_weakness_of_the_grade_only_when_there_are_some(
    monkeypatch,
):
    plan = AnalysisPlan.model_validate(s.plan_json())

    def weaknesses(dropped):
        results = mains(None)
        if dropped:
            results["H1-main"]["dropped_unseen_level"] = dropped
        _, ws = assessed(monkeypatch, plan, results)
        return [b for b in ws["grades"]["H1-main"]["bearing"] if b["kind"] == "weakness"]

    assert len(weaknesses(1)) == len(weaknesses(0)) + 1


def test_a_code_of_the_claim_that_holds_it_below_an_effect_bears_on_the_grade_as_well(monkeypatch):
    raw = s.plan_json()
    rival = {"kind": "confounder", "statement": "a common cause", "columns": [], "handled": False}
    first = next(h for h in raw["hypotheses"] if h["id"] == "H1")
    first["rivals"] = [rival]
    verdicts, ws = assessed(monkeypatch, AnalysisPlan.model_validate(raw), mains(None))
    codes = verdicts["H1-main"]["assessment"]["codes"]
    grade = ws["grades"]["H1-main"]
    assert "rivals_open" in codes
    assert "claim" in {b["kind"] for b in grade["bearing"]} and grade["grade"] != "A"
    # positive control: the same plan with no rival has no such code and no such limit
    clear, ws = assessed(monkeypatch, AnalysisPlan.model_validate(s.plan_json()), mains(None))
    assert "rivals_open" not in clear["H1-main"]["assessment"]["codes"]
    assert "claim" not in {b["kind"] for b in ws["grades"]["H1-main"]["bearing"]}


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


def test_a_robustness_flag_lowers_the_claim_only_when_no_sensitivity_evidence_carries_it(
    monkeypatch,
):
    raw = s.plan_json()
    fork_id = raw["robustness"]["H1"]["forks"][0]["program"]["experiment_id"]
    results = mains(None)
    results[fork_id] = s.result(fork_id, "H1", s.INCONCLUSIVE, kind="fork")
    plan = AnalysisPlan.model_validate(raw)
    verdicts, _ = assessed(monkeypatch, plan, results)
    main = verdicts["H1-main"]
    alone = next(v for v in judge(plan, results) if v["experiment_id"] == "H1-main")
    assert "not_robust" in main["flags"]
    # the verdict is the judge's own; the claim is the layer that is lowered
    assert (main["verdict"], main["row"], main["statement"]) == (
        alone["verdict"],
        alone["row"],
        alone["statement"],
    )
    assert main["verdict"] == "supported"
    assert main["identification"]["status"] != "robust"
    assert main["assessment"]["value"] == "exploratory"
    assert "not_robust" in main["assessment"]["codes"]
    # positive control: a robust identification carries the claim, the flag stays a code
    robust = {"status": "robust", "reason": "robust: strong"}
    held = assess(COMPUTED, "supported", flags=["not_robust"], identification=robust)
    assert (held["value"], held["codes"]) == ("supported", ["not_robust"])
    fragile = {"status": "fragile", "reason": "fragile: weak"}
    lowered = assess(COMPUTED, "supported", flags=["not_robust"], identification=fragile)
    assert (lowered["value"], lowered["codes"]) == ("exploratory", ["not_robust"])


@pytest.mark.parametrize(
    ("check", "verdict", "flagged"),
    [
        ("not_converged", "inconclusive", True),  # a bad check the estimate does not allow for
        ("vif_above_10", "supported", True),  # a warning: the interval already carries the cost
        ("heteroscedasticity", "supported", False),  # allowed for by the robust standard errors
    ],
)
def test_a_bad_diagnostic_the_estimate_does_not_allow_for_makes_the_rule_unread(
    monkeypatch, check, verdict, flagged
):
    results = mains(None)
    results["H1-main"]["diagnostics"] = [{"check": check, "bad": True}]
    plan = AnalysisPlan.model_validate(s.plan_json())
    verdicts, _ = assessed(monkeypatch, plan, results)
    main = verdicts["H1-main"]
    assert main["verdict"] == verdict
    assert ("bad_diagnostic" in main["flags"]) is flagged
    assert (check in main["reason"]) is (verdict == "inconclusive")
    assert (main["assessment"]["value"] == "inconclusive") is (verdict == "inconclusive")
    # the evidence state agrees: only a model that cannot be trusted is "diagnostics failed"
    state = evidence_of(main, results["H1-main"])["state"]
    assert (state == "diagnostics_failed") is (verdict == "inconclusive")


def test_a_fork_whose_interval_holds_zero_lowers_the_claim():
    raw = s.plan_json()
    fork_id = raw["robustness"]["H1"]["forks"][0]["program"]["experiment_id"]
    plan = AnalysisPlan.model_validate(raw)
    results = mains(None)
    results[fork_id] = s.result(fork_id, "H1", s.INCONCLUSIVE, kind="fork")
    crossing = forks_crossing_zero(plan, "H1", results)
    assert len(crossing) == 1
    found = assess(COMPUTED, "supported", crossing=crossing)
    assert (found["value"], found["codes"]) == ("exploratory", ["not_robust"])
    # positive control: a fork that places the effect where the main result does lowers nothing
    results[fork_id] = s.result(fork_id, "H1", s.SUPPORTED, kind="fork")
    assert forks_crossing_zero(plan, "H1", results) == []
    assert assess(COMPUTED, "supported", crossing=[])["value"] == "supported"


@pytest.mark.parametrize("flag", ["negative_control_associated", "adjustment_flips"])
def test_a_flag_on_one_hypothesis_lowers_its_claim_with_its_own_code(flag):
    found = assess(COMPUTED, "supported", flags=[flag])
    assert (found["value"], found["codes"]) == ("exploratory", [flag])
    # positive control: a verdict that is not supported has no claim to lower
    assert assess(COMPUTED, "contradicted", flags=[flag])["value"] == "unsupported"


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
    assert main.assessment.value == "conditional" and main.assessment.codes == ["timing"]
    assert main.assessment.conditional.columns == ["tenure"]
    assert fork.execution_status.state == "computed" and fork.assessment is None
    assert h2.verdict == WIRE_VERDICT["not_computed"] == "not_tested"
    assert h2.execution_status.state == "not_computed"
    assert h2.assessment.value == "inconclusive"
    # the fields round-trip through the wire model
    again = EvidenceRecord.model_validate(main.model_dump(mode="json"))
    assert again.assessment == main.assessment
