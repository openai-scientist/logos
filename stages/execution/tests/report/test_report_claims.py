import copy

import pytest
from logos_contract.handoff import AnalysisPlan, Fitness

from logos_execution import judging
from logos_execution.report import render
from logos_execution.report.claims import (
    COVARIATE_WAIVED,
    DATASET_FITNESS,
    EMULATION_NOT_HELD,
    POPULATION_LIMITED,
    PRIOR_KNOWLEDGE_NOT_RECORDED,
    FailedMust,
    assumption_notes,
    data_limits,
    failed_musts,
)
from logos_execution.report.grade import grade
from logos_execution.report.judge import next_step_after_failed_musts
from tests.report import scenario
from tests.report import support as s

FIT = s.snapshot().model_copy(update={"fitness": Fitness.fit, "fitness_reasons": []})
LIMITED = FIT.model_copy(
    update={"fitness": Fitness.fit_with_limits, "fitness_reasons": ["one cross-section", "bias"]}
)
UNFIT = FIT.model_copy(
    update={"fitness": Fitness.not_fit, "fitness_reasons": ["one cross-section", "bias"]}
)
COPY = {
    "kind": "near_copy",
    "columns": ["WorkExp", "Age"],
    "text": "WorkExp and Age move almost together",
}
COPIED = LIMITED.model_copy(update={"profile": {"anomalies": [COPY]}})
EMULATION = {
    "limitations": [
        {"kind": "emulation_not_held", "text": "The target trial emulation does not hold."}
    ]
}
POPULATION = [{"column": "JobSat_score", "requirement": "Population: developers in US"}]
WAIVED = {"Age": 'the researcher wrote: "drop the last variable"'}
NOT_RECORDED = {"status": "not_recorded", "text": "", "reason": "the researcher chose not to say"}

# What each failed requirement changes in the plan item or the snapshot.
KINDS = {
    DATASET_FITNESS: {"snapshot": UNFIT},
    EMULATION_NOT_HELD: {"item": {"dag": EMULATION}},
    POPULATION_LIMITED: {"item": {"population_limitations": POPULATION}},
    PRIOR_KNOWLEDGE_NOT_RECORDED: {"item": {"prior_knowledge": NOT_RECORDED}},
    COVARIATE_WAIVED: {"item": {"waived_covariates": WAIVED}},
}


def item(**over):
    return {**copy.deepcopy(s.plan_json()["hypotheses"][0]), **over}


def judged(monkeypatch, snapshot=FIT, over=None, extra=None):
    """The stored verdicts and grades of H1, judged from a supported result."""
    body = s.plan_json()
    body["hypotheses"][0] = {**body["hypotheses"][0], **(over or {})}
    results = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
        **(extra or {}),
    }
    stored = {}
    monkeypatch.setattr(judging, "plan_of", lambda _ws: AnalysisPlan.model_validate(body))
    monkeypatch.setattr(judging, "snapshot_of", lambda _ws: snapshot)
    monkeypatch.setattr(judging.handoff, "all_results", lambda _ws: results)
    monkeypatch.setattr(judging, "put", lambda _ws, name, value: stored.update({name: value}))
    judging.judge_results(None)
    h1 = next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main")
    return h1, stored["grades"]["H1-main"]


def test_a_run_with_no_failed_must_has_the_grade_dict_it_had_before(monkeypatch):
    verdict, got = judged(monkeypatch)
    assert failed_musts(FIT, item()) == []
    assert set(got) == {"grade", "points", "reasons"}
    assert got == grade("supported", [], True, False) and not got["reasons"][1:]
    assert verdict["next_step"] == "write_paper" and "next_step_note" not in verdict


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_failed_must_is_found_once_by_its_kind(kind):
    change = KINDS[kind]
    found = failed_musts(change.get("snapshot", FIT), item(**change.get("item", {})))
    assert [m.kind for m in found] == [kind]
    assert found[0].reason


def test_the_reasons_of_each_kind_say_what_failed():
    assert failed_musts(UNFIT, item())[0].reason == "one cross-section; bias"
    assert failed_musts(UNFIT, item())[0].source == "dataset"
    assert failed_musts(FIT, item(dag=EMULATION))[0].reason.startswith("The target trial")
    assert "JobSat_score" in failed_musts(FIT, item(population_limitations=POPULATION))[0].reason
    assert "chose not to say" in failed_musts(FIT, item(prior_knowledge=NOT_RECORDED))[0].reason
    waived = failed_musts(FIT, item(waived_covariates=WAIVED))[0]
    assert waived.source == "experiment_design" and "Age" in waived.reason
    assert "drop the last variable" in waived.reason


def test_a_population_limit_on_another_column_or_a_recorded_prior_is_not_a_failure():
    other = [{"column": "Country", "requirement": "x"}]
    recorded = {"status": "recorded", "text": "a chart", "reason": ""}
    assert failed_musts(FIT, item(population_limitations=other, prior_knowledge=recorded)) == []


def test_a_limit_of_the_data_is_a_note_and_fails_no_requirement():
    assert failed_musts(LIMITED, item()) == []
    assert data_limits(LIMITED) == ["one cross-section", "bias"] and data_limits(FIT) == []


def test_an_anomaly_on_a_column_the_hypothesis_reads_fails_a_requirement_and_one_elsewhere_not():
    (found,) = failed_musts(COPIED, item())
    assert found.kind == DATASET_FITNESS and found.reason == COPY["text"]
    elsewhere = COPY | {"columns": ["Country2", "Age2"]}
    other = COPIED.model_copy(update={"profile": {"anomalies": [elsewhere]}})
    assert failed_musts(other, item()) == []


ASSUMED = {
    "kind": "measure_assumed",
    "columns": ["Age"],
    "text": "Age holds whole numbers and is read as a count",
}


@pytest.mark.parametrize("kind", ["near_copy", "scale_shift", "unit_break", "outside_scope"])
def test_a_defect_on_a_column_the_hypothesis_reads_still_fails_the_requirement(kind):
    snapshot = LIMITED.model_copy(
        update={"profile": {"anomalies": [{**COPY, "kind": kind, "text": "defect"}]}}
    )
    (found,) = failed_musts(snapshot, item())
    assert found.kind == DATASET_FITNESS and found.reason == "defect"


EXAM_COPY = {
    "kind": "near_copy",
    "columns": ["exam_score", "final_course_mark"],
    "text": "exam_score and final_course_mark move almost together",
}
EXAM_PROGRAM = {"outcome": ["exam_score"], "exposure": ["RemoteWork"], "covariates": ["Age"]}


def _exam_item(**program):
    base = item()
    return {**base, "program": {**base["program"], **EXAM_PROGRAM, "transforms": [], **program}}


def test_a_near_copy_with_one_column_read_is_a_note_and_the_next_step_stays(monkeypatch):
    snapshot = LIMITED.model_copy(update={"profile": {"anomalies": [EXAM_COPY]}})
    one_read = _exam_item()
    assert failed_musts(snapshot, one_read) == []
    assert assumption_notes(snapshot, one_read) == [EXAM_COPY["text"]]
    verdict, got = judged(monkeypatch, snapshot, {"program": one_read["program"]})
    assert "failed_musts" not in got
    unflagged = judged(monkeypatch, LIMITED, {"program": one_read["program"]})[1]
    assert got["points"] == unflagged["points"]
    assert verdict["next_step"] == "write_paper"
    assert EXAM_COPY["text"] in got["notes"]


def test_a_near_copy_with_both_columns_read_still_fails_the_requirement(monkeypatch):
    snapshot = LIMITED.model_copy(update={"profile": {"anomalies": [EXAM_COPY]}})
    both = _exam_item(covariates=["final_course_mark"])
    (found,) = failed_musts(snapshot, both)
    assert found.kind == DATASET_FITNESS and found.reason == EXAM_COPY["text"]
    assert assumption_notes(snapshot, both) == []
    verdict, _ = judged(monkeypatch, snapshot, {"program": both["program"]})
    assert verdict["next_step"] == "replicate"


def test_an_assumed_measure_is_a_note_and_fails_no_requirement():
    snapshot = LIMITED.model_copy(update={"profile": {"anomalies": [ASSUMED]}})
    assert failed_musts(snapshot, item()) == []
    assert assumption_notes(snapshot, item()) == [ASSUMED["text"]]
    elsewhere = snapshot.model_copy(
        update={"profile": {"anomalies": [ASSUMED | {"columns": ["Other9"]}]}}
    )
    assert assumption_notes(elsewhere, item()) == []


def test_all_kinds_together_are_one_failure_each():
    both = {k: v for change in KINDS.values() for k, v in change.get("item", {}).items()}
    assert len(failed_musts(UNFIT, item(**both))) == len(KINDS)


@pytest.mark.parametrize("kind", list(KINDS))
def test_each_kind_lowers_the_grade_and_the_next_step_and_leaves_the_verdict(monkeypatch, kind):
    before, grade_before = judged(monkeypatch)
    change = KINDS[kind]
    after, grade_after = judged(monkeypatch, change.get("snapshot", FIT), change.get("item"))
    assert grade_after["points"] == grade_before["points"] - 1
    assert len(grade_after["reasons"]) == len(grade_before["reasons"]) + 1
    assert grade_after["failed_musts"][0]["kind"] == kind
    assert before["next_step"] == "write_paper"
    assert after["next_step"] == "replicate" and kind in after["next_step_note"]
    for key in ("verdict", "statement", "gate", "reason", "p", "alpha"):
        assert after[key] == before[key], key


def test_a_step_that_a_flag_changed_stays(monkeypatch):
    control = s.result(
        "H1-negative-control",
        "H1",
        s.estimate(0.3, 0.1, 0.5, 0.001),
        kind="negative_control",
    )
    change = KINDS[DATASET_FITNESS]
    verdict, _ = judged(monkeypatch, change["snapshot"], extra={"H1-negative-control": control})
    assert verdict["next_step"] == "revise_plan"
    assert "dataset_fitness" not in verdict["next_step_note"]


@pytest.mark.parametrize("step", ["collect_more_data", "replicate", "revise_plan"])
def test_a_step_other_than_write_paper_is_kept(step):
    verdict = {"next_step": step}
    next_step_after_failed_musts(verdict, [FailedMust(DATASET_FITNESS, "dataset", "x")])
    assert verdict == {"next_step": step}


def test_the_report_shows_the_failed_musts_beside_the_grade():
    must = FailedMust(DATASET_FITNESS, "dataset", "one cross-section")
    got = grade("supported", [], True, False, failed_musts=[must])
    verdict = {
        "hypothesis_id": "H1",
        "experiment_id": "H1-main",
        "verdict": "supported",
        "statement": "x",
        "gate": "primary",
        "reason": "r",
        "p_adjusted": 0.001,
    }
    text = "\n".join(
        render._hypothesis_lines(verdict, s.result("H1-main", "H1", s.SUPPORTED), got, {})
    )
    assert "- required step not met (dataset_fitness, dataset): one cross-section" in text


def test_a_limit_of_the_data_costs_no_point_and_the_report_lists_it_once(monkeypatch):
    verdict, got = judged(monkeypatch, LIMITED)
    _, plain = judged(monkeypatch)
    assert got["points"] == plain["points"] and got["notes"] == ["one cross-section", "bias"]
    assert verdict["next_step"] == "write_paper"
    bundle, _ = scenario.bundle()
    grades = {hid: {**g, "notes": got["notes"]} for hid, g in bundle.grade.items()}
    text = render.results_md(bundle.model_copy(update={"grade": grades}), s.plan())
    assert text.count("- one cross-section") == 1
    assert text.index("- one cross-section") < text.index("## Summary")


def test_a_failed_must_shared_by_hypotheses_opens_the_report_once():
    bundle, _ = scenario.bundle()
    must = {"kind": DATASET_FITNESS, "source": "dataset", "reason": "one cross-section"}
    grades = {hid: {**g, "failed_musts": [must]} for hid, g in bundle.grade.items()}
    grades["H9"] = {**next(iter(grades.values())), "failed_musts": [must]}
    text = render.results_md(bundle.model_copy(update={"grade": grades}), s.plan())
    assert text.count("- dataset_fitness (dataset): one cross-section") == 1
    assert text.index("one cross-section") < text.index("## Summary")
