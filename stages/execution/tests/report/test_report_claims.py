import copy

import pytest
from logos_contract.handoff import AnalysisPlan
from logos_contract.handoff_dataset import Finding, PairDimension, PairFitness

from logos_execution import judging
from logos_execution.report import render
from logos_execution.report.claims import (
    COVARIATE_WAIVED,
    DATASET_FITNESS,
    EMULATION_NOT_HELD,
    POPULATION_DIFFERS,
    POPULATION_LIMITED,
    POPULATION_NOT_FILTERED,
    PRIOR_KNOWLEDGE_NOT_RECORDED,
    FailedMust,
    _reads,
    _table_not_fit,
    assumption_notes,
    data_limits,
    failed_musts,
)
from logos_execution.report.grade import OBSERVATIONAL_NOTE, grade, lose_not_fresh_point
from logos_execution.report.headline import headline
from logos_execution.report.judge import next_step_after_failed_musts
from tests.report import scenario
from tests.report import support as s

OK = PairDimension(status="ok")
# The words the dataset stage writes for a pair (its measurement and generalisation sides).
MEASURED = "RemoteWork is a proxy for what the question asks"
GENERAL = "the sample (self_selected) does not stand for the larger set"
LIMITS = {
    "measurement": PairDimension(status="limited", reason=MEASURED),
    "generalisation": PairDimension(status="limited", reason=GENERAL),
}


def _pair(ceiling="association", exposure="RemoteWork", outcome="JobSat_score", **sides):
    """The fitness of one pair; by default the pair the program of H1 reads."""
    sides = {
        name: sides.get(name, OK)
        for name in (
            "timing",
            "measurement",
            "sample_strength",
            "missing",
            "positivity",
            "cluster",
            "generalisation",
        )
    }
    return PairFitness(exposure=exposure, outcome=outcome, claim_ceiling=ceiling, **sides)


def _paired(*pairs):
    return s.snapshot().model_copy(update={"pair_fitness": list(pairs)})


def _with_findings(snapshot, *findings):
    return snapshot.model_copy(update={"findings": [Finding(**f) for f in findings]})


FIT = _paired(_pair())
LIMITED = _paired(_pair(**LIMITS))
UNFIT = _paired(_pair("descriptive", **LIMITS))
COPY = {
    "id": "near_copy:WorkExp+Age",
    "check_id": "near_copy",
    "category": "plausibility",
    "columns": ["WorkExp", "Age"],
    "text": "WorkExp and Age move almost together",
}
COPIED = _with_findings(LIMITED, COPY)
EMULATION = {
    "limitations": [
        {"kind": "emulation_not_held", "text": "The target trial emulation does not hold."}
    ]
}
POPULATION = [{"column": "JobSat_score", "requirement": "Population: developers in US"}]
# the question names a population that no filter of the plan applies
UNFILTERED = [
    {"column": "Country", "requirement": "Population: developers in US", "why": "not_filtered"}
]
WAIVED = {"Age": 'the researcher wrote: "drop the last variable"'}
NOT_RECORDED = {"status": "not_recorded", "text": "", "reason": "the researcher chose not to say"}

# What each failed requirement changes in the plan item or the snapshot.
KINDS = {
    DATASET_FITNESS: {"snapshot": UNFIT},
    EMULATION_NOT_HELD: {"item": {"dag": EMULATION}},
    POPULATION_LIMITED: {"item": {"population_limitations": POPULATION}},
    POPULATION_NOT_FILTERED: {"item": {"population_limitations": UNFILTERED}},
    PRIOR_KNOWLEDGE_NOT_RECORDED: {"item": {"prior_knowledge": NOT_RECORDED}},
    COVARIATE_WAIVED: {"item": {"waived_covariates": WAIVED}},
}


def item(**over):
    return {**copy.deepcopy(s.plan_json()["hypotheses"][0]), **over}


def judged(monkeypatch, snapshot=FIT, over=None, extra=None, dry_runs=None):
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
    judging.judge_results(None, None, dry_runs)
    h1 = next(v for v in stored["verdicts"] if v["experiment_id"] == "H1-main")
    return h1, stored["grades"]["H1-main"]


def test_a_run_with_no_failed_must_has_the_grade_dict_it_had_before(monkeypatch):
    verdict, got = judged(monkeypatch)
    assert failed_musts(FIT, item()) == []
    assert set(got) == {"grade", "points", "reasons", "notes"}
    assert got == grade("supported", [], True, False) and got["reasons"] == []
    assert got["notes"] == [OBSERVATIONAL_NOTE] and got["grade"] == "A"
    assert verdict["next_step"] == "write_paper" and "next_step_note" not in verdict


@pytest.mark.parametrize("kind", list(KINDS))
def test_a_failed_must_is_found_once_by_its_kind(kind):
    change = KINDS[kind]
    found = failed_musts(change.get("snapshot", FIT), item(**change.get("item", {})))
    assert [m.kind for m in found] == [kind]
    assert found[0].reason


def test_a_workbench_design_that_never_asks_prior_knowledge_is_not_charged_for_it(monkeypatch):
    assert failed_musts(FIT, item(prior_knowledge=NOT_RECORDED, workbench=True)) == []
    _, charged = judged(monkeypatch, over={"prior_knowledge": NOT_RECORDED})
    _, free = judged(monkeypatch, over={"prior_knowledge": NOT_RECORDED, "workbench": True})
    # positive control: the same unrecorded answer outside the workbench costs its point
    assert charged["points"] == free["points"] - 1
    assert "failed_musts" not in free


def test_the_label_of_a_main_hypothesis_costs_no_point(monkeypatch):
    _, plain = judged(monkeypatch)
    _, labelled = judged(monkeypatch, over={"label": "exploratory"})
    assert labelled["points"] == plain["points"] == 4
    assert not any("exploratory" in reason for reason in labelled["reasons"])
    # a claim seen before costs one point, once, however the design labelled it for that reason
    seen = lose_not_fresh_point(labelled)
    assert seen["points"] == 3 and lose_not_fresh_point(seen) == seen


def test_the_reasons_of_each_kind_say_what_failed():
    assert failed_musts(UNFIT, item())[0].reason == f"{MEASURED}; {GENERAL}"
    assert failed_musts(UNFIT, item())[0].source == "dataset"
    assert failed_musts(FIT, item(dag=EMULATION))[0].reason.startswith("The target trial")
    assert "JobSat_score" in failed_musts(FIT, item(population_limitations=POPULATION))[0].reason
    assert "chose not to say" in failed_musts(FIT, item(prior_knowledge=NOT_RECORDED))[0].reason
    waived = failed_musts(FIT, item(waived_covariates=WAIVED))[0]
    assert waived.source == "experiment_design" and "Age" in waived.reason
    assert "drop the last variable" in waived.reason


def test_a_table_with_too_few_rows_fails_the_dataset_requirement_with_its_reason():
    reason = "150 rows are complete, fewer than the 200 a split needs"
    small = FIT.model_copy(update={"split": {"code": "too_few_rows", "reason": reason}})
    assert [(m.kind, m.source, m.reason) for m in failed_musts(small, item())] == [
        (DATASET_FITNESS, "dataset", reason)
    ]
    # positive control: a table with too few units is a limit, not a failure
    units = FIT.model_copy(update={"split": {"code": "too_few_units", "reason": "few units"}})
    assert failed_musts(units, item()) == []


def _mapped(*rows):
    return FIT.model_copy(update={"question_map": list(rows)})


def test_a_question_with_no_column_for_its_exposure_or_outcome_fails_with_that_reason():
    gap = _mapped(
        {"kind": "outcome", "coverage": "gap", "column": None},
        {"kind": "exposure", "coverage": "gap", "column": None},
    )
    (must,) = failed_musts(gap, item())
    assert must.kind == DATASET_FITNESS
    assert must.reason == "no column covers the exposure and outcome"
    # positive control: a proxy and a covariate with no column are limits, not failures
    fine = _mapped(
        {"kind": "exposure", "coverage": "proxy", "column": "RemoteWork"},
        {"kind": "outcome", "coverage": "exact", "column": "JobSat_score"},
        {"kind": "covariate", "coverage": "gap", "column": None},
    )
    assert failed_musts(fine, item()) == []


def test_a_population_limit_on_another_column_or_a_recorded_prior_is_not_a_failure():
    other = [{"column": "Country", "requirement": "x"}]
    recorded = {"status": "recorded", "text": "a chart", "reason": ""}
    assert failed_musts(FIT, item(population_limitations=other, prior_knowledge=recorded)) == []


def test_a_limit_of_the_data_is_a_note_and_fails_no_requirement():
    assert failed_musts(LIMITED, item()) == []
    assert data_limits(LIMITED) == [MEASURED, GENERAL] and data_limits(FIT) == []


NOT_ASSESSED = (
    "The limits of the data were not assessed: this dataset snapshot records no screening findings "
    "and no fitness of the exposure and outcome pairs, so the absence of limits here does not mean "
    "the data have none."
)


def test_a_snapshot_with_no_limits_of_the_table_and_no_pairs_says_its_limits_were_not_assessed():
    saved = s.snapshot()
    assert not saved.table_limits and not saved.pair_fitness
    assert data_limits(saved) == [NOT_ASSESSED]
    # a finding is a fact about a column, not a statement of how far the data can carry a claim
    assert data_limits(_with_findings(saved, COPY)) == [NOT_ASSESSED]
    # positive control: a record of either kind is an assessment, and a clean pair states no limit
    assert data_limits(FIT) == []
    table = saved.model_copy(update={"table_limits": ["one cross-section"]})
    assert data_limits(table) == ["one cross-section"]


def test_the_limits_of_the_table_and_of_the_pairs_are_read_together_each_once():
    snapshot = LIMITED.model_copy(update={"table_limits": ["one cross-section", GENERAL]})
    assert data_limits(snapshot) == ["one cross-section", GENERAL, MEASURED]
    assert failed_musts(snapshot, item()) == []  # a limit of the table is a note, not a failure


def test_limits_that_were_not_assessed_reach_the_report_and_cost_no_point(monkeypatch):
    _, got = judged(monkeypatch, snapshot=s.snapshot())
    assert got["notes"] == [OBSERVATIONAL_NOTE, NOT_ASSESSED]
    assert got["grade"] == judged(monkeypatch)[1]["grade"]


def test_each_limit_of_the_pairs_is_shown_once_and_the_time_order_is_not_one_of_them():
    timing = PairDimension(status="unknown", reason="the order of the columns is not known")
    snapshot = _paired(_pair(timing=timing, **LIMITS), _pair(outcome="Other", **LIMITS))
    assert data_limits(snapshot) == [MEASURED, GENERAL]


def test_a_pair_the_hypothesis_does_not_read_is_a_limit_and_fails_no_requirement():
    other = _paired(_pair("descriptive", outcome="ConvertedCompYearly", **LIMITS))
    assert failed_musts(other, item()) == []
    assert data_limits(other) == [MEASURED, GENERAL]


def test_a_pair_that_can_only_be_described_says_so_when_no_side_gives_a_reason():
    (found,) = failed_musts(_paired(_pair("descriptive")), item())
    assert found.kind == DATASET_FITNESS
    assert found.reason == "RemoteWork and JobSat_score cannot be tested"


def test_an_anomaly_on_a_column_the_hypothesis_reads_fails_a_requirement_and_one_elsewhere_not():
    (found,) = failed_musts(COPIED, item())
    assert found.kind == DATASET_FITNESS and found.reason == COPY["text"]
    elsewhere = COPY | {"columns": ["Country2", "Age2"]}
    assert failed_musts(_with_findings(LIMITED, elsewhere), item()) == []


ASSUMED = {
    "id": "measure_assumed:Age",
    "check_id": "measure_assumed",
    "category": "conformance",
    "columns": ["Age"],
    "text": "Age holds whole numbers and is read as a count",
}


@pytest.mark.parametrize("kind", ["near_copy", "scale_shift", "unit_break", "outside_scope"])
def test_a_defect_on_a_column_the_hypothesis_reads_still_fails_the_requirement(kind):
    snapshot = _with_findings(LIMITED, {**COPY, "check_id": kind, "text": "defect"})
    (found,) = failed_musts(snapshot, item())
    assert found.kind == DATASET_FITNESS and found.reason == "defect"


@pytest.mark.parametrize("kind", ["scale_shift", "unit_break"])
def test_a_program_that_reads_only_the_grouping_column_does_not_meet_the_defect(kind):
    anomaly = {"kind": kind, "columns": ["income", "region"]}
    assert not _reads(anomaly, {"region", "age"})
    assert _reads(anomaly, {"income"})  # positive control: the mismeasured column is read


def test_a_map_with_no_row_of_the_exposure_or_the_outcome_is_not_fit():
    snapshot = _with_findings(LIMITED).model_copy(
        update={"question_map": [{"kind": "outcome", "coverage": "exact", "column": "y"}]}
    )
    assert _table_not_fit(snapshot) == ["no column covers the exposure"]
    both = [
        {"kind": "exposure", "coverage": "exact", "column": "x"},
        {"kind": "outcome", "coverage": "exact", "column": "y"},
    ]
    assert _table_not_fit(snapshot.model_copy(update={"question_map": both})) == []  # control
    assert _table_not_fit(snapshot.model_copy(update={"question_map": []})) == []  # records none


EXAM_COPY = {
    "id": "near_copy:exam_score+final_course_mark",
    "check_id": "near_copy",
    "category": "plausibility",
    "columns": ["exam_score", "final_course_mark"],
    "text": "exam_score and final_course_mark move almost together",
}
EXAM_PROGRAM = {"outcome": ["exam_score"], "exposure": ["RemoteWork"], "covariates": ["Age"]}


def _exam_item(**program):
    base = item()
    return {**base, "program": {**base["program"], **EXAM_PROGRAM, "transforms": [], **program}}


def test_a_near_copy_with_one_column_read_is_a_note_and_the_next_step_stays(monkeypatch):
    snapshot = _with_findings(LIMITED, EXAM_COPY)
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
    snapshot = _with_findings(LIMITED, EXAM_COPY)
    both = _exam_item(covariates=["final_course_mark"])
    (found,) = failed_musts(snapshot, both)
    assert found.kind == DATASET_FITNESS and found.reason == EXAM_COPY["text"]
    assert assumption_notes(snapshot, both) == []
    verdict, _ = judged(monkeypatch, snapshot, {"program": both["program"]})
    # the plan can repair the column or read another, so the step revises the plan
    assert verdict["next_step"] == "revise_plan"
    assert "an anomaly of a column the hypothesis reads" in verdict["next_step_note"]


def test_an_assumed_measure_is_a_note_and_fails_no_requirement():
    snapshot = _with_findings(LIMITED, ASSUMED)
    assert failed_musts(snapshot, item()) == []
    assert assumption_notes(snapshot, item()) == [ASSUMED["text"]]
    elsewhere = _with_findings(LIMITED, ASSUMED | {"columns": ["Other9"]})
    assert assumption_notes(elsewhere, item()) == []


def test_all_kinds_together_are_one_failure_each():
    both: dict = {}
    for change in KINDS.values():
        for k, v in change.get("item", {}).items():
            # two kinds read rows of the same list: the item holds the rows of both
            both[k] = [*both[k], *v] if isinstance(v, list) and k in both else v
    assert len(failed_musts(UNFIT, item(**both))) == len(KINDS)


#: The step that can meet each failed requirement: other rows, another plan, or unseen rows.
STEPS = {
    DATASET_FITNESS: "collect_more_data",
    EMULATION_NOT_HELD: "revise_plan",
    POPULATION_LIMITED: "collect_more_data",
    POPULATION_NOT_FILTERED: "revise_plan",
    PRIOR_KNOWLEDGE_NOT_RECORDED: "replicate",
    COVARIATE_WAIVED: "revise_plan",
}


@pytest.mark.parametrize("kind", list(KINDS))
def test_each_kind_lowers_the_grade_and_the_next_step_and_leaves_the_verdict(monkeypatch, kind):
    before, grade_before = judged(monkeypatch)
    change = KINDS[kind]
    after, grade_after = judged(monkeypatch, change.get("snapshot", FIT), change.get("item"))
    assert grade_after["points"] == grade_before["points"] - 1
    assert len(grade_after["reasons"]) == len(grade_before["reasons"]) + 1
    assert grade_after["failed_musts"][0]["kind"] == kind
    assert before["next_step"] == "write_paper"
    assert after["next_step"] == STEPS[kind] and kind in after["next_step_note"]
    assert f"changes it to {STEPS[kind]}:" in after["next_step_note"]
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


def test_an_unfiltered_population_sends_the_claim_back_to_choose_its_rows(monkeypatch):
    # the question names workclass and the plan chose no level: replicating the same plan would
    # speak for every row again, so the step is to choose the rows
    change = KINDS[POPULATION_NOT_FILTERED]
    verdict, _ = judged(monkeypatch, FIT, change["item"])
    assert verdict["next_step"] == "revise_plan"
    assert "the next plan chooses its rows" in verdict["next_step_note"]
    # positive control: when the first failed requirement is one only unseen rows meet, the
    # step is a replication
    prior = KINDS[PRIOR_KNOWLEDGE_NOT_RECORDED]
    assert judged(monkeypatch, FIT, prior["item"])[0]["next_step"] == "replicate"


def test_the_first_failed_requirement_sets_the_step_and_the_note_names_them_all():
    verdict = {"next_step": "write_paper"}
    failed = [
        FailedMust(POPULATION_NOT_FILTERED, "experiment_design", "x"),
        FailedMust(PRIOR_KNOWLEDGE_NOT_RECORDED, "experiment_design", "y"),
    ]
    next_step_after_failed_musts(verdict, failed)
    assert verdict["next_step"] == "revise_plan"
    assert "population_not_filtered, prior_knowledge_not_recorded" in verdict["next_step_note"]


def _dry_run(differs):
    """The dry run of H1-main as cont10 saw it: 313 incomplete rows against 17444 complete."""
    check = {"complete_rows": 17444, "incomplete_rows": 313, "differs": differs, "variables": []}
    return {"H1-main": {"missingness": {"complete_vs_incomplete": check}}}


def test_incomplete_rows_that_differ_reach_the_grade_notes_and_cost_nothing(monkeypatch):
    plain, plain_grade = judged(monkeypatch, dry_runs=_dry_run([]))
    verdict, got = judged(monkeypatch, dry_runs=_dry_run(["education_num", "race"]))
    note = (
        "313 rows with a missing value were left out, and they differ from the 17444 complete "
        "rows on education_num, race: the estimate describes the complete rows and may not hold "
        "for the rows left out"
    )
    assert note in got["notes"]
    # positive control: rows left out that differ on nothing add no note
    assert not any("rows with a missing value" in n for n in plain_grade["notes"])
    # a note: no point, no gate, no other step
    assert got["points"] == plain_grade["points"] and got["grade"] == plain_grade["grade"]
    assert verdict["next_step"] == plain["next_step"] == "write_paper"
    assert verdict["verdict"] == plain["verdict"]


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
    assert got["points"] == plain["points"]
    assert got["notes"] == [OBSERVATIONAL_NOTE, MEASURED, GENERAL]
    assert verdict["next_step"] == "write_paper"
    bundle, _ = scenario.bundle()
    grades = {hid: {**g, "notes": got["notes"]} for hid, g in bundle.grade.items()}
    text = render.results_md(bundle.model_copy(update={"grade": grades}), s.plan())
    assert text.count(f"- {GENERAL}") == 1
    assert text.index(f"- {GENERAL}") < text.index("## Summary")


def test_a_failed_must_shared_by_hypotheses_opens_the_report_once():
    bundle, _ = scenario.bundle()
    must = {"kind": DATASET_FITNESS, "source": "dataset", "reason": "one cross-section"}
    grades = {hid: {**g, "failed_musts": [must]} for hid, g in bundle.grade.items()}
    grades["H9"] = {**next(iter(grades.values())), "failed_musts": [must]}
    text = render.results_md(bundle.model_copy(update={"grade": grades}), s.plan())
    assert text.count("- dataset_fitness (dataset): one cross-section") == 1
    assert text.index("one cross-section") < text.index("## Summary")


def test_a_population_the_plan_did_not_filter_fails_and_says_what_the_result_speaks_for():
    (must,) = failed_musts(FIT, item(population_limitations=UNFILTERED))
    assert (must.kind, must.source) == (POPULATION_NOT_FILTERED, "experiment_design")
    assert must.reason == (
        "the question names Population: developers in US through Country and no level of it was "
        "chosen, so the result speaks for every row of the table"
    )
    # positive control: the same column under a filter the researcher did not approve is a limit
    unconfirmed = [{**UNFILTERED[0], "why": "unconfirmed"}]
    assert failed_musts(FIT, item(population_limitations=unconfirmed)) == []


def _said(*differs, reason=None, rows="every row of the table"):
    return {"rows_words": rows, "differs": list(differs), "reason": reason, "words": "-"}


ASKED = "the question asks about Working adults (workclass is one of Private)"
NOT_CONFIRMED = {"kind": "unconfirmed", "column": "workclass", "words": f"{ASKED}, and not sure"}
OTHER = {"kind": "other_levels", "column": "workclass", "words": f"{ASKED}, and other rows"}


def test_rows_the_researcher_did_not_confirm_fail_once_the_plan_says_what_they_speak_for():
    # cont10: the question named working adults, the row was unconfirmed and the claim was silent
    (must,) = failed_musts(FIT, item(speaks_for=_said(NOT_CONFIRMED)))
    assert (must.kind, must.source) == (POPULATION_NOT_FILTERED, "experiment_design")
    assert must.reason == f"the result speaks for every row of the table: {ASKED}, and not sure"
    # code's statement replaces the old not-filtered rows, so the same gap is not charged twice
    both = item(speaks_for=_said(NOT_CONFIRMED), population_limitations=UNFILTERED)
    assert [m.kind for m in failed_musts(FIT, both)] == [POPULATION_NOT_FILTERED]
    # positive control: rows that match the question fail nothing
    assert (
        failed_musts(FIT, item(speaks_for=_said(rows="the rows where workclass is one of P"))) == []
    )


def test_other_rows_than_the_question_names_are_a_failed_must_with_the_agents_reason():
    rows = "the rows where workclass is one of Self-emp"
    (must,) = failed_musts(FIT, item(speaks_for=_said(OTHER, reason="few rows", rows=rows)))
    assert must.kind == POPULATION_DIFFERS
    assert (
        must.reason
        == f"the result speaks for {rows}: {ASKED}, and other rows (the agent's reason: few rows)"
    )
    two = failed_musts(FIT, item(speaks_for=_said(NOT_CONFIRMED, OTHER)))
    assert [m.kind for m in two] == [POPULATION_NOT_FILTERED, POPULATION_DIFFERS]


def test_the_headline_says_whom_the_result_speaks_for_only_when_the_rows_differ():
    rule = {"direction": "> 0", "sesoi": 1.0, "metric": "linear_coefficient", "alpha": 0.05}
    verdict = {"verdict": "supported", "assessment": {"value": "supported"}}
    estimate = {"metric": "linear_coefficient", "value": 2.0, "ci_low": 1.5, "ci_high": 2.5}
    plain = {"decision_rule": rule, "rivals": [], "claim_type": "association"}
    said = headline(verdict, {**plain, "speaks_for": _said(NOT_CONFIRMED)}, {"estimate": estimate})
    assert said["text"].endswith(f" It speaks for every row of the table: {ASKED}, and not sure.")
    matched = {**plain, "speaks_for": _said(rows="the rows where workclass is one of Private")}
    # positive control: rows that match the question add nothing to the headline
    assert (
        headline(verdict, matched, {"estimate": estimate})["text"]
        == headline(verdict, plain, {"estimate": estimate})["text"]
    )
    assert "speaks for" not in headline(verdict, plain, {"estimate": estimate})["text"]


def test_the_headline_says_a_concept_a_column_only_stands_in_for_and_charges_no_point():
    rule = {"direction": "> 0", "sesoi": 1.0, "metric": "linear_coefficient", "alpha": 0.05}
    verdict = {"verdict": "supported", "assessment": {"value": "supported"}}
    estimate = {"metric": "linear_coefficient", "value": 2.0, "ci_low": 1.5, "ci_high": 2.5}
    proxy = "The column hours stands in for work effort (a proxy)."
    said = {**_said(), "measures_words": proxy}
    hypothesis = {"decision_rule": rule, "rivals": [], "speaks_for": said}
    assert headline(verdict, hypothesis, {"estimate": estimate})["text"].endswith(f" {proxy}")
    # the dataset stage's measurement check grades the pair; the proxy is stated, not charged
    assert failed_musts(FIT, item(speaks_for=said)) == []


def test_rows_other_than_the_question_names_send_the_claim_back_to_the_plan(monkeypatch):
    # replicating the same plan would speak for the same other rows, so the step is the plan
    before, grade_before = judged(monkeypatch)
    rows = "the rows where workclass is one of Self-emp"
    after, grade_after = judged(monkeypatch, FIT, {"speaks_for": _said(OTHER, rows=rows)})
    assert grade_after["points"] == grade_before["points"] - 1
    assert grade_after["failed_musts"][0]["kind"] == POPULATION_DIFFERS
    assert after["next_step"] == "revise_plan" and POPULATION_DIFFERS in after["next_step_note"]
    assert "keeps other rows than the question names" in after["next_step_note"]
    assert after["verdict"] == before["verdict"]
    # positive control: a kind with no step of its own falls back to a replication
    assert FailedMust("no_such_kind", "x", "y").next_step()[0] == "replicate"
