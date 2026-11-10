"""The student report: a table with one row per hypothesis whose cells are the bundle's values, then
the timeline of the logged decisions. Code builds both and calls no model."""

import copy
import re

from logos_contract.artifacts import StoryDecision
from logos_contract.artifacts.evidence import CERTAINTY_OF_GRADE
from logos_contract.handoff import AnalysisPlan, EvidenceBundle

from logos_execution.report.render import ASSOCIATION_NOTE, fmt
from logos_execution.report.student import (
    NOT_AVAILABLE,
    student_report_md,
    summary_rows,
    timeline_lines,
)
from tests.report import scenario
from tests.report import support as s

CAUSAL = re.compile(
    r"\b(causes?|caused|causing|because of|due to|leads? to|results? in|makes?|drives?|raises?)\b",
    re.I,
)


def decision(action: str, **over) -> StoryDecision:
    fields = {"actor": "agent", "level": "auto", "outcome": "done", **over}
    return StoryDecision(action=action, **fields)


def with_estimate(bundle: EvidenceBundle, experiment_id: str, **fields) -> EvidenceBundle:
    results = copy.deepcopy(bundle.confirmatory_results)
    for result in results:
        if result["experiment_id"] == experiment_id:
            result["estimate"] = {**result["estimate"], **fields}
    return bundle.model_copy(update={"confirmatory_results": results})


def with_claim_type(claim_type: str) -> AnalysisPlan:
    raw = s.plan_json()
    for hypothesis in raw["hypotheses"]:
        hypothesis["claim_type"] = claim_type
    return AnalysisPlan.model_validate(raw)


def test_the_table_has_one_row_per_hypothesis_with_the_values_of_the_bundle():
    bundle, parts = scenario.bundle()
    rows = summary_rows(bundle, parts["plan"])
    assert [r[0] for r in rows] == [h["id"] for h in parts["plan"].hypotheses]
    by_id = {r[0]: r for r in rows}
    for result in bundle.confirmatory_results:
        estimate = result["estimate"]
        row = by_id[result["hypothesis_id"]]
        assert row[2] == estimate["n_used"]
        assert row[3] == (
            f"{fmt(estimate['value'])} [{fmt(estimate['ci_low'])}, {fmt(estimate['ci_high'])}]"
        )
    verdicts = {v["hypothesis_id"]: v["verdict"] for v in bundle.verdicts if v["gate"] != "fork"}
    assert all(by_id[hid][6] == word for hid, word in verdicts.items() if hid in by_id)


def test_a_changed_package_value_changes_the_cell():
    bundle, parts = scenario.bundle()
    before = {r[0]: r for r in summary_rows(bundle, parts["plan"])}
    changed = with_estimate(bundle, "H2-main", value=0.123, n_used=4321)
    after = {r[0]: r for r in summary_rows(changed, parts["plan"])}
    assert before["H2"][3] != after["H2"][3] and "0.123" in after["H2"][3]
    assert before["H2"][2] == 1000 and after["H2"][2] == 4321
    assert before["H1"] == after["H1"]


def test_the_standard_deviation_effect_comes_from_the_bundle_or_reads_not_available():
    bundle, parts = scenario.bundle()
    rows = {r[0]: r for r in summary_rows(bundle, parts["plan"])}
    d = next(e["d"] for e in bundle.robustness if e.get("kind") == "confounding_evalue")
    assert rows["H1"][4] == fmt(d)
    assert rows["H2"][4] == NOT_AVAILABLE


def test_the_ratio_is_the_odds_ratio_of_a_log_odds_estimate_only():
    bundle, parts = scenario.bundle()
    rows = {r[0]: r for r in summary_rows(bundle, parts["plan"])}
    assert rows["H1"][5] == NOT_AVAILABLE
    odds = with_estimate(bundle, "H1-main", metric="log_odds_ratio", value=0.0, ci_low=0.0)
    row = {r[0]: r for r in summary_rows(odds, parts["plan"])}["H1"]
    assert row[5].startswith("1 [1,")


def test_the_literature_range_shows_only_when_the_plan_carries_it():
    bundle, _ = scenario.bundle()
    raw = s.plan_json()
    assert {r[8] for r in summary_rows(bundle, AnalysisPlan.model_validate(raw))} == {NOT_AVAILABLE}
    raw["hypotheses"][0]["prior_effect_range"] = {
        "measure": "correlation",
        "low": 0.1,
        "high": 0.3,
        "card_ids": ["c1"],
    }
    rows = {r[0]: r for r in summary_rows(bundle, AnalysisPlan.model_validate(raw))}
    first = raw["hypotheses"][0]["id"]
    assert rows[first][8] == "0.1 to 0.3 (correlation)"
    assert [r[8] for k, r in rows.items() if k != first] == [NOT_AVAILABLE] * (len(rows) - 1)


def test_certainty_is_the_grade_with_every_reason_it_was_lowered():
    bundle, parts = scenario.bundle()
    rows = {r[0]: r for r in summary_rows(bundle, parts["plan"])}
    grade = bundle.grade["H1"]
    assert grade["reasons"]
    assert rows["H1"][7].startswith(
        f"Certainty: {CERTAINTY_OF_GRADE[grade['grade']].replace('_', ' ')} "
        f"(grade {grade['grade']}, {grade['points']} points)."
    )
    assert all(reason in rows["H1"][7] for reason in grade["reasons"])
    text = student_report_md(bundle, parts["plan"], [])
    assert "How certainty is computed" in text and "no step adds a point back" in text


def test_a_grade_c_reads_low_certainty_and_the_note_names_the_four_words():
    bundle, parts = scenario.bundle()
    grades = {**bundle.grade, "H1": {**bundle.grade["H1"], "grade": "C", "points": 2}}
    graded = bundle.model_copy(update={"grade": grades})
    rows = {r[0]: r for r in summary_rows(graded, parts["plan"])}
    assert rows["H1"][7].startswith("Certainty: low (grade C, 2 points).")
    text = student_report_md(graded, parts["plan"], [])
    note = next(line for line in text.splitlines() if line.startswith("How certainty"))
    assert "grade C is 2 points (low)" in note
    assert "high, moderate, low, very low" in note


def test_an_association_report_names_no_cause_and_says_so():
    bundle, _ = scenario.bundle()
    plan = with_claim_type("association")
    text = student_report_md(bundle, plan, [decision("execution.request_unseal")])
    assert "do not show that one thing causes the other" in text
    # the note that denies a cause is the one sentence allowed to name it
    body = text.replace(ASSOCIATION_NOTE, "")
    assert not CAUSAL.search(body), CAUSAL.search(body)
    # the matcher does find a cause when one is written
    assert CAUSAL.search("Working remote raises job satisfaction.")


def test_the_timeline_lists_each_decision_in_order_after_the_table():
    bundle, parts = scenario.bundle()
    decisions = [
        decision("execution.request_unseal", confirmed=True, actor="user", typed="go on"),
        decision("execution.explore.ask", reason="the plan names no subgroup"),
        decision("execution.confirm_candidates", affected=["candidates"], reason="a rule"),
    ]
    text = student_report_md(bundle, parts["plan"], decisions)
    assert text.index("## Summary of findings") < text.index("## Decision timeline")
    table = text.split("## Decision timeline", 1)[1]
    assert table.index("request unseal") < table.index("question in explore")
    assert table.index("question in explore") < table.index("confirm candidates")
    assert "| 1 | request unseal | you | done | none given | go on | none |" in table
    assert "the plan names no subgroup" in table and "| candidates |" in table
    assert "does not record which numbers" in table


def test_a_run_without_decisions_says_so():
    assert "The run logged no decisions." in timeline_lines([])
