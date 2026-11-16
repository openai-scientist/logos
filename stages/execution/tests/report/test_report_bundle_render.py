import json
import re

import pytest
from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import EvidenceBundle, NextStepKind, content_hash

from logos_execution.report.bundle import _robustness
from logos_execution.report.iceman import rate
from logos_execution.report.judge import _WITHOUT_MARGIN
from logos_execution.report.package import replicator_report
from logos_execution.report.render import (
    _PLAIN_VERDICT,
    _TIER_WORDS,
    _margin_note,
    _plain_claim,
    fmt,
    results_md,
)
from tests.report import scenario
from tests.report import support as s

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:e[+-]?\d+)?(?![\w])")


def bundle_numbers(bundle: EvidenceBundle) -> set[str]:
    found: set[str] = set()

    def walk(value):
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int):
            found.add(str(value))
        elif isinstance(value, float):
            found.update({fmt(value), format(value, ".3g"), str(value)})
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(json.loads(bundle.model_dump_json(by_alias=True)))
    return found


def test_the_bundle_validates_and_fills_every_field():
    bundle, p = scenario.bundle()
    EvidenceBundle.model_validate(bundle.model_dump(by_alias=True, mode="json"))
    assert [r["experiment_id"] for r in bundle.confirmatory_results] == [
        "H1-main",
        "H2-main",
        "H3-main",
    ]
    assert [v["hypothesis_id"] for v in bundle.verdicts][:3] == ["H1", "H2", "H3"]
    assert set(bundle.grade) == {"H1", "H2", "H3"}
    assert bundle.grade["H1"] == p["grades"]["H1-main"]
    kinds = [r["kind"] for r in bundle.robustness]
    assert {"fork", "validation", "negative_control", "confounding_evalue", "post_hoc"} <= set(
        kinds
    )
    assert "missing_data" in kinds
    assert [c.claim_key for c in bundle.candidates] == [c.claim_key for c in p["candidates"]]
    assert len(bundle.tables_and_figures) == len(s.plan().figure_slots)
    assert bundle.replication_package["lock"]["id"] == s.lock().id
    assert bundle.replicator_report["all_equal"] is True
    assert bundle.envelope_log == [{"event": "unseal", "approved_by": "auto"}]
    assert bundle.tried_ledger[0]["procedure"] == "subgroup_scan"
    assert bundle.diagnostics == []


def test_pinned_holds_the_content_hashes_of_snapshot_plan_and_lock():
    bundle, _ = scenario.bundle()
    assert bundle.pinned == {
        s.snapshot().id: content_hash(s.snapshot()),
        s.plan().id: content_hash(s.plan()),
        s.lock().id: content_hash(s.lock()),
    }


def test_the_content_hash_is_stable_for_equal_inputs_and_changes_with_them():
    first, _ = scenario.bundle()
    second, _ = scenario.bundle()
    assert content_hash(first) == content_hash(second)
    third, _ = scenario.bundle(version=2)
    assert content_hash(third) != content_hash(first)


def test_next_step_is_the_primary_row_next_step():
    bundle, _ = scenario.bundle()
    assert bundle.next_step is NextStepKind.write_paper
    assert not any(d.get("kind") == "next_step" for d in bundle.deviation_log)


@pytest.mark.parametrize("raw", ["bogus", None])
def test_a_missing_or_invalid_next_step_is_none_and_the_reason_is_in_the_deviation_log(raw):
    verdicts = [dict(v) for v in scenario.parts()["verdicts"]]
    verdicts[0]["next_step"] = raw
    bundle, _ = scenario.bundle(verdicts=verdicts)
    assert bundle.next_step is None
    [entry] = [d for d in bundle.deviation_log if d.get("kind") == "next_step"]
    assert "primary" in entry["reason"]


def test_the_report_names_every_hypothesis_verdict_and_grade():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())
    for verdict in bundle.verdicts[:3]:
        assert f"## {verdict['hypothesis_id']}" in text
        assert f"- Verdict: {verdict['verdict']}" in text
        grade = bundle.grade[verdict["hypothesis_id"]]
        assert f"- Grade: {grade['grade']}" in text
        for reason in grade["reasons"]:
            assert reason in text
    assert "Confounding E-value for H1" in text and "explain the estimate away" in text
    assert "Negative control for H1" in text
    assert "age tertiles" in text and "rank_family used" in text
    assert "Next step: Write the paper." in text


def test_the_report_opens_with_one_summary_row_per_hypothesis():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())
    summary = text.split("## Summary", 1)[1].split("\n## ", 1)[0]
    assert text.index("## Summary") < text.index("## H1")
    for verdict in bundle.verdicts[:3]:
        hid = verdict["hypothesis_id"]
        row = next(line for line in summary.splitlines() if line.startswith(f"| {hid} |"))
        assert f"| {verdict['verdict']} |" in row and f"| {bundle.grade[hid]['grade']} |" in row
    assert "- Replicator:" in summary and "- Next step: Write the paper." in summary
    validations = [e for e in bundle.robustness if e.get("kind") == "validation"]
    assert validations
    for entry in validations:
        row = next(
            line
            for line in summary.splitlines()
            if line.startswith(f"| {entry['hypothesis_id']} |")
        )
        main = next(
            v for v in bundle.verdicts if v["experiment_id"] == f"{entry['hypothesis_id']}-main"
        )
        word = "agrees" if entry["verdict"] == main["verdict"] else "differs"
        assert f"| {entry['verdict']} ({word}) |" in row


def test_the_report_says_plainly_that_an_unsealed_tier_is_weaker():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())

    def tier(claim: str) -> str:
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith(f"- {claim}"))
        return next(line for line in lines[start + 1 :] if line.startswith("  - Tier"))

    reserve, touched = tier("remotework*country"), tier("remotework*orgsize")
    assert "weaker" not in reserve and "weaker than a reserve or replicated" in touched


def test_every_number_in_the_report_is_a_number_of_the_bundle_or_the_plan():
    bundle, _ = scenario.bundle()
    plan = s.plan()
    text = results_md(bundle, plan)
    # the confidence level of the registry, printed in the interval headers; the margins and the
    # size of the family, which the plan fixed before any result
    margins = {fmt(h["decision_rule"].get("sesoi")) for h in plan.hypotheses}
    family = {fmt(len(plan.family_structure.get("order") or []))}
    allowed = bundle_numbers(bundle) | {f"{CI_LEVEL * 100:.0f}", "90"} | margins | family
    stray = [n for n in NUMBER.findall(text) if n not in allowed]
    assert stray == []
    assert NUMBER.findall(text)  # the check saw numbers


def test_a_candidate_prints_its_credibility_rating_labelled_as_an_adaptation():
    p = scenario.parts()
    record = rate(
        timing="before",
        test={"computed": True, "p_one_sided": 0.0005, "sign_agrees": True, "p_adjusted": 0.4},
        entry={"surprise": True, "noise_bar": 2.5},
    )
    first, second = p["candidates"]
    rated = first.model_copy(
        update={"details": {**first.details, "card": {**first.details["card"], "iceman": record}}}
    )
    bundle, _ = scenario.bundle(candidates=[rated, second])
    text = results_md(bundle, s.plan())
    assert "highest rating the form allows: moderate" in text
    assert "adaptation of ICEMAN version 1.1, a form for effect modification in randomised" in text
    assert "Direction hypothesised beforehand: Definitely no" in text
    assert text.count("Credibility of the modification") == 1  # the unrated candidate prints none
    allowed = bundle_numbers(bundle) | {f"{CI_LEVEL * 100:.0f}", "90"}
    assert [n for n in NUMBER.findall(text) if n not in allowed] == []


def test_a_run_without_estimates_still_renders():
    results = {
        "H1-main": s.result("H1-main", "H1", None),
        "H2-main": s.result("H2-main", "H2", None),
        "H3-main": s.result("H3-main", "H3", None),
    }
    from logos_execution.report.grade import grade
    from logos_execution.report.judge import judge

    verdicts = judge(s.plan(), results)
    grades = {v["experiment_id"]: grade(v["verdict"], [], True, False) for v in verdicts}
    bundle, _ = scenario.bundle(
        verdicts=verdicts,
        results=results,
        grades=grades,
        evalues={},
        candidates=[],
        tried_ledger=[],
        post_hoc=[],
        deviation_log=[],
        dry_runs={},
    )
    text = results_md(bundle, s.plan())
    assert "- Verdict: not_computed" in text and "no estimate" in text
    assert "None recorded." in text and "Nothing was tried." in text
    assert bundle.next_step is NextStepKind.revise_plan


def test_a_candidate_that_failed_its_confirmation_is_shown_as_not_a_finding():
    bundle, _ = scenario.bundle()
    entry = {
        **bundle.tried_ledger[0],
        "candidate": "C9",
        "candidate_outcome": "not confirmed on the reserve rows",
    }
    failed = bundle.model_copy(update={"tried_ledger": [*bundle.tried_ledger, entry]})
    text = results_md(failed, s.plan())
    line = next(line for line in text.splitlines() if line.startswith("- C9"))
    assert "not confirmed on the reserve rows" in line and "It is not a finding." in line
    assert "C9: not confirmed on the reserve rows" in text  # its row of the ledger table


def test_a_signal_set_aside_shows_its_reason_in_the_ledger_table():
    bundle, _ = scenario.bundle()
    entry = {**bundle.tried_ledger[0], "set_aside": "the level merges many small countries"}
    aside = bundle.model_copy(update={"tried_ledger": [*bundle.tried_ledger, entry]})
    text = results_md(aside, s.plan())
    assert "| set aside: the level merges many small countries |" in text


def test_only_reserve_and_replicated_candidates_are_called_held_back():
    bundle, _ = scenario.bundle()
    summary = results_md(bundle, s.plan()).split("## Summary", 1)[1].split("\n## ", 1)[0]
    line = next(x for x in summary.splitlines() if x.startswith("- Candidates from the"))
    strong, weaker = line.split("checked only on rows already opened", 1)
    assert "confirmed" not in line and "|" not in line
    assert "1 held on rows kept back" in strong and "remotework*country and jobsat" in strong
    assert "remotework*orgsize" not in strong and "remotework*orgsize" in weaker


def test_the_exploration_findings_are_grouped_by_how_strongly_they_hold():
    bundle, _ = scenario.bundle()
    found = results_md(bundle, s.plan()).split("## What this study found", 1)[1]
    found = found.split("## Summary", 1)[0]
    held, weaker = (
        next(x for x in found.splitlines() if x.startswith(f"- {head}"))
        for head in ("Held on rows kept back", "Checked only on rows already opened")
    )
    assert "remotework*country and jobsat (higher with higher)" in held
    assert "remotework*orgsize" in weaker and "remotework*orgsize" not in held
    assert "|" not in found.split("worth a new study", 1)[1]
    assert "none of them shows that one causes the other" in found


def test_a_p_value_below_one_in_a_thousand_reads_as_a_bound_and_the_stored_number_is_kept():
    from logos_execution.report.judge import p_text
    from logos_execution.report.render import fmt_p

    assert p_text(0.0) == "< 0.001" and p_text(8.4e-90) == "< 0.001"
    assert p_text(0.0214) == "0.0214" and p_text(0.001) == "0.001"
    assert fmt_p(0.0) == "< 0.001" and fmt_p(3.373e-156) == "< 0.001"
    assert fmt_p(0.02145) == "0.02145" and fmt_p(None) == "none"
    bundle, _ = scenario.bundle()
    results = [dict(r) for r in bundle.confirmatory_results]
    results[0]["estimate"] = {**results[0]["estimate"], "p_value": 0.0}
    tiny = bundle.model_copy(update={"confirmatory_results": results})
    text = results_md(tiny, s.plan())
    row = next(x for x in text.splitlines() if x.startswith("| H1-main |"))
    assert "| < 0.001 |" in row and "| 0 |" not in row
    assert tiny.confirmatory_results[0]["estimate"]["p_value"] == 0.0


def test_a_replicator_that_did_not_run_is_not_presented_as_a_run():
    bundle, _ = scenario.bundle(
        replicator={**replicator_report(scenario.parts()["package"], {}), "ran": False}
    )
    text = results_md(bundle, s.plan())
    summary = text.split("## Summary", 1)[1].split("\n## ", 1)[0]
    assert "- Replicator: the replicator did not run." in summary
    section = text.split("## Replicator", 1)[1]
    assert section.lstrip().startswith("The replicator did not run.")
    assert "| Entry |" not in section


def test_a_flagged_missingness_enters_the_diagnostics_and_the_report():
    p = scenario.parts()
    flagged = {
        "experiment_id": "H1-main",
        "flag": "differential_missingness",
        "sentence": "In H1-main, the outcome is missing more often in the arm 'b' than in 'a'.",
    }
    dry_runs = {**p["dry_runs"], "H1-main": {**p["dry_runs"]["H1-main"], "missingness": flagged}}
    bundle, _ = scenario.bundle(dry_runs=dry_runs)
    EvidenceBundle.model_validate(bundle.model_dump(by_alias=True, mode="json"))
    assert bundle.diagnostics == [{"kind": "missingness_by_arm", **flagged}]
    assert flagged["sentence"] in results_md(bundle, s.plan())
    assert all(d.get("kind") != "missingness_by_arm" for d in scenario.bundle()[0].diagnostics)


def test_a_verdict_that_depends_on_the_threshold_says_so_with_its_values():
    bundle, _ = scenario.bundle()
    first = bundle.verdicts[0]
    first["sesoi_sensitivity"] = {
        "half": "supported",
        "double": "inconclusive",
        "half_sesoi": 0.25,
        "double_sesoi": 1.0,
        "stable": False,
    }
    text = results_md(bundle, s.plan())
    assert "The verdict depends on the threshold" in text
    assert f"it is {first['verdict']} at the SESOI 0.5, supported at half of it (0.25)" in text
    assert "inconclusive at double (1)" in text
    first["sesoi_sensitivity"] = {**first["sesoi_sensitivity"], "stable": True}
    assert "depends on the threshold" not in results_md(bundle, s.plan())


def test_a_deviation_has_its_type_the_locked_wording_and_what_code_knows_of_its_effect():
    bundle, p = scenario.bundle(
        deviation_log=[
            {
                "what": "result of H1-main",
                "why": "the released result does not match the receipt",
                "at": "t",
            },
            {"what": "H2-fork-1 used a rank test", "why": "the data are skewed", "at": "t"},
            {"what": "the sample was narrower", "why": "a filter", "at": "t"},
        ]
    )
    plan = p["plan"]
    h1 = plan.hypotheses[0]
    fork = plan.robustness["H2"]["forks"][0]
    discarded, forked, unnamed = bundle.deviation_log[:3]
    assert discarded["type"] == "result_not_used"
    assert discarded["original"] == f"H1-main: {h1['statement']}"
    assert "judged not computed" in discarded["impact"]
    assert f"H1 has verdict {bundle.verdicts[0]['verdict']}" in discarded["impact"]
    assert f"grade {bundle.grade['H1']['grade']}" in discarded["impact"]
    assert discarded["why"] and discarded["at"] == "t"  # the reason and the time stay
    assert forked["type"] == "reported"
    assert forked["original"] == f"H2-fork-1: {fork['change']}"
    assert "H2 has verdict" in forked["impact"]
    assert "no plan id is named" in unnamed["original"]
    assert "does not say which verdict" in unnamed["impact"]


def test_a_rerun_deviation_is_a_technical_rerun_and_the_ids_are_matched_whole():
    bundle, _ = scenario.bundle(
        deviation_log=[
            {"what": "rerun of H1-main", "why": "x", "at": "t"},
            {"what": "H1-main-extra is no plan id", "why": "x", "at": "t"},
        ]
    )
    rerun, other = bundle.deviation_log[:2]
    assert rerun["type"] == "technical_rerun" and "computed again" in rerun["impact"]
    assert other["original"].startswith("no plan id is named")


def test_the_deviations_section_prints_the_type_the_original_wording_and_the_impact():
    bundle, p = scenario.bundle(
        deviation_log=[{"what": "result of H1-main", "why": "x", "at": "t"}]
    )
    text = results_md(bundle, p["plan"])
    line = next(row for row in text.splitlines() if row.startswith("- what: result of H1-main"))
    assert "type: result_not_used" in line and "original: H1-main:" in line and "impact:" in line


def test_an_evalue_gap_is_a_recorded_robustness_entry_and_the_report_says_why():
    bundle, p = scenario.bundle(evalues={"H1": {"gap": "the exposure contrast could not be read"}})
    [entry] = [r for r in bundle.robustness if r["kind"] == "confounding_evalue_gap"]
    assert entry["hypothesis_id"] == "H1" and "contrast" in entry["reason"]
    assert not any(r["kind"] == "confounding_evalue" for r in bundle.robustness)
    assert "No confounding E-value for H1: the exposure contrast could not be read." in results_md(
        bundle, p["plan"]
    )


def test_a_sensitivity_result_reaches_the_robustness_of_the_bundle():
    result = {
        "experiment_id": "H1-sensitivity",
        "hypothesis_id": "H1",
        "kind": "sensitivity",
        "sensitivity": {"status": "gap", "reason": "not available under a survey design"},
    }
    [entry] = [
        e
        for e in _robustness([], {"H1-sensitivity": result}, set(), {}, {}, [])
        if e["kind"] == "missing_data_sensitivity"
    ]
    assert entry["hypothesis_id"] == "H1" and entry["status"] == "gap"
    assert "survey design" in entry["reason"]


def test_the_evalue_line_names_its_contrast():
    bundle, p = scenario.bundle()
    line = next(
        row for row in results_md(bundle, p["plan"]).splitlines() if "Confounding E-value" in row
    )
    assert "Contrast: one standard deviation of RemoteWork" in line


def test_the_report_says_when_a_flag_changed_the_next_step():
    verdicts = scenario.parts()["verdicts"]
    primary = next(
        v for v in verdicts if v["gate"] == "primary" and v["experiment_id"] == "H1-main"
    )
    primary["next_step"] = "revise_plan"
    primary["next_step_note"] = "the table gives write_paper; the flag x changes it to revise_plan"
    bundle, p = scenario.bundle(verdicts=verdicts)
    assert bundle.next_step == NextStepKind.revise_plan
    assert "the flag x changes it to revise_plan" in results_md(bundle, p["plan"])


def test_the_next_step_reads_as_advice_with_the_reason_from_the_note():
    verdicts = scenario.parts()["verdicts"]
    primary = next(
        v for v in verdicts if v["gate"] == "primary" and v["experiment_id"] == "H1-main"
    )
    primary["next_step"] = "replicate"
    primary["next_step_note"] = (
        "the table of the hypothesis gives write_paper; the failed requirement dataset_fitness "
        "changes it to replicate: the claim rests on a requirement that was not met"
    )
    bundle, p = scenario.bundle(verdicts=verdicts)
    text = results_md(bundle, p["plan"])
    line = next(x for x in text.splitlines() if x.startswith("- Next step:"))
    assert line == (
        "- Next step: Replicate the result on new data. The table alone would say to write the "
        "paper, but the claim rests on a requirement that was not met."
    )
    assert bundle.next_step is NextStepKind.replicate and "(replicate)" not in text


def _with_sensitivity(entry):
    bundle, p = scenario.bundle()
    robustness = [*bundle.robustness, {"kind": "missing_data_sensitivity", **entry}]
    return bundle.model_copy(update={"robustness": robustness}), p


def test_the_report_prints_the_pooled_grid_beside_the_complete_case_estimate_and_tipping():
    row = {"delta_sd": 0.0, "estimate": 0.38, "ci_low": 0.2, "ci_high": 0.56, "p_value": 0.001}
    shifted = {**row, "delta_sd": -1.0, "estimate": 0.11}
    bundle, p = _with_sensitivity(
        {
            "hypothesis_id": "H1",
            "status": "done",
            "incomplete_share": 0.35,
            "imputations": 20,
            "outcome_sd": 1.1,
            "sesoi": 0.2,
            "complete_case": {"estimate": 0.52},
            "grid": [row, shifted],
            "tipping_point_sd": -1.0,
            "limitation": "the estimate no longer reaches the smallest effect of interest",
        }
    )
    text = results_md(bundle, p["plan"])
    line = next(r for r in text.splitlines() if "Missing-data sensitivity for H1" in r)
    assert "complete-case estimate 0.52 stays the result" in line
    assert "| -1 | 0.11 |" in text
    assert "Tipping point: the estimate no longer reaches" in text


def test_with_no_tipping_point_the_report_states_the_range_tried_against_the_margin():
    grid = [
        {"delta_sd": d, "estimate": e, "ci_low": 0, "ci_high": 1, "p_value": 0.01}
        for d, e in ((-1.0, 0.36), (0.0, 0.40), (1.0, 0.42))
    ]
    bundle, p = _with_sensitivity(
        {
            "hypothesis_id": "H1",
            "status": "done",
            "incomplete_share": 0.35,
            "imputations": 20,
            "outcome_sd": 1.1,
            "sesoi": 0.2,
            "complete_case": {"estimate": 0.4},
            "grid": grid,
            "tipping_point_sd": None,
        }
    )
    text = results_md(bundle, p["plan"])
    line = next(r for r in text.splitlines() if "Tipping point:" in r)
    assert "shifts of -1 to 1 standard deviations" in line
    assert "between 0.36 and 0.42" in line and "spread of 0.3 of the margin 0.2" in line
    assert "none in the grid" not in text


def test_the_report_says_why_a_sensitivity_analysis_did_not_run():
    for entry, words in (
        ({"status": "not_needed", "incomplete_share": 0.01, "share_at": 0.05}, "not run"),
        ({"status": "gap", "gap": "sensitivity not available for this family"}, "gap: sensitivity"),
    ):
        bundle, p = _with_sensitivity({"hypothesis_id": "H1", **entry})
        line = next(
            r for r in results_md(bundle, p["plan"]).splitlines() if "sensitivity for H1" in r
        )
        assert words in line


def test_a_covariate_difference_of_the_incomplete_rows_is_printed():
    bundle, p = scenario.bundle()
    diagnostics = [
        {"kind": "missingness_by_arm", "covariate_sentence": "rows left out differ on 'age'."}
    ]
    bundle = bundle.model_copy(update={"diagnostics": [*bundle.diagnostics, *diagnostics]})
    assert "Complete rows against incomplete rows: rows left out differ on 'age'." in results_md(
        bundle, p["plan"]
    )


def test_the_report_opens_with_the_answer_in_plain_words():
    bundle, _ = scenario.bundle()
    plan = s.plan()
    text = results_md(bundle, plan)
    found = text.split("## What this study found", 1)[1].split("## Summary", 1)[0]
    statement = plan.hypotheses[0]["statement"]
    assert statement and statement in found
    assert any(words in found for words in _PLAIN_VERDICT.values())
    assert text.index("## What this study found") < text.index("## Summary")
    assert found.count("Requirements of earlier stages") <= 1


def test_an_equivalence_verdict_is_worded_as_an_association_within_the_plan_margin():
    words = _PLAIN_VERDICT["equivalent"]
    assert "within the margin the plan set" in words and "not adjusted for unmeasured" in words
    assert "no effect that matters" not in words
    convention = {"decision_rule": {"sesoi_source_kind": "convention"}}
    assert "generic convention" in _margin_note("equivalent", convention)
    assert _margin_note("equivalent", {"decision_rule": {"sesoi_source_kind": "literature"}}) == ""
    assert _margin_note("supported", convention) == ""


def test_a_trivial_verdict_is_not_worded_as_a_real_effect():
    words = _PLAIN_VERDICT["trivial"]
    assert "differs from zero" in words and "whole interval lies inside the margin" in words
    assert "too small to matter" in words and "real" not in words
    assert "There is an effect" not in words


def test_every_verdict_of_the_tables_has_plain_words():
    assert {*_WITHOUT_MARGIN, "not_computed"} <= set(_PLAIN_VERDICT)


def test_a_claim_key_reads_as_words():
    assert _plain_claim("sleep|wellbeing|<0") == "sleep and wellbeing (higher with lower)"
    assert _plain_claim("tutoring|exam|>0") == "tutoring and exam (higher with higher)"
    assert _plain_claim("remote*country|jobsat") == "remote*country and jobsat"
    assert _plain_claim("alone") == "alone"


def test_the_report_states_once_how_the_standard_errors_were_computed():
    bundle, _ = scenario.bundle()
    assert "## Standard errors" not in results_md(bundle, s.plan())
    clustered = [
        {**r, "se_method": "cluster_cr1", "permutation_units": {"column": "pupil", "n_units": 41}}
        for r in bundle.confirmatory_results
    ]
    text = results_md(bundle.model_copy(update={"confirmatory_results": clustered}), s.plan())
    assert text.count("## Standard errors") == 1
    assert "clustered by pupil (41 units)" in text


REPEAT_NOTE = (
    "rows repeat one unit: student_id (7879 units), so the table is in long or panel "
    "format; the linear and logistic regressions cluster their standard errors by the unit"
)
#: The same note of a snapshot written while the note still counted the rows.
OLD_REPEAT_NOTE = REPEAT_NOTE.replace("(7879 units)", "(7879 units in 8000 rows)")


def _with_repeat_note(bundle, results, note=REPEAT_NOTE):
    grade = {key: {**g, "notes": [note]} for key, g in bundle.grade.items()}
    return bundle.model_copy(update={"grade": grade, "confirmatory_results": results})


@pytest.mark.parametrize("note", [REPEAT_NOTE, OLD_REPEAT_NOTE])
def test_the_repeat_note_gives_way_when_the_analysed_rows_hold_each_unit_once(note):
    bundle, _ = scenario.bundle()
    robust = [{**r, "se_method": "hc3"} for r in bundle.confirmatory_results]
    text = results_md(_with_repeat_note(bundle, robust, note), s.plan())
    assert "after the cleaning recipe each student_id has one row" in text
    assert "so standard errors do not need clustering" in text
    assert "rows repeat one unit" not in text and "cluster their standard errors" not in text


def test_the_repeat_note_stays_when_the_analysis_clustered_or_did_not_say():
    bundle, _ = scenario.bundle()
    clustered = [
        {**r, "se_method": "cluster_cr1", "permutation_units": {"column": "pupil", "n_units": 41}}
        for r in bundle.confirmatory_results
    ]
    unsaid = [{**r, "se_method": "model"} for r in bundle.confirmatory_results]
    for results in (clustered, unsaid):
        text = results_md(_with_repeat_note(bundle, results), s.plan())
        assert "rows repeat one unit: student_id (7879 units)" in text
        assert "do not need clustering" not in text


def test_the_report_names_what_the_hypothesis_stage_did_not_study():
    bundle, _ = scenario.bundle()
    plan = s.plan().model_copy(
        update={
            "not_studied": [
                {"target": "sleep x wellbeing", "reason": "the researcher cared about exams"},
                {"target": "tutoring_attended", "reason": "no card links it to an outcome"},
            ]
        }
    )
    text = results_md(bundle, plan)
    section = text.split("## Not studied", 1)[1].split("\n## ", 1)[0]
    assert "- sleep x wellbeing: the researcher cared about exams" in section
    assert "- tutoring_attended: no card links it to an outcome" in section
    assert text.index("## Not studied") < text.index("## Next step")


def test_a_plan_with_nothing_left_out_has_no_not_studied_section():
    bundle, _ = scenario.bundle()
    assert "Not studied" not in results_md(bundle, s.plan())


def test_a_long_not_studied_list_is_cut_and_says_how_many_more():
    bundle, _ = scenario.bundle()
    items = [{"target": f"col{i}", "reason": "left out"} for i in range(15)]
    text = results_md(bundle, s.plan().model_copy(update={"not_studied": items}))
    assert "- col11: left out" in text and "col12" not in text
    assert "- and 3 more, listed in the hypothesis set" in text


def test_the_realised_power_is_printed_beside_the_planned_power():
    bundle, _ = scenario.bundle()
    first = bundle.verdicts[0]
    assert "Power at the SESOI" not in results_md(bundle, s.plan())
    first["realised_power"] = {"planned": 0.935, "realised": 0.388, "se": 0.226, "sesoi": 0.5}
    text = results_md(bundle, s.plan())
    assert "Power at the SESOI 0.5: the plan diagnosed 0.935;" in text
    assert "the standard error of this run (0.226) gives 0.388." in text
    first["realised_power"] = {"planned": None, "realised": 0.388, "se": 0.226, "sesoi": 0.5}
    text = results_md(bundle, s.plan())
    assert "Power at the SESOI 0.5: the plan diagnosed no power;" in text


def test_no_tier_word_calls_a_tier_strong_and_the_top_tiers_say_what_they_do_not_test():
    for tier, words in _TIER_WORDS.items():
        assert "strong" not in words, tier
    for tier in ("replicated", "reserve"):
        words = _TIER_WORDS[tier]
        assert "Chance is unlikely to explain it" in words
        assert "tests neither confounding nor which column came first" in words
        # a tier is about chance on held-back rows, never a confirmation of the claim
        assert "confirmed" not in words
