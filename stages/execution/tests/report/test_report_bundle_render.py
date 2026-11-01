import json
import re

import pytest
from logos_analysis.registry.core import CI_LEVEL
from logos_contract.handoff import EvidenceBundle, NextStepKind, content_hash

from logos_execution.report.package import replicator_report
from logos_execution.report.render import fmt, results_md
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
    assert "Next step: write the paper (write_paper)" in text


def test_the_report_opens_with_one_summary_row_per_hypothesis():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())
    summary = text.split("## Summary", 1)[1].split("\n## ", 1)[0]
    assert text.index("## Summary") < text.index("## H1")
    for verdict in bundle.verdicts[:3]:
        hid = verdict["hypothesis_id"]
        row = next(line for line in summary.splitlines() if line.startswith(f"| {hid} |"))
        assert f"| {verdict['verdict']} |" in row and f"| {bundle.grade[hid]['grade']} |" in row
    assert "- Replicator:" in summary and "- Next step: write the paper" in summary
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


def test_every_number_in_the_report_is_a_number_of_the_bundle():
    bundle, _ = scenario.bundle()
    text = results_md(bundle, s.plan())
    # the confidence level of the registry, printed in the interval headers
    allowed = bundle_numbers(bundle) | {f"{CI_LEVEL * 100:.0f}"}
    stray = [n for n in NUMBER.findall(text) if n not in allowed]
    assert stray == []
    assert NUMBER.findall(text)  # the check saw numbers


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


def test_only_reserve_and_replicated_candidates_count_as_confirmed():
    bundle, _ = scenario.bundle()
    summary = results_md(bundle, s.plan()).split("## Summary", 1)[1].split("\n## ", 1)[0]
    line = next(x for x in summary.splitlines() if x.startswith("- Candidates from the"))
    confirmed, weaker = line.split("weaker tier", 1)
    assert "1 confirmed" in confirmed and "remotework*country|jobsat|>0" in confirmed
    assert "remotework*orgsize" not in confirmed and "remotework*orgsize" in weaker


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
