"""Code rules on plan text: numbers, frozen decision rules, approved resources."""

import json

from logos_contract import FindingCategory

from logos_experiment_design.contracts import FINDING_CATEGORIES, Finding
from logos_experiment_design.publication.findings import to_contract_finding
from logos_experiment_design.steps.common import deterministic_findings
from logos_experiment_design.workflow.plan_rules import (
    changed_rules,
    unanswered_rule_changes,
    unapproved_resources,
    uncovered_validity_lenses,
    unmatched_numbers,
)
from tests.support.stores import store_for
from tests.unit.publication.test_check_index import valid_index

PLAN = """# Plan
## Experiment E1
Seeds: 5 runs of 3 folds.
### Power and sample size
1. Target power 0.80 at alpha 0.05 needs 64 per arm.
2. We add 20% attrition: 77 per arm.
### Decision rule for H1
Reject when the 95% CI of the difference excludes 0.
"""
CALCULATION = {
    "result": {"power": 0.8013, "required_n_per_arm": 63.2, "normalized_inputs": {"alpha": 0.05}}
}


def test_a_calculated_or_sourced_number_has_provenance():
    found = unmatched_numbers(PLAN, ["Effect 0.5, 95% interval wanted."], [CALCULATION])
    # 0.80, 64 (ceil of 63.2), 0.05 and 95% are calculated or sourced; "5 runs" is outside.
    assert found == {"rule": [], "other": ["20%", "77"]}


def test_a_chosen_number_declared_with_a_justification_is_allowed():
    plan = PLAN + "## Assumptions\n- Attrition of 20% is chosen from similar past trials.\n"
    plan = plan.replace("77 per arm.", "64 per arm.")
    assert unmatched_numbers(plan, ["95%"], [CALCULATION]) == {"rule": [], "other": []}
    # A bare number under Assumptions has no justification.
    bare = PLAN.replace("77 per arm.", "64 per arm.") + "## Assumptions\n- 20%\n"
    assert unmatched_numbers(bare, ["95%"], [CALCULATION])["other"] == ["20%"]


def test_an_unsupported_number_is_major_in_a_decision_rule_and_minor_elsewhere(tmp_path):
    assert unmatched_numbers(PLAN, [], []) == {
        "rule": ["95%"],
        "other": ["0.80", "0.05", "64", "20%", "77"],
    }
    store = store_for(tmp_path)
    index = valid_index()
    store.write(3, "draft_plan.md", PLAN)
    store.write(3, "index.json", index.model_dump_json(by_alias=True))
    store.update(plan_stage=3, plan_name="draft_plan.md")
    found = {f.id: f for f in deterministic_findings(store, 3, "draft_plan.md")}
    assert found["numbers-rule"].severity == "MAJOR"
    assert found["numbers-other"].severity == "MINOR"


def test_decision_rule_changes_are_found_and_need_a_matching_fixed_response():
    revised = PLAN.replace("excludes 0", "excludes 0.1")
    paths = changed_rules(PLAN, revised)
    assert len(paths) == 1 and paths[0].endswith("decision rule for h1")
    assert changed_rules(PLAN, PLAN) == []
    unrelated = [{"finding_id": "F1", "anchor": "Power", "issue": "Sample size is unclear"}]
    fixed = [{"finding_id": "F1", "outcome": "fixed"}]
    assert unanswered_rule_changes(paths, unrelated, fixed) == paths
    about_rule = [{"finding_id": "F1", "anchor": "", "issue": "The decision rule is ambiguous"}]
    assert unanswered_rule_changes(paths, about_rule, fixed) == []
    # A rebuttal changed nothing, so it cannot account for a change.
    rebutted = [{"finding_id": "F1", "outcome": "rebutted", "note": "no"}]
    assert unanswered_rule_changes(paths, about_rule, rebutted) == paths


def test_removed_decision_rule_counts_as_changed():
    assert len(changed_rules(PLAN, PLAN.split("### Decision rule")[0])) == 1


def test_only_listed_resources_may_be_named_by_id_or_name():
    index = valid_index()
    experiment = index.experiments[0]
    experiment.datasets = ["CIFAR-10", "org/imagenet"]
    experiment.baselines = ["ResNet-50 baseline", "Secret model"]
    resources = {
        "resources": [
            {"resource_id": "ds1", "name": "CIFAR-10", "kind": "dataset"},
            {
                "resource_id": "ds2",
                "name": "ImageNet",
                "hf_repo_id": "org/imagenet",
                "kind": "dataset",
            },
            {"resource_id": "bl1", "name": "ResNet-50", "kind": "baseline"},
        ]
    }
    assert unapproved_resources(index, resources) == ["Secret model"]


def test_deterministic_findings_report_unapproved_resources_and_unmatched_numbers(tmp_path):
    store = store_for(tmp_path)
    plan = "# Plan\n## Experiment E1\n### Power\nNeeds 99 per arm.\n"
    index = valid_index()
    index.experiments[0].baselines = ["Secret model"]
    store.write(3, "draft_plan.md", plan)
    store.write(3, "index.json", index.model_dump_json(by_alias=True))
    resources = {"resources": [{"resource_id": "a", "name": "A", "kind": "dataset"}]}
    store.write(3, "resources.json", json.dumps(resources))
    store.update(plan_stage=3, plan_name="draft_plan.md")
    found = {f.id: f for f in deterministic_findings(store, 3, "draft_plan.md")}
    assert found["resources-1"].severity == "MAJOR" and found["resources-1"].kind == "fix"
    assert found["numbers-other"].kind == "fix"
    assert "99" in found["numbers-other"].issue and "Secret model" in found["resources-1"].issue
    assert "rules-1" not in found


def test_a_revision_that_changes_a_rule_without_an_objection_is_a_major_finding(tmp_path):
    store = store_for(tmp_path)
    old = "# Plan\n## Experiment E1\n### Decision rule\nReject when p < 0.05.\n"
    new = old.replace("0.05", "0.10")
    index = valid_index()
    store.write(4, "revised_plan.md", new)
    store.write(4, "index.json", index.model_dump_json(by_alias=True))
    store.write(4, "revision_findings.md", json.dumps([{"finding_id": "F1-1", "issue": "Power"}]))
    store.write(
        4, "revision_responses.md", json.dumps([{"finding_id": "F1-1", "outcome": "fixed"}])
    )
    store.event("revision.pending", {"attempt": 1, "plan": old, "objections": {}})
    store.update(attempt=2, plan_stage=4, plan_name="revised_plan.md")
    found = {f.id: f for f in deterministic_findings(store)}
    # MINOR: a moved or renamed section looks the same to this check, so it never forces a loop.
    assert found["rules-1"].severity == "MINOR" and found["rules-1"].kind == "fix"
    # The same change answering an objection about the rule is allowed.
    store.write(
        4,
        "revision_findings.md",
        json.dumps([{"finding_id": "F1-1", "issue": "The decision rule is too strict"}]),
    )
    assert "rules-1" not in {f.id for f in deterministic_findings(store)}


def test_conventional_interval_endpoints_need_no_provenance():
    plan = "# Plan\n\n## Decision rules\n\nTake the 2.5th and 97.5th percentiles as endpoints.\n"
    assert unmatched_numbers(plan, [], []) == {"rule": [], "other": []}


def test_an_input_hypothesis_quantity_needs_no_redeclaration():
    plan = PLAN.replace("77 per arm.", "64 per arm.")
    assert unmatched_numbers(plan, ["95%"], [CALCULATION])["other"] == ["20%"]
    assert unmatched_numbers(plan, ["95%"], [CALCULATION], ["20%"])["other"] == []
    # Any provenance counts, and a different number is still flagged.
    assert unmatched_numbers(PLAN, ["95%"], [CALCULATION], ["20%"])["other"] == ["77"]


LENSES = ["benchmark choice", "data leakage", "metric validity", "selective reporting"]


def _validity_finding(tmp_path, plan):
    store = store_for(tmp_path)
    store.write(3, "draft_plan.md", plan)
    store.write(3, "index.json", valid_index().model_dump_json(by_alias=True))
    store.update(plan_stage=3, plan_name="draft_plan.md")
    return {f.id: f for f in deterministic_findings(store, 3, "draft_plan.md")}.get("validity-1")


def test_a_plan_without_a_threats_section_misses_all_four_lenses(tmp_path):
    plan = "# Plan\n## Experiment E1\nWe discuss leakage and metrics here.\n"
    assert uncovered_validity_lenses(plan) == LENSES
    found = _validity_finding(tmp_path, plan)
    assert found.severity == "MINOR" and found.kind == "fix" and found.category == "other"
    assert all(lens in found.issue for lens in LENSES)


def test_partial_coverage_names_only_the_missing_lenses(tmp_path):
    plan = (
        "# Plan\n## Threats to validity\nBenchmark choice is fixed in advance.\n"
        "Leakage is controlled by a held-out split.\n"
    )
    assert uncovered_validity_lenses(plan) == ["metric validity", "selective reporting"]
    found = _validity_finding(tmp_path, plan)
    assert found.severity == "MINOR"
    assert "metric validity" in found.issue and "selective reporting" in found.issue
    assert "benchmark choice" not in found.issue and "data leakage" not in found.issue


def test_full_coverage_adds_no_finding(tmp_path):
    plan = (
        "# Plan\n## Threats to validity\n"
        "Benchmark choice: tasks are fixed before results.\n"
        "Leakage: tuning never sees test data.\n"
        "Metric validity: one pinned primary metric.\n"
        "Selective reporting: no best seed is picked; every analysis is reported.\n"
    )
    assert uncovered_validity_lenses(plan) == []
    assert _validity_finding(tmp_path, plan) is None


def test_lens_words_outside_the_section_do_not_count():
    plan = (
        "# Plan\n## Analysis\nMetric, benchmark, leakage, cherry.\n## Threats to validity\nNone.\n"
    )
    assert uncovered_validity_lenses(plan) == LENSES


def test_validity_categories_validate_and_map_one_to_one():
    for category in ("benchmark_choice", "metric_validity", "selective_reporting"):
        assert category in FINDING_CATEGORIES
        finding = Finding(
            id="F1",
            severity="MINOR",
            issue="i",
            consequence="c",
            suggestion="s",
            category=category,
        )
        wire = to_contract_finding(
            finding, open_after_final=False, author="reviewer", artifact_id=None, finding_id="F1"
        )
        assert wire.category == FindingCategory(category)


def test_precision_and_detectable_effect_sections_are_checked():
    """Audit of live6: MDE numbers under 'Precision and detectable effects' had no check."""
    plan = (
        "# Plan\n## Precision and detectable effects\n"
        "The minimum detectable difference is 0.37 years.\n"
    )
    assert unmatched_numbers(plan, [], [], []) == {"rule": [], "other": ["0.37"]}
