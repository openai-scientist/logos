"""Each pack rule must catch its scientific defect and leave a valid design alone."""

from dataclasses import replace

import pytest

from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack
from logos_experiment_design.packs.validators import VALIDATORS, run
from tests.unit.publication.test_check_index import valid_index


def scenario():
    index = valid_index()
    experiment = index.experiments[0]
    experiment.type = "comparative_benchmark"
    experiment.seeds = 3
    experiment.baselines = ["baseline-a", "baseline-b"]
    experiment.compute_budget = "Equal fixed GPU-hours for each baseline"
    experiment.controls = ["flaky test reruns", "contamination exclusions"]
    resources = {
        "resources": [
            {
                "resource_id": "data",
                "kind": "dataset",
                "name": "data",
                "origin": "hf_hub",
                "hf_repo_id": "org/data",
                "splits": ["train", "test"],
            },
            {
                "resource_id": "bench",
                "kind": "benchmark",
                "name": "bench",
                "origin": "registry",
                "contamination_risk": "high",
            },
        ]
    }
    return index, resources


@pytest.mark.parametrize(
    "name,category",
    [
        ("seed_policy", "reproducibility"),
        ("equal_compute", "control"),
        ("split_overlap", "leakage"),
        ("benchmark_contamination", "leakage"),
        ("flaky_tests", "control"),
        ("project_diversity", "reproducibility"),
    ],
)
def test_validator_rejects_its_defect_and_accepts_valid_design(name, category):
    index, resources = scenario()
    assert VALIDATORS[name](index, resources) == []
    experiment = index.experiments[0]
    if name == "seed_policy":
        experiment.seeds = 2
    elif name == "equal_compute":
        experiment.compute_budget = None
    elif name == "split_overlap":
        resources["resources"][0]["splits"] = ["train", "test", "test"]
    elif name == "benchmark_contamination":
        experiment.controls = ["flaky test reruns"]
    elif name == "flaky_tests":
        experiment.controls = ["contamination exclusions"]
    else:
        resources["resources"][1]["hf_repo_id"] = "org/data"
        resources["resources"][1]["name"] = "org/data"
    findings = VALIDATORS[name](index, resources)
    assert len(findings) == 1
    assert findings[0].severity == "MAJOR" and findings[0].category == category
    assert findings[0].suggestion


def test_run_uses_only_pack_enabled_validators():
    index, resources = scenario()
    index.experiments[0].seeds = None
    index.experiments[0].compute_budget = None
    pack = replace(load_pack(Profile()), validators=("seed_policy",))
    findings = run(pack, index, resources)
    assert len(findings) == 1 and findings[0].category == "reproducibility"


def test_duplicate_split_names_are_flagged():
    index, resources = scenario()
    resources["resources"][0]["splits"] = ["train", "test", "test"]
    assert VALIDATORS["split_overlap"](index, resources)[0].category == "leakage"


@pytest.mark.parametrize(
    "control",
    [
        "qualifying failure must reproduce in three clean reruns",
        "Re-run each failing test",
        "Test flakiness: tests failing intermittently across 5 runs are excluded",
    ],
)
def test_a_rerun_rule_counts_as_flaky_test_handling(control):
    # Live 2026-10-16: a plan with a three-rerun rule but no word "flaky" was revised until the
    # engine stopped.
    index, resources = scenario()
    index.experiments[0].controls = [control]
    assert VALIDATORS["flaky_tests"](index, resources) == []


def test_project_diversity_counts_distinct_sources_not_a_missing_field():
    index, resources = scenario()
    # No resource carries a project count; two distinct sources are enough.
    assert all("project_count" not in r for r in resources["resources"])
    assert VALIDATORS["project_diversity"](index, resources) == []
    resources["resources"] = resources["resources"][:1]
    (finding,) = VALIDATORS["project_diversity"](index, resources)
    assert finding.kind == "needs_evidence"
    resources["resources"] = []
    assert VALIDATORS["project_diversity"](index, resources) == []


def test_attached_dataset_without_splits_is_asked_for_them_not_accused_of_leakage():
    index, resources = scenario()
    resources["resources"][0] |= {"origin": "researcher", "splits": []}
    (finding,) = VALIDATORS["split_overlap"](index, resources)
    assert (finding.severity, finding.kind) == ("MINOR", "needs_evidence")
    assert "splits" in finding.suggestion
    # A hub dataset with no test split (BEIR keeps judgments apart) is asked the same, not accused;
    # only overlapping split names are leakage.
    for extra in ({"origin": "hf_hub", "splits": []}, {"origin": "hf_hub", "splits": ["train"]}):
        resources["resources"][0] |= extra
        (finding,) = VALIDATORS["split_overlap"](index, resources)
        assert (finding.severity, finding.kind) == ("MINOR", "needs_evidence")


def test_datasets_without_a_test_split_give_one_finding_on_the_whole_plan():
    index, resources = scenario()
    datasets = [
        {"resource_id": f"d{n}", "kind": "dataset", "name": f"Set {n}", "origin": "hf_hub",
         "splits": ["train"]}
        for n in range(3)
    ]  # fmt: skip
    resources["resources"] = datasets
    (finding,) = VALIDATORS["split_overlap"](index, resources)
    assert finding.id == "split-test" and finding.anchor == ""
    assert all(f"Set {n}" in finding.issue for n in range(3))
