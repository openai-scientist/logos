"""The take-away files of a research package: each is read from an object of the run, the failed
directions of the exploration are kept, and a file whose object is absent is left out."""

from __future__ import annotations

import csv
import io

from logos_contract import PLATFORM_EXPERIMENT_RESULT

from management.research.package import BUNDLE, table_files
from management.research.package.tables import CHECKLIST, CHECKS, EXPLORATION

RESULT = {
    "results": {
        "checks": [
            {
                "analysis_id": "H1-analysis",
                "check_id": "H1-fork-wide-vif",
                "assumption": "vif above 10",
                "status": "violated",
                "evidence": "value 22.68, the wide set",
            }
        ]
    },
    "quality": {
        "strobe": {
            "covered": [{"checklist": "STROBE", "item": "1", "label": "title", "record": "a.b"}],
            "missing": [
                {"checklist": "STROBE", "item": "22", "label": "funding", "reason": "no record"}
            ],
        },
        "trust": {"H1": {"specifications": 1}},
    },
}
TREE = {
    "counts": {"tried": 2, "buggy": 1},
    "nodes": [
        {"node_id": "n01", "hypothesis_id": "H1", "status": "chosen", "line": "planned | ok"},
        {
            "node_id": "n05",
            "hypothesis_id": "H1",
            "status": "buggy",
            "parent_id": "n01",
            "line": "own code: failed",
            "error": "not computed: missing_variable",
        },
    ],
}


def test_every_check_is_one_csv_row_with_its_words_kept_whole():
    files = table_files({PLATFORM_EXPERIMENT_RESULT: RESULT})
    rows = list(csv.DictReader(io.StringIO(files[CHECKS])))
    assert rows == [
        {
            "analysis_id": "H1-analysis",
            "check_id": "H1-fork-wide-vif",
            "assumption": "vif above 10",
            "status": "violated",
            "evidence": "value 22.68, the wide set",
        }
    ]


def test_the_exploration_record_keeps_a_failed_direction_and_its_reason():
    text = table_files({BUNDLE: {"research_tree": TREE}})[EXPLORATION]
    assert "| n05 | H1 |" in text and "not computed: missing_variable" in text
    assert "planned \\| ok" in text  # a bar of the words never splits a row
    assert "tried: 2, buggy: 1" in text


def test_the_checklist_says_what_is_held_where_and_why_the_rest_is_not():
    text = table_files({PLATFORM_EXPERIMENT_RESULT: RESULT})[CHECKLIST]
    assert "| STROBE | 1 | title | held | a.b |" in text
    assert "| STROBE | 22 | funding | not held | no record |" in text


def test_a_file_whose_object_is_absent_is_left_out():
    assert table_files({}) == {}
    assert set(table_files({BUNDLE: {"research_tree": TREE}})) == {EXPLORATION}


def _full() -> dict:
    from management.research.package import LOCK, PLAN, SNAPSHOT

    bundle = {
        "replication_package": {
            "library_versions": {"numpy": "2.5.3", "pandas": "3.0.6", "statsmodels": "0.15.0"},
            "file_sha256": {"primary": "ab" * 32},
        }
    }
    return {SNAPSHOT: {"split": {}}, PLAN: {"hypotheses": []}, LOCK: {"id": "x"}, BUNDLE: bundle}


def test_the_second_computation_ships_as_its_own_source_with_the_versions_the_run_recorded():
    import logos_recompute.core as core

    from management.research.package.tables import CODE_README, RECOMPUTE, REQUIREMENTS

    files = table_files(_full())
    assert files[RECOMPUTE] == open(core.__file__, encoding="utf-8").read()
    pins = files[REQUIREMENTS].split()
    assert {"numpy==2.5.3", "pandas==3.0.6", "statsmodels==0.15.0"} <= set(pins)
    assert any(p.startswith("scipy") for p in pins)  # the recompute package's own requirement
    readme = files[CODE_README]
    assert "ab" * 32 in readme  # the sha256 the reader's copy of the data must have
    assert "--bundle objects/execution.bundle.v1.json" in readme
    assert "--plan objects/experiment_design.plan.v1.json" in readme


def test_without_every_object_it_reads_the_second_computation_is_left_out():
    from management.research.package.tables import RECOMPUTE

    partial = {k: v for k, v in _full().items() if k != BUNDLE}
    assert RECOMPUTE not in table_files(partial)


def test_the_readme_names_only_the_folders_the_package_holds():
    from management.research.package import package_readme

    text = package_readme(["research_report.md", "results/checks.csv", "objects/a.json"])
    assert "`results/`" in text and "`objects/`" in text
    assert "`code/`" not in text and "`figures/`" not in text
    assert "not here" in text  # it says the data file is not in the package
