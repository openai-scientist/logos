"""The STROBE and RECORD coverage of the result package: an item is covered only when a stored
record answers it."""

import copy

import pytest
from logos_contract.artifacts import ExperimentResultPackage

from logos_execution.report.result_package import build_package
from logos_execution.report.strobe import strobe_coverage
from tests.support import world

PACKAGE = {
    "protocol": {
        "specification": {
            "title": "Does tenure relate to pay?",
            "hypotheses": [{"hypothesis_id": "H1"}],
            "exclusion_rule": "H1: complete case",
        }
    },
    "provenance": {"data": [{"uri": "https://example.com/t.csv", "rows": 400}]},
    "results": {"descriptives": [{"descriptive_id": "H1-main-step-0"}]},
    "figures": [],
}


def coverage(package=PACKAGE, plan=None, snapshot=None):
    found = strobe_coverage(package, plan or {}, snapshot or {})
    return (
        {i["item"]: i["record"] for i in found["covered"]},
        {i["item"]: i["reason"] for i in found["missing"]},
    )


def test_an_item_is_covered_by_the_path_of_the_record_that_answers_it():
    covered, missing = coverage()
    assert covered["1"] == "protocol.specification.title"
    assert covered["3"] == "protocol.specification.hypotheses"
    assert covered["5"] == "provenance.data[0].uri"
    assert covered["10"] == "provenance.data[0].rows"
    assert covered["13"] == "results.descriptives[0].descriptive_id"
    assert "15" in missing and "no observation" in missing["15"]


def test_the_limitations_item_is_covered_by_the_conditions_of_the_package():
    with_limits = {**PACKAGE, "quality": {"assurance": {"conditions": ["self-reported answers"]}}}
    assert coverage(with_limits)[0]["19"] == "quality.assurance.conditions"
    without = {**PACKAGE, "quality": {"assurance": {"conditions": []}}}
    assert "19" in coverage(without)[1]


def test_positive_control_removing_the_record_makes_the_item_missing():
    assert "10" in coverage()[0]
    without = copy.deepcopy(PACKAGE)
    del without["provenance"]["data"][0]["rows"]
    covered, missing = coverage(without)
    assert "10" not in covered and "10" in missing
    emptied = copy.deepcopy(PACKAGE)
    emptied["protocol"]["specification"]["hypotheses"] = []
    assert "3" in coverage(emptied)[1]


def test_a_value_the_package_marks_as_not_provided_is_not_a_record():
    package = copy.deepcopy(PACKAGE)
    package["provenance"]["data"][0]["uri"] = "not provided"
    assert "5" in coverage(package)[1]


def test_the_step_counts_and_the_table_of_groups_are_told_apart():
    covered, missing = coverage()
    assert "13" in covered and "14" in missing
    package = copy.deepcopy(PACKAGE)
    package["results"]["descriptives"].append({"descriptive_id": "H1-main-table-one-a-n"})
    assert "14" in coverage(package)[0]


def test_items_that_only_the_paper_can_state_are_always_missing():
    _, missing = coverage()
    assert {"21", "22", "R1.2", "R6.2"} <= set(missing)


def test_record_items_read_the_plan_and_the_snapshot():
    plan = {"hypotheses": [{"program": {"population": [{"variable": "age"}]}}]}
    snapshot = {"cleaning_recipe": {"steps": ["trim"]}}
    covered, missing = coverage(plan=plan, snapshot=snapshot)
    assert covered["R6.1"] == "plan.hypotheses[0].program.population"
    assert covered["R12.2"] == "snapshot.cleaning_recipe"
    _, missing = coverage()
    assert "R12.2" in missing and "R6.1" in missing


def test_the_whole_list_is_22_strobe_and_13_record_items_with_no_item_twice():
    found = strobe_coverage({}, {}, {})
    items = [(i["checklist"], i["item"]) for i in [*found["covered"], *found["missing"]]]
    assert len(items) == len(set(items))
    assert sum(1 for c, _ in items if c == "STROBE") == 22
    assert sum(1 for c, _ in items if c == "RECORD") == 13
    assert found["covered"] == []


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("strobe")))
    world.call(ctx, ws, "request_unseal")
    return ws


def test_the_built_package_carries_a_coverage_whose_records_exist(done):
    package = ExperimentResultPackage.model_validate(build_package(done))
    strobe = package.quality.strobe
    assert strobe is not None
    covered = {c.item: c.record for c in strobe.covered}
    assert covered["3"] == "protocol.specification.hypotheses"
    body = package.model_dump(mode="json", by_alias=True)
    for item in strobe.covered:
        head = item.record.split(".")[0]
        assert head in body or head in ("plan", "snapshot"), item
