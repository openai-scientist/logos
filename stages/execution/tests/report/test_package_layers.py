"""The result package carries, for each hypothesis, the layers code reached and the researcher's
act: the assessment of the claim, the state of the second computation and the claim acceptance."""

from __future__ import annotations

import json

import pytest
from logos_contract.artifacts import ExperimentResultPackage, check_result_package

from logos_execution import handoff
from logos_execution.report.result_package import result_package
from logos_execution.tools.acceptance import KEY
from logos_execution.workspace import listing, lock_of, mapping, plan_of, put, snapshot_of
from tests.support import world

SENTENCE = "It shows an association in this table and not a cause."


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    ctx, found = world.prepared(world.build(tmp_path_factory.mktemp("layers")))
    world.call(ctx, found, "request_unseal")
    return found


def package_of(ws) -> ExperimentResultPackage:
    built = result_package(
        plan_of(ws),
        lock_of(ws),
        snapshot_of(ws),
        handoff.build_bundle(ws),
        mapping(ws, "run_record"),
    )
    assert built is not None
    return built


def verdicts_of(package: ExperimentResultPackage) -> dict[str, dict]:
    dumped = package.model_dump(mode="json", by_alias=True)
    return {v["hypothesis_id"]: v for v in dumped["results"]["verdicts"]}


def test_a_result_computed_once_reaches_the_package_inconclusive_and_unproven(ws):
    results = mapping(ws, "results")
    again = {
        **results,
        "H1-main": {
            **results["H1-main"],
            "second_path": {"status": "unproven", "reason": "the file was not sent"},
        },
        "H2-main": {**results["H2-main"], "second_path": {"status": "equal", "fields": []}},
    }
    put(ws, "results", again)
    try:
        package = package_of(ws)
    finally:
        put(ws, "results", results)
    found = verdicts_of(package)
    once = found["H1"]
    assert once["assessment"]["value"] == "inconclusive"
    assert once["assessment"]["codes"] == ["not_computed"]
    assert once["second_path"] == {"status": "unproven", "reason": "the file was not sent"}
    # the control: a result that two paths produced says so
    twice = found["H2"]
    assert twice["second_path"] == {"status": "equal", "reason": None}
    assert (
        twice["assessment"]["value"] != "inconclusive"
        or "computed once" not in (twice["assessment"]["reason"])
    )
    # the package still has its own shape and passes its own check
    again_read = ExperimentResultPackage.model_validate_json(
        json.dumps(package.model_dump(mode="json", by_alias=True))
    )
    assert check_result_package(again_read) == []
    assert check_result_package(package) == []


def test_the_acceptance_of_a_claim_travels_with_its_verdict(ws):
    before = verdicts_of(package_of(ws))
    assert before["H1"]["claim_acceptance"] == {
        "accepted": False,
        "teach_back": None,
        "by": None,
        "at": None,
    }
    kept = listing(ws, KEY)
    put(
        ws,
        KEY,
        [
            {
                "hypothesis_id": "H1",
                "accepted": True,
                "teach_back": SENTENCE,
                "by": "user",
                "at": "2026-11-16T00:00:00.000000Z",
            }
        ],
    )
    try:
        after = verdicts_of(package_of(ws))
    finally:
        put(ws, KEY, kept)
    assert after["H1"]["claim_acceptance"] == {
        "accepted": True,
        "teach_back": SENTENCE,
        "by": "user",
        "at": "2026-11-16T00:00:00.000000Z",
    }
    assert after["H2"]["claim_acceptance"]["accepted"] is False
