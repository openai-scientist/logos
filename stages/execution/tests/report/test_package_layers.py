"""The result package carries, for each hypothesis, the layers code reached and the researcher's
act: the assessment of the claim, the state of the second computation and the claim acceptance."""

from __future__ import annotations

import json

import pytest
from logos_contract.artifacts import ExperimentResultPackage, check_result_package
from logos_contract.handoff import ClaimAcceptance
from logos_contract.handoff_finding import (
    DecisiveQuestion,
    FindingAnswer,
    FindingBound,
    FindingReply,
)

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


@pytest.mark.parametrize(
    ("status", "computation"), [("unproven", "computed once"), ("differs", "differs")]
)
def test_a_result_two_computations_do_not_confirm_is_inconclusive_and_its_finding_says_so(
    ws, status, computation
):
    results = mapping(ws, "results")
    again = {
        **results,
        "H1-main": {
            **results["H1-main"],
            "second_path": {"status": status, "reason": "the file was not sent"},
        },
        "H2-main": {**results["H2-main"], "second_path": {"status": "equal", "fields": []}},
    }
    put(ws, "results", again)
    try:
        package = package_of(ws)
        findings = {f.hypothesis_id: f for f in handoff.build_bundle(ws).findings}
    finally:
        put(ws, "results", results)
    found = verdicts_of(package)
    once = found["H1"]
    assert once["assessment"]["value"] == "inconclusive"
    assert once["assessment"]["codes"] == ["not_computed"]
    reason = "the file was not sent" if status == "unproven" else None
    assert once["second_path"] == {"status": status, "reason": reason}
    # the finding states the computation as it is, as a limit that changes the claim, and the
    # step is code's second computation, never a step that uses the number
    finding = findings["H1"]
    assert finding.provenance.computations == computation
    assert [x.source for x in finding.limits if x.changes_claim][:1] == ["computation"]
    assert finding.settles is not None and finding.settles.what == "computation"
    assert finding.next_step is None
    # the control: two agreeing computations are stated as such
    assert findings["H2"].provenance.computations == "agreed"
    assert not [x for x in findings["H2"].limits if x.source == "computation"]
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


# run1: an adjusted association, inconclusive, whose 90% interval rules out a benefit of the
# margin; and a claim that turns on the order of one column with the exposure
_RUN1 = {
    "claim": "inconclusive",
    "codes": ["not_computed"],
    "claim_kind": "associates",
    "rules_out": FindingBound(
        below=-1.489, above=-0.041, margin=1.0, ruled_out=["above"], predicted="above"
    ),
}
_ORDER = {
    "claim": "conditional",
    "codes": ["timing"],
    "claim_kind": "associates",
    "answers": [
        FindingAnswer(premise="Medu before paid", experiment_id="H1-main", verdict="x", claim="x"),
        FindingAnswer(premise="Medu after paid", experiment_id="H1-fork-1", verdict="x", claim="x"),
    ],
    "decisive": DecisiveQuestion(
        question="q",
        columns=["Medu"],
        replies=[
            FindingReply(reply="before", words="w", selects="H1-main"),
            FindingReply(reply="after", words="w", selects="H1-fork-1"),
        ],
    ),
}


@pytest.mark.parametrize("shape", [_RUN1, _ORDER], ids=["run1", "order"])
def test_the_package_carries_each_finding_and_its_acceptance_as_typed_data(ws, shape):
    bundle = handoff.build_bundle(ws)
    findings = [
        f.model_copy(update=shape) if f.hypothesis_id == "H1" else f for f in bundle.findings
    ]
    accepted = ClaimAcceptance(
        hypothesis_id="H1", accepted=True, teach_back=SENTENCE, by="user", at="2026-11-16T00:00Z"
    )
    package = result_package(
        plan_of(ws),
        lock_of(ws),
        snapshot_of(ws),
        bundle.model_copy(update={"findings": findings, "claim_acceptances": [accepted]}),
        mapping(ws, "run_record"),
    )
    assert package is not None
    # the stored form: what the writing stage reads back
    read = ExperimentResultPackage.model_validate_json(
        json.dumps(package.model_dump(mode="json", by_alias=True))
    )
    assert check_result_package(read) == []
    assert read.results.findings == findings
    assert read.results.claim_acceptances == [accepted]
    h1 = next(f for f in read.results.findings if f.hypothesis_id == "H1")
    assert (h1.claim, h1.claim_kind) == (shape["claim"], "associates")
    assert h1.rules_out == shape.get("rules_out")
    assert (h1.decisive.columns if h1.decisive else None) == (
        ["Medu"] if "decisive" in shape else None
    )
