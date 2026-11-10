import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from logos_contract import DatasetSnapshot
from logos_contract.artifacts.dataset import Measure
from logos_contract.handoff import content_hash
from logos_contract.handoff_dataset import (
    Claim,
    ClaimEvidence,
    Finding,
    PairDimension,
    PairFitness,
    Provenance,
    Timeline,
)

SNAPSHOT = Path(__file__).parents[3] / "eval" / "fixtures" / "so2025" / "dataset_snapshot.json"
QUOTE = ClaimEvidence(quote="asked at intake", locator="guide.txt, line 4")


def _confirmed(tier: str, source: str = "codebook") -> Claim:
    return Claim(value=tier, source=source, status="confirmed", evidence=QUOTE)


def _timeline(**columns: Claim) -> Timeline:
    return Timeline(tiers=["intake", "visit", "followup"], columns=columns)


def test_a_model_claim_is_never_confirmed():
    with pytest.raises(ValidationError, match="never confirmed"):
        Claim(value="intake", source="model", status="confirmed")
    assert Claim(value="intake", source="model", status="proposed").status == "proposed"


def test_a_document_claim_needs_its_quote():
    with pytest.raises(ValidationError, match="quotes the document"):
        Claim(value="intake", source="document", status="confirmed")
    assert _confirmed("intake", "document").evidence == QUOTE


def test_an_unknown_claim_has_no_value_and_a_settled_one_has_one():
    with pytest.raises(ValidationError, match="unknown claim has no value"):
        Claim(value="intake", source="code", status="unknown")
    with pytest.raises(ValidationError, match="has a value"):
        Claim(source="file", status="confirmed")
    assert Claim(source="code", status="unknown").value is None


def test_precedes_is_true_only_for_two_confirmed_claims_in_tier_order():
    timeline = _timeline(age=_confirmed("intake"), score=_confirmed("followup"))
    assert timeline.precedes("age", "score") is True
    assert timeline.precedes("score", "age") is False


def test_precedes_is_false_on_the_same_tier():
    timeline = _timeline(age=_confirmed("visit"), score=_confirmed("visit"))
    assert timeline.precedes("age", "score") is False


@pytest.mark.parametrize(
    "unsettled",
    [
        Claim(value="intake", source="model", status="proposed"),
        Claim(source="code", status="unknown"),
    ],
)
def test_precedes_never_orders_a_claim_that_is_not_confirmed(unsettled):
    timeline = _timeline(age=unsettled, score=_confirmed("followup"))
    assert timeline.precedes("age", "score") is False
    assert timeline.precedes("score", "age") is False


def test_precedes_is_false_for_a_column_without_a_claim():
    timeline = _timeline(score=_confirmed("followup"))
    assert timeline.precedes("age", "score") is False


def test_a_timeline_refuses_a_tier_it_does_not_list():
    with pytest.raises(ValidationError, match="not one of the tiers"):
        _timeline(age=_confirmed("nowhere"))


def _pair(**changes) -> PairFitness:
    ok = PairDimension(status="ok")
    values = {
        "exposure": "e",
        "outcome": "y",
        "timing": ok,
        "measurement": ok,
        "sample_strength": ok,
        "missing": ok,
        "positivity": ok,
        "cluster": ok,
        "generalisation": ok,
        "claim_ceiling": "causal",
    }
    return PairFitness(**(values | changes))


def test_a_pair_without_a_settled_order_has_no_causal_ceiling():
    assert _pair().claim_ceiling == "causal"
    unsettled = PairDimension(status="unknown", reason="no confirmed order")
    with pytest.raises(ValidationError, match="no causal ceiling"):
        _pair(timing=unsettled)
    assert _pair(timing=unsettled, claim_ceiling="association").claim_ceiling == "association"


def test_count_is_a_measure():
    assert TypeAdapter(Measure).validate_python("count") == "count"


def _plain() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_a_snapshot_with_no_facts_keeps_the_hash_its_lock_pinned():
    plain = DatasetSnapshot.model_validate(_plain())
    plan = json.loads((SNAPSHOT.parent / "analysis_plan.json").read_text(encoding="utf-8"))
    assert plan["pinned"][plain.id] == content_hash(plain)
    assert "findings" not in plain.model_dump(mode="json")


def test_the_facts_travel_in_the_snapshot_and_change_its_hash():
    plain = DatasetSnapshot.model_validate(_plain())
    finding = Finding(id="missing_share:age", check_id="missing_share", category="completeness")
    provenance = Provenance(split_algorithm="numpy default_rng", digest_method="sha256 of bytes")
    full = DatasetSnapshot.model_validate(
        {
            **_plain(),
            "findings": [finding.model_dump(mode="json")],
            "provenance": provenance.model_dump(mode="json"),
            "timeline": _timeline(age=_confirmed("intake")).model_dump(mode="json"),
        }
    )
    assert full.findings == [finding]
    assert full.timeline.precedes("age", "age") is False
    assert content_hash(full) != content_hash(plain)
