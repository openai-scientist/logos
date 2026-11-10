import json
from pathlib import Path
from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from logos_contract import DatasetSnapshot
from logos_contract.artifacts.dataset import Measure
from logos_contract.handoff import content_hash
from logos_contract.handoff_dataset import (
    CEILING_RANK,
    INTERNAL_DIMENSIONS,
    NO_TIMELINE,
    Claim,
    ClaimCeiling,
    ClaimEvidence,
    Finding,
    PairDimension,
    PairFitness,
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


def test_a_column_is_after_another_only_on_a_confirmed_order():
    timeline = _timeline(a=_confirmed("intake"), b=_confirmed("visit"))
    assert timeline.after_any("b", ["z", "a"])
    assert not timeline.after_any("a", ["b"])
    proposed = Claim(value="intake", source="model", status="proposed")
    assert not _timeline(a=proposed, b=_confirmed("visit")).after_any("b", ["a"])


def test_a_saved_snapshot_gives_its_timeline_and_one_without_orders_nothing():
    timeline = _timeline(a=_confirmed("intake"), b=_confirmed("visit"))
    read = Timeline.of_snapshot({"timeline": timeline.model_dump(mode="json")})
    assert read.precedes("a", "b")
    assert Timeline.of_snapshot({}) is NO_TIMELINE


def test_the_ceilings_rank_from_a_description_up_to_a_cause():
    assert CEILING_RANK["descriptive"] < CEILING_RANK["association"] < CEILING_RANK["causal"]
    assert set(CEILING_RANK) == set(get_args(ClaimCeiling))


def test_every_internal_dimension_is_a_side_of_a_pair_and_generalisation_is_not_one():
    assert set(INTERNAL_DIMENSIONS) < set(PairFitness.model_fields)
    assert "generalisation" in PairFitness.model_fields
    assert "generalisation" not in INTERNAL_DIMENSIONS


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
    full = DatasetSnapshot.model_validate(
        {
            **_plain(),
            "findings": [finding.model_dump(mode="json")],
            "timeline": _timeline(age=_confirmed("intake")).model_dump(mode="json"),
        }
    )
    assert full.findings == [finding]
    assert full.timeline.precedes("age", "age") is False
    assert content_hash(full) != content_hash(plain)


def test_a_saved_snapshot_keeps_its_retired_fields_in_its_dump_and_its_hash():
    saved = _plain()
    assert {"fitness", "profile", "table_model"} <= set(saved)  # the fixture holds retired fields
    loaded = DatasetSnapshot.model_validate(saved)
    assert loaded.model_dump(mode="json")["fitness"] == saved["fitness"]
    without = {k: v for k, v in saved.items() if k != "fitness"}
    assert content_hash(DatasetSnapshot.model_validate(without)) != content_hash(loaded)


def test_a_snapshot_refuses_a_field_that_was_never_part_of_it():
    with pytest.raises(ValidationError, match="unknown snapshot fields"):
        DatasetSnapshot.model_validate({**_plain(), "fitnes": "fit"})


def test_a_new_snapshot_needs_none_of_the_retired_fields():
    fresh = {k: v for k, v in _plain().items() if k not in ("fitness", "profile", "table_model")}
    assert "fitness" not in DatasetSnapshot.model_validate(fresh).model_dump(mode="json")
