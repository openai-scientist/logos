import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from logos_contract import DatasetSnapshot
from logos_contract.handoff import content_hash
from logos_contract.handoff_dataset import (
    Claim,
    ClaimEvidence,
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


def test_precedes_is_true_only_for_two_confirmed_claims_in_tier_order():
    timeline = _timeline(age=_confirmed("intake"), score=_confirmed("followup"))
    assert timeline.precedes("age", "score") is True
    assert timeline.precedes("score", "age") is False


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


def _plain() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def test_a_snapshot_with_no_facts_keeps_the_hash_its_lock_pinned():
    plain = DatasetSnapshot.model_validate(_plain())
    plan = json.loads((SNAPSHOT.parent / "analysis_plan.json").read_text(encoding="utf-8"))
    assert plan["pinned"][plain.id] == content_hash(plain)
    assert "findings" not in plain.model_dump(mode="json")


def test_a_saved_snapshot_keeps_its_retired_fields_in_its_dump_and_its_hash():
    saved = _plain()
    assert {"fitness", "profile", "table_model"} <= set(saved)  # the fixture holds retired fields
    loaded = DatasetSnapshot.model_validate(saved)
    assert loaded.model_dump(mode="json")["fitness"] == saved["fitness"]
    without = {k: v for k, v in saved.items() if k != "fitness"}
    assert content_hash(DatasetSnapshot.model_validate(without)) != content_hash(loaded)
