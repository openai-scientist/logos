import hashlib
import json

import pytest
from pydantic import ValidationError

from logos_contract import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    Forecast,
    HypothesisSet,
    Lock,
    content_hash,
    parse_schema_id,
)


def _set(claim_keys, primaries=1):
    return {
        "id": "hs1",
        "version": 1,
        "hypotheses": [
            {
                "statement": f"claim {key}",
                "claim_key": key,
                "claim_type": "association",
                "primary": index < primaries,
                "contribution_type": "extension",
                "origin": "literature",
            }
            for index, key in enumerate(claim_keys)
        ],
    }


def _snapshot(order="ab"):
    roles = {"a": "primary", "b": "enrichment"}
    keys = list(order)
    return DatasetSnapshot.model_validate(
        {
            "id": "ds1",
            "version": 1,
            "pinned": {k: "h" for k in keys},
            "source_roles": {k: roles[k] for k in keys},
            "fitness": "fit",
        }
    )


def test_hypothesis_set_needs_one_hypothesis_distinct_claims_and_one_primary():
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=[]))
    assert len(HypothesisSet.model_validate(_set(claim_keys=["a"])).hypotheses) == 1
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "a"]))
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "b"], primaries=0))
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(_set(claim_keys=["a", "b"], primaries=2))
    assert len(HypothesisSet.model_validate(_set(claim_keys=["a", "b"])).hypotheses) == 2


def test_an_unset_hypothesis_id_stays_out_of_the_dump_and_a_set_one_stays_in():
    plain = HypothesisSet.model_validate(_set(claim_keys=["a", "b"]))
    assert all("id" not in entry for entry in plain.model_dump(mode="json")["hypotheses"])
    body = _set(claim_keys=["a", "b"])
    for entry, hid in zip(body["hypotheses"], ("H1", "H4"), strict=True):
        entry["id"] = hid
    named = HypothesisSet.model_validate(body)
    assert [e["id"] for e in named.model_dump(mode="json")["hypotheses"]] == ["H1", "H4"]


def test_hypothesis_ids_are_all_given_or_none_and_distinct():
    def with_ids(*ids):
        body = _set(claim_keys=["a", "b"])
        for entry, hid in zip(body["hypotheses"], ids, strict=True):
            if hid:
                entry["id"] = hid
        return body

    assert [h.id for h in HypothesisSet.model_validate(with_ids("H1", "H4")).hypotheses] == [
        "H1",
        "H4",
    ]
    assert HypothesisSet.model_validate(with_ids(None, None)).hypotheses[0].id is None
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(with_ids("H1", "H1"))
    with pytest.raises(ValidationError):
        HypothesisSet.model_validate(with_ids("H1", None))


def test_content_hash_is_stable_across_key_order():
    assert content_hash(_snapshot(order="ab")) == content_hash(_snapshot(order="ba"))
    assert len(content_hash(_snapshot())) == 64


def test_a_plan_that_sets_nothing_aside_keeps_the_hash_it_had_without_the_field():
    plan = AnalysisPlan(id="p1", version=1)
    without = {k: v for k, v in plan.model_dump(mode="json").items() if k != "set_aside"}
    canonical = json.dumps(without, sort_keys=True, separators=(",", ":"))
    assert content_hash(plan) == hashlib.sha256(canonical.encode()).hexdigest()
    aside = AnalysisPlan(id="p1", version=1, set_aside=[{"id": "H3", "reason": "no rows"}])
    assert content_hash(aside) != content_hash(plan)


def test_every_handoff_model_round_trips_its_schema_id():
    assert len(HANDOFF_SCHEMAS) == 7
    for model, schema in HANDOFF_SCHEMAS.items():
        assert parse_schema_id(schema)[1] == 1 and model.model_json_schema()


def test_handoff_objects_are_frozen_and_versioned():
    snapshot = _snapshot()
    with pytest.raises(ValidationError):
        snapshot.version = 2
    with pytest.raises(ValidationError):
        DatasetSnapshot.model_validate({"id": "x", "version": 0, "fitness": "fit"})


def test_bundle_candidate_needs_a_confirmation_tier():
    base = {"id": "b1", "version": 1}
    ok = {"claim_key": "a", "confirmation_tier": "reserve"}
    assert EvidenceBundle.model_validate(base | {"candidates": [ok]}).candidates
    with pytest.raises(ValidationError):
        EvidenceBundle.model_validate(base | {"candidates": [{"claim_key": "a"}]})


_LOCK = {
    "id": "lock1",
    "version": 1,
    "spec_hash": "a",
    "program_hash": "b",
    "golden_outputs_hash": "c",
    "snapshot_version": 1,
    "split_digest": "d",
    "locked_by": "researcher",
    "locked_at": "2026-01-01T00:00:00Z",
}


def test_a_lock_without_forecasts_parses_and_keeps_its_hash():
    lock = Lock.model_validate(_LOCK)
    assert lock.forecasts == []
    assert "forecasts" not in lock.model_dump(mode="json")
    assert content_hash(lock) == content_hash(Lock.model_validate(_LOCK | {"forecasts": []}))


def test_a_lock_keeps_its_forecasts_and_bounds_each_probability():
    forecast = {"hypothesis_id": "H1", "probability": 0.25, "reason": "small effects in the cards"}
    lock = Lock.model_validate(_LOCK | {"forecasts": [forecast]})
    assert lock.model_dump(mode="json")["forecasts"] == [forecast]
    assert content_hash(lock) != content_hash(Lock.model_validate(_LOCK))
    for probability in (0.01, 0.99):
        assert Forecast.model_validate(forecast | {"probability": probability})
    for probability in (0.0, 0.009, 0.991, 1.0):
        with pytest.raises(ValidationError):
            Forecast.model_validate(forecast | {"probability": probability})
    with pytest.raises(ValidationError):
        Forecast.model_validate(forecast | {"reason": ""})
