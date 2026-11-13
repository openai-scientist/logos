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
    LiteratureBase,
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


_TRACE = {
    "scan_id": "scan-1",
    "op": "exposure_scan",
    "args_digest": "a" * 64,
    "part": "exploration",
    "rows": 300,
    "pairs_tested": 12,
    "rank": 1,
}


def _data_set(**fields):
    raw = _set(["a"])
    raw["hypotheses"][0].update(fields)
    return raw


def test_a_set_saved_with_a_retired_field_still_reads_and_no_longer_carries_it():
    saved = _data_set(draft_power=None)
    entry = HypothesisSet.model_validate(saved).hypotheses[0]
    assert "draft_power" not in entry.model_dump(mode="json")


def test_a_literature_base_saved_with_a_retired_field_still_reads_and_no_longer_carries_it():
    saved = {"id": "b", "version": 1, "pooled_priors": []}
    assert "pooled_priors" not in LiteratureBase.model_validate(saved).model_dump(mode="json")


def test_another_unknown_field_of_a_hypothesis_is_still_refused():
    with pytest.raises(ValidationError, match="not_a_field"):
        HypothesisSet.model_validate(_data_set(not_a_field=1))


def test_a_data_hypothesis_needs_its_trace_and_a_trace_needs_basis_data():
    assert (
        HypothesisSet.model_validate(_data_set(basis="data", origin="data", exploration=_TRACE))
        .hypotheses[0]
        .exploration.pairs_tested
        == 12
    )
    with pytest.raises(ValidationError, match="exploration trace"):
        HypothesisSet.model_validate(_data_set(basis="data", origin="data"))
    with pytest.raises(ValidationError, match="exploration trace"):
        HypothesisSet.model_validate(_data_set(basis="gap", origin="data", exploration=_TRACE))


def test_a_trace_cannot_come_from_a_literature_hypothesis():
    with pytest.raises(ValidationError, match="origin data"):
        HypothesisSet.model_validate(_data_set(basis="data", exploration=_TRACE))


@pytest.mark.parametrize("part", ["confirmation", "reserve"])
def test_a_trace_cannot_name_rows_outside_the_exploration_part(part):
    trace = {**_TRACE, "part": part}
    with pytest.raises(ValidationError, match="exploration"):
        HypothesisSet.model_validate(_data_set(basis="data", origin="data", exploration=trace))


def test_a_hypothesis_with_no_trace_keeps_the_hash_it_had_without_the_field():
    built = HypothesisSet.model_validate(_set(["a"]))
    assert "exploration" not in built.model_dump(mode="json")["hypotheses"][0]


_INQUIRY = {
    "rivals": [
        {
            "kind": "confounder",
            "statement": "Seniority raises both pay and hours.",
            "columns": ["YearsCode"],
            "card_ids": ["card-1"],
            "distinguishable": True,
            "distinguishing_note": "YearsCode is a column of the table",
        },
        {"kind": "measurement_error", "statement": "Not measurable in this table."},
    ],
    "stakes": {
        "mde": 0.12,
        "mde_scale": "standardised difference",
        "confirmation_rows": 900,
        "p_no_change": 0.4,
        "scenarios": [{"name": "no effect", "changes_understanding": True}],
    },
    "contribution_objective": "Test whether the pay gap holds beyond seniority.",
    "evidence_requirements": ["a seniority column"],
}


def test_a_hypothesis_with_no_inquiry_keeps_the_hash_it_had_without_the_field():
    plain = HypothesisSet.model_validate(_set(["a"]))
    assert "inquiry" not in plain.model_dump(mode="json")["hypotheses"][0]
    asked = HypothesisSet.model_validate(_data_set(inquiry=_INQUIRY))
    assert asked.hypotheses[0].inquiry.rivals[0].kind == "confounder"  # positive control
    assert content_hash(plain) != content_hash(asked)


def test_a_rival_must_come_from_the_closed_list_and_other_fields_are_refused():
    rival = {"kind": "magic", "statement": "x"}
    with pytest.raises(ValidationError, match="kind"):
        HypothesisSet.model_validate(_data_set(inquiry={"rivals": [rival]}))
    with pytest.raises(ValidationError, match="verdict"):
        HypothesisSet.model_validate(_data_set(inquiry={"verdict": "rival 1 is right"}))


def test_stakes_probabilities_stay_between_zero_and_one():
    with pytest.raises(ValidationError, match="p_no_change"):
        HypothesisSet.model_validate(_data_set(inquiry={"stakes": {"p_no_change": 1.5}}))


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


def _with_pairs(*pairs):
    body = _set(claim_keys=[f"k{i}" for i in range(len(pairs))])
    for item, pair in zip(body["hypotheses"], pairs, strict=True):
        item["claim_key"] = "one concept"
        item["pair_key"] = pair
    return body


def test_two_columns_of_one_concept_share_a_claim_key_and_the_same_columns_twice_do_not_pass():
    found = HypothesisSet.model_validate(_with_pairs("a|y", "b|y"))
    assert [h.pair_key for h in found.hypotheses] == ["a|y", "b|y"]
    with pytest.raises(ValidationError, match="distinct"):
        HypothesisSet.model_validate(_with_pairs("a|y", "a|y"))


def test_a_set_saved_without_a_pair_key_dumps_as_before():
    dumped = HypothesisSet.model_validate(_set(claim_keys=["a"])).model_dump(mode="json")
    assert "pair_key" not in dumped["hypotheses"][0]
    # control: the same entry with the key carries it
    body = _set(claim_keys=["a"])
    body["hypotheses"][0]["pair_key"] = "x|y"
    assert HypothesisSet.model_validate(body).model_dump(mode="json")["hypotheses"][0]["pair_key"]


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
