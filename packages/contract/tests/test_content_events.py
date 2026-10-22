import pytest
from pydantic import ValidationError

from logos_contract.activity import (
    CONTENT_RESET,
    ContentPayload,
    content_kinds,
    content_model,
    register,
    validate_content,
)
from logos_contract.activity.hypothesis import KINDS, CardExtracted


def test_every_hypothesis_kind_is_registered_with_a_valid_example():
    kinds = content_kinds("hypothesis")
    assert set(kinds) == {m.KIND for m in KINDS} | {CONTENT_RESET}
    for kind, model in kinds.items():
        payload = validate_content(f"hypothesis.{kind}", model.EXAMPLE)
        assert isinstance(payload, model)
        assert payload.key and payload.scope


def test_an_activity_that_is_not_content_is_not_validated():
    assert content_model("hypothesis.progress") is None
    assert validate_content("hypothesis.progress", {"kind": "card"}) is None
    assert content_model("unknown.card.extracted") is None


def test_a_content_payload_needs_key_and_scope():
    body = {k: v for k, v in CardExtracted.EXAMPLE.items() if k != "key"}
    with pytest.raises(ValidationError):
        validate_content("hypothesis.card.extracted", body)


def test_a_payload_keeps_fields_the_engine_adds():
    body = CardExtracted.EXAMPLE | {"new_field": 1}
    body["card"] = body["card"] | {"venue": "TACL"}
    payload = validate_content("hypothesis.card.extracted", body)
    dumped = payload.model_dump(by_alias=True)
    assert dumped["new_field"] == 1 and dumped["card"]["venue"] == "TACL"


def test_aliased_fields_read_and_write_from():
    gap = validate_content(
        "hypothesis.synthesis.gap", content_kinds("hypothesis")["synthesis.gap"].EXAMPLE
    )
    assert gap.model_dump(by_alias=True)["gap"]["from"] == ["card-W1"]


def test_register_refuses_a_kind_declared_twice():
    class One(ContentPayload):
        KIND = "a.b"

    with pytest.raises(ValueError):
        register("engine_x", [One, One])
