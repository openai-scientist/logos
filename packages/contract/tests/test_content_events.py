from logos_contract.activity import (
    validate_content,
)
from logos_contract.activity.hypothesis import CardExtracted


def test_a_payload_keeps_fields_the_engine_adds():
    body = CardExtracted.EXAMPLE | {"new_field": 1}
    body["card"] = body["card"] | {"venue": "TACL"}
    payload = validate_content("hypothesis.card.extracted", body)
    dumped = payload.model_dump(by_alias=True)
    assert dumped["new_field"] == 1 and dumped["card"]["venue"] == "TACL"
