from logos_contract import (
    ContractModel,
    parse_schema_id,
)


def test_parse_schema_id():
    assert parse_schema_id("hypothesis.hypotheses/v1") == ("hypothesis.hypotheses", 1)


def test_contract_receiver_ignores_additive_fields():
    class M(ContractModel):
        a: int

    assert M(a=1, b=2).model_dump() == {"a": 1}
