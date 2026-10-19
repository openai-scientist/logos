import pytest

from logos_contract import (
    ContractModel,
    is_compatible,
    parse_schema_id,
)


@pytest.mark.parametrize("version", ["", "one", "1", "1.x", "1.0.extra", "01.0"])
def test_malformed_version_is_incompatible(version):
    assert not is_compatible(version)


def test_parse_schema_id():
    assert parse_schema_id("hypothesis.hypotheses/v1") == ("hypothesis.hypotheses", 1)


@pytest.mark.parametrize(
    "schema_id", ["hypotheses", "/v1", "hypothesis.hypotheses/v0", "x/v1/more"]
)
def test_parse_schema_id_rejects_invalid(schema_id):
    with pytest.raises(ValueError):
        parse_schema_id(schema_id)


def test_contract_receiver_ignores_additive_fields():
    class M(ContractModel):
        a: int

    assert M(a=1, b=2).model_dump() == {"a": 1}
