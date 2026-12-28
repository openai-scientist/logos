from logos_contract import (
    ContractModel,
)


def test_contract_receiver_ignores_additive_fields():
    class M(ContractModel):
        a: int

    assert M(a=1, b=2).model_dump() == {"a": 1}
