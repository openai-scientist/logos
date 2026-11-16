"""A withheld multi-response separator is represented explicitly."""

import pytest
from pydantic import ValidationError

from logos_contract.artifacts.dataset import Variable
from logos_contract.jobs import NodeReceipt


@pytest.mark.parametrize(
    "flags,values,valid",
    [
        (["levels_withheld"], [], True),
        ([], [], False),
        (["levels_withheld"], [{"value": "a"}], False),
    ],
)
def test_a_multi_response_separator_may_be_withheld_only_with_empty_values(flags, values, valid):
    fields = dict(
        name="v1",
        position=0,
        type="string",
        measure="nominal",
        measure_source="code",
        kind="multi_response",
        flags=flags,
        values=values,
        summary={"n_valid": 100, "n_missing": 0},
    )
    if valid:
        assert Variable.model_validate(fields).delimiter is None
    else:
        with pytest.raises(ValidationError, match="delimiter"):
            Variable.model_validate(fields)


def test_a_receipt_accepts_the_card_body_limit_and_rejects_a_larger_body():
    assert len(NodeReceipt(body_json="x" * 262144, signature="0" * 128).body_json) == 262144
    with pytest.raises(ValidationError):
        NodeReceipt(body_json="x" * 262145, signature="0" * 128)
