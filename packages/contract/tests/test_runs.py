import json

import pytest
from pydantic import ValidationError

from logos_contract import (
    ArtifactRef,
    RunCreateRequest,
)


def test_request_secrets_hidden_and_explicit_wire_unmasks(request_data):
    req = RunCreateRequest(**request_data)
    for marker in ("sk-test", "integration-secret"):
        assert marker not in repr(req)
        assert marker not in json.dumps(req.model_dump(mode="json"))
        assert marker not in str(req.model_dump())
    assert req.to_wire()["models"]["stage"]["api_key"] == "sk-test"
    assert req.to_wire()["integrations"]["search"] == "integration-secret"


def test_request_rejects_incompatible_contract(request_data):
    with pytest.raises(ValidationError, match="incompatible contract_version"):
        RunCreateRequest(**(request_data | {"contract_version": "2.0"}))


def test_artifact_ref_schema_alias_roundtrip():
    data = dict(
        artifact_id="a",
        schema="hypothesis.hypotheses/v1",
        version=1,
        sha256="0" * 64,
        download_url="http://p/a",
    )
    assert ArtifactRef(**data).model_dump(by_alias=True)["schema"] == "hypothesis.hypotheses/v1"
    with pytest.raises(ValidationError):
        ArtifactRef(**(data | {"schema": "broken"}))


@pytest.mark.parametrize(
    ("body", "valid"),
    [
        ({"action": "comment", "text": "the limits section is too short"}, True),
        ({"action": "comment", "text": "   "}, False),  # control: no words and no findings
        ({"action": "comment"}, False),
        ({"action": "comment", "text": "words", "option_id": "x"}, False),
    ],
)
def test_a_comment_carries_words_or_findings(body, valid):
    from logos_contract import GateAnswer

    if valid:
        assert GateAnswer(**body, actor="user").text == body["text"]
    else:
        with pytest.raises(ValidationError):
            GateAnswer(**body, actor="user")
