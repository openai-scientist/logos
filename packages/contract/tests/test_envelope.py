import hashlib

import pytest
from pydantic import ValidationError

from logos_contract import EnvelopeEntry, result_sha256


def _entry(**changes):
    result = {"b": 1, "a": [1.5, None]}
    fields = {
        "lock_id": "l",
        "spec_hash": "s",
        "entry_id": "H1-main",
        "kind": "confirmatory",
        "job_id": "j",
        "finished_at": "2026-01-01T00:00:00.000000Z",
        "result": result,
        "result_sha256": result_sha256(result),
    }
    return EnvelopeEntry(**{**fields, **changes})


def test_the_digest_is_of_the_canonical_json():
    assert result_sha256({"b": 1, "a": 2}) == result_sha256({"a": 2, "b": 1})
    assert result_sha256({"a": 1}) != result_sha256({"a": 2})


def test_an_entry_with_another_digest_is_refused():
    with pytest.raises(ValidationError, match="result_sha256"):
        _entry(result_sha256="0" * 64)
    with pytest.raises(ValidationError, match="result_sha256"):
        _entry(result={"a": 1})


def test_a_result_with_a_number_that_is_not_finite_keeps_its_digest_on_the_wire():
    result = {"estimate": float("nan"), "ci": [float("-inf"), 2.0]}
    sent = _entry(result=result, result_sha256=result_sha256(result)).model_dump(mode="json")
    received = EnvelopeEntry.model_validate(sent)  # the Platform takes the digest again
    assert received.result == {"estimate": None, "ci": [None, 2.0]}
    # a finite result keeps the digest stored entries already carry
    assert result_sha256({"b": 1.5, "a": 2}) == hashlib.sha256(b'{"a":2,"b":1.5}').hexdigest()
