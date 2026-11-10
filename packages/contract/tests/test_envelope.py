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


def test_an_entry_with_a_matching_digest_is_accepted():
    assert _entry().entry_id == "H1-main"


def test_an_entry_with_another_digest_is_refused():
    with pytest.raises(ValidationError, match="result_sha256"):
        _entry(result_sha256="0" * 64)
    with pytest.raises(ValidationError, match="result_sha256"):
        _entry(result={"a": 1})


def test_a_kind_other_than_confirmatory_or_robustness_is_refused():
    with pytest.raises(ValidationError):
        _entry(kind="exploration")
