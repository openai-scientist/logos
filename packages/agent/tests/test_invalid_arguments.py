"""A call with arguments that do not fit the tool is answered with what to correct: each field
and why, never the value sent."""

from pydantic import BaseModel, ValidationError

from logos_agent.runtime import _invalid


class _Args(BaseModel):
    on: str
    data: int
    evidence: list[str]


def test_an_invalid_call_names_each_field_and_why_without_the_value():
    try:
        _Args.model_validate_json('{"on": "hypothesis-1", "data": "secret-value"}')
    except ValidationError as error:
        text = _invalid(error)
    assert text.startswith("invalid arguments: ")
    assert "data:" in text and "evidence:" in text
    assert "secret-value" not in text
    assert _invalid(ValueError("x")) == "invalid arguments (ValueError)"
