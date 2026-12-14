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


def test_a_tool_cannot_take_the_runtimes_own_why():
    """The runtime adds ``why`` to every call and takes it out before the tool runs: a tool's
    own parameter of that name never arrives, so such a tool is refused when it is set up."""
    import pytest
    from agents.testing import ScriptedModel

    from logos_agent import CellDisclosure, MemoryRecord, Mode, Result, Runtime, tool

    @tool(reads_outcome=False, changes_data=False, decision=False)
    async def score(on: str, why: str) -> Result:
        """Score one item."""
        return Result({"scored": 1})

    with pytest.raises(ValueError, match="'why' is the runtime's"):
        Runtime(model=ScriptedModel([]), tools=[score], instructions="x", record=MemoryRecord(),
                disclosure=CellDisclosure(), mode=Mode.TOGETHER)  # fmt: skip
