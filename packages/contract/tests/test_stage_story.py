import pytest
from pydantic import ValidationError

from logos_contract.artifacts import StageStory


def _story(**parts) -> dict:
    return {
        "stage": "toy",
        "facts": [{"key": "rows.total", "value": 120, "source": "card"}],
        **parts,
    }


def test_a_sentence_with_marks_that_resolve_is_accepted():
    limitation = {
        "kind": "external",
        "text": "Only {{rows.total}} rows were read.",
        "source": "card",
    }
    story = StageStory.model_validate(_story(limitations=[limitation]))
    assert story.limitations[0].kind.value == "external"


def test_a_bare_digit_in_a_limitation_is_refused():
    limitation = {"kind": "external", "text": "Only 120 rows were read.", "source": "card"}
    with pytest.raises(ValidationError, match="digit stands outside a mark"):
        StageStory.model_validate(_story(limitations=[limitation]))


def test_a_mark_with_no_fact_is_refused():
    figure = {"kind": "flow", "data": {}, "caption": "Flow of {{rows.kept}} rows"}
    with pytest.raises(ValidationError, match="names no fact"):
        StageStory.model_validate(_story(figures=[figure]))
