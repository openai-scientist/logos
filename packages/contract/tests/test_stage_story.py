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


def test_a_bare_digit_in_a_caption_is_refused():
    figure = {"kind": "flow", "data": {}, "caption": "Flow of {{rows.total}} rows in 2 steps"}
    with pytest.raises(ValidationError, match="digit stands outside a mark"):
        StageStory.model_validate(_story(figures=[figure]))


def test_a_mark_with_no_fact_is_refused():
    figure = {"kind": "flow", "data": {}, "caption": "Flow of {{rows.kept}} rows"}
    with pytest.raises(ValidationError, match="names no fact"):
        StageStory.model_validate(_story(figures=[figure]))


def test_a_digit_inside_a_mark_key_is_allowed():
    story = _story(facts=[{"key": "p25.v1", "value": 3, "source": "card"}])
    figure = {"kind": "flow", "data": {}, "caption": "Quartile {{p25.v1}}"}
    assert StageStory.model_validate({**story, "figures": [figure]}).figures


def test_repeated_fact_keys_are_refused():
    facts = [{"key": "a", "source": "s"}, {"key": "a", "source": "s"}]
    with pytest.raises(ValidationError, match="unique"):
        StageStory.model_validate({"stage": "toy", "facts": facts})
