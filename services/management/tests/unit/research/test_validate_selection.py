"""The accept selection is checked against the ids the gate offered, whatever the stage."""

from types import SimpleNamespace

import pytest

from management.core.errors import APIError
from management.research.orchestrator import validate_selection

OFFERED = {
    "key": "section_ids",
    "noun_singular": "section",
    "noun_plural": "sections",
    "valid_ids": ["intro", "results"],
}


def stage(**snapshot):
    return SimpleNamespace(config_snapshot=snapshot)


def test_ids_the_gate_offered_pass():
    validate_selection(stage(selection=OFFERED), {"section_ids": ["results"]})


@pytest.mark.parametrize(
    "selection,message",
    [
        ({}, "Select at least one section"),
        ({"section_ids": []}, "Select at least one section"),
        ({"hypothesis_ids": ["H1"]}, "Select at least one section"),  # another stage's key
        ({"section_ids": ["intro", "x"]}, "Selection contains an unknown section id"),
    ],
)
def test_a_missing_or_unknown_id_is_refused_with_the_gates_noun(selection, message):
    with pytest.raises(APIError) as caught:
        validate_selection(stage(selection=OFFERED), selection)
    assert caught.value.code == "INVALID_SELECTION" and message in str(caught.value.message)


def test_a_stage_whose_gates_offered_nothing_has_nothing_to_check():
    validate_selection(stage(), {})
