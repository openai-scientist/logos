"""An approach is given the columns of the file and the columns the runner derives: an outcome its
program makes by a transform that the runner can make is given as itself, with its recipe."""

from __future__ import annotations

import pytest
from logos_contract import DatasetSnapshot

from logos_execution.search import columns_of, derivations, measured_columns


def test_a_binarized_outcome_is_given_as_a_derived_column_with_its_recipe():
    program = {
        "outcome": ["Target = Dropout"],
        "exposure": ["Units approved"],
        "covariates": ["Age", "Gender"],
        "transforms": [
            {
                "kind": "binarize",
                "variables": ["Target"],
                "levels": ["Dropout"],
                "into": "Target = Dropout",
            }
        ],
    }
    assert columns_of(program) == ["Target = Dropout", "Units approved", "Age", "Gender"]
    assert derivations(program) == [
        {
            "kind": "binarize",
            "variables": ["Target"],
            "levels": ["Dropout"],
            "into": "Target = Dropout",
        }
    ]


def test_an_outcome_a_transform_changes_in_place_is_given_as_its_sources():
    program = {
        "outcome": ["Grade"],
        "exposure": ["Hours"],
        "covariates": [],
        "transforms": [{"kind": "binarize", "variables": ["Grade"], "levels": ["A"]}],
    }
    assert derivations(program) == []
    assert columns_of(program) == ["Grade", "Hours"]


def test_an_outcome_of_the_file_is_given_as_it_is():
    program = {"outcome": ["Grade"], "exposure": ["Hours"], "covariates": []}
    assert columns_of(program) == ["Grade", "Hours"]


@pytest.mark.parametrize(
    ("marks", "counted"),
    [
        ({}, True),
        ({"measure": "code"}, True),
        ({"measure": "file"}, True),
        ({"measure": "researcher"}, True),
        ({"measure": "model"}, False),
        ({"measure": "codebook"}, False),
    ],
)
def test_a_measure_the_agent_set_does_not_make_a_column_a_measurement(marks, counted):
    row = {"column": "dose", "measure": "scale", "source_marks": marks}
    snapshot = DatasetSnapshot(id="s", version=1, fitness="fit", dictionary=[row])
    assert (measured_columns(snapshot) == ["dose"]) is counted
