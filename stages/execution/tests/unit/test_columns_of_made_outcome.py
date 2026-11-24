"""An approach is given the columns of the file: an outcome its program makes by a transform is
given as the columns it is made from, since the runner reads only the file's own columns."""

from __future__ import annotations

from logos_execution.search import columns_of


def test_a_binarized_outcome_is_given_as_its_source_column():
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
    assert columns_of(program) == ["Target", "Units approved", "Age", "Gender"]


def test_an_outcome_of_the_file_is_given_as_it_is():
    program = {"outcome": ["Grade"], "exposure": ["Hours"], "covariates": []}
    assert columns_of(program) == ["Grade", "Hours"]
