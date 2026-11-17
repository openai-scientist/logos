"""What a result speaks for is stated by code from the program that runs, and each way its rows
differ from the population the question names is said, never refused."""

from __future__ import annotations

from typing import Any

import pytest
from logos_engine.harness import Actor, Workspace

from logos_experiment_design.speaks_for import QUESTION_POPULATION, speaks_for

WORKING = {
    "column": "workclass",
    "requirement": "Working adults",
    "levels": ["Private", "Self-emp"],
    "confirmed": True,
    "no_levels": False,
}


class _Host:
    def write(self, name: str, value: Any) -> None:
        pass


def _ws(*asked: dict[str, Any]) -> Workspace:
    ws = Workspace(_Host())  # type: ignore[arg-type]
    ws.put(QUESTION_POPULATION, list(asked), Actor.code)
    return ws


def program(*filters: dict[str, Any]) -> dict[str, Any]:
    return {"exposure": ["education_num"], "outcome": ["hours"], "population": list(filters)}


def keep(column: str, *levels: str) -> dict[str, Any]:
    return {"variable": column, "levels": list(levels), "min": None, "max": None}


def test_rows_that_keep_the_people_the_question_names_differ_in_nothing():
    said = speaks_for(_ws(WORKING), program(keep("workclass", "Self-emp", "Private")))
    assert said["differs"] == []
    assert said["rows_words"] == "the rows where workclass is one of Self-emp, Private"
    assert said["asked"] == ["Working adults (workclass is one of Private, Self-emp)"]
    assert said["words"] == (
        "The result speaks for the rows where workclass is one of Self-emp, Private."
    )


@pytest.mark.parametrize(
    ("asked", "filters", "kind", "words"),
    [
        (
            {**WORKING, "confirmed": False},
            [],
            "unconfirmed",
            "the researcher did not confirm which rows they are, so no filter keeps them",
        ),
        (
            {**WORKING, "levels": [], "no_levels": True},
            [],
            "no_levels",
            "the column has no levels to choose",
        ),
        (WORKING, [], "not_filtered", "no level of the column was chosen"),
        (
            WORKING,
            [keep("workclass", "Private")],
            "other_levels",
            "the rows kept are workclass is one of Private",
        ),
    ],
)
def test_each_way_the_rows_differ_from_the_question_is_named(asked, filters, kind, words):
    said = speaks_for(_ws(asked), program(*filters))
    (one,) = said["differs"]
    assert one["kind"] == kind and words in one["words"]
    assert "the question asks about Working adults (workclass" in one["words"]
    assert words in said["words"]


def test_rows_the_question_does_not_name_are_said_with_the_agents_reason():
    said = speaks_for(_ws(), program(keep("sex", "Female")), reason="the field is about women")
    (one,) = said["differs"]
    assert one["kind"] == "not_asked"
    assert said["words"] == (
        "The result speaks for the rows where sex is one of Female: the rows are kept by sex is "
        "one of Female, which the question does not name. The agent chose the rows because: the "
        "field is about women."
    )


def test_nothing_is_stated_when_the_question_names_no_one_and_every_row_runs():
    assert speaks_for(_ws(), program()) is None
    assert speaks_for(_ws(WORKING), None) is None
    # positive control: the same program on a question that names a population is stated
    assert speaks_for(_ws(WORKING), program())["rows_words"] == "every row of the table"


def test_the_contrast_of_the_exposure_and_a_requirement_on_the_outcome_are_not_rows():
    contrast = keep("education_num", "9", "13")
    on_outcome = {**WORKING, "column": "hours", "requirement": "Full-time workers"}
    said = speaks_for(
        _ws(WORKING, on_outcome), program(contrast, keep("workclass", *WORKING["levels"]))
    )
    assert said["rows"] == [keep("workclass", *WORKING["levels"])] and said["differs"] == []
    assert "Full-time" not in " ".join(said["asked"])


def test_the_population_the_hypothesis_carries_is_the_one_the_rows_are_compared_with():
    carried = {
        "column": "workclass",
        "requirement": "Working adults",
        "levels": ["Private"],
        "confirmed": True,
    }
    said = speaks_for(
        _ws({**WORKING, "no_levels": False}),
        program(keep("workclass", "Private")),
        hypothesis={"population": [carried]},
    )
    assert said["differs"] == []
    # positive control: without the carried rows the prelude's rows say other levels were kept
    (one,) = speaks_for(_ws(WORKING), program(keep("workclass", "Private")))["differs"]
    assert one["kind"] == "other_levels"


def test_a_concept_a_column_only_stands_in_for_is_said_beside_the_rows():
    fits = [
        {"concept": "years of schooling", "variable": "education_num", "fit": "direct"},
        {"concept": "work effort", "variable": "hours", "fit": "proxy"},
        {"concept": "motivation", "variable": None, "fit": "unmeasured"},
    ]
    said = speaks_for(_ws(), program(), hypothesis={"construct_fit": fits})
    assert [c["concept"] for c in said["measures"]] == ["work effort", "motivation"]
    assert said["measures_words"] == (
        "The column hours stands in for work effort (a proxy): the result speaks for hours, not "
        "for work effort as such. No column measures motivation."
    )
    assert said["words"].endswith(said["measures_words"]) and said["differs"] == []
    # positive control: concepts measured directly leave nothing to state
    assert speaks_for(_ws(), program(), hypothesis={"construct_fit": fits[:1]}) is None
