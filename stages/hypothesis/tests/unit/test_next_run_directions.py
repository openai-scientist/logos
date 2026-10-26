"""Directions for a later run: public datasets suggested by the dataset stage, checked by code."""

from __future__ import annotations

from pathlib import Path

import pytest
from logos_contract.artifacts import HypothesesArtifact
from logos_engine import StepError

from logos_hypothesis import documents
from logos_hypothesis.dataset_inputs import DatasetContext, read_dataset
from logos_hypothesis.pipeline.contracts import MAX_DIRECTIONS, check_hypotheses
from logos_hypothesis.prompts.loader import PromptLoader
from logos_hypothesis.science.hypothesis_gen import render_hypotheses_markdown
from tests.fixtures.dataset import DatasetFiles, run_with, suggestions_bytes
from tests.unit.test_stage_helpers import hypothesis

GAPS, REFS = {"G1"}, {"card-p-1"}


URL = "https://dataverse.example.org/dataset.xhtml?id=1"


def direction(
    candidate_id: str = "C1", statement: str = "Income shapes satisfaction.", url: str = URL
) -> dict:
    return {"statement": statement, "candidate_id": candidate_id, "source_url": url}


def load(tmp_path: Path, suggestions: bytes | None) -> DatasetContext:
    found = read_dataset(run_with(tmp_path, DatasetFiles.make(), suggestions=suggestions))
    assert found is not None
    return found


@pytest.fixture
def suggested(tmp_path: Path) -> DatasetContext:
    return load(tmp_path, suggestions_bytes())


def named(i: int, **extra: object) -> dict:
    variables = {"outcome": ["satisfaction"], "exposure": ["remote"], "covariates": []}
    return hypothesis(i, variables=variables, **extra)


def check(dataset: DatasetContext | None, directions: object = None, *items: dict):
    data: dict = {"hypotheses": list(items) or [named(1), named(2, prediction="< 0")]}
    if directions is not None:
        data["next_run_directions"] = directions
    return check_hypotheses(data, GAPS, REFS, None, dataset)


def test_only_new_direction_suggestions_are_read(tmp_path: Path) -> None:
    assert set(load(tmp_path, suggestions_bytes()).suggestions) == {"C1"}
    other = load(tmp_path, suggestions_bytes("replication"))
    assert other.suggestions == {} and other.suggestions_block == ""
    assert load(tmp_path, None).suggestions == {}


def test_the_block_names_id_title_repository_first_sentence_and_columns(
    suggested: DatasetContext,
) -> None:
    assert suggested.suggestions_block == (
        "C1: Household income panel (Harvard Dataverse). Measures household income. "
        "Columns: income -> income_level."
    )


def test_an_invalid_suggestions_input_is_refused(tmp_path: Path) -> None:
    with pytest.raises(StepError) as raised:
        load(tmp_path, b'{"suggestions": "no"}')
    assert "data suggestions are not valid" in str(raised.value)


def test_a_direction_with_a_known_id_passes(suggested: DatasetContext) -> None:
    assert check(suggested, [direction()]).ok


def test_an_unknown_candidate_id_is_a_hard_error(suggested: DatasetContext) -> None:
    result = check(suggested, [direction("C9")])
    assert any("candidate_id must be one of ['C1']" in e for e in result.errors)


def test_more_than_three_directions_are_a_hard_error(suggested: DatasetContext) -> None:
    result = check(suggested, [direction()] * (MAX_DIRECTIONS + 1))
    assert any("at most 3" in e for e in result.errors)
    assert check(suggested, [direction()] * MAX_DIRECTIONS).ok


@pytest.mark.parametrize(
    "bad", [direction(statement="  "), {"candidate_id": "C1"}, "C1", direction("")]
)
def test_an_empty_or_malformed_direction_is_a_hard_error(suggested: DatasetContext, bad) -> None:
    assert check(suggested, [bad]).errors


def test_without_suggestions_a_direction_is_rejected_and_none_is_fine(tmp_path: Path) -> None:
    for dataset in (load(tmp_path, None), None):
        errors = check(dataset, [direction()]).errors
        assert any("no public dataset was suggested" in e for e in errors)
        assert check(dataset, []).ok and check(dataset).ok


def test_a_column_only_a_suggested_dataset_has_is_not_accepted(suggested: DatasetContext) -> None:
    """The candidate's column is never a variable of the run: the card check refuses it."""
    h = hypothesis(
        1,
        variables={"outcome": ["satisfaction"], "exposure": ["income_level"], "covariates": []},
        confounders=["income_level"],
        constructs=[{"concept": "income", "variable": "income_level", "fit": "direct"}],
    )
    result = check(suggested, None, h, named(2, prediction="< 0"))
    assert not result.ok
    assert sum("income_level" in e for e in result.errors) >= 2
    assert "income_level" not in suggested.allowed


def test_the_lock_adds_origin_title_doi_and_url_from_the_candidate(
    suggested: DatasetContext,
) -> None:
    doc = {"topic": "t", "hypotheses": [named(1)], "next_run_directions": [direction()]}
    published = documents.hypotheses_document(doc, None, [], suggested)
    documents.validate_hypotheses(published)
    assert published["next_run_directions"] == [
        {
            "origin": "data_suggestion",
            "statement": "Income shapes satisfaction.",
            "candidate_id": "C1",
            "title": "Household income panel",
            "doi": "10.7910/DVN/1",
            "source_url": "https://dataverse.example.org/dataset.xhtml?id=1",
        }
    ]
    parsed = HypothesesArtifact.model_validate(published)
    assert parsed.next_run_directions[0].origin == "data_suggestion"


def test_a_set_without_directions_publishes_none() -> None:
    published = documents.hypotheses_document({"topic": "t", "hypotheses": [named(1)]}, None, [])
    assert "next_run_directions" not in published
    assert HypothesesArtifact.model_validate(published).next_run_directions == []


@pytest.mark.parametrize(
    "stale", [direction("C9"), direction(url="https://dataverse.example.org/other"), None]
)
def test_a_direction_whose_dataset_is_no_longer_suggested_is_dropped_with_a_gap(
    suggested: DatasetContext, stale: dict | None, tmp_path: Path
) -> None:
    """Another dataset under the same id, an unknown id or no suggestions at all: never paired."""
    doc = {"topic": "t", "hypotheses": [named(1)], "next_run_directions": [stale or direction()]}
    gaps: list[str] = []
    current = suggested if stale else load(tmp_path, None)
    published = documents.hypotheses_document(doc, None, [], current, gaps)
    documents.validate_hypotheses(published)
    assert "next_run_directions" not in published
    assert gaps == [
        "a next-run direction was dropped: its suggested dataset is no longer in the input"
    ]


def test_a_current_direction_adds_no_gap(suggested: DatasetContext) -> None:
    doc = {"topic": "t", "hypotheses": [named(1)], "next_run_directions": [direction()]}
    gaps: list[str] = []
    published = documents.hypotheses_document(doc, None, [], suggested, gaps)
    assert len(published["next_run_directions"]) == 1 and gaps == []


def test_the_prompt_shows_the_block_and_the_rules_only_with_suggestions(
    suggested: DatasetContext,
) -> None:
    loader = PromptLoader("ml")
    shown = loader.dataset_variables("Dataset: Survey (10 rows)")
    variables = {
        "topic": "t", "case_block": "", "constraints": "c", "valid_refs": "r", "valid_gaps": "g",
        "synthesis_json": "{}", "perspectives": "p", "judge_assessment": "", "feedback": "",
        "min_hypotheses": "3", "max_hypotheses": "6",
    }  # fmt: skip
    plain = loader.render("hypothesis_gen", **variables, **loader.with_suggestions(shown, ""))
    assert plain == loader.render("hypothesis_gen", **variables, **shown)
    assert "PUBLIC DATASETS" not in plain.user and "next_run_directions" not in plain.user
    both = loader.with_suggestions(shown, suggested.suggestions_block)
    user = loader.render("hypothesis_gen", **variables, **both).user
    assert suggested.suggestions_block in user
    for rule in ("at most 3", "outside this run", "is not empty", "one of the ids"):
        assert rule in user, rule


def test_the_markdown_lists_directions_only_when_present() -> None:
    doc = {"topic": "t", "hypotheses": [named(1)]}
    assert "Directions for a later run" not in render_hypotheses_markdown(doc)
    text = render_hypotheses_markdown({**doc, "next_run_directions": [direction()]})
    assert "## Directions for a later run" in text
    assert "outside this run" in text and "does not test them" in text
    assert "- Income shapes satisfaction. (dataset C1)" in text
