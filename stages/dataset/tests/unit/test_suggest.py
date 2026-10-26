"""suggest: public datasets for another hypothesis direction, beside the data card."""

import json

import pytest
from logos_contract.artifacts import DATASET_DATA_SUGGESTIONS, DataCard, DataSuggestions
from logos_contract.artifacts.discovery import Candidates
from logos_engine import ProviderError, ProviderUnavailable, StageCapReached
from logos_tables.profiling import profile

from logos_dataset.card import build_card
from logos_dataset.reading import read_dataset
from logos_dataset.settings import DatasetSettings
from logos_dataset.steps import describe, suggest
from tests.fakes import BRIEF, candidate, case_params


class Ctx:
    def __init__(self, card, **settings):
        self.params = case_params("Does salary change satisfaction?", kind="test")
        self.settings = DatasetSettings(**settings)
        self.files = {}
        if card is not None:
            self.files[(describe.STEP, describe.CARD)] = json.loads(card.model_dump_json())

    def read_json(self, step, name):
        return self.files[(step, name)]

    def exists(self, step, name):
        return (step, name) in self.files


@pytest.fixture
def card(so_csv, settings):
    loaded = read_dataset(so_csv, "so.csv")
    built = build_card(
        loaded, profile(loaded.frame, loaded, settings), settings, {}, [], len(loaded.frame)
    )
    return DataCard.model_validate(json.loads(built.model_dump_json()))


@pytest.fixture
def search(monkeypatch):
    """Replace the public search; it records what it was asked and returns ``found``."""
    calls = []

    def fake(ctx, problem, **kwargs):
        calls.append((problem, kwargs))
        found = fake.found
        if isinstance(found, Exception):
            raise found
        return Candidates.model_validate(
            {
                "purpose": kwargs["purpose"],
                "brief": BRIEF,
                "candidates": found,
            }
        )

    fake.calls = calls
    fake.found = [candidate(1), candidate(2)]
    monkeypatch.setattr(suggest, "discover", fake)
    return fake


def test_a_card_gives_suggestions_for_a_new_direction_with_the_search_limits(card, search):
    result = suggest.run(Ctx(card, discover_per_source=7, discover_max_shown=3))
    document = DataSuggestions.model_validate(result.outputs[suggest.DATA_SUGGESTIONS])
    assert document.schema_id == DATASET_DATA_SUGGESTIONS
    assert [view.purpose for view in document.suggestions] == ["new_direction"]
    assert [c.candidate_id for c in document.suggestions[0].candidates] == ["C1", "C2"]
    problem, kwargs = search.calls[0]
    assert kwargs["purpose"] == "new_direction" and kwargs["widen"] is False
    assert (kwargs["per_source"], kwargs["max_shown"]) == (7, 3)
    assert problem["problem"] == "Does salary change satisfaction?"
    names = [v["name"] for v in problem["variables"]]
    assert names == [v.name for v in card.variables]
    assert "# Data suggestions" in result.outputs[suggest.DATA_SUGGESTIONS_MD]
    assert "## C1. Survey 1" in result.outputs[suggest.DATA_SUGGESTIONS_MD]


def test_the_dataset_of_the_run_is_left_out_by_doi_or_title(card, search):
    card.source.citation = "Survey 1. Harvard Dataverse. https://doi.org/10.7910/DVN/1"
    search.found = [
        candidate(1),
        candidate(2, doi=None, title=card.title.upper() + "!"),
        candidate(3),
    ]
    result = suggest.run(Ctx(card))
    document = DataSuggestions.model_validate(result.outputs[suggest.DATA_SUGGESTIONS])
    assert [c.candidate_id for c in document.suggestions[0].candidates] == ["C3"]


def test_the_setting_off_or_a_run_without_a_card_never_searches(card, search):
    for ctx in (Ctx(card, suggest=False), Ctx(None)):
        result = suggest.run(ctx)
        assert result.outputs == {} and result.gaps == []
    assert search.calls == []


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (suggest.DiscoveryError("no brief"), "the search could not start: no brief"),
        (ProviderError("refused"), "a model call failed: ProviderError"),
        (StageCapReached("cap"), "the stage token cap was reached during the search"),
    ],
)
def test_a_failed_search_is_a_gap_not_a_failure(card, search, error, text):
    search.found = error
    result = suggest.run(Ctx(card))
    assert result.outputs == {} and result.gaps == [f"data suggestions: {text}"]


def test_a_transient_provider_outage_propagates_so_the_run_pauses(card, search):
    search.found = ProviderUnavailable("down")
    with pytest.raises(ProviderUnavailable):
        suggest.run(Ctx(card))
