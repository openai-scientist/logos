"""Data suggestions after the lock: one search, a view for each purpose that applies."""

import json
from functools import partial

import httpx
import pytest
from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_contract.artifacts import DATASET_DATA_CARD, DataSuggestions
from logos_discovery.pipeline import DiscoveryError, discover
from logos_engine import ProviderError, ProviderUnavailable, StageCapReached

from logos_experiment_design.config import ExperimentDesignSettings
from logos_experiment_design.steps import suggest
from logos_experiment_design.steps.suggest import concepts_of
from tests.support.data_card import card_body
from tests.support.discovery import FakeSource, ScriptedModel, hit, make_host
from tests.unit.steps.test_analysis_role import open_run

TYPED = {"prediction": "> 0", "falsify": {"text": "No gain", "zone": [None, 0], "unit": "points"}}


def construct(concept, variable=None):
    return {
        "concept": concept,
        "variable": variable,
        "fit": "direct" if variable else "unmeasured",
    }


def hypotheses(*constructs):
    body = {"id": "H1", "statement": "Commuting lowers satisfaction", **TYPED}
    return {"hypotheses": [body | ({"constructs": list(constructs)} if constructs else {})]}


MEASURED_AND_MISSING = hypotheses(
    construct("satisfaction", "satisfaction"), construct("commute time")
)


def documents(hyp, *, citation=None, with_card=True):
    source = card_body()["source"] | ({"citation": citation} if citation else {})
    card = card_body() | {"source": source}
    return [(HYPOTHESIS_HYPOTHESES, hyp), *([(DATASET_DATA_CARD, card)] if with_card else [])]


def fake_repository(monkeypatch, *hits):
    source = FakeSource(*hits)
    monkeypatch.setattr(suggest, "discover", partial(discover, sources=[source], client=OFFLINE))
    return source


#: The search reads file headers over HTTP; here every file answers 404, offline.
OFFLINE = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404)))


def run_suggest(tmp_path, model, hyp, *, power=False, docs=None, **settings):
    ctx, run = open_run(tmp_path, documents(hyp, **(docs or {})))
    host = make_host(model)
    host.settings = ExperimentDesignSettings(**settings)
    host.inputs, host.request = ctx.inputs, ctx.request
    if power:
        run.store.write(5, "deterministic_findings.json", json.dumps([{"id": "sesoi-power-E1"}]))
    return suggest.suggest(host, run.store)


def views(result) -> dict:
    document = DataSuggestions.model_validate(result.outputs[suggest.DATA_SUGGESTIONS])
    return {view.purpose: view for view in document.suggestions}


def test_an_unmeasured_construct_gets_a_missing_construct_view_with_the_matched_column(
    tmp_path, monkeypatch
):
    has = hit("Commute survey", ("commute_minutes", "satisfaction"), doi="10.1/commute")
    lacks = hit("Wage survey", ("wage",))
    fake_repository(monkeypatch, has, lacks)
    model = ScriptedModel({"commute time": "commute_minutes"})
    result = run_suggest(tmp_path, model, MEASURED_AND_MISSING)
    assert model.concepts == [["commute time", "satisfaction"]]  # unmeasured first
    found = views(result)
    assert list(found) == ["replication", "missing_construct"]
    assert [c.title for c in found["replication"].candidates] == ["Commute survey", "Wage survey"]
    (match,) = found["missing_construct"].candidates
    assert match.title == "Commute survey"
    assert match.concept_columns["commute time"] == "commute_minutes"
    markdown = result.outputs[suggest.DATA_SUGGESTIONS_MD]
    assert "## Missing constructs" in markdown and "| commute time | commute_minutes |" in markdown
    assert result.gaps == []


def test_no_unmeasured_construct_means_no_missing_construct_view(tmp_path, monkeypatch):
    fake_repository(monkeypatch, hit("Survey", ("satisfaction",)))
    both_measured = hypotheses(construct("satisfaction", "satisfaction"), construct("rank", "rank"))
    result = run_suggest(tmp_path, ScriptedModel(), both_measured)
    assert list(views(result)) == ["replication"]


def test_a_power_view_needs_the_sesoi_power_finding_and_a_larger_candidate(tmp_path, monkeypatch):
    big = hit("Big survey", ("satisfaction",), n_rows=500)
    equal = hit("Equal survey", ("satisfaction",), n_rows=84)
    unknown = hit("Unsized survey", ("satisfaction",), n_rows=None)
    fake_repository(monkeypatch, big, equal, unknown)
    without = run_suggest(tmp_path / "a", ScriptedModel(), MEASURED_AND_MISSING)
    assert "power" not in views(without)
    assert "Larger samples" not in without.outputs[suggest.DATA_SUGGESTIONS_MD]
    found = run_suggest(tmp_path / "b", ScriptedModel(), MEASURED_AND_MISSING, power=True)
    (match,) = views(found)["power"].candidates
    assert match.title == "Big survey"
    markdown = found.outputs[suggest.DATA_SUGGESTIONS_MD]
    assert "This run has 84 rows." in markdown and "500 rows here, 84 rows in this run" in markdown


def test_the_run_own_dataset_is_not_a_replication_suggestion(tmp_path, monkeypatch):
    own_doi = hit("Remote work data", ("satisfaction",), doi="10.1234/OWN")
    own_title = hit("remote WORK survey!", ("satisfaction",), source_url="https://x.example.org/2")
    other = hit("Other survey", ("satisfaction",), source_url="https://x.example.org/3")
    fake_repository(monkeypatch, own_doi, own_title, other)
    result = run_suggest(
        tmp_path,
        ScriptedModel(),
        MEASURED_AND_MISSING,
        docs={"citation": "Remote work. Zenodo. https://doi.org/10.1234/own"},
    )
    assert [c.title for c in views(result)["replication"].candidates] == ["Other survey"]


def test_the_run_own_dataset_is_in_no_view(tmp_path, monkeypatch):
    own = hit("Remote work data", ("commute_minutes", "satisfaction"), doi="10.1234/OWN")
    other = hit(
        "Other survey",
        ("commute_minutes", "satisfaction"),
        source_url="https://x.example.org/3",
    )
    fake_repository(monkeypatch, own, other)
    model = ScriptedModel({"commute time": "commute_minutes"})
    result = run_suggest(
        tmp_path,
        model,
        MEASURED_AND_MISSING,
        power=True,
        docs={"citation": "Remote work. Zenodo. https://doi.org/10.1234/own"},
    )
    found = views(result)
    assert list(found) == ["replication", "missing_construct", "power"]
    for view in found.values():
        assert all(c.title != "Remote work data" for c in view.candidates)
    assert [c.title for c in found["missing_construct"].candidates] == ["Other survey"]


def test_no_search_when_the_setting_is_off_or_the_run_has_no_data_card(tmp_path, monkeypatch):
    source = fake_repository(monkeypatch, hit("Survey", ("satisfaction",)))
    model = ScriptedModel()
    off = run_suggest(tmp_path / "a", model, MEASURED_AND_MISSING, suggest=False)
    no_card = run_suggest(tmp_path / "b", model, MEASURED_AND_MISSING, docs={"with_card": False})
    for result in (off, no_card):
        assert result.outputs == {} and result.gaps == []
    assert source.queries == [] and model.concepts == []


def test_fewer_than_two_concepts_is_a_gap_and_no_search(tmp_path, monkeypatch):
    source = fake_repository(monkeypatch, hit("Survey", ("satisfaction",)))
    one = hypotheses(construct("satisfaction", "satisfaction"))
    result = run_suggest(tmp_path, ScriptedModel(), one)
    assert result.outputs == {} and "fewer than 2" in result.gaps[0]
    assert source.queries == []


def test_a_search_that_cannot_start_is_a_gap_not_a_failure(tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise DiscoveryError("the search brief failed: no answer")

    monkeypatch.setattr(suggest, "discover", failing)
    result = run_suggest(tmp_path, ScriptedModel(), MEASURED_AND_MISSING)
    assert result.outputs == {}
    assert result.gaps == [
        "data suggestions: the search could not start: the search brief failed: no answer"
    ]


def test_a_failed_model_call_is_a_gap_because_the_plan_is_already_locked(tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise ProviderError("the provider refused the call")

    monkeypatch.setattr(suggest, "discover", failing)
    result = run_suggest(tmp_path, ScriptedModel(), MEASURED_AND_MISSING)
    assert result.outputs == {}
    assert result.gaps == ["data suggestions: a model call failed: ProviderError"]


def test_the_stage_cap_during_the_search_is_a_gap(tmp_path, monkeypatch):
    def capped(*args, **kwargs):
        raise StageCapReached("cap")

    monkeypatch.setattr(suggest, "discover", capped)
    result = run_suggest(tmp_path, ScriptedModel(), MEASURED_AND_MISSING)
    assert result.outputs == {}
    assert result.gaps == ["data suggestions: the stage token cap was reached during the search"]


def test_a_transient_provider_outage_propagates_so_the_run_pauses(tmp_path, monkeypatch):
    def down(*args, **kwargs):
        raise ProviderUnavailable("down")

    monkeypatch.setattr(suggest, "discover", down)
    with pytest.raises(ProviderUnavailable):
        run_suggest(tmp_path, ScriptedModel(), MEASURED_AND_MISSING)


def test_the_search_is_one_pass_with_the_settings_limits(tmp_path, monkeypatch):
    seen = {}

    def spy(ctx, problem, **kwargs):
        seen.update(problem=problem, **kwargs)
        return discover(ctx, problem, sources=[FakeSource()], **kwargs)

    monkeypatch.setattr(suggest, "discover", spy)
    run_suggest(tmp_path, ScriptedModel(), MEASURED_AND_MISSING, suggest_per_source=3)
    assert seen["widen"] is False and seen["purpose"] == "replication"
    assert (seen["per_source"], seen["max_shown"]) == (3, 5)
    assert seen["max_bytes"] == 200_000_000
    assert seen["problem"] == {
        "hypotheses": ["Commuting lowers satisfaction"],
        "unit_of_observation": "one respondent",
    }


def test_concepts_are_deduplicated_unmeasured_first_and_capped_at_six():
    docs = [
        {"constructs": [construct("Income", "inc"), construct("age", "age")]},
        {"constructs": [construct("income", "inc2"), construct("Mood")]},
        {"constructs": [construct(f"c{n}", f"v{n}") for n in range(5)]},
    ]
    names, unmeasured = concepts_of(docs)
    assert names[:1] == ["Mood"] and unmeasured == {"Mood"}
    assert len(names) == 6 and names[1:3] == ["Income", "age"]
    assert [n.casefold() for n in names].count("income") == 1


def test_a_concept_one_hypothesis_measures_is_not_unmeasured():
    docs = [{"constructs": [construct("Mood")]}, {"constructs": [construct("mood", "mood")]}]
    assert concepts_of(docs) == (["Mood"], set())


def test_without_constructs_the_variable_names_stand_in():
    docs = [
        {"variables": {"outcome": ["satisfaction"], "exposure": ["group"], "covariates": ["rank"]}}
    ]
    assert concepts_of(docs) == (["satisfaction", "group", "rank"], set())
    assert concepts_of([{"statement": "x"}]) == ([], set())
