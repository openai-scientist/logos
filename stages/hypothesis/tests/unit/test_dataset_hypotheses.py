"""Hypotheses of a dataset run name variables of the data card; code checks the names."""

from __future__ import annotations

from pathlib import Path

import pytest

from logos_hypothesis import documents
from logos_hypothesis.dataset_inputs import DatasetContext, read_dataset, screen_scope
from logos_hypothesis.pipeline.contracts import (
    CAUSAL_WITHOUT_CONFOUNDERS,
    Findings,
    check_hypotheses,
    settle_claim,
)
from logos_hypothesis.pipeline.gates import review_hypotheses
from tests.fixtures.dataset import DatasetFiles, run_with
from tests.unit.test_stage_helpers import hypothesis

GAPS, REFS = {"G1"}, {"card-p-1"}


@pytest.fixture
def dataset(tmp_path: Path) -> DatasetContext:
    found = read_dataset(run_with(tmp_path, DatasetFiles.make()))
    assert found is not None
    return found


def named(i: int, outcome: list[str], exposure: list[str], **extra: object) -> dict:
    variables = {"outcome": outcome, "exposure": exposure, "covariates": []}
    return hypothesis(i, variables=variables, **extra)


def check(dataset: DatasetContext | None, *items: dict) -> Findings:
    return check_hypotheses({"hypotheses": list(items)}, GAPS, REFS, None, dataset)


def good(dataset: DatasetContext) -> Findings:
    return check(
        dataset,
        named(1, ["satisfaction"], ["remote"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )


def test_a_set_that_names_card_variables_passes(dataset: DatasetContext) -> None:
    assert good(dataset).ok


def test_variables_are_ignored_without_a_dataset() -> None:
    plain = [hypothesis(1), hypothesis(2, prediction="< 0")]
    with_names = [named(1, ["nope"], ["nope"]), named(2, ["x"], ["x"], prediction="< 0")]
    assert check(None, *plain).ok
    assert check(None, *with_names).ok


def test_a_missing_or_empty_variables_field_is_soft(dataset: DatasetContext) -> None:
    ok = named(2, ["satisfaction"], ["tenure"], prediction="< 0")
    both = {"exposure": ["remote"]}
    soft = [
        ("variables is missing", hypothesis(1)),
        ("variables.outcome needs", hypothesis(1, variables=both)),
        ("variables.exposure needs", hypothesis(1, variables={"outcome": ["satisfaction"]})),
        ("variables.outcome needs", hypothesis(1, variables={**both, "outcome": []})),
    ]
    for needle, h in soft:
        result = check(dataset, h, ok)
        assert not result.errors, needle
        assert any(needle in s for s in result.soft), needle


def test_a_present_but_malformed_variables_field_is_a_hard_error(dataset: DatasetContext) -> None:
    ok = named(2, ["satisfaction"], ["tenure"], prediction="< 0")
    both = {"exposure": ["remote"]}
    bad = [
        ("must be an object", hypothesis(1, variables=["satisfaction"])),
        (
            "variables.outcome must be a list",
            hypothesis(1, variables={**both, "outcome": "satisfaction"}),
        ),
        (
            "covariates must be",
            hypothesis(1, variables={**both, "outcome": ["satisfaction"], "covariates": "tenure"}),
        ),
    ]
    for needle, h in bad:
        result = check(dataset, h, ok)
        assert any(needle in e for e in result.errors), needle


def test_an_unknown_variable_name_is_a_hard_error(dataset: DatasetContext) -> None:
    result = check(
        dataset,
        named(1, ["job_satisfaction"], ["remote"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )
    assert any("job_satisfaction" in e and "not variables" in e for e in result.errors)


def test_an_unknown_covariate_is_a_hard_error(dataset: DatasetContext) -> None:
    h = named(1, ["satisfaction"], ["remote"])
    h["variables"]["covariates"] = ["age"]
    result = check(dataset, h, named(2, ["satisfaction"], ["tenure"], prediction="< 0"))
    assert any("covariates" in e and "age" in e for e in result.errors)


def test_the_same_variable_as_outcome_and_exposure_is_a_hard_error(
    dataset: DatasetContext,
) -> None:
    result = check(
        dataset,
        named(1, ["satisfaction"], ["satisfaction"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )
    assert any("both outcome and exposure" in e for e in result.errors)


def test_an_identifier_outcome_is_a_soft_problem_only(dataset: DatasetContext) -> None:
    result = check(
        dataset,
        named(1, ["respondent_id"], ["remote"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )
    assert not result.errors
    assert any("respondent_id" in s and "identifier" in s for s in result.soft)


def test_personal_data_and_flagged_variables_are_soft(dataset: DatasetContext) -> None:
    result = check(
        dataset,
        named(1, ["satisfaction"], ["email"]),
        named(2, ["satisfaction"], ["shoe_size"], prediction="< 0"),
    )
    assert not result.errors
    assert any("email" in s and "personal data" in s for s in result.soft)
    assert any("shoe_size" in s and "missing" in s for s in result.soft)


def test_a_multi_response_outcome_only_counts_as_a_concern_for_an_outcome(
    dataset: DatasetContext,
) -> None:
    var = dataset.card.variable("role")
    assert var is not None
    var.kind, var.delimiter = "multi_response", ";"
    as_outcome = check(
        dataset,
        named(1, ["role"], ["remote"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )
    as_exposure = check(
        dataset,
        named(1, ["satisfaction"], ["role"]),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )
    assert any("multi-response" in s for s in as_outcome.soft)
    assert as_exposure.ok


def test_chosen_question_variable_rule_is_soft(dataset: DatasetContext) -> None:
    # role and shoe_size are not variables of the chosen question; the rule is soft
    miss = check(
        dataset,
        named(1, ["role"], ["shoe_size"]),
        named(2, ["role"], ["shoe_size"], prediction="< 0"),
    )
    assert not miss.errors and any("chosen question Q1" in s for s in miss.soft)
    # an exposure or a covariate of the question counts
    assert not any("chosen question" in s for s in good(dataset).soft)


def test_the_chosen_question_rule_needs_a_brief(tmp_path: Path) -> None:
    card_only = read_dataset(run_with(tmp_path, DatasetFiles.make(), brief=False))
    result = check(
        card_only,
        named(1, ["role"], ["shoe_size"]),
        named(2, ["role"], ["shoe_size"], prediction="< 0"),
    )
    assert not any("chosen question" in s for s in result.soft)


def _gate(dataset: DatasetContext, candidate: dict) -> tuple[dict, list[str]]:
    synthesis = {"gaps": [{"id": "G1"}]}
    cards = [{"card_id": "card-p-1", "paper_id": "p-1"}]
    doc = {
        "hypotheses": [
            named(1, ["satisfaction"], ["remote"]),
            named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
        ],
        "held_back": [{"candidate": "innovator-1", "hypothesis": candidate, "objections": []}],
    }
    return review_hypotheses(
        doc, synthesis, cards, dropped=(), kept=("innovator-1",), note="", dataset=dataset
    )


def test_a_kept_candidate_without_variables_is_not_refused(dataset: DatasetContext) -> None:
    final, problems = _gate(dataset, hypothesis(3, prediction="≠ 0"))
    assert not problems
    assert [h["id"] for h in final["hypotheses"]] == ["H1", "H2", "H3"]


def test_a_kept_candidate_with_broken_variables_is_refused(dataset: DatasetContext) -> None:
    broken = hypothesis(
        3, prediction="≠ 0", variables={"outcome": ["nope"], "exposure": ["remote"]}
    )
    final, problems = _gate(dataset, broken)
    assert any("innovator-1 cannot join" in p and "not variables" in p for p in problems)
    assert len(final["hypotheses"]) == 2


def test_screen_scope_names_constructs_not_columns(dataset: DatasetContext) -> None:
    scope = screen_scope(dataset.card, dataset.brief)
    q = dataset.brief.question
    assert scope.startswith("Dataset: Remote work survey; unit of observation: one respondent")
    for name in q.variables:
        v = dataset.card.variable(name)
        assert v.label in scope and (v.concept is None or v.concept in scope)


def test_screen_scope_cuts_long_survey_wording_at_a_word() -> None:
    from logos_hypothesis.dataset_inputs import MAX_LABEL, _short

    long = "word " * 200
    cut = _short(long)
    assert len(cut) <= MAX_LABEL + 2 and cut.endswith(" …") and "wor …" not in cut
    assert _short("If your answer is '0', please leave blank.") == (
        "If your answer is '0', please leave blank."
    )


def _claim(dataset: DatasetContext, **extra: object) -> Findings:
    return check(
        dataset,
        named(1, ["satisfaction"], ["remote"], **extra),
        named(2, ["satisfaction"], ["tenure"], prediction="< 0"),
    )


def test_a_confounder_of_the_card_passes(dataset: DatasetContext) -> None:
    result = _claim(dataset, claim_type="causal", confounders=["tenure"])
    assert result.ok and not result.soft


def test_unknown_confounder_is_rejected(dataset: DatasetContext) -> None:
    result = _claim(dataset, confounders=["nope"])
    assert any("confounders" in e and "nope" in e for e in result.errors)


def test_confounder_cannot_be_the_exposure(dataset: DatasetContext) -> None:
    result = _claim(dataset, confounders=["remote"])
    assert any("confounders" in e and "outcome or the exposure" in e for e in result.errors)


def test_malformed_constructs_are_hard_errors(dataset: DatasetContext) -> None:
    bad = [
        [{"concept": "pay", "variable": None, "fit": "proxy"}],
        [{"concept": "pay", "variable": "tenure", "fit": "unmeasured"}],
        [{"concept": "pay", "variable": "nope", "fit": "direct"}],
        [{"concept": "pay", "variable": "tenure", "fit": "maybe"}],
        "pay",
    ]
    for constructs in bad:
        assert _claim(dataset, constructs=constructs).errors, constructs
    good = [
        {"concept": "pay", "variable": "tenure", "fit": "proxy"},
        {"concept": "culture", "variable": None, "fit": "unmeasured"},
    ]
    assert not _claim(dataset, constructs=good).errors


def test_causal_without_confounders_is_soft(dataset: DatasetContext) -> None:
    result = _claim(dataset, claim_type="causal")
    assert not result.errors
    assert any("causal claim must name" in s for s in result.soft)


def test_causal_verb_in_association_is_soft(dataset: DatasetContext) -> None:
    result = _claim(dataset, statement="Remote work increases pay", claim_type="association")
    assert not result.errors
    assert any("'increases'" in s for s in result.soft)
    causal = _claim(dataset, statement="Remote work increases pay", claim_type="causal")
    assert not any("causal verb" in s for s in causal.soft)


def test_an_unknown_claim_type_is_soft(dataset: DatasetContext) -> None:
    result = _claim(dataset, claim_type="magic")
    assert not result.errors and any("claim_type" in s for s in result.soft)
    plain = check(None, hypothesis(1, claim_type="magic"), hypothesis(2, prediction="< 0"))
    assert not plain.errors and any("claim_type" in s for s in plain.soft)


def test_causal_without_confounders_is_kept_as_association() -> None:
    h = {
        "claim_type": "causal",
        "confounders": [],
        "limitations": ["observational"],
        "variables": {"outcome": ["pay"], "exposure": ["remote"]},
    }
    settle_claim(h)
    assert h["claim_type"] == "association"
    assert h["limitations"] == ["observational", CAUSAL_WITHOUT_CONFOUNDERS]
    assert "without named confounders" in CAUSAL_WITHOUT_CONFOUNDERS


def test_accepted_claim_fields_are_made_safe() -> None:
    odd = {"claim_type": "magic", "confounders": "tenure", "limitations": []}
    settle_claim(odd)
    assert odd == {
        "claim_type": "association",
        "confounders": [],
        "constructs": [],
        "limitations": [],
    }
    causal = {"claim_type": "causal", "confounders": ["tenure"], "limitations": []}
    settle_claim(causal)
    assert causal["claim_type"] == "causal" and causal["limitations"] == []


def test_a_literature_causal_claim_stays_causal() -> None:
    # an experiment that manipulates the exposure is causal by design: no data card variables
    h = {"claim_type": "causal", "confounders": [], "limitations": []}
    settle_claim(h)
    assert h["claim_type"] == "causal" and h["limitations"] == []


def test_a_kept_hypothesis_with_odd_claim_fields_still_publishes() -> None:
    h = hypothesis(1, claim_type="Causal!", confounders="age", constructs=[{"concept": "x"}])
    doc = documents.hypotheses_document({"topic": "t", "hypotheses": [h]}, None, [])
    documents.validate_hypotheses(doc)
    published = doc["hypotheses"][0]
    assert published["claim_type"] == "association"
    assert published["confounders"] == [] and published["constructs"] == []


def test_a_kept_hypothesis_with_incomplete_variables_still_publishes() -> None:
    h = hypothesis(1, variables={"outcome": ["pay"], "exposure": None, "covariates": None})
    missing = hypothesis(2, variables={"outcome": ["pay"]})
    doc = documents.hypotheses_document({"topic": "t", "hypotheses": [h, missing]}, None, [])
    documents.validate_hypotheses(doc)
    for published in doc["hypotheses"]:
        assert published["variables"] == {"outcome": ["pay"], "exposure": [], "covariates": []}
