import numpy as np
import pytest

from logos_execution.data.candidates import confirm, replicate
from logos_execution.data.subgroups import interaction_scan
from tests.data.builders import clustered, program, survey, survey_card

ALPHA = 0.05
MOST = 3


def _candidate(level="s", estimate=0.8, **program_changes):
    return {
        "id": f"C-{level}",
        "program": program(covariates=["age"], **program_changes),
        "card": survey_card(),
        "modifier": "site",
        "level": level,
        "estimate": estimate,
    }


def _half(n):
    keep = np.zeros(n, dtype=bool)
    keep[n // 2 :] = True
    return keep


def test_a_planted_interaction_is_confirmed_on_the_reserve_rows():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    found = confirm([_candidate()], frame, _half(4000), ALPHA, 1, MOST)
    assert found[0]["tier"] == "reserve"
    assert found[0]["sign_agrees"] is True
    assert found[0]["p_adjusted"] < ALPHA


def test_the_adjusted_p_is_bonferroni_over_the_most_candidates_a_run_may_have():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    candidates = [_candidate("s"), _candidate("n", 0.8), _candidate("e", 0.8)]
    found = confirm(candidates, frame, _half(4000), ALPHA, 1, MOST)
    by_id = {t["candidate_id"]: t for t in found}
    assert by_id["C-s"]["tier"] == "reserve"
    assert by_id["C-n"]["tier"] is None
    for test in found:
        assert test["p_adjusted"] == pytest.approx(min(1.0, test["p_one_sided"] * MOST))


def test_a_fake_candidate_is_rarely_confirmed():
    hits = sum(
        confirm([_candidate()], survey(n=800, seed=seed), _half(800), ALPHA, 1, MOST)[0]["tier"]
        == "reserve"
        for seed in range(40)
    )
    assert hits <= 6


def test_a_fake_candidate_of_clustered_rows_is_rarely_confirmed_and_is_tested_by_units():
    hits = 0
    for seed in range(100):
        frame = clustered(seed, clusters=60, size=20)
        labels = np.random.default_rng(seed).random(len(frame)) < 0.5  # a split by row
        scan = interaction_scan(
            program(covariates=["age"]), survey_card(), frame, labels, "site", 5, seed
        )
        if not scan.cells:
            continue
        best = max(scan.cells, key=lambda c: abs(c.z))
        candidate = _candidate(level=best.level, estimate=best.estimate)
        test = confirm([candidate], frame, ~labels, ALPHA, seed, MOST)[0]
        hits += test["tier"] == "reserve"
    assert hits <= 15  # the same units in both parts keep it above 5%; by row it was above 40%
    assert scan.unit_column == "school_id"
    assert test["computed"] and test["z"] != 0


def test_a_sign_that_disagrees_is_not_confirmed():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    found = confirm([_candidate(estimate=-0.8)], frame, _half(4000), ALPHA, 1, MOST)
    assert found[0]["tier"] is None
    assert found[0]["sign_agrees"] is False


def test_a_candidate_replicates_when_the_validation_rows_agree():
    kwargs = dict(card=survey_card(), modifier="site", level="s", alpha=ALPHA, seed=1)
    this = _candidate()
    real = replicate(
        this, survey(n=4000, interaction=("s", 0.8), seed=9), this["program"], **kwargs
    )
    fake = replicate(this, survey(n=4000, seed=9), this["program"], **kwargs)
    assert real["tier"] == "replicated"
    assert fake["tier"] is None
