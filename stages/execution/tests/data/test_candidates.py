import numpy as np
import pytest

from logos_execution.data.candidates import confirm, replicate, reserve_only, untouched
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


def test_candidates_confirmed_in_two_calls_get_the_adjusted_p_of_one_call():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    both = confirm([_candidate("s"), _candidate("n", 0.8)], frame, _half(4000), ALPHA, 1, MOST)
    first = confirm([_candidate("s")], frame, _half(4000), ALPHA, 1, MOST)
    second = confirm([_candidate("n", 0.8)], frame, _half(4000), ALPHA, 1, MOST)
    assert [t["p_adjusted"] for t in both] == [first[0]["p_adjusted"], second[0]["p_adjusted"]]
    assert [t["tier"] for t in both] == [first[0]["tier"], second[0]["tier"]]
    assert first[0]["p_adjusted"] > first[0]["p_one_sided"]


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


def test_a_cell_the_reserve_rows_lack_is_not_computed():
    frame = survey(n=400, seed=3)
    found = confirm([_candidate(level="zz")], frame, _half(400), ALPHA, 1, MOST)
    assert found[0]["tier"] is None
    assert found[0]["computed"] is False
    assert "zz" in found[0]["reason"]


def test_a_candidate_replicates_when_the_validation_rows_agree():
    kwargs = dict(card=survey_card(), modifier="site", level="s", alpha=ALPHA, seed=1)
    this = _candidate()
    real = replicate(
        this, survey(n=4000, interaction=("s", 0.8), seed=9), this["program"], **kwargs
    )
    fake = replicate(this, survey(n=4000, seed=9), this["program"], **kwargs)
    assert real["tier"] == "replicated"
    assert fake["tier"] is None


def test_a_validation_model_missing_a_covariate_cannot_set_the_replicated_tier():
    kwargs = dict(card=survey_card(), modifier="site", level="s", alpha=ALPHA, seed=1)
    this = _candidate()
    real = replicate(
        this, survey(n=4000, interaction=("s", 0.8), seed=9), this["program"], **kwargs
    )
    assert real["tier"] == "replicated"
    assert reserve_only(real, [])["tier"] == "replicated"
    held = reserve_only(real, ["age"])
    assert held["tier"] is None and held["p_one_sided"] == real["p_one_sided"]
    assert "leaves out age" in held["reason"] and "stays reserve" in held["reason"]
    assert reserve_only({"tier": None}, ["age"]) == {"tier": None}


RELEASES = [
    {"id": "release-1", "columns": ["group", "age"], "related": ["group", "age"], "population": []},
    {"id": "release-2", "columns": ["site"], "related": [], "population": []},
]


def test_a_candidate_is_untouched_when_no_release_related_its_modifier():
    assert untouched(_candidate(), RELEASES) is True


def test_a_release_that_related_the_modifier_with_the_exposure_touches_it():
    touching = [
        *RELEASES,
        {"id": "r3", "columns": ["group", "site"], "related": ["site", "group"], "population": []},
    ]
    assert untouched(_candidate(), touching) is False


def test_a_release_filtered_on_the_modifier_touches_a_candidate_that_shares_its_columns():
    filtered = [
        {
            "id": "r3",
            "columns": ["group"],
            "related": [],
            "population": [{"variable": "site", "levels": ["s"], "min": None, "max": None}],
        }
    ]
    assert untouched(_candidate(), filtered) is False


def test_a_release_of_the_source_of_a_derived_outcome_touches_the_candidate():
    this = _candidate(
        outcome=["score"], transforms=[{"kind": "scale_mean", "variables": ["y"], "into": "score"}]
    )
    related = [{"id": "r", "columns": ["y", "site"], "related": ["y", "site"], "population": []}]
    assert untouched(this, related) is False


def test_confirm_accepts_the_json_of_the_program_and_the_card():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    this = _candidate()
    as_json = {
        **this,
        "program": this["program"].model_dump(mode="json"),
        "card": this["card"].model_dump(mode="json"),
    }
    assert confirm([as_json], frame, _half(4000), ALPHA, 1, MOST)[0]["tier"] == "reserve"


def test_candidates_tested_by_earlier_runs_on_the_same_reserve_rows_raise_the_family():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)

    run_one = confirm([_candidate("s")], frame, _half(4000), ALPHA, 1, MOST)[0]
    run_two = confirm([_candidate("s")], frame, _half(4000), ALPHA, 1, MOST, prior_reserve_tests=4)[
        0
    ]

    assert run_one["p_one_sided"] == run_two["p_one_sided"]  # the same data, the same test
    assert run_one["p_adjusted"] == pytest.approx(min(1.0, run_one["p_one_sided"] * MOST))
    assert run_two["p_adjusted"] == pytest.approx(min(1.0, run_two["p_one_sided"] * (MOST + 4)))
    assert run_two["p_adjusted"] > run_one["p_adjusted"]


def test_a_candidate_that_passes_in_a_first_run_can_miss_the_bar_in_a_later_one():
    frame = survey(n=4000, interaction=("s", 0.8), seed=7)
    first = confirm([_candidate("s")], frame, _half(4000), ALPHA, 1, MOST)[0]
    # a family so large that the same p can no longer pass
    family = int(ALPHA / first["p_one_sided"]) + 2

    later = confirm(
        [_candidate("s")], frame, _half(4000), ALPHA, 1, MOST, prior_reserve_tests=family
    )[0]

    assert first["tier"] == "reserve" and later["tier"] is None
