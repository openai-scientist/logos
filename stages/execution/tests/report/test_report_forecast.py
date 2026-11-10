"""The model forecasts of the lock: scored by code after the unseal, shown in results.md, and read
by no verdict, grade, flag or next step."""

import re

import pytest
from logos_contract.handoff import Forecast

from logos_execution.report.forecast import (
    COIN_FLIP_SCORE,
    NOT_RUN,
    OUTCOME_OF,
    brier,
    mean_score,
    score_forecasts,
)
from logos_execution.report.render import fmt, results_md
from tests.report import scenario
from tests.report import support as s


def forecast(hid, probability, reason="the cards agree on the sign"):
    return Forecast(hypothesis_id=hid, probability=probability, reason=reason)


def locked_with(*forecasts):
    return s.lock().model_copy(update={"forecasts": list(forecasts)})


def with_verdicts(bundle, **words):
    """The bundle with the verdict of the main program of each named hypothesis replaced."""
    changed = [
        {**v, "verdict": words[v["hypothesis_id"]]}
        if v["hypothesis_id"] in words and v["experiment_id"].endswith("-main")
        else v
        for v in bundle.verdicts
    ]
    return bundle.model_copy(update={"verdicts": changed})


# -- the arithmetic ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("probability", "outcome", "expected"),
    [(0.7, 1.0, 0.09), (0.7, 0.0, 0.49), (0.2, 0.0, 0.04), (0.9, 0.0, 0.81), (0.5, 1.0, 0.25)],
)
def test_the_brier_score_is_the_squared_gap_to_the_outcome(probability, outcome, expected):
    assert brier(probability, outcome) == pytest.approx(expected)


def test_the_forecast_of_one_half_scores_the_reference_whatever_happens():
    assert COIN_FLIP_SCORE == brier(0.5, 1.0) == brier(0.5, 0.0)


def test_each_verdict_has_one_stated_scoring():
    assert OUTCOME_OF == {"supported": 1.0, "contradicted": 0.0, "trivial": 0.0, "equivalent": 0.0}


def test_scores_follow_the_verdict_and_unsettled_verdicts_are_not_scored():
    forecasts = [
        forecast("H1", 0.7),
        forecast("H2", 0.7),
        forecast("H3", 0.2),
        forecast("H4", 0.9),
        forecast("H5", 0.4),
        forecast("H6", 0.4),
        forecast("H7", 0.4),
    ]
    verdicts = {
        "H1": "supported",
        "H2": "contradicted",
        "H3": "trivial",
        "H4": "equivalent",
        "H5": "inconclusive",
        "H6": "not_computed",
    }
    scores = score_forecasts(forecasts, verdicts)
    assert [x.brier for x in scores[:4]] == pytest.approx([0.09, 0.49, 0.04, 0.81])
    assert [x.brier for x in scores[4:]] == [None, None, None]
    assert scores[6].verdict == NOT_RUN
    # 0.09 + 0.49 + 0.04 + 0.81 = 1.43 over four scored forecasts
    assert mean_score(scores) == pytest.approx(0.3575)


def test_the_mean_is_none_when_no_forecast_is_scored():
    assert mean_score(score_forecasts([forecast("H1", 0.5)], {"H1": "inconclusive"})) is None


# -- the report --------------------------------------------------------------------------------


def test_the_report_shows_each_forecast_with_its_label_and_its_score():
    bundle, p = scenario.bundle()
    bundle = with_verdicts(bundle, H2="contradicted", H3="inconclusive")
    lock = locked_with(
        forecast("H1", 0.8, "large effects in the cards"), forecast("H2", 0.7), forecast("H3", 0.6)
    )
    text = results_md(bundle, p["plan"], lock=lock)
    section = text.split("## Model forecasts", 1)[1].split("\n## ", 1)[0]
    assert "These are model forecasts" in section
    assert "changed no verdict, grade or next step" in section
    assert "| H1 | 0.8 | supported | 0.04 | large effects in the cards |" in section
    assert "| H2 | 0.7 | contradicted | 0.49 | the cards agree on the sign |" in section
    assert "| H3 | 0.6 | inconclusive | not scored |" in section
    assert "Not scored: H3 (the data cannot say either way)." in section
    assert "Mean score over 2 scored forecasts: 0.265." in section
    assert "0.25" in section  # the reference of a forecast of one half


def test_the_report_has_no_section_when_the_lock_holds_no_forecast():
    bundle, p = scenario.bundle()
    assert "Model forecasts" not in results_md(bundle, p["plan"], lock=s.lock())
    assert "Model forecasts" not in results_md(bundle, p["plan"])


def test_the_section_states_no_estimate():
    bundle, p = scenario.bundle()
    lock = locked_with(forecast("H1", 0.33), forecast("H2", 0.44), forecast("H3", 0.55))
    text = results_md(bundle, p["plan"], lock=lock)
    section = text.split("## Model forecasts", 1)[1].split("\n## ", 1)[0]
    shown = {
        fmt(result["estimate"][key])
        for result in bundle.confirmatory_results
        if result["kind"] == "main"
        for key in ("value", "ci_low", "ci_high")
    }
    shown = {number for number in shown if "." in number}  # "1" and "0" are in the prose
    assert shown
    for number in shown:
        found = re.compile(rf"(?<![\d.]){re.escape(number)}(?![\d])")
        assert found.search(text.split("## Model forecasts", 1)[0])  # the matcher finds it
        assert not found.search(section), number


# -- the forecast decides nothing --------------------------------------------------------------


def without_forecast_section(text):
    head, found, rest = text.partition("## Model forecasts")
    return head + "## " + rest.partition("\n## ")[2] if found else text


def test_verdicts_grades_flags_and_next_step_do_not_change_when_the_forecasts_differ():
    low = locked_with(forecast("H1", 0.01), forecast("H2", 0.01), forecast("H3", 0.01))
    high = locked_with(forecast("H1", 0.99), forecast("H2", 0.99), forecast("H3", 0.99))
    made = [scenario.bundle(lock=lock) for lock in (low, high, s.lock())]
    first, plan = made[0][0], made[0][1]["plan"]
    assert first.verdicts and first.grade and first.next_step is not None  # positive control
    reports = [
        without_forecast_section(results_md(b, plan, lock=k))
        for (b, _), k in zip(made, (low, high, s.lock()), strict=True)
    ]
    assert reports[0] == reports[1] == reports[2]
    for other, _ in made[1:]:
        assert other.verdicts == first.verdicts
        assert other.grade == first.grade
        assert other.next_step == first.next_step
        # the bundle pins the lock by its hash, which covers the forecasts; nothing else differs
        assert other.model_dump(mode="json", exclude={"pinned"}) == first.model_dump(
            mode="json", exclude={"pinned"}
        )


def test_the_scores_differ_when_the_forecasts_differ_while_the_verdicts_stay():
    """The control of the test above: the forecast does reach the score, and only the score."""
    bundle, p = scenario.bundle()
    scores = {}
    for probability in (0.1, 0.9):
        lock = locked_with(forecast("H1", probability))
        section = results_md(bundle, p["plan"], lock=lock).split("## Model forecasts", 1)[1]
        scores[probability] = section.split("\n## ", 1)[0]
    assert "| H1 | 0.1 | supported | 0.81 |" in scores[0.1]
    assert "| H1 | 0.9 | supported | 0.01 |" in scores[0.9]
