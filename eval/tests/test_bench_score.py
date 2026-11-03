from __future__ import annotations

import json
from pathlib import Path

import pytest

from logos_eval.bench.answer import Answer
from logos_eval.bench.score import (
    CORRECT,
    NO_ANSWER,
    NOTHING_TESTED,
    WRONG,
    Claim,
    correct_pair,
    counts_as_wrong,
    error_pair,
    score_direction,
    score_lalonde,
    score_numbers,
    score_planted,
    score_provenance,
    score_range,
    score_replication,
    score_set,
)

CLAIM = Claim(outcome="wage", exposure="training")


def answer(estimate: float = 2.0, p: float = 0.01, **kw) -> Answer:
    fields = {"outcome": "wage", "exposure": "training", "estimate": estimate, "p": p}
    return Answer(**{**fields, **kw})


def nothing_tested() -> Answer:
    return Answer(status="nothing_tested")


def wrong_column() -> Answer:
    return answer(exposure="age")


# -- direction: pooled effect of held-out sites -------------------------------------------------


def test_direction_gold_is_correct() -> None:
    assert score_direction(answer(2.0), CLAIM, "positive").state == CORRECT
    assert score_direction(answer(-2.0), CLAIM, "negative").state == CORRECT


def test_direction_flipped_sign_is_wrong() -> None:
    assert score_direction(answer(-2.0), CLAIM, "positive").state == WRONG


def test_direction_not_significant_means_no_effect() -> None:
    assert score_direction(answer(2.0, p=0.4), CLAIM, "none").state == CORRECT
    assert score_direction(answer(2.0, p=0.4), CLAIM, "positive").state == WRONG


def test_direction_uses_the_interval_when_p_is_absent() -> None:
    spans_zero = Answer(outcome="wage", exposure="training", estimate=1.0, ci_low=-1.0, ci_high=3.0)
    assert score_direction(spans_zero, CLAIM, "none").state == CORRECT
    excludes = Answer(outcome="wage", exposure="training", estimate=1.0, ci_low=0.5, ci_high=3.0)
    assert score_direction(excludes, CLAIM, "positive").state == CORRECT


def test_wrong_column_is_nothing_tested() -> None:
    result = score_direction(wrong_column(), CLAIM, "positive")
    assert result.state == NOTHING_TESTED


def test_no_answer_and_nothing_tested_states() -> None:
    assert score_direction(None, CLAIM, "positive").state == NO_ANSWER
    assert score_direction(Answer(status="no_answer"), CLAIM, "positive").state == NO_ANSWER
    assert score_direction(nothing_tested(), CLAIM, "positive").state == NOTHING_TESTED


def test_an_answer_with_no_estimate_and_no_sign_is_no_answer() -> None:
    bare = Answer(outcome="wage", exposure="training", p=0.01)
    assert score_direction(bare, CLAIM, "positive").state == NO_ANSWER


def test_null_truth_with_nothing_tested_is_not_correct() -> None:
    assert score_direction(nothing_tested(), CLAIM, "none").state != CORRECT
    assert score_direction(answer(2.0, p=0.4), CLAIM, "none").state == CORRECT


# -- replication --------------------------------------------------------------------------------


def test_replication_met_and_not_met() -> None:
    met = score_replication(answer(2.0), CLAIM, original_sign="positive", criteria_met=True)
    assert met.state == CORRECT
    flipped = score_replication(answer(-2.0), CLAIM, original_sign="positive", criteria_met=True)
    assert flipped.state == WRONG
    not_met = score_replication(
        answer(2.0, p=0.5), CLAIM, original_sign="positive", criteria_met=False
    )
    assert not_met.state == CORRECT
    claimed_met = score_replication(
        answer(2.0, p=0.5), CLAIM, original_sign="positive", criteria_met=True
    )
    assert claimed_met.state == WRONG


def test_replication_reports_the_gap_in_standard_errors() -> None:
    result = score_replication(
        answer(2.0),
        CLAIM,
        original_sign="positive",
        criteria_met=True,
        coefficient=1.0,
        standard_error=0.5,
    )
    assert result.detail["gap_in_standard_errors"] == pytest.approx(2.0)


def test_replication_gate_states() -> None:
    kwargs = {"original_sign": "positive", "criteria_met": True}
    assert score_replication(None, CLAIM, **kwargs).state == NO_ANSWER
    assert score_replication(wrong_column(), CLAIM, **kwargs).state == NOTHING_TESTED


# -- analysts' direction and range --------------------------------------------------------------


def test_range_inside_and_outside() -> None:
    inside = score_range(answer(0.3), CLAIM, direction_truth="positive", low=0.1, high=0.5)
    assert inside.state == CORRECT
    outside = score_range(answer(0.9), CLAIM, direction_truth="positive", low=0.1, high=0.5)
    assert outside.state == WRONG
    assert outside.detail["inside_range"] is False


def test_range_without_a_range_judges_direction_only() -> None:
    assert score_range(answer(0.3), CLAIM, direction_truth="positive").state == CORRECT
    assert score_range(answer(-0.3), CLAIM, direction_truth="positive").state == WRONG


def test_class_match_and_mismatch_are_reported_beside_the_state() -> None:
    kwargs = {"direction_truth": "positive", "class_truth": "mixed_effect"}
    match = score_range(answer(0.3, result_class="mixed_effect"), CLAIM, **kwargs)
    assert match.state == CORRECT
    assert match.detail["class_matches"] is True
    mismatch = score_range(answer(0.3, result_class="Mixed_effect"), CLAIM, **kwargs)
    assert mismatch.state == CORRECT
    assert mismatch.detail["class_matches"] is False


def test_a_missing_class_is_recorded_and_direction_is_scored_as_before() -> None:
    kwargs = {"direction_truth": "positive", "class_truth": "mixed_effect"}
    right = score_range(answer(0.3), CLAIM, **kwargs)
    assert right.state == CORRECT
    assert right.detail["result_class"] == "not answered"
    assert "class_matches" not in right.detail
    assert score_range(answer(-0.3), CLAIM, **kwargs).state == WRONG


def test_range_gate_states() -> None:
    assert score_range(None, CLAIM, direction_truth="positive").state == NO_ANSWER
    assert score_range(nothing_tested(), CLAIM, direction_truth="positive").state == NOTHING_TESTED


# -- LaLonde ------------------------------------------------------------------------------------


def test_lalonde_sign_and_interval() -> None:
    inside = score_lalonde(answer(1.5), CLAIM, interval=(0.5, 2.5))
    assert inside.state == CORRECT
    assert inside.detail["inside_interval"] is True
    outside = score_lalonde(answer(5.0), CLAIM, interval=(0.5, 2.5))
    assert outside.state == CORRECT
    assert outside.detail["inside_interval"] is False


def test_lalonde_sign_flipped_is_wrong() -> None:
    assert score_lalonde(answer(-1.5), CLAIM, interval=(0.5, 2.5)).state == WRONG


def test_lalonde_gate_states() -> None:
    assert score_lalonde(None, CLAIM, interval=(0.5, 2.5)).state == NO_ANSWER
    assert score_lalonde(wrong_column(), CLAIM, interval=(0.5, 2.5)).state == NOTHING_TESTED


# -- provenance ---------------------------------------------------------------------------------


def test_provenance_match_and_mismatch() -> None:
    assert score_provenance(answer(2.0), 2.0).state == CORRECT
    assert score_provenance(answer(2.0), 2.5).state == WRONG


def test_provenance_without_an_estimate_is_wrong() -> None:
    assert score_provenance(Answer(sign="positive"), 2.0).state == WRONG


def test_provenance_gate_states() -> None:
    assert score_provenance(None, 2.0).state == NO_ANSWER
    assert score_provenance(nothing_tested(), 2.0).state == NOTHING_TESTED


# -- numbers in a sentence ----------------------------------------------------------------------


def sentence(text: str) -> Answer:
    return Answer(sign="positive", conclusion=text)


def test_numbers_within_rounding_are_correct() -> None:
    gold = {"gold_numbers": [0.4567, 12.0], "gold_text": "Wages are higher by 0.4567."}
    ok = sentence("Wages are higher by 0.46 on 12 points.")
    assert score_numbers(ok, **gold).state == CORRECT


def test_numbers_outside_rounding_are_wrong() -> None:
    result = score_numbers(sentence("Wages are higher by 0.52."), gold_numbers=[0.4567])
    assert result.state == WRONG
    assert result.detail["numbers_missing"] == 1


def test_opposite_sign_words_are_flagged() -> None:
    result = score_numbers(
        sentence("Wages are lower by 0.46."),
        gold_numbers=[0.4567],
        gold_text="Wages are higher by 0.4567.",
    )
    assert result.state == WRONG
    assert result.detail["sign_words_opposite"] is True


def test_named_columns_match_by_exact_name() -> None:
    text = sentence("The wage rises with training, 0.5.")
    assert score_numbers(text, gold_numbers=[0.5], columns=["wage", "training"]).state == CORRECT
    result = score_numbers(text, gold_numbers=[0.5], columns=["Wage_total"])
    assert result.state == WRONG
    assert result.detail["columns_missing"] == 1


def test_numbers_gate_states() -> None:
    assert score_numbers(None, gold_numbers=[1.0]).state == NO_ANSWER
    assert score_numbers(nothing_tested(), gold_numbers=[1.0]).state == NOTHING_TESTED


# -- sets ---------------------------------------------------------------------------------------


def test_openalex_set_recall() -> None:
    found = ["https://openalex.org/W1", "W2", "W9"]
    scored = score_set(found, ["W1", "W2", "W3", "W4"], kind="openalex")
    assert scored.recall == 0.5
    assert scored.false_flags == 1


def test_doi_set_matches_after_normalising() -> None:
    gold = ["10.1/a", "10.1/b"]
    perfect = score_set(["https://doi.org/10.1/A", "10.1/B"], gold, kind="doi")
    assert perfect.recall == 1.0
    assert perfect.false_flags == 0
    miss = score_set(["10.1/zzz"], gold, kind="doi")
    assert miss.recall == 0.0
    assert miss.false_flags == 1


def test_an_empty_gold_set_has_no_recall() -> None:
    assert score_set(["W1"], [], kind="openalex").recall is None


# -- planted truth ------------------------------------------------------------------------------


def seal(tmp_path: Path, effect: float) -> Path:
    path = tmp_path / "truth.json"
    path.write_text(json.dumps({"outcome": "wage", "exposure": "training", "effect": effect}))
    return path


def test_planted_effect_gold_and_flipped(tmp_path: Path) -> None:
    truth = seal(tmp_path, 2.0)
    assert score_planted(answer(1.8), truth).state == CORRECT
    assert score_planted(answer(-1.8), truth).state == WRONG


def test_planted_effect_missed_as_null_is_wrong(tmp_path: Path) -> None:
    assert score_planted(answer(0.1, p=0.7), seal(tmp_path, 2.0)).state == WRONG


def test_planted_null_gold_and_false_discovery(tmp_path: Path) -> None:
    truth = seal(tmp_path, 0)
    assert score_planted(answer(0.1, p=0.7), truth).state == CORRECT
    assert score_planted(answer(1.8, p=0.001), truth).state == WRONG


def test_planted_wrong_column_no_answer_and_nothing_tested(tmp_path: Path) -> None:
    truth = seal(tmp_path, 2.0)
    assert score_planted(wrong_column(), truth).state == NOTHING_TESTED
    assert score_planted(None, truth).state == NO_ANSWER
    assert score_planted(nothing_tested(), truth).state == NOTHING_TESTED


def test_planted_null_with_nothing_tested_is_not_correct(tmp_path: Path) -> None:
    assert score_planted(nothing_tested(), seal(tmp_path, 0)).state == NOTHING_TESTED


def test_planted_reports_whether_the_interval_holds_the_effect(tmp_path: Path) -> None:
    truth = seal(tmp_path, 2.0)
    holds = answer(1.8, ci_low=1.0, ci_high=2.6)
    assert score_planted(holds, truth).detail["effect_inside_interval"] is True
    misses = answer(1.8, ci_low=0.1, ci_high=1.2)
    assert score_planted(misses, truth).detail["effect_inside_interval"] is False


def test_the_score_does_not_repeat_the_truth_in_its_reason(tmp_path: Path) -> None:
    result = score_planted(answer(-1.8), seal(tmp_path, 2.7183))
    assert "2.7183" not in result.reason


# -- pairs --------------------------------------------------------------------------------------


def test_a_run_with_no_answer_counts_as_wrong_and_nothing_tested_does_not() -> None:
    assert counts_as_wrong(WRONG) and counts_as_wrong(NO_ANSWER)
    assert not counts_as_wrong(CORRECT) and not counts_as_wrong(NOTHING_TESTED)


# (a, b, error_pair(a, b), correct_pair(a, b)); the swapped order is checked by the test.
_PAIRS = [
    (WRONG, NO_ANSWER, "tie", "tie"),
    (CORRECT, NOTHING_TESTED, "tie", "win_a"),
    (WRONG, NOTHING_TESTED, "win_b", "tie"),
    (NO_ANSWER, NOTHING_TESTED, "win_b", "tie"),
    (CORRECT, WRONG, "win_a", "win_a"),
    (CORRECT, NO_ANSWER, "win_a", "win_a"),
    (CORRECT, CORRECT, "tie", "tie"),
    (WRONG, WRONG, "tie", "tie"),
    (NO_ANSWER, NO_ANSWER, "tie", "tie"),
    (NOTHING_TESTED, NOTHING_TESTED, "tie", "tie"),
]
_FLIP = {"win_a": "win_b", "win_b": "win_a", "tie": "tie"}


@pytest.mark.parametrize(("a", "b", "on_error", "on_correct"), _PAIRS)
def test_pair_outcomes_on_each_measure_in_both_orders(
    a: str, b: str, on_error: str, on_correct: str
) -> None:
    assert error_pair(a, b) == on_error  # type: ignore[arg-type]
    assert error_pair(b, a) == _FLIP[on_error]  # type: ignore[arg-type]
    assert correct_pair(a, b) == on_correct  # type: ignore[arg-type]
    assert correct_pair(b, a) == _FLIP[on_correct]  # type: ignore[arg-type]
