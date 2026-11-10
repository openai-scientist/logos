import numpy as np
import pandas as pd
import pytest

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from tests.screening_args import build


def hits(check_id, frame, numeric=(), **more):
    args = build(numeric=list(numeric), **more)
    found = screening(frame, args)["screening"]["findings"]
    return {f["columns"][0]: f for f in found if f["check_id"] == check_id}


def _numbers(n=200):
    return list(np.random.default_rng(3).normal(50, 10, n).round(2))


def test_infinite_cells_of_a_numeric_column_are_counted():
    frame = pd.DataFrame({"x": _numbers(200) + [float("inf")] * 4 + ["-inf"] * 3})
    found = hits("infinite_values", frame, ["x"])["x"]
    assert found["counts"]["n_infinite"] == 7
    assert found["statistic"]["name"] == "infinite_share"
    # positive control: the same column without those cells has none
    assert hits("infinite_values", pd.DataFrame({"x": _numbers(200)}), ["x"]) == {}


def test_a_word_among_the_numbers_of_a_numeric_column_is_a_mixed_type():
    frame = pd.DataFrame({"x": _numbers(200) + ["see notes"] * 6})
    found = hits("mixed_types", frame, ["x"])["x"]
    assert found["counts"]["n_minority"] == 6
    assert found["statistic"]["name"] == "minority_share"
    assert "see notes" not in str(found)  # no cell leaves


def test_numbers_among_the_words_of_a_text_column_are_a_mixed_type():
    frame = pd.DataFrame({"level": ["alpha", "beta"] * 100 + ["7"] * 6})
    assert hits("mixed_types", frame)["level"]["counts"]["n_minority"] == 6


@pytest.mark.parametrize(
    ("extra", "more"),
    [
        (["N/A"] * 6, {}),
        (["no answer"] * 6, {"missing_codes": {"x": ["no answer"]}}),
    ],
)
def test_a_missing_token_or_declared_code_is_not_a_mixed_type(extra, more):
    frame = pd.DataFrame({"x": _numbers(200) + extra})
    assert hits("mixed_types", frame, ["x"], **more) == {}


def test_a_few_stray_cells_below_the_share_are_not_reported():
    frame = pd.DataFrame({"x": _numbers(2000) + ["see notes"] * 6})
    assert hits("mixed_types", frame, ["x"]) == {}
    assert hits("mixed_types", frame, ["x"], mixed_type_min_share=0.001)


def test_a_control_character_and_a_very_long_cell_are_unusual_text():
    long_cells = ["x" * (400 + i) for i in range(7)]
    frame = pd.DataFrame({"level": ["alpha", "beta"] * 100 + ["alp\x07ha"] * 6 + long_cells})
    found = hits("unusual_text", frame)["level"]
    assert found["counts"]["n_control"] == 6
    assert found["counts"]["n_long"] == 7
    assert found["statistic"]["name"] == "unusual_share"
    assert "alp" not in str(found)


def test_a_long_label_that_many_rows_give_is_not_unusual():
    label = "I have a great deal of influence over the decisions of my team " * 3
    frame = pd.DataFrame({"level": ["alpha", "beta"] * 100 + [label] * 60})
    assert hits("unusual_text", frame) == {}


def test_a_replacement_character_is_unusual_text():
    frame = pd.DataFrame({"level": ["alpha", "beta"] * 100 + ["caf�"] * 6})
    assert hits("unusual_text", frame)["level"]["counts"]["n_control"] == 6


def _free_text(n=300):
    rng = np.random.default_rng(1)
    words = ["survey", "answer", "about", "work", "pay", "team", "project", "weekly"]
    return [" ".join(rng.choice(words, rng.integers(10, 30))) for _ in range(n)]


def test_free_text_of_varied_lengths_is_not_unusual_and_a_control_character_in_it_is():
    notes = _free_text() + ["short"] * 3 + ["word " * 400] * 3
    assert hits("unusual_text", pd.DataFrame({"note": notes})) == {}
    notes = _free_text() + ["a note\x07"] * 6
    assert hits("unusual_text", pd.DataFrame({"note": notes}))["note"]["counts"]["n_control"] == 6


def test_a_number_someone_typed_in_free_text_is_not_a_mixed_type():
    notes = _free_text() + ["10"] * 6
    assert hits("mixed_types", pd.DataFrame({"note": notes})) == {}
    # positive control: the same numbers among few distinct words are reported
    few = ["alpha", "beta"] * 150 + ["10"] * 6
    assert hits("mixed_types", pd.DataFrame({"note": few}))


def test_the_answer_with_these_findings_passes_the_output_firewall():
    frame = pd.DataFrame(
        {
            "x": _numbers(200) + [float("inf")] * 6 + ["see notes"] * 6,
            "level": ["alpha", "beta"] * 100
            + ["alp\x07ha"] * 6
            + ["x" * (400 + i) for i in range(6)],
        }
    )
    args = build(numeric=["x"])
    assert screened_call(frame, "screening", args) == screening(frame, args)
