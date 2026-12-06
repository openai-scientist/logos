"""The check of rows that stop before the end of the form and the kinds of empty cells of a
column of the question."""

import numpy as np
import pandas as pd

from logos_tables.firewall import screened_call
from logos_tables.screening import screening
from tests.screening_args import build

ROWS = 2000
QUESTIONS = [f"q{i:02d}" for i in range(30)]


def _form(stop_share: float = 0.2, seed: int = 4) -> pd.DataFrame:
    """A form of 30 questions in file order where ``stop_share`` of the rows leave after question
    10 at the earliest (at least a third of the questions empty at the end)."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(ROWS, 30)), columns=QUESTIONS)
    stopped = rng.random(ROWS) < stop_share
    for row in np.flatnonzero(stopped):
        frame.iloc[row, int(rng.integers(10, 20)) :] = np.nan
    return frame


def _args(frame: pd.DataFrame, **more) -> dict:
    return build(numeric=list(frame.columns), **more)


def _hits(frame: pd.DataFrame, args: dict, check_id: str) -> list[dict]:
    answer = screening(frame, args)["screening"]
    return [f for f in answer["findings"] if f["check_id"] == check_id]


def test_rows_that_leave_every_later_question_empty_are_a_finding():
    frame = _form()
    [hit] = _hits(frame, _args(frame), "break_off")
    stopped = int(frame[QUESTIONS[-1]].isna().sum())
    assert hit["counts"] == {"n_stopped": stopped, "n_rows": ROWS}
    assert hit["statistic"]["value"] == round(stopped / ROWS, 6)
    assert hit["columns"][0] in QUESTIONS[10:21]  # a column where the most rows stop


def _with_question(frame: pd.DataFrame, **more) -> dict:
    return build(numeric=[c for c in frame.columns if c != "role"], **more)


def test_an_outcome_is_split_by_its_mask_alone():
    frame = _form()
    args = build(numeric=QUESTIONS[:-1], outcomes=[QUESTIONS[-1]], question_columns=[QUESTIONS[-1]])
    first = _hits(frame, args, "blank_kinds")
    changed = frame.assign(**{QUESTIONS[-1]: frame[QUESTIONS[-1]] * -2.0})
    assert _hits(changed, args, "blank_kinds") == first
    # positive control: the mask is what is read
    masked = frame.assign(**{QUESTIONS[-1]: frame[QUESTIONS[-1]].fillna(1.0)})
    assert _hits(masked, args, "blank_kinds") != first


def test_the_words_of_the_checks_pass_the_output_firewall():
    frame = _form()
    answer = screened_call(frame, "screening", _with_question(frame, question_columns=["q29"]))
    kinds = {f["check_id"] for f in answer["screening"]["findings"]}
    assert {"break_off", "blank_kinds"} <= kinds
