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


def test_the_named_column_is_the_first_question_the_rows_left_empty():
    frame = _form(stop_share=0)
    stopped = np.random.default_rng(3).random(ROWS) < 0.2
    frame.loc[stopped, QUESTIONS[15:]] = np.nan
    [hit] = _hits(frame, _args(frame), "break_off")
    assert hit["columns"] == ["q15"]
    # an identifier ahead of the form is no question, and must not shift the name
    keyed = frame.copy()
    keyed.insert(0, "row_id", [f"r{i}" for i in range(ROWS)])
    args = build(numeric=QUESTIONS, identifiers=["row_id"])
    [named] = _hits(keyed, args, "break_off")
    assert named["columns"] == ["q15"]


def test_the_same_rows_in_another_order_give_the_same_answer():
    # a few dozen rows: every check this lane added reads rows as a set, never in order
    frame = _form(stop_share=0.3).iloc[:80].reset_index(drop=True)
    frame.insert(0, "role", np.where(np.arange(80) % 3 == 0, "hobby", "dev"))
    frame.loc[frame["role"] == "hobby", "q05"] = np.nan
    args = build(numeric=QUESTIONS, outcomes=["q29"], question_columns=["q05", "q29"])
    first = screening(frame, args)["screening"]
    assert first == screening(frame, args)["screening"]  # same input, same answer
    shuffled = frame.sample(frac=1, random_state=1).reset_index(drop=True)
    again = screening(shuffled, args)["screening"]
    kinds = ("gated_missing", "break_off", "blank_kinds", "completers", "co_missing")
    seen = [f for f in first["findings"] if f["check_id"] in kinds]
    assert seen and {f["check_id"] for f in seen} >= {"gated_missing", "blank_kinds"}  # control
    assert [f for f in again["findings"] if f["check_id"] in kinds] == seen


def test_a_table_with_scattered_empty_cells_has_no_break_off():
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(ROWS, 30)), columns=QUESTIONS)
    frame = frame.mask(rng.random(frame.shape) < 0.3)
    assert _hits(frame, _args(frame), "break_off") == []


def test_a_row_order_with_no_meaning_is_no_break_off():
    # the same rows, with the columns of the file in another order: stopping leaves no trailing
    # run any more, and the shuffled orders agree with the file's order
    frame = _form()[list(np.random.default_rng(9).permutation(QUESTIONS))]
    assert _hits(frame, _args(frame), "break_off") == []
    # positive control: the same table in the order of the form is a finding
    assert _hits(_form(), _args(_form()), "break_off") != []


def test_a_table_with_few_columns_is_not_read_for_break_off():
    frame = _form()[QUESTIONS[:8]]
    assert _hits(frame, _args(frame), "break_off") == []


def test_a_row_the_form_routes_past_a_block_has_not_stopped():
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(size=(ROWS, 30)), columns=QUESTIONS)
    routed = rng.random(ROWS) < 0.4
    role = pd.Series(np.where(routed, "hobby", "dev"), dtype=object)
    frame.loc[routed, QUESTIONS[15:]] = np.nan
    frame.insert(0, "role", role)
    args = build(numeric=QUESTIONS)
    assert _hits(frame, args, "break_off") == []
    # positive control: the same blocks with nothing that gates them read as stopping
    alone = frame.drop(columns="role")
    assert _hits(alone, build(numeric=QUESTIONS), "break_off") != []


def _with_question(frame: pd.DataFrame, **more) -> dict:
    return build(numeric=[c for c in frame.columns if c != "role"], **more)


def test_the_empty_cells_of_a_column_are_split_in_three():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(ROWS, 30)), columns=QUESTIONS)
    role = np.where(rng.random(ROWS) < 0.25, "hobby", "dev")
    frame.insert(0, "role", pd.Series(role, dtype=object))
    target = "q25"
    frame.loc[role == "hobby", target] = np.nan
    developers = np.flatnonzero(role == "dev")
    stopped = developers[: len(developers) // 5]
    frame.iloc[stopped, frame.columns.get_loc("q15") :] = np.nan
    left = developers[len(developers) // 5 :][:100]
    frame.iloc[left, frame.columns.get_loc(target)] = np.nan
    args = _with_question(frame, question_columns=[target])
    [hit] = _hits(frame, args, "blank_kinds")
    assert hit["columns"] == [target]
    assert hit["counts"]["n_not_asked"] == int((role == "hobby").sum())
    assert hit["counts"]["n_stopped"] == len(stopped)
    assert hit["counts"]["n_left_blank"] == len(left)
    assert hit["counts"]["n_missing"] == (
        hit["counts"]["n_not_asked"] + hit["counts"]["n_stopped"] + hit["counts"]["n_left_blank"]
    )


def test_a_question_before_the_stop_is_left_blank_and_not_stopped():
    frame = _form()
    target = "q02"
    gone = frame.index[frame[QUESTIONS[-1]].isna()]
    frame.loc[gone, target] = np.nan
    [hit] = _hits(frame, _with_question(frame, question_columns=[target]), "blank_kinds")
    assert hit["counts"]["n_stopped"] == 0
    assert hit["counts"]["n_left_blank"] == len(gone)
    # positive control: the same rows empty after the stop are counted as stopped
    later = _form()
    [after] = _hits(later, _with_question(later, question_columns=["q29"]), "blank_kinds")
    assert after["counts"]["n_stopped"] == len(gone)


def test_a_count_under_the_minimum_cell_leaves_no_part_to_subtract():
    frame = _form()
    target = "q29"
    alive = frame.index[frame[target].notna()]
    frame.loc[alive[:3], target] = np.nan
    [hit] = _hits(frame, _with_question(frame, question_columns=[target]), "blank_kinds")
    assert hit["counts"]["n_left_blank"] is None
    assert hit["counts"]["n_stopped"] is None  # the small part would come back by subtraction


def test_a_column_nobody_asked_about_gets_no_breakdown():
    frame = _form()
    assert _hits(frame, _with_question(frame), "blank_kinds") == []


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
