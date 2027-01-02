"""Which group holds the rows nobody settled, told from the table without the outcome."""

import numpy as np
import pandas as pd
import pytest

from logos_data.objects import DatasetVersion, Document
from logos_data.record import MemoryRecord
from logos_dataset import handoff
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import add_range_check, settle_context
from logos_dataset.dictionary import add_document
from logos_dataset.held_by import held_by
from logos_dataset.multiverse import left_open
from logos_dataset.study import check

LIMITS = {"age": 120, "height": 250}


@pytest.fixture(scope="module")
def cleaning(tmp_path_factory):
    rng = np.random.default_rng(5)
    table = pd.DataFrame({"plan": np.repeat(["new", "old"], 150)})
    table["age"], table["height"] = rng.integers(20, 70, 300), rng.integers(150, 190, 300)
    table["y"] = rng.normal(50, 5, 300)
    table.loc[:29, "age"] = 455  # only on the new plan, the outcome typed too high as well
    table.loc[:29, "y"] += 40
    table.loc[200:202, "height"] = 999
    path = tmp_path_factory.mktemp("held") / "t.csv"
    table.to_csv(path, index=False)
    record = MemoryRecord()
    check(path, record, outcome="y", seal_text="random:0.2")
    made = Cleaning(record, next(iter(record.items(DatasetVersion))))
    for column, high in LIMITS.items():
        add_range_check(made, column=column, low=0, high=high, evidence=[], reason="people",
                        source={"kind": "reasoning", "said": "people"})  # fmt: skip
    return made


def _held(cleaning, compares):
    settle_context(cleaning.record, domain="members", evidence=[{"ref": "column:age"}],
                   certainty="settled", by="agent:a", compares=compares)  # fmt: skip
    return handoff.doubts_by_group(cleaning, cleaning.head())


def test_a_doubt_left_says_which_group_holds_it_and_nothing_of_the_outcome(cleaning):
    first = _held(cleaning, "plan")[0]
    seen = cleaning.exploration(cleaning.frame)
    wrong, sizes = (seen.age == 455).sum(), seen.plan.value_counts()
    assert first.startswith("age: ")
    assert f"{wrong} of the {sizes['new']} rows of new" in first
    assert f"0 of the {sizes['old']} rows of old" in first
    head = cleaning.head()
    handed = handoff.handed_limitations(cleaning, head, handoff.readiness(cleaning, head))
    assert any("rows of new" in x["text"] and x["columns"] == ["age"] for x in handed)
    # with the outcome dealt out anew not a word changes: who cleans cannot choose by the answer
    y = cleaning.frame["y"].copy()
    try:
        cleaning.frame["y"] = y.to_numpy()[::-1]
        assert _held(cleaning, "plan")[0] == first
    finally:
        cleaning.frame["y"] = y


def test_where_it_cannot_be_told_it_says_why(cleaning):
    assert _held(cleaning, "") == []
    [few] = [x for x in _held(cleaning, "plan") if x.startswith("height: ")]
    assert "fewer than 5 rows" in few
    assert any("not groups to compare" in x for x in _held(cleaning, "height"))


def test_rows_found_in_the_outcome_wait_for_the_lock(cleaning):
    add_range_check(cleaning, column="y", low=0, high=70, evidence=[], reason="a score",
                    source={"kind": "reasoning", "said": "a score"})  # fmt: skip
    (made,) = [f for f in cleaning.findings() if f.columns == ["y"] and f.kind == "out_of_range"]
    _held(cleaning, "plan")
    text, _ = held_by(cleaning, cleaning.head(), made)
    assert "once the plan is locked" in text and "rows of" not in text
    # kept as it is, it is handed on with how many values it is about (run 0102-065842-1b84: the
    # answer turned on 145 of them, and the limitation named none)
    cleaning.keep_as_is(made.id, "the range is approximate.", "ana")
    head = cleaning.head()
    handed = handoff.handed_limitations(cleaning, head, handoff.readiness(cleaning, head))
    [kept] = [x["text"] for x in handed if x["kind"] == "kept_as_is"]
    assert f"n outside {made.counts['n_outside']:,}" in kept and "once the plan is locked" in kept


def test_one_doubt_is_told_once_whoever_else_gives_limits(cleaning):
    """Runs 0102-040956-abb1 and 0102-065842-1b84: the contract's limits stood beside those of the
    document, and the same values were handed on, and left out after the lock, as two doubts."""
    def add(column, high, kind, **more):
        return add_range_check(cleaning, column=column, low=0, high=high, evidence=[], reason="r",
                               source={"kind": kind, **more})  # fmt: skip

    def told():
        head = cleaning.head()
        ready = handoff.readiness(cleaning, head)
        handed = handoff.handed_limitations(cleaning, head, ready)
        mine = [f for f in left_open(cleaning.findings()) if f.columns == ["age"]]
        return [x["text"] for x in handed if x["columns"] == ["age"]], mine

    before = len(told()[0]), len(told()[1])  # the limits of 120 somebody reasoned out
    again = add("age", 120, "reasoning", said="people, looked at again")  # run 0102-074027-997c
    assert (len(told()[0]), len(told()[1])) == before
    cleaning.keep_as_is(again.id, "left", "ana")  # told once, in the words it was kept with
    assert len(told()[0]) == before[0] and any("kept as it is: left" in x for x in told()[0])
    before = len(told()[0]), len(told()[1])
    twin = add("age", 120, "contract", said="people")
    assert (len(told()[0]), len(told()[1])) == before
    cleaning.keep_as_is(twin.id, "left", "ana")
    assert (len(told()[0]), len(told()[1])) == before
    add("age", 200, "contract", said="people")  # other limits, and no source against them
    assert (len(told()[0]), len(told()[1])) == (before[0] + 1, before[1] + 1)
    record = cleaning.record
    add_document(record, "codes.txt", "Members are 0 to 110 years old.", "upload")
    (paper,) = record.items(Document)
    add("age", 110, "document", ref=paper.sha256, quote="Members are 0 to 110 years old.")
    assert (len(told()[0]), len(told()[1])) == (before[0] + 1, before[1] + 1)


def test_a_doubt_says_how_many_are_left_after_the_cleaning(cleaning):
    """Run 0102-074027-997c: 199 values outside were handed on, and the cleaned table held 164."""
    made = add_range_check(cleaning, column="height", low=0, high=185, evidence=[], reason="tall",
                           source={"kind": "reasoning", "said": "tall"})  # fmt: skip
    step = cleaning.propose("to_missing", ["height"], {"values": ["999"], "reason": "unknown"},
                            reason="typed wrong", by="a")  # fmt: skip
    cleaning.approve(step.id, "ana", "yes")
    head = cleaning.head()
    explored = cleaning.exploration(cleaning.frame)["height"]  # the rows it was counted on
    left = int(explored.between(185, 998, inclusive="neither").sum())
    assert 0 < left < made.counts["n_outside"]

    def told():
        handed = handoff.handed_limitations(cleaning, head, handoff.readiness(cleaning, head))
        return [x["text"] for x in handed if ": tall" in x["text"] or ": as told" in x["text"]]

    (text,) = told()
    assert f"n outside {made.counts['n_outside']}" in text
    assert f"after the cleaning {left} left)" in text
    cleaning.keep_as_is(made.id, "as told", "ana")
    (text,) = told()
    assert f"after the cleaning {left} left)" in text
