"""When most rows cannot answer the question, the agent may propose variants; code counts the rows
and keeps only variants that fill more of them, and the card shows them as options."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from logos_dataset import variants
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.variants import _schema
from logos_dataset.workspace import put
from tests.support import call, meanings, pair, prepared


@pytest.fixture
def state(tmp_path):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame.loc[frame.index % 10 < 7, "JobSat"] = None  # 30% of the rows answer
    frame["Mood"] = 5  # a column every row fills
    frame["Sparse"] = None
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    put(
        ws,
        "question_map",
        [{"column": "JobSat", "kind": "outcome"}, {"column": "RemoteWork", "kind": "exposure"}],
    )
    put(ws, "split", {"n_rows": 600, "n_complete": 180})
    return ctx, ws


def propose(state, *items):
    ctx, ws = state
    return call(ctx, ws, "propose_variant", variants=list(items))


GOOD = {"replace": "JobSat", "with": "Mood", "why": "Both say how the person feels."}


def test_the_description_holds_every_rule_word_for_word_and_the_columns_are_enums(state):
    held = next(t for t in dataset_tools() if t.tool.name == "propose_variant")
    for rule in variants.RULES:
        assert f"- {rule.text}" in held.tool.description
    item = _schema(state[1])["properties"]["variants"]["items"]["properties"]
    assert item["replace"]["enum"] == ["JobSat", "RemoteWork"]
    assert "Mood" in item["with"]["enum"] and "JobSat" not in item["with"]["enum"]


def test_the_goal_is_open_only_when_most_rows_cannot_answer_the_question(state):
    _, ws = state
    assert variants.check_variants(ws).ok is False
    put(ws, "split", {"n_rows": 600, "n_complete": 480})
    check = variants.check_variants(ws)
    assert check.ok and check.not_applicable


def test_a_variant_that_fills_more_rows_is_kept_with_counts_code_made(state):
    _, ws = state
    assert propose(state, GOOD)["check"] == "accepted"
    (kept,) = variants.held(ws)
    assert kept["rows"] > kept["question_rows"] and kept["question_rows"] <= 180
    assert variants.check_variants(ws).ok is True
    (line,) = variants.lines(variants.held(ws))
    assert "This is an option" in line and "your question is not changed" in line


def test_no_better_variant_may_be_said_with_an_empty_list(state):
    _, ws = state
    assert propose(state)["check"] == "accepted"
    assert variants.held(ws) == []
    assert variants.check_variants(ws).ok is True


def test_each_way_to_break_a_proposal_comes_back_with_the_rule_and_the_fix(state):
    broken = {
        "more than three": [GOOD] * 4,
        "a column the question does not need": [{**GOOD, "replace": "Pay"}],
        "a column that is already in the question": [{**GOOD, "with": "RemoteWork"}],
        "a reason with a number": [{**GOOD, "why": "It has 100 more rows."}],
        "a reason without a period": [{**GOOD, "why": "Both say how the person feels"}],
        "a column that fills no more rows": [{**GOOD, "with": "Sparse"}],
    }
    for label, given in broken.items():
        result = propose(state, *given)
        assert "error" in result and result["check"] and result["next"], label
    assert variants.held(state[1]) is None
