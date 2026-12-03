"""The contract checks: each one green on a state that meets it and red, with a reason, on a state
that breaks it."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    mask_digest,
    split_labels,
)

from logos_dataset import derived, items, tables
from logos_dataset.derived import decision_of
from logos_dataset.workspace import PRIMARY, put, zero_key
from tests.support import (
    as_researcher,
    asks,
    call,
    confirmed,
    mapped,
    meanings,
    one_check,
    prepared,
    stated,
    with_codebook,
)


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def red(check, ws) -> str:
    result = check(ws)
    assert not result.ok and not result.not_applicable
    return result.reason


# -- sources, table model, profile --------------------------------------------------------------


# -- dictionary ---------------------------------------------------------------------------------


# -- cleaning recipe ----------------------------------------------------------------------------


def test_a_levels_rule_that_cuts_a_quarter_of_a_categorical_column_is_refused_and_the_values_stay(
    state,
):
    ctx, ws = state
    meanings(ws)
    with_codebook(ws)
    one_check(
        ctx,
        ws,
        kind="levels",
        columns=["Education"],
        params={"allowed": ["Bachelor’s degree", "Bachelor's degree", "Master’s degree"]},
        source_mark="codebook",
        quote=stated(ws, "Bachelor's degree", "Master's degree"),
    )
    confirmed(ctx, ws, "levels:Education")
    result = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Education",
        cites="check:levels:Education",
        check_id="levels:Education",
    )
    assert "25%" in result["error"] and "5%" in result["error"]
    assert ws.get("cleaning_recipe")["steps"] == []


def test_an_agent_cannot_write_the_duplicate_step(state):
    ctx, ws = state
    result = call(
        ctx, ws, "write_recipe_step", kind="drop_duplicate_rows", column="ResponseId", cites="x"
    )
    assert "cleaning never drops rows" in result["error"]


# -- question map, split ------------------------------------------------------------------------


def _row_numbers(labels: np.ndarray, part: int) -> set[int]:
    return set(np.flatnonzero(labels == part).tolist())


def test_a_usual_run_has_exploration_rows_and_none_of_them_confirms(state):
    ctx, ws = state
    mapped(ctx, ws)
    split = ws.get("split")
    assert not ws.get("intent")["exploring"]
    table = tables.read_table(ctx, PRIMARY)
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    draw = (split["fractions"], None, table, split["outcomes"])
    labels = split_labels(len(table), sha, *draw)
    assert mask_digest(labels) == split["mask_digest"]
    exploring, confirming = _row_numbers(labels, EXPLORATION), _row_numbers(labels, CONFIRMATION)
    assert len(exploring) == split["parts"]["exploration"] > 0
    assert len(confirming) == split["parts"]["confirmation"] > 0
    assert not exploring & confirming
    # the same comparison finds shared rows when two draws do share them
    assert _row_numbers(split_labels(len(table), "f" * 64, *draw), EXPLORATION) & confirming


def test_a_table_with_a_repeated_unit_is_split_by_unit_and_no_unit_crosses_parts(state):
    ctx, ws = state
    mapped(ctx, ws)
    by_row = ws.get("split")
    assert (by_row["method"], by_row["unit_column"]) == ("random_rows", None)
    put(ws, "repeated_units", [{"column": "YearsCode", "n_units": 250, "n_rows": 600}])
    assert "out of date" in red(items.check_split, ws)
    derived.refresh_split(ctx, ws)
    split = ws.get("split")
    assert (split["method"], split["unit_column"]) == ("by_unit", "YearsCode")
    assert "once per unit of YearsCode" in split["reason"]
    assert items.check_split(ws).ok and split["mask_digest"] != by_row["mask_digest"]
    assert sum(split["parts"].values()) == split["n_rows"] == 600
    table = tables.read_table(ctx, PRIMARY)
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    labels = split_labels(len(table), sha, split["fractions"], table["YearsCode"], table)
    assert mask_digest(labels) == split["mask_digest"]
    assert pd.Series(labels).groupby(table["YearsCode"].to_numpy()).nunique().max() == 1
    assert decision_of(split).unit_column == "YearsCode"
    assert split["analysis_unit"] == split["unit_column"]


def test_the_split_leaves_the_outcomes_out_when_it_tells_the_copies_and_goes_stale_with_them(state):
    ctx, ws = state
    mapped(ctx, ws)
    split = ws.get("split")
    assert split["outcomes"] == ["JobSat"]
    table = tables.read_table(ctx, PRIMARY)
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    units = table[split["unit_column"]] if split["unit_column"] else None
    labels = split_labels(len(table), sha, split["fractions"], units, table, split["outcomes"])
    assert mask_digest(labels) == split["mask_digest"]
    assert items.check_split(ws).ok
    rows = [
        {**r, "kind": "covariate"} if r["kind"] == "outcome" else r for r in ws.get("question_map")
    ]
    put(ws, "question_map", rows)
    put(ws, "outcome", None)
    assert "out of date" in red(items.check_split, ws)


# -- data checks, fitness, disclosure, harmonisation --------------------------------------------


def _not_fit(ctx, ws):
    mapped(ctx, ws)
    _set_attributes(ctx, ws, larger_set="all adults")
    with as_researcher():  # a gap only a model names is a limit; the researcher's makes it not fit
        asks(ws, "How does resting blood pressure relate to job satisfaction?")
        call(
            ctx,
            ws,
            "map_question",
            question="How does resting blood pressure relate to job satisfaction?",
            requirements=[
                {"label": "exposure", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"},
                {"label": "outcome", "kind": "outcome", "columns": [], "coverage": "gap"},
            ],
        )


def test_a_not_fit_verdict_still_waits_for_the_researcher_and_goes_out_of_date(state):
    ctx, ws = state
    _not_fit(ctx, ws)
    assert "not accepted" in red(items.check_fitness, ws)
    assert items.fitness_call(ws)[0] == "accept_fitness"
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    assert items.check_fitness(ws).ok
    put(ws, "fitness", {**ws.get("fitness"), "reasons": ["the reasons of an earlier verdict"]})
    assert "out of date" in red(items.check_fitness, ws)


def test_the_agent_cannot_accept_a_verdict_that_only_the_researcher_may_accept(state):
    ctx, ws = state
    mapped(ctx, ws)
    _set_attributes(ctx, ws, larger_set="all adults")
    assert "in the question at the end of the stage" in call(ctx, ws, "accept_fitness")["error"]
    assert ws.get("fitness") is None
    with as_researcher():  # positive control: the researcher's own call is recorded
        call(ctx, ws, "accept_fitness")
    assert ws.get("fitness")["accepted_by"] == "researcher"


def _set_attributes(ctx, ws, **fields):
    args = {
        "measurement": "instrument",
        "design": "panel",
        "sampling": "probability",
        "source": "model",
        **fields,
    }
    call(ctx, ws, "set_source_attributes", **args)


@pytest.mark.parametrize(
    ("count", "marked"),
    [(3, True), (30, False)],  # a count over the floor is the positive control
    ids=["small_cell", "clean"],
)
def test_a_small_count_in_the_card_is_marked_and_the_stage_goes_on(tmp_path, count, marked):
    ctx, ws = prepared(tmp_path, away=True)
    mapped(ctx, ws)
    card = copy.deepcopy(ws.get("data_card"))
    card["variables"][0]["values"] = [{"value": "x", "count": 99}]
    put(ws, "data_card", card)
    # the card shows the rows of a level as the exploration rows hold them
    held = {card["variables"][0]["name"]: {"n_of": 99, "missing": 0, "levels": {"x": count}}}
    put(ws, "zero_counts", {"key": zero_key(ws), "columns": held})
    shown = items.check_disclosure(ws)
    assert shown.ok
    assert ("variables[0].values[0].count" in shown.reason) is marked
    assert shown.reason.startswith("not disclosed") is marked


# -- numeric oddities found by code ---------------------------------------------------------------

def test_the_split_is_red_when_a_unit_or_a_copy_has_rows_in_two_parts(state):
    ctx, ws = state
    mapped(ctx, ws)
    assert items.check_split(ws).ok  # positive control: the counted overlap is 0
    split = ws.get("split")
    put(ws, "split", {**split, "overlap": {"units": 2, "copies": 0}})
    assert "2 units" in red(items.check_split, ws)
    put(ws, "split", {**split, "overlap": {"units": 0, "copies": 3}})
    assert "3 sets of copied rows" in red(items.check_split, ws)
    put(ws, "split", {k: v for k, v in split.items() if k != "overlap"})
    assert items.check_split(ws).ok  # a runner that counts nothing leaves it unchecked
