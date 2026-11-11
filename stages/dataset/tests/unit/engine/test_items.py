"""The contract checks: each one green on a state that meets it and red, with a reason, on a state
that breaks it."""

from __future__ import annotations

import copy
import json
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
from logos_tables.checks import DataCheck
from logos_tables.split import (
    CONFIRMATION,
    EXPLORATION,
    mask_digest,
    parts_shared,
    split_labels,
)

from logos_dataset import derived, handoff, items, tables
from logos_dataset.derived import decision_of
from logos_dataset.tools.cleaning import _share_refusal
from logos_dataset.workspace import PRIMARY, dictionary_of, put, put_anomalies
from tests.fixtures import pair
from tests.support import (
    as_researcher,
    asks,
    call,
    confirmed,
    held_values,
    mapped,
    meanings,
    one_check,
    one_no_rule,
    one_row,
    prepared,
    stated,
    with_codebook,
    with_row,
)


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def red(check, ws) -> str:
    result = check(ws)
    assert not result.ok and not result.not_applicable
    return result.reason


# -- sources, table model, profile --------------------------------------------------------------


def test_sources_are_green_with_a_hash_a_role_and_a_licence(state):
    assert items.check_sources(state[1]).ok


def test_a_validation_source_without_a_licence_is_a_gap_of_the_card_not_a_red_item(state):
    _, ws = state
    assert handoff.validation_licence_gaps(ws) == []  # positive control: with a licence, no gap
    sources = [{**s, "licence": None} if s["id"] != PRIMARY else s for s in ws.get("sources")]
    put(ws, "sources", sources)
    assert items.check_sources(ws).ok
    assert handoff.validation_licence_gaps(ws) == [
        "source validation: the licence of this validation source is not recorded"
    ]
    assert handoff.validation_licence_gaps(ws)[0] in handoff.build_data_card(ws)["gaps"]


def test_an_enrichment_source_without_a_licence_is_red(state):
    _, ws = state
    sources = [
        {**s, "role": "enrichment", "licence": None} if s["id"] != PRIMARY else s
        for s in ws.get("sources")
    ]
    put(ws, "sources", sources)
    assert "validation" in red(items.check_sources, ws)
    assert handoff.validation_licence_gaps(ws) == []


def test_two_primary_sources_are_red(state):
    _, ws = state
    put(ws, "sources", [{**s, "role": "primary"} for s in ws.get("sources")])
    assert "exactly one primary" in red(items.check_sources, ws)


def test_a_source_without_a_file_hash_is_red(state):
    _, ws = state
    put(ws, "sources", [{**s, "sha256": ""} for s in ws.get("sources")])
    assert "no file hash" in red(items.check_sources, ws)


def test_the_table_model_names_every_source_and_the_candidate_keys(state):
    _, ws = state
    assert items.check_table_model(ws).ok
    model = ws.get("table_model")
    keys = {(k["source_id"], k["column"]): k for k in model["keys"]}
    assert keys[("primary", "ResponseId")]["row_sequence"] is True
    put(ws, "table_model", {**model, "tables": model["tables"][:1]})
    assert "validation" in red(items.check_table_model, ws)


def test_a_join_without_its_match_rate_is_red(state):
    _, ws = state
    model = ws.get("table_model")
    put(ws, "table_model", {**model, "joins": [{"left": "primary", "right": "x", "key": "k"}]})
    assert "cardinality" in red(items.check_table_model, ws)


def test_the_quality_profile_has_four_dimensions_for_every_column(state):
    _, ws = state
    assert items.check_profile_quality(ws).ok
    quality = copy.deepcopy(ws.get("profile"))
    del quality[PRIMARY]["columns"]["Pay"]["completeness"]
    put(ws, "profile", quality)
    assert "Pay" in red(items.check_profile_quality, ws)


# -- dictionary ---------------------------------------------------------------------------------


def test_a_dictionary_without_meanings_is_red_and_names_them(state):
    assert "no meaning for" in red(items.check_dictionary, state[1])


def test_a_model_meaning_of_a_key_needs_the_researcher(state):
    _, ws = state
    meanings(ws)
    assert "has not confirmed it" in red(items.check_dictionary, ws)
    with_row(ws, "ResponseId", key_confirmed=True)
    assert items.check_dictionary(ws).ok


def test_every_column_but_a_key_needs_a_time_axis_and_unknown_is_allowed(state):
    _, ws = state
    meanings(ws)
    with_row(ws, "ResponseId", key_confirmed=True)
    with_row(ws, "RemoteWork", role="exposure", time_axis=None)
    with_row(ws, "Pay", role="other", time_axis=None)
    reason = red(items.check_dictionary, ws)
    assert "time axis" in reason and "RemoteWork" in reason and "Pay" in reason
    assert "ResponseId" not in reason  # a key needs none
    marks = {
        "meaning": "model",
        "type": "code",
        "role": "model",
        "time_axis": "model",
        "unit": "model",
    }
    with_row(ws, "RemoteWork", time_axis="unknown", source_marks=marks)
    with_row(ws, "Pay", time_axis="before", source_marks=marks)
    assert items.check_dictionary(ws).ok


def test_a_rule_without_a_source_mark_is_red(state):
    _, ws = state
    meanings(ws)
    with_row(ws, "ResponseId", key_confirmed=True)
    with_row(ws, "Pay", min=1000)
    assert "a rule has no source mark" in red(items.check_dictionary, ws)


def test_row_numbering_is_not_a_key_across_sources(state):
    _, ws = state
    meanings(ws)
    with_row(ws, "ResponseId", key_confirmed=True, key_scope="across_sources")
    assert "row numbering" in red(items.check_dictionary, ws)


# -- cleaning recipe ----------------------------------------------------------------------------


def test_an_empty_recipe_is_green_when_the_table_plants_only_a_suspect_code(state):
    """Six rows of Pay hold 2000000 far from the rest: a doubt that needs no answer by the agent."""
    assert items.check_cleaning_recipe(state[1]).ok


def test_a_step_that_cites_no_anomaly_is_red(state):
    _, ws = state
    recipe = ws.get("cleaning_recipe")
    steps = [{"kind": "normalise_text", "column": "Education", "cites": "nothing", "codes": []}]
    put(ws, "cleaning_recipe", {**recipe, "steps": steps, "steps_digest": derived.digest(steps)})
    assert "does not exist" in red(items.check_cleaning_recipe, ws)


def test_a_replay_that_gives_another_hash_is_red(state):
    _, ws = state
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "replayed_hash": "other"})
    assert "replay" in red(items.check_cleaning_recipe, ws)


def test_a_recipe_changed_after_its_replay_is_red(state):
    _, ws = state
    steps = [{"kind": "normalise_text", "column": "Education", "cites": "text:Education"}]
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "steps": steps})
    assert "changed after its replay" in red(items.check_cleaning_recipe, ws)


def test_a_validity_anomaly_needs_a_step_or_a_plan_requirement(state):
    ctx, ws = state
    meanings(ws)
    with_codebook(ws)
    quote = stated(ws, 1000, 1_000_000)
    one_row(ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=quote)
    confirmed(ctx, ws, "range:Pay")
    assert "check:range:Pay" in red(items.check_cleaning_recipe, ws)
    assert call(ctx, ws, "record_requirement", column="Pay", cites="check:range:Pay")["ok"]
    assert "check:range:Pay" not in (items.check_cleaning_recipe(ws).reason or "")


def test_a_validity_anomaly_of_a_question_variable_says_how_to_write_its_plan_requirement(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_codebook(ws)
    args = {"kind": "range", "columns": ["JobSat"], "params": {"min": 1, "max": 5}}
    one_check(ctx, ws, source_mark="codebook", quote=stated(ws, 1, 5), **args)
    confirmed(ctx, ws, "range:JobSat")
    reason = red(items.check_cleaning_recipe, ws)
    assert "a plan requirement must answer" in reason and "check:range:JobSat" in reason
    assert "record_requirement" in reason
    found = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="JobSat",
        cites="check:range:JobSat",
        check_id="range:JobSat",
    )
    assert "record_requirement" in found["error"]
    assert "check:range:JobSat" in red(items.check_cleaning_recipe, ws)
    assert call(ctx, ws, "record_requirement", column="JobSat", cites="check:range:JobSat")["ok"]
    assert "check:range:JobSat" not in (items.check_cleaning_recipe(ws).reason or "")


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


def test_a_range_that_cuts_two_fifths_of_a_numeric_column_is_refused_and_the_values_stay(state):
    ctx, ws = state
    meanings(ws)
    with_codebook(ws)
    quote = stated(ws, 1000, 84_000)
    one_row(ctx, ws, column="Pay", min=1000, max=84_000, rule_source="codebook", quote=quote)
    confirmed(ctx, ws, "range:Pay")
    result = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:range:Pay",
        check_id="range:Pay",
    )
    assert "numeric column" in result["error"] and "25%" in result["error"]
    assert ws.get("cleaning_recipe")["steps"] == []


def test_an_agent_cannot_write_the_duplicate_step(state):
    ctx, ws = state
    result = call(
        ctx, ws, "write_recipe_step", kind="drop_duplicate_rows", column="ResponseId", cites="x"
    )
    assert "cleaning never drops rows" in result["error"]


def test_a_step_that_a_later_role_turns_into_a_cut_of_a_question_variable_is_red(state):
    ctx, ws = state
    meanings(ws)
    with_codebook(ws)
    quote = stated(ws, 1000, 1_000_000)
    one_row(ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=quote)
    confirmed(ctx, ws, "range:Pay")
    result = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:range:Pay",
        check_id="range:Pay",
    )
    assert result["ok"] is True
    with_row(ws, "Pay", role="outcome")
    assert "is refused" in red(items.check_cleaning_recipe, ws)


# -- question map, split ------------------------------------------------------------------------


def test_an_empty_question_map_is_red_and_the_split_waits(state):
    _, ws = state
    assert "empty" in red(items.check_question_map, ws)
    assert items.check_split(ws).not_applicable


def test_a_mapped_question_with_an_outcome_is_green_with_a_split(state):
    ctx, ws = state
    mapped(ctx, ws)
    assert items.check_question_map(ws).ok and items.check_split(ws).ok
    split = ws.get("split")
    assert split["kind"] == "three_way" and split["n_rows"] == 600
    assert sum(split["parts"].values()) == 600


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


def test_a_usual_run_with_the_setting_off_has_no_exploration_rows(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"split_keeps_exploration": False})
    mapped(ctx, ws)
    split = ws.get("split")
    assert set(split["fractions"]) == {"confirmation", "reserve"}
    assert split["parts"]["exploration"] == 0


def test_changing_the_exploration_setting_makes_the_stored_split_stale(state):
    ctx, ws = state
    mapped(ctx, ws)
    assert items.check_split(ws).ok
    put(ws, "limits", {**ws.get("limits"), "split_keeps_exploration": False})
    assert "out of date" in red(items.check_split, ws)


def test_without_a_defined_outcome_the_map_is_red(state):
    ctx, ws = state
    meanings(ws)
    call(
        ctx,
        ws,
        "map_question",
        question="How does the work setting relate to job satisfaction?",
        requirements=[
            {
                "label": "exposure",
                "kind": "exposure",
                "columns": ["RemoteWork"],
                "coverage": "exact",
            },
            {"label": "outcome", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
        ],
    )
    assert "outcome is not defined" in red(items.check_question_map, ws)


@pytest.mark.parametrize(("approved", "limited"), [(False, True), (True, False)])
def test_only_a_map_the_researcher_approved_clears_the_coverage_limit(state, approved, limited):
    ctx, ws = state
    with as_researcher() if approved else nullcontext():
        mapped(ctx, ws)
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes", "confirmed": True})
    assert ("coverage_unconfirmed" in derived.verdict(ws)[2]) is limited


def test_a_map_without_an_exposure_is_red(state):
    ctx, ws = state
    meanings(ws)
    asks(ws, "What is the level of job satisfaction?")
    call(
        ctx,
        ws,
        "map_question",
        question="What is the level of job satisfaction?",
        requirements=[
            {"label": "outcome", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
        ],
    )
    put(ws, "outcome", {"column": "JobSat", "question_id": None, "concerns": []})
    assert "no exposure requirement" in red(items.check_question_map, ws)


def test_a_run_that_explores_needs_a_proposed_question(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset")
    mapped(ctx, ws)
    assert "no proposed question" in red(items.check_question_map, ws)
    put(ws, "questions", {"questions": [{"id": "Q1", "text": "x" * 20, "variables": ["JobSat"]}]})
    put(ws, "outcome", {"column": "JobSat", "question_id": "Q1", "concerns": []})
    assert items.check_question_map(ws).ok


def test_the_split_is_red_when_the_question_columns_change(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(ws, "question_map", [r for r in ws.get("question_map") if r["column"] != "RemoteWork"])
    assert "out of date" in red(items.check_split, ws)
    derived.refresh_split(ctx, ws)
    assert items.check_split(ws).ok


def test_the_split_follows_the_recipe(state):
    ctx, ws = state
    mapped(ctx, ws)
    before = ws.get("split")["inputs"]["recipe"]
    call(
        ctx,
        ws,
        "write_recipe_step",
        kind="normalise_text",
        column="Education",
        cites="text:Education",
    )
    assert ws.get("split")["inputs"]["recipe"] != before and items.check_split(ws).ok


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


def test_the_coarsest_repeated_column_is_the_unit_and_the_choice_is_in_the_reason(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(
        ws,
        "repeated_units",
        [
            {"column": "YearsCode", "n_units": 400, "n_rows": 600},
            {"column": "Education", "n_units": 200, "n_rows": 600},
            {"column": "Employment", "n_units": 4, "n_rows": 600},  # too few units for a part
        ],
    )
    derived.refresh_split(ctx, ws)
    assert ws.get("split")["unit_column"] == "Education"
    assert "once per unit of Education" in ws.get("split")["reason"]


# -- data checks, fitness, disclosure, harmonisation --------------------------------------------


def test_every_question_column_needs_a_check_and_the_outcome_needs_leakage_flags(state):
    ctx, ws = state
    mapped(ctx, ws)
    assert "RemoteWork, JobSat" in red(items.check_data_checks, ws)
    one_check(
        ctx,
        ws,
        kind="levels",
        columns=["RemoteWork"],
        params={"allowed": held_values(ws, "RemoteWork")},
        source_mark="model",
    )
    one_check(ctx, ws, kind="not_missing", columns=["JobSat"], source_mark="model")
    assert "leakage flags" in red(items.check_data_checks, ws)
    put(ws, "leakage", {"outcome": "JobSat", "flags": []})
    assert "JobSat" in red(items.check_data_checks, ws)
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["JobSat"],
        params={"min": 1, "max": 10},
        source_mark="model",
    )
    assert items.check_data_checks(ws).ok


def test_the_draft_checks_hold_the_levels_as_the_file_spells_them_and_the_tool_takes_them(state):
    ctx, ws = state
    mapped(ctx, ws)
    drafts = [json.loads(line) for line in items.data_check_draft(ws).splitlines()]
    assert {d["columns"][0] for d in drafts} == {"RemoteWork", "JobSat"}
    by_column = {d["columns"][0]: d for d in drafts}
    assert by_column["RemoteWork"]["kind"] == "levels"
    assert by_column["RemoteWork"]["params"]["allowed"] == held_values(ws, "RemoteWork")
    assert by_column["JobSat"]["kind"] in ("levels", "range")
    for draft in drafts:  # the tool keeps every draft: no label typed wrong, no bound refused
        one_check(ctx, ws, **draft)
    put(ws, "leakage", {"outcome": "JobSat", "flags": []})
    assert items.check_data_checks(ws).ok
    assert items.data_check_draft(ws) == ""  # nothing is left to draft once the columns are covered


def _one_failing_check(ws, failing: int, checked: int, mark: str = "model") -> None:
    check = {
        "id": "levels:RemoteWork",
        "kind": "levels",
        "columns": ["RemoteWork"],
        "params": {"allowed": ["Remote"]},
        "source_mark": mark,
        "origin": "proposed",
    }
    run = {"rows_checked": checked, "failing": failing, "status": "fail"}
    put(ws, "data_checks", {"checks": [check], "runs": {check["id"]: run}})


def test_a_check_that_fails_on_many_rows_keeps_the_item_red_and_states_the_numbers(state):
    _, ws = state
    _one_failing_check(ws, 16807, 33780)
    [wide] = derived.wide_failures(ws)
    assert wide["columns"] == ["RemoteWork"]
    assert "16807 of the 33780 rows checked" in wide["text"] and "49.8%" in wide["text"]
    assert wide["text"] in red(items.check_data_checks, ws)


@pytest.mark.parametrize(
    ("origin", "way"),
    [("proposed", "replace_check"), ("dictionary", "set_dictionary_row"), ("code", None)],
)
def test_a_widely_failing_check_is_named_with_the_ways_to_settle_it(state, origin, way):
    _, ws = state
    _one_failing_check(ws, 16807, 33780)
    stored = ws.get("data_checks")
    put(ws, "data_checks", {**stored, "checks": [{**stored["checks"][0], "origin": origin}]})
    reason = red(items.check_data_checks, ws)
    assert "check levels:RemoteWork," in reason and "confirm_rule" in reason
    corrections = [w for w in ("replace_check", "set_dictionary_row") if w in reason]
    assert corrections == ([way] if way else [])


def test_a_check_that_fails_on_few_rows_is_not_a_wide_failure(state):
    _, ws = state
    _one_failing_check(ws, 42, 42893)
    assert derived.wide_failures(ws) == []
    assert "rows checked" not in (items.check_data_checks(ws).reason or "")


def test_the_share_that_counts_as_wide_is_a_setting(tmp_path):
    _, ws = prepared(tmp_path, settings={"check_fail_share_max": 0.6})
    _one_failing_check(ws, 16807, 33780)
    assert derived.wide_failures(ws) == []
    _one_failing_check(ws, 30000, 33780)
    assert derived.wide_failures(ws)


def test_a_rule_the_researcher_confirmed_is_not_a_wide_failure(state):
    _, ws = state
    _one_failing_check(ws, 16807, 33780, mark="researcher")
    assert derived.wide_failures(ws) == []


def test_a_wide_failure_never_names_a_small_count(tmp_path):
    _, ws = prepared(tmp_path, settings={"min_cell": 10})
    _one_failing_check(ws, 6, 12)
    [wide] = derived.wide_failures(ws)
    assert "some of the 12 rows checked" in wide["text"]
    assert "%" not in wide["text"] and "6" not in wide["text"]


def test_a_wide_failure_of_a_question_column_reaches_the_table_limits(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes", "confirmed": True})
    before = derived.verdict(ws)[1]
    assert not any("rows checked" in reason for reason in before)
    _one_failing_check(ws, 16807, 33780)
    [wide] = derived.wide_failures(ws)
    assert wide["text"] in derived.verdict(ws)[1]
    assert "check_fails_widely" in derived.verdict(ws)[2]


def test_the_researcher_asked_about_a_widely_failing_rule_sees_the_numbers(state):
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.cleaning import ConfirmRuleArgs, _describe_confirm_rule

    _, ws = state
    _one_failing_check(ws, 16807, 33780)
    with bound_workspace(ws):
        text = _describe_confirm_rule(ConfirmRuleArgs(check_id="levels:RemoteWork"))
    assert "16807 of the 33780 rows checked" in text and "49.8%" in text


def numeric_question(ws) -> None:
    """Pay and WorkExp are numeric covariates with one unit; JobSat has its range."""
    for column in ("Pay", "WorkExp"):
        with_row(ws, column, type="numeric", role="covariate", unit="Years")
    with_row(ws, "Pay", unit="years")


def unexamined(ws) -> str:
    return " | ".join(p for p in items._unexamined(ws, ws.get("data_checks")["checks"]) if p)


def test_a_numeric_question_column_needs_a_two_sided_range_or_a_recorded_reason(state):
    ctx, ws = state
    mapped(ctx, ws)
    numeric_question(ws)
    assert "JobSat, WorkExp, Pay" in unexamined(ws)
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"min": 0},
        source_mark="model",
    )
    assert "Pay" in unexamined(ws)  # one side is not a range
    assert "error" in one_no_rule(ctx, ws, kind="no_bound", columns=["Pay"], reason=" ")
    done = one_no_rule(ctx, ws, kind="no_bound", columns=["Pay"], reason="open scale")
    assert done["ok"]
    assert "JobSat, WorkExp" in unexamined(ws) and "WorkExp, Pay" not in unexamined(ws)


def test_no_unit_entries_and_order_candidates_appear_in_the_snapshot(state):
    ctx, ws = state
    mapped(ctx, ws)
    numeric_question(ws)
    for column in ("Pay", "WorkExp"):
        one_check(
            ctx,
            ws,
            kind="range",
            columns=[column],
            params={"min": 0, "max": 10_000_000},
            source_mark="model",
        )
    put(ws, "leakage", {"outcome": "JobSat", "flags": []})
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["JobSat"],
        params={"min": 1, "max": 10},
        source_mark="model",
    )
    one_check(ctx, ws, kind="not_missing", columns=["RemoteWork"], source_mark="model")
    assert items.check_data_checks(ws).ok
    one_no_rule(ctx, ws, kind="no_unit", columns=["Pay"], reason="r")
    put_anomalies(
        ws,
        [
            {
                "id": "order:WorkExp+Pay",
                "kind": "order_candidate",
                "columns": ["WorkExp", "Pay"],
                "counts": {"failing": 3, "rows_checked": 40},
            }
        ],
    )
    shown = handoff.build_snapshot(ws).findings
    assert [(f.id, f.counts["failing"]) for f in shown if f.check_id == "order_candidate"] == [
        ("order:WorkExp+Pay", None)
    ]
    snapshot = handoff.build_snapshot(ws).data_checks
    assert any(c["kind"] == "no_unit" and c["reason"] == "r" for c in snapshot)


def test_a_check_without_a_source_mark_is_red(state):
    _, ws = state
    entry = {"id": "c", "kind": "not_missing", "columns": ["Pay"], "params": {}, "source_mark": ""}
    put(
        ws,
        "data_checks",
        {"checks": [{**entry, "origin": "proposed"}], "runs": {"c": {"failing": 0}}},
    )
    assert "no source mark" in red(items.check_data_checks, ws)


def test_fitness_is_met_once_code_computed_a_verdict_nobody_had_to_accept(state):
    ctx, ws = state
    assert "waits for" in red(items.check_fitness, ws)
    mapped(ctx, ws)
    _set_attributes(ctx, ws, measurement="instrument", sampling="census")
    assert items.check_fitness(ws).ok and items.fitness_call(ws) is None
    assert ws.get("fitness") is None  # no acceptance was recorded for anyone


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


def test_a_limited_comparison_of_columns_says_the_extreme_values_were_capped_too():
    from logos_dataset.anomalies import numeric_anomalies

    copies = {"pairs": [], "compared": 200, "limited": True}
    assert "extreme values" in numeric_anomalies({"near_copies": copies})[1][0]


@pytest.mark.parametrize(("approved", "tentative"), [(False, True), (True, False)])
def test_only_the_researcher_accepting_the_verdict_ends_a_tentative_source(
    state, approved, tentative
):
    ctx, ws = state
    mapped(ctx, ws)
    _set_attributes(ctx, ws, larger_set="all adults")
    put(ws, "sources", [{**s, "tentative": True} for s in ws.get("sources")])
    with as_researcher() if approved else nullcontext():
        call(ctx, ws, "accept_fitness")
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {tentative}


def test_an_acceptance_of_a_verdict_that_changed_leaves_the_source_tentative(state):
    ctx, ws = state
    mapped(ctx, ws)
    _set_attributes(ctx, ws, larger_set="all adults")
    put(ws, "sources", [{**s, "tentative": True} for s in ws.get("sources")])
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {False}  # control
    put(ws, "fitness", {**ws.get("fitness"), "reasons": ["the reasons of an earlier verdict"]})
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {True}


def test_fitness_is_red_until_the_larger_set_is_named_unless_the_sample_is_a_census(state):
    ctx, ws = state
    mapped(ctx, ws)
    _set_attributes(ctx, ws)
    call(ctx, ws, "accept_fitness")
    assert "larger set" in red(items.check_fitness, ws)
    _set_attributes(ctx, ws, larger_set="  ")
    assert "larger set" in red(items.check_fitness, ws)
    _set_attributes(ctx, ws, larger_set="all adults in the country")
    call(ctx, ws, "accept_fitness")
    assert items.check_fitness(ws).ok
    _set_attributes(ctx, ws, sampling="census")
    call(ctx, ws, "accept_fitness")
    assert items.check_fitness(ws).ok


def test_fitness_is_red_when_stored_attributes_do_not_say_whether_the_sample_represents_it(state):
    ctx, ws = state
    mapped(ctx, ws)
    _set_attributes(ctx, ws, larger_set="all adults")
    call(ctx, ws, "accept_fitness")
    stored = {k: v for k, v in ws.get("source_attributes").items() if k != "represents"}
    put(ws, "source_attributes", stored)
    assert "represents" in red(items.check_fitness, ws)
    put(ws, "source_attributes", {**stored, "sampling": "self_selected", "represents": "yes"})
    assert "cannot be said to represent" in red(items.check_fitness, ws)


def test_code_asks_for_acceptance_only_of_a_not_fit_verdict_with_complete_attributes(state):
    ctx, ws = state
    assert items.fitness_call(ws) is None  # no question map, split or attributes yet
    mapped(ctx, ws)
    _set_attributes(ctx, ws)  # a sample of a larger set that is not named
    assert items.fitness_call(ws) is None
    _set_attributes(ctx, ws, larger_set="all adults")
    assert items.fitness_call(ws) is None  # fit_with_limits: code has nothing to accept
    _not_fit(ctx, ws)
    name, args = items.fitness_call(ws)
    assert name == "accept_fitness" and args.model_dump() == {}


def test_the_dictionary_the_recipe_the_map_and_the_fitness_items_are_repaired_by_a_call_of_code():
    from logos_dataset.engine import CONTRACT

    keyed = {i.key: i.by_code for i in CONTRACT if i.by_code is not None}
    assert keyed == {
        "dictionary": items.dictionary_call,
        "cleaning_recipe": items.requirement_call,
        "question_map": items.question_call,
        "fitness": items.fitness_call,
    }


def test_a_small_count_in_the_card_is_a_disclosure_violation(state):
    _, ws = state
    assert items.check_disclosure(ws).ok
    card = copy.deepcopy(ws.get("data_card"))
    card["variables"][0]["values"] = [{"value": "x", "count": 3}]
    put(ws, "data_card", card)
    assert "variables[0].values[0].count" in red(items.check_disclosure, ws)


def test_harmonisation_does_not_apply_without_a_validation_source(tmp_path):
    _, ws = prepared(tmp_path, validation=False)
    assert items.check_harmonisation(ws).not_applicable


def test_every_question_column_needs_a_pair_or_a_recorded_absence(state):
    ctx, ws = state
    mapped(ctx, ws)
    # code paired JobSat, which has the same name in both tables; RemoteWork has another name there
    reason = red(items.check_harmonisation, ws)
    assert "RemoteWork" in reason and "JobSat" not in reason
    call(ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="WorkSetting")
    assert items.check_harmonisation(ws).ok


def test_a_pair_whose_levels_barely_overlap_is_red(state):
    ctx, ws = state
    mapped(ctx, ws)
    call(ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="Education")
    call(ctx, ws, "harmonise_pair", primary_column="JobSat", validation_column="JobSat")
    assert "overlap" in red(items.check_harmonisation, ws)


def test_order_candidates_follow_the_units_of_the_dictionary(state, monkeypatch):
    ctx, ws = state
    base = list(range(1, 41))
    frame = pd.DataFrame(
        {
            "WorkExp": base,
            "Pay": [x - 1 if x <= 5 else x + 1 for x in base],  # 5 of 40 rows below WorkExp
            "JobSat": [(x * 17) % 41 for x in base],
        }
    )
    monkeypatch.setattr(derived.tables, "read_table", lambda _ctx, _id, _kept=None: frame)
    for column in frame.columns:
        with_row(ws, column, type="numeric", role="other", unit="years")
    derived.refresh_order_candidates(ctx, ws)
    found = [a for a in ws.get("anomalies") if a["kind"] == "order_candidate"]
    assert [(a["id"], a["columns"], a["counts"]["failing"]) for a in found] == [
        ("order:WorkExp+Pay", ["WorkExp", "Pay"], 5)
    ]
    with_row(ws, "Pay", unit="USD")
    derived.refresh_order_candidates(ctx, ws)
    assert not [a for a in ws.get("anomalies") if a["kind"] == "order_candidate"]


def test_a_no_bound_entry_for_a_question_variable_does_not_count(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_row(ws, "JobSat", type="numeric")
    put(ws, "check_waivers", [{"kind": "no_bound", "columns": ["JobSat"], "reason": "subjective"}])
    assert "JobSat" in items._unexamined(ws, ws.get("data_checks")["checks"])[0]


def test_a_numeric_column_needs_a_unit_with_a_mark_or_a_recorded_reason(state):
    ctx, ws = state
    meanings(ws)
    with_row(ws, "ResponseId", key_confirmed=True)
    assert items.check_dictionary(ws).ok
    with_row(ws, "Pay", unit="")
    assert "Pay" in red(items.check_dictionary, ws)
    with_row(ws, "Pay", unit="USD", source_marks={**row_marks(ws, "Pay"), "unit": "model"})
    assert items.check_dictionary(ws).ok
    with_row(ws, "WorkExp", unit=None)
    assert "WorkExp" in red(items.check_dictionary, ws)
    assert "error" in one_no_rule(ctx, ws, kind="no_unit", columns=["WorkExp"], reason="")
    assert one_no_rule(ctx, ws, kind="no_unit", columns=["WorkExp"], reason="a count")["ok"]
    assert items.check_dictionary(ws).ok


def test_a_numeric_column_retyped_ordinal_still_needs_a_unit_and_a_range(state):
    ctx, ws = state
    meanings(ws)
    with_row(ws, "ResponseId", key_confirmed=True)
    with_row(ws, "Pay", type="ordinal", unit="", role="covariate")
    assert "Pay" in red(items.check_dictionary, ws)
    assert "Pay" in items.undescribed(ws)
    assert "Pay" in unexamined(ws)
    # positive control: an ordinal column of words has neither a unit nor a range
    with_row(ws, "Pay", type="numeric", unit="USD", role="covariate")
    with_row(ws, "Education", type="ordinal", unit="", role="covariate")
    assert "Education" not in unexamined(ws)
    assert "Education" not in items.undescribed(ws)


def test_a_numeric_column_retyped_ordinal_keeps_the_cut_limit_of_a_numeric_column(state):
    _, ws = state
    with_row(ws, "Pay", type="ordinal")
    assert _share_refusal(ws, "Pay", "the rule", 20, 100) is None
    with_row(ws, "Education", type="ordinal")
    assert "categorical" in _share_refusal(ws, "Education", "the rule", 20, 100)


def row_marks(ws, column):
    return next(r for r in ws.get("dictionary") if r["column"] == column)["source_marks"]


# -- numeric oddities found by code ---------------------------------------------------------------

CODE = {
    "id": "code:Pay:999",
    "kind": "suspect_code",
    "columns": ["Pay"],
    "value": "999",
    "counts": {"n_rows": 30},
    "source": "code",
}
RULED = {**CODE, "id": "check:book", "kind": "validity"}
COPY = {
    "id": "near_copy:Pay+WorkExp",
    "kind": "near_copy",
    "columns": ["Pay", "WorkExp"],
    "source": "code",
}


def test_a_suspect_code_and_a_near_copy_need_no_answer_and_a_rule_does(state):
    ctx, ws = state
    put_anomalies(ws, [COPY, CODE])
    assert items.check_cleaning_recipe(ws).ok
    _book_rule(ctx, ws)
    assert RULED["id"] in red(items.check_cleaning_recipe, ws)
    code = {"kind": "set_missing_codes", "column": "Pay", "codes": ["999"]}
    found = call(ctx, ws, "write_recipe_step", cites=CODE["id"], **code)
    assert "the values stay" in found["error"]
    step = {"kind": "set_invalid_missing", "column": "Pay", "check_id": "book"}
    assert call(ctx, ws, "write_recipe_step", cites=RULED["id"], **step).get("ok")
    assert items.check_cleaning_recipe(ws).ok


def _book_rule(ctx, ws):
    """A confirmed range on Pay that the six rows of two million fail: the anomaly check:book."""
    rule = {"kind": "range", "columns": ["Pay"], "params": {"max": 1_000_000}, "id": "book"}
    assert one_check(ctx, ws, **rule, source_mark="codebook", quote=stated(ws, 1_000_000))["ok"]
    confirmed(ctx, ws, "book")


def _step_then_pay_becomes_the_outcome(ctx, ws, cites):
    """A failed-check step is accepted while Pay is a covariate; the dictionary then makes Pay the
    outcome, so the recipe holds a step the stage now refuses."""
    _book_rule(ctx, ws)
    step = {"kind": "set_invalid_missing", "column": "Pay", "check_id": "book", "cites": cites}
    assert call(ctx, ws, "write_recipe_step", **step).get("ok")
    rows = [{**r, "role": "outcome"} if r["column"] == "Pay" else r for r in dictionary_of(ws)]
    put(ws, "dictionary", rows)
    return step


def test_a_step_refused_after_a_role_change_leaves_the_recipe_when_withdrawn(state):
    ctx, ws = state
    step = _step_then_pay_becomes_the_outcome(ctx, ws, RULED["id"])
    reason = red(items.check_cleaning_recipe, ws)
    assert "is refused" in reason and "with withdraw true" in reason
    # sent again as it is, the step is refused and stays
    assert "with withdraw true" in call(ctx, ws, "write_recipe_step", **step)["error"]
    assert len(ws.get("cleaning_recipe")["steps"]) == 1
    found = call(ctx, ws, "write_recipe_step", **step, withdraw=True)
    assert found.get("ok") and "values it set to missing are back" in found["withdrawn"], found
    assert ws.get("cleaning_recipe")["steps"] == []
    assert not ws.get("plan_requirements")
    assert RULED["id"] in red(items.check_cleaning_recipe, ws)
    assert call(ctx, ws, "record_requirement", column="Pay", cites=RULED["id"])["ok"]
    assert items.check_cleaning_recipe(ws).ok


def test_a_step_whose_anomaly_is_gone_can_still_be_withdrawn_past_the_enum(state):
    from logos_engine.harness.loop import outside_enum

    from logos_dataset.tools import dataset_tools

    ctx, ws = state
    step = _step_then_pay_becomes_the_outcome(ctx, ws, RULED["id"])
    put_anomalies(ws, [], drop_prefix=RULED["id"])  # a screening run again replaced the anomaly
    assert RULED["id"] not in {a["id"] for a in ws.get("anomalies")}
    held = next(t for t in dataset_tools() if t.tool.name == "write_recipe_step")
    schema = held.schema(ws)
    assert outside_enum(schema, {**step, "withdraw": True}) == ""
    # control: a cites that neither an anomaly nor a step of the recipe holds is still refused
    assert "cites" in outside_enum(schema, {**step, "cites": "check:none", "withdraw": True})


def test_withdrawing_a_refused_step_does_not_hide_a_cleaning_still_open(state):
    ctx, ws = state
    other = {**RULED, "id": "check:other"}
    step = _step_then_pay_becomes_the_outcome(ctx, ws, RULED["id"])
    put_anomalies(ws, [other])
    call(ctx, ws, "write_recipe_step", **step, withdraw=True)
    assert "withdraw it" not in red(items.check_cleaning_recipe, ws)  # the stale step is gone
    assert other["id"] in red(items.check_cleaning_recipe, ws)  # the open anomaly is not hidden


def test_the_prelude_states_each_numeric_oddity_without_an_estimate():
    from logos_dataset.anomalies import numeric_anomalies

    found, gaps = numeric_anomalies(
        {
            "suspect_codes": [{"column": "Pay", "value": 999.0, "negative": True, "n_rows": 20}],
            "near_copies": {"pairs": [["Pay", "WorkExp"]], "compared": 2, "limited": True},
            "scale_shifts": [{"column": "Pay", "by": "Set", "levels": ["b"], "power": 10}],
            "unit_breaks": [{"column": "Weight", "by": "Month", "cut": 19.0}],
            "mixed_units": [{"column": "Pay", "by": "Currency", "ratio": 386.0}],
        }
    )
    by_kind = {a["kind"]: a for a in found}
    assert by_kind["mixed_unit"]["columns"] == ["Pay", "Currency"]
    assert by_kind["mixed_unit"]["id"] == "units:Pay:by:Currency"
    assert by_kind["mixed_unit"]["ratio"] == 386.0  # the card reads it when Pay is the outcome
    assert "about 386 times" in by_kind["mixed_unit"]["text"]
    assert (
        "suggests it" in by_kind["mixed_unit"]["text"]
        and "converted" in by_kind["mixed_unit"]["text"]
    )
    assert by_kind["unit_break"]["columns"] == ["Weight", "Month"]
    assert by_kind["unit_break"]["text"].startswith(
        "Weight changes sharply where Month reaches 19,"
    )
    assert (
        by_kind["suspect_code"]["id"] == "code:Pay:-999"
        and by_kind["suspect_code"]["value"] == "-999"
    )
    assert by_kind["suspect_code"]["counts"] == {"n_rows": 20}
    assert "move almost together" in by_kind["near_copy"]["text"]
    assert not any(ch.isdigit() for ch in by_kind["near_copy"]["text"])
    assert (
        by_kind["scale_shift"]["levels"] == ["b"]
        and "another unit" in by_kind["scale_shift"]["text"]
    )
    assert gaps and "first 2 numeric columns" in gaps[0]


def test_an_older_runner_answer_without_the_oddities_states_none():
    from logos_dataset.anomalies import numeric_anomalies

    assert numeric_anomalies({"patterns": [], "n_missing": {}}) == ([], [])


def test_extreme_values_become_an_anomaly_with_a_plain_reason_and_no_row_value():
    from logos_dataset.anomalies import numeric_anomalies

    answer = {
        "extremes": [
            {"column": "Pay", "n_beyond": None, "skew": 0.62, "negative": False, "lopsided": True},
            {"column": "Age", "n_beyond": 7, "skew": 0.1, "negative": True, "lopsided": False},
            {"column": "RowNo", "n_beyond": 9, "skew": 0.7, "negative": False, "lopsided": True},
        ]
    }
    found, _ = numeric_anomalies(answer, identifiers=["RowNo"])
    by_column = {a["columns"][0]: a for a in found}
    assert set(by_column) == {"Pay", "Age"}
    pay, age = by_column["Pay"], by_column["Age"]
    assert pay["kind"] == "extreme_values" and pay["id"] == "extreme:Pay"
    assert "some values lie very far" in pay["text"] and "long right tail" in pay["text"]
    assert pay["counts"] == {"n_rows": None}
    assert "7 values lie very far" in age["text"] and "lopsided" not in age["text"]


def test_duplicate_rows_above_the_share_are_an_anomaly_without_the_share_or_a_small_count():
    from logos_dataset.anomalies import duplicate_anomalies

    (found,) = duplicate_anomalies({"rows": 1000, "duplicate_rows": 121}, 0.01, 5)
    assert found["kind"] == "duplicate_rows" and found["counts"] == {"n_rows": 121}
    assert "121 rows repeat an earlier row" in found["text"] and "1%" in found["text"]
    assert duplicate_anomalies({"rows": 1000, "duplicate_rows": 10}, 0.01, 5) == []
    (small,) = duplicate_anomalies({"rows": 100, "duplicate_rows": 3}, 0.01, 5)
    assert small["counts"] == {"n_rows": None} and "some rows repeat" in small["text"]
    assert duplicate_anomalies({"rows": 0, "duplicate_rows": 0}, 0.01, 5) == []


def test_the_prelude_reports_the_exact_duplicates_of_the_primary_table_and_never_drops_them(
    tmp_path,
):
    from tests.fixtures import pair

    frame = pair.primary_frame()
    frame = pd.concat([frame, frame.iloc[:20]], ignore_index=True)
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    duplicates = [a for a in ws.get("anomalies") if a["kind"] == "duplicate_rows"]
    assert len(duplicates) == 1 and duplicates[0]["counts"] == {"n_rows": 20}
    recipe = ws.get("cleaning_recipe")
    assert recipe["steps"] == [] and recipe["rows"] == len(frame)


def test_the_prelude_keeps_rows_that_share_an_id_but_differ(tmp_path):
    from tests.fixtures import pair

    frame = pair.primary_frame()
    again = frame.iloc[:20].copy()
    again["Bonus"] = "1234.5"  # same id, another value: a repeated unit, not a copy
    frame = pd.concat([frame, again], ignore_index=True)
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["rows"] == len(frame)


def _survey_rows(n: int, seed: int = 1) -> pd.DataFrame:
    """Three short items, a binary exposure and a binary outcome: few answer patterns, so honest
    respondents share a row."""
    rng = np.random.default_rng(seed)
    x = rng.binomial(1, 0.5, n)
    return pd.DataFrame(
        {
            "x": x,
            "y": rng.binomial(1, 0.10 + 0.30 * x),
            "item_a": rng.integers(1, 6, n),
            "item_b": rng.integers(1, 6, n),
            "item_c": rng.integers(1, 6, n),
        }
    )


def test_independent_respondents_who_share_a_row_stay_and_raise_no_duplicate_anomaly(tmp_path):
    frame = _survey_rows(3000)
    assert frame.duplicated().sum() > 1000  # the old count: more than a third of the rows
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["rows"] == 3000
    assert [a for a in ws.get("anomalies") if a["kind"] == "duplicate_rows"] == []


def test_a_copy_entered_under_a_new_row_id_is_seen_and_stays(tmp_path):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(
        {f"m{i}": rng.normal(size=3000).round(3) for i in range(6)} | {"RowId": np.arange(1, 3001)}
    )
    copies = frame.iloc[:60].copy()  # 2 percent
    copies["RowId"] = np.arange(3001, 3061)
    frame = pd.concat([frame, copies], ignore_index=True)
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    (found,) = [a for a in ws.get("anomalies") if a["kind"] == "duplicate_rows"]
    assert found["counts"] == {"n_rows": 60}
    assert ws.get("cleaning_recipe")["rows"] == len(frame)


def _disorder_table() -> bytes:
    n = 1000
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "disorder": ["None"] * 600 + ["Insomnia"] * 200 + ["Apnea"] * 200,
            "age": [str(v) for v in rng.integers(20, 60, n)],
        }
    )
    frame.loc[:79, "age"] = "NA"  # a number column: its NA is a missing cell, not a word
    return frame.to_csv(index=False).encode()


def test_a_levels_cut_that_would_empty_a_kept_word_is_measured_on_the_cleaned_table(tmp_path):
    frame = pd.DataFrame(
        {"disorder": ["None"] * 300 + ["Other"] * 20 + ["Insomnia"] * 340 + ["Apnea"] * 340}
    )
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    word = {"kind": "keep_word_as_level", "column": "disorder", "codes": ["None"]}
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", cites="token_as_missing:None", **word)["ok"]
    rule = {"kind": "levels", "columns": ["disorder"], "params": {"allowed": ["Insomnia", "Apnea"]}}
    with_codebook(ws)
    quote = stated(ws, "Insomnia", "Apnea")
    assert one_check(ctx, ws, **rule, id="book", source_mark="codebook", quote=quote)["ok"]
    confirmed(ctx, ws, "book")
    cut = {"kind": "set_invalid_missing", "column": "disorder", "check_id": "book"}
    found = call(ctx, ws, "write_recipe_step", cites="check:book", **cut)
    assert "32%" in found["error"]
    assert len(ws.get("cleaning_recipe")["steps"]) == 1


def test_a_refused_retry_of_another_word_keeps_the_step_that_was_accepted(tmp_path):
    frame = pd.DataFrame({"disorder": ["None"] * 30 + ["Insomnia"] * 485 + ["Apnea"] * 485})
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    word = {"kind": "set_missing_codes", "column": "disorder"}
    cites = "token_as_missing:None"
    assert call(ctx, ws, "write_recipe_step", cites=cites, codes=["None"], **word)["ok"]
    found = call(ctx, ws, "write_recipe_step", cites=cites, codes=["N/A"], **word)
    assert "names exactly that" in found["error"]
    assert [s["codes"] for s in ws.get("cleaning_recipe")["steps"]] == [["None"]]


def test_a_word_in_a_text_column_is_an_anomaly_that_needs_an_answer(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_disorder_table())
    found = [a for a in ws.get("anomalies") if a["kind"] == "token_as_missing"]
    assert [a["id"] for a in found] == ["token_as_missing:None"]
    assert found[0]["counts"] == {"n_cells": 600} and found[0]["columns"] == ["disorder"]
    assert "token_as_missing:None" in red(items.check_cleaning_recipe, ws)


def test_a_missing_code_for_a_word_can_be_taken_back_so_its_column_can_be_asked_about(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_disorder_table())
    meanings(ws)
    cites = "token_as_missing:None"
    before = ws.get("cleaning_recipe")["hash"]
    step = {"kind": "set_missing_codes", "column": "disorder", "codes": ["None"], "cites": cites}

    def asked():
        requirement = {
            "label": "e",
            "kind": "exposure",
            "columns": ["disorder"],
            "coverage": "exact",
        }
        asks(ws, "How does a sleep disorder relate to age?")
        return call(
            ctx,
            ws,
            "map_question",
            question="How does a sleep disorder relate to age?",
            requirements=[requirement],
        )

    assert call(ctx, ws, "write_recipe_step", **step)["ok"]
    assert "with withdraw true" in asked()["error"]
    found = call(ctx, ws, "write_recipe_step", **step, withdraw=True)
    # the file reader read the word as missing, so taking the step back fills no cell
    assert found["ok"] and "stay empty" in found["withdrawn"]
    assert "values are back" not in found["withdrawn"]
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before
    assert cites in red(items.check_cleaning_recipe, ws)  # the word needs an answer again
    assert asked()["ok"]


def test_a_kept_word_that_is_not_the_word_read_as_missing_changes_no_cell(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_disorder_table())
    before = ws.get("cleaning_recipe")["hash"]
    word = {"kind": "keep_word_as_level", "column": "disorder", "codes": ["NA"]}
    found = call(ctx, ws, "write_recipe_step", cites="token_as_missing:None", **word)
    assert "names exactly that word" in found["error"]
    assert ws.get("cleaning_recipe")["hash"] == before and not ws.get("cleaning_recipe")["steps"]


def test_the_recipe_hash_is_the_hash_of_the_table_with_its_kept_word(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, primary=_disorder_table())
    without = ws.get("cleaning_recipe")["hash"]
    word = {"kind": "keep_word_as_level", "column": "disorder", "codes": ["None"]}
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", cites="token_as_missing:None", **word)["ok"]
    read = tables.ask_one(ctx, ws, PRIMARY, "hash", derived.recipe_of(ws))
    assert ws.get("cleaning_recipe")["hash"] == read["hash"] != without


def test_a_kept_word_answers_the_anomaly_and_stays_a_level_after_the_recipe(tmp_path):
    from logos_contract import TableRecipe
    from logos_tables.recipe import kept_words

    ctx, ws = prepared(tmp_path, validation=False, primary=_disorder_table())
    before = tables.read_table(ctx, PRIMARY)
    assert before["disorder"].isna().sum() == 600
    with as_researcher():
        done = call(
            ctx,
            ws,
            "write_recipe_step",
            kind="keep_word_as_level",
            column="disorder",
            cites="token_as_missing:None",
            codes=["None"],
        )
    assert done["ok"] is True and done["replay_hash_equal"] is True
    steps = ws.get("cleaning_recipe")["steps"]
    assert items.check_cleaning_recipe(ws).ok
    after = tables.read_table(ctx, PRIMARY, kept_words(steps))
    assert after["disorder"].isna().sum() == 0
    assert after["disorder"].value_counts().to_dict() == {
        "None": 600,
        "Insomnia": 200,
        "Apnea": 200,
    }
    assert after["age"].isna().sum() == 80  # the number column's NA stays missing
    recipe = TableRecipe(steps=steps, checks=[])
    (quality,) = tables.ask(ctx, ws, PRIMARY, [tables.call("quality", min_cell=5)], recipe)
    assert quality["quality"]["columns"]["disorder"]["completeness"]["value"] == 1.0


def _people_csv() -> bytes:
    """The survey with a ``subject`` column of 300 people, two rows each, and a sex and a birth
    year that stay the same within a person."""
    frame = pair.primary_frame()
    person = np.arange(len(frame)) // 2
    rng = np.random.default_rng(1)
    frame["subject"] = [f"p{i}" for i in person]
    frame["sex"] = np.where(rng.random(300) < 0.5, "f", "m")[person]
    frame["birth_year"] = rng.integers(1950, 2005, 300)[person]
    return frame.to_csv(index=False).encode("utf-8")


def test_a_repeated_person_under_any_name_is_found_and_kept_in_one_part(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_people_csv(), validation=False)
    assert [u["column"] for u in ws.get("repeated_units")] == ["subject"]
    assert ws.get("repeated_units")[0]["found"] is True
    assert any("subject repeats" in gap for gap in ws.get("data_card")["gaps"])
    mapped(ctx, ws)
    split = ws.get("split")
    assert (split["method"], split["unit_column"]) == ("by_unit", "subject")
    assert split["analysis_unit"] == "subject"
    assert split["overlap"] == {"units": 0, "copies": 0} and items.check_split(ws).ok
    table = tables.read_table(ctx, PRIMARY)
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == PRIMARY)
    by_row = split_labels(len(table), sha, split["fractions"])
    assert parts_shared(by_row, table["subject"])["units"] > 50  # positive control
    labels = split_labels(len(table), sha, split["fractions"], table["subject"], table)
    assert mask_digest(labels) == split["mask_digest"]
    assert parts_shared(labels, table["subject"], table) == {"units": 0, "copies": 0}


def test_four_sites_leave_the_table_unsplit_with_the_reason_stated(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(ws, "repeated_units", [{"column": "site_id", "n_units": 4, "n_rows": 600}])
    derived.refresh_split(ctx, ws)
    split = ws.get("split")
    assert (split["kind"], split["code"], split["method"]) == (
        "none",
        "too_few_units",
        "random_rows",
    )
    assert "4" in split["reason"] and set(split["parts"]) == {
        "exploration",
        "confirmation",
        "reserve",
    }
    assert split["parts"]["exploration"] == 0 and split["parts"]["reserve"] == 0
    assert items.check_split(ws).ok
    assert decision_of(split).code == "too_few_units"
    assert "analysis_unit" in split and split["analysis_unit"] is None  # 4 clusters are too few


def test_75_people_with_two_rows_each_are_an_analysis_unit_although_the_table_is_not_split(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(
        ws,
        "repeated_units",
        [
            {"column": "site_id", "n_units": 4, "n_rows": 150},
            {"column": "person_id", "n_units": 75, "n_rows": 150},
        ],
    )
    derived.refresh_split(ctx, ws)
    split = ws.get("split")
    assert split["kind"] == "none" and split["analysis_unit"] == "person_id"


def test_a_found_grouping_with_too_few_values_is_no_analysis_unit(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(
        ws,
        "repeated_units",
        [{"column": "region", "n_units": 12, "n_rows": 600, "found": True}],
    )
    derived.refresh_split(ctx, ws)
    split = ws.get("split")
    assert split["method"] == "random_rows" and split["analysis_unit"] is None
    assert derived.analysis_unit(ws) is None and items.check_split(ws).ok


def test_a_table_without_a_repeated_column_has_no_analysis_unit(state):
    ctx, ws = state
    mapped(ctx, ws)  # a state column of 50 values that no other column follows is not a unit
    assert "analysis_unit" in ws.get("split") and ws.get("split")["analysis_unit"] is None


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


def test_a_step_on_another_column_cannot_answer_a_suspect_code(state):
    ctx, ws = state
    put_anomalies(ws, [CODE])
    found = call(
        ctx, ws, "write_recipe_step", kind="normalise_text", column="Education", cites=CODE["id"]
    )
    assert "concerns Pay, not Education" in found["error"]
    assert ws.get("cleaning_recipe")["steps"] == []
    # the same step citing the anomaly of its own column is accepted
    ok = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="normalise_text",
        column="Education",
        cites="text:Education",
    )
    assert ok.get("ok"), ok


def test_a_missing_code_step_cannot_answer_a_suspect_code(state):
    ctx, ws = state
    put_anomalies(ws, [CODE])
    found = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_missing_codes",
        column="Pay",
        codes=["999.0"],
        cites=CODE["id"],
    )
    assert "the values stay" in found["error"]
    assert ws.get("cleaning_recipe")["steps"] == []


def test_a_range_that_reads_no_row_covers_nothing(state):
    ctx, ws = state
    mapped(ctx, ws)
    with_row(ws, "RemoteWork", type="numeric", role="covariate")
    proposed = one_check(
        ctx,
        ws,
        kind="range",
        columns=["RemoteWork"],
        params={"min": 0, "max": 9},
        source_mark="model",
    )
    assert "reads no row" in str(proposed["refused"])  # a proposed one is not kept
    # one stored by an earlier version still runs, and it covers nothing
    blind = DataCheck(
        id="range:RemoteWork",
        kind="range",
        columns=["RemoteWork"],
        params={"min": 0, "max": 9},
        source_mark="model",
    )
    entry = derived.check_entry(blind, "proposed")
    derived.run_checks(ctx, ws, [*derived.proposed_checks(ws), entry])
    one_check(ctx, ws, kind="not_missing", columns=["JobSat"], source_mark="model")
    put(ws, "leakage", {"outcome": "JobSat", "flags": []})
    stored = ws.get("data_checks")
    assert stored["runs"]["range:RemoteWork"]["rows_checked"] == 0  # a text column
    reason = red(items.check_data_checks, ws)
    assert "range:RemoteWork" in reason and "read no row" in reason
    assert "RemoteWork" in items._unexamined(ws, stored["checks"])[0]
    assert "no data check covers these question columns: RemoteWork" in reason


@pytest.mark.parametrize(
    ("low", "high"), [(1234567.4, 2345678.6), (-0.00123456789, 0.0987654321), (0, 7)]
)
def test_a_draft_range_is_never_narrower_than_the_values_of_the_file(low, high):
    # the card keeps six significant digits: its min and max can lie inside the file's own
    card = {"min": float(f"{low:.6g}"), "max": float(f"{high:.6g}")}
    draft = items._draft_check({"name": "Pay", "summary": card}, numeric=True)
    assert draft["params"]["min"] <= low and draft["params"]["max"] >= high
    assert draft["params"]["min"] < card["min"] or low == 0
