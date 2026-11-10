"""The tools and guards: every refusal leaves the workspace as it was and names what to fix."""

from __future__ import annotations

import pytest
from logos_contract.actions import ActionGroup, ActionType, Level
from logos_contract.artifacts import SignalKind
from logos_engine.harness import bound_workspace, open_signals, signals_of

from logos_dataset import derived
from logos_dataset.checkpoints import CHECKPOINTS
from logos_dataset.guards import join_guard, outcome_guard
from logos_dataset.tools import cleaning, dataset_tools, sources
from logos_dataset.tools.fitness import fitness_tools
from logos_dataset.tools.question import DEFINE_OUTCOME
from logos_dataset.tools.sources import JOIN_PUBLIC_DATA
from logos_dataset.workspace import dictionary_of, put, put_anomalies, survey_design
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


def refused(result, fragment: str) -> None:
    assert "error" in result and fragment in result["error"], result


def row(ws, column: str) -> dict:
    return next(r for r in dictionary_of(ws) if r["column"] == column)


# -- dictionary ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ({"column": "Nope", "meaning": "x"}, "not in the dictionary"),
        ({"column": "Pay"}, "at least one field"),
        ({"column": "Pay", "min": 1}, "rule_source"),
        ({"column": "Pay", "min": 1, "rule_source": "codebook"}, "no codebook"),
        ({"column": "Pay", "min": 9, "max": 1, "rule_source": "model"}, "min is above max"),
    ],
)
def test_set_dictionary_row_refusals(state, args, fragment):
    ctx, ws = state
    before = dictionary_of(ws)
    refused(one_row(ctx, ws, **args), fragment)
    assert dictionary_of(ws) == before


def test_a_rule_runs_its_check_and_marks_the_row(state):
    ctx, ws = state
    result = one_row(ctx, ws, column="Pay", min=1000, rule_source="file")
    assert result["ok"] and result["accepted"][0]["checks"]
    assert row(ws, "Pay")["min"] == 1000 and row(ws, "Pay")["source_mark"] == "file"


def test_a_new_meaning_unconfirms_the_key(state):
    ctx, ws = state
    with as_researcher():
        call(ctx, ws, "confirm_key_meaning", column="ResponseId")
    assert row(ws, "ResponseId")["key_confirmed"]
    one_row(ctx, ws, column="ResponseId", meaning="the respondent number")
    assert not row(ws, "ResponseId")["key_confirmed"]


def test_row_numbering_is_refused_as_a_key_across_sources(state):
    ctx, ws = state
    refused(
        one_row(
            ctx,
            ws,
            column="ResponseId",
            role="key",
            key_scope="across_sources",
        ),
        "row numbering",
    )


def test_a_question_column_is_not_cut(state):
    ctx, ws = state
    with_codebook(ws)
    quote = stated(ws, 1000, 1_000_000)
    one_row(ctx, ws, column="Pay", min=1000, max=1_000_000, rule_source="codebook", quote=quote)
    confirmed(ctx, ws, "range:Pay")
    call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column="Pay",
        cites="check:range:Pay",
        check_id="range:Pay",
    )
    refused(one_row(ctx, ws, column="Pay", role="outcome"), "never cut")


def test_confirm_key_meaning_is_for_keys_and_signed_by_the_researcher(state):
    ctx, ws = state
    refused(call(ctx, ws, "confirm_key_meaning", column="Pay"), "not a key")
    assert call(ctx, ws, "confirm_key_meaning", column="ResponseId")["confirmed"] is False
    assert row(ws, "ResponseId")["source_marks"].get("meaning") != "researcher"
    with as_researcher():
        assert call(ctx, ws, "confirm_key_meaning", column="ResponseId")["ok"]
    assert row(ws, "ResponseId")["source_marks"]["meaning"] == "researcher"


def test_source_attributes_refuse_a_codebook_that_was_not_read(state):
    ctx, ws = state
    args = {"measurement": "instrument", "design": "panel", "sampling": "census"}
    refused(call(ctx, ws, "set_source_attributes", source="codebook", **args), "no codebook")
    assert call(ctx, ws, "set_source_attributes", source="file", **args)["ok"]


def test_source_attributes_stay_unconfirmed_until_the_researcher_confirms(state):
    ctx, ws = state
    refused(call(ctx, ws, "confirm_source_attributes"), "set_source_attributes")
    args = {"measurement": "instrument", "design": "panel", "sampling": "census", "source": "model"}
    call(ctx, ws, "set_source_attributes", **args)
    assert ws.get("source_attributes")["confirmed"] is False
    with as_researcher():
        assert call(ctx, ws, "confirm_source_attributes")["ok"]
    stored = ws.get("source_attributes")
    assert stored["confirmed"] is True and stored["sampling"] == "census"
    assert set(stored["source_marks"].values()) == {"researcher"}
    call(ctx, ws, "set_source_attributes", **{**args, "sampling": "probability"})
    assert ws.get("source_attributes")["confirmed"] is False


def test_a_confirmation_without_the_researchers_answer_stays_a_proposal(state):
    ctx, ws = state
    args = {"measurement": "instrument", "design": "panel", "sampling": "census", "source": "model"}
    call(ctx, ws, "set_source_attributes", **args)
    result = call(ctx, ws, "confirm_source_attributes")
    stored = ws.get("source_attributes")
    assert result["confirmed"] is False and stored["confirmed"] is False
    assert set(stored["source_marks"].values()) == {"model"}


def test_the_confirmation_question_shows_the_stated_attributes_in_plain_words(state):
    ctx, ws = state
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        larger_set="all Stack Overflow users in 2025",
        represents="unknown",
        source="model",
    )
    held = next(t for t in dataset_tools() if t.tool.name == "confirm_source_attributes")
    with bound_workspace(ws):
        text = held.describe(held.tool.args())
    assert "Collected by: what people said about themselves (self-report)." in text
    assert "Timing: one point in time: each unit once." in text
    assert "Sample: people chose to take part." in text
    assert "Larger group: all Stack Overflow users in 2025." in text
    assert "Sample stands for that group: not known." in text
    assert "a proposal until you confirm" in text and "self_selected" not in text
    assert "answer no and type it" in text and "stays marked as not known" in text


def test_the_confirmation_question_has_no_answer_path_when_nothing_is_unknown(state):
    ctx, ws = state
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling="self_selected",
        larger_set="all Stack Overflow users in 2025",
        represents="no",
        source="model",
    )
    held = next(t for t in dataset_tools() if t.tool.name == "confirm_source_attributes")
    with bound_workspace(ws):
        text = held.describe(held.tool.args())
    assert "answer no and type it" not in text


def test_source_attributes_keep_the_larger_set_and_whether_the_sample_represents_it(state):
    ctx, ws = state
    args = {"measurement": "self_report", "design": "cross_section", "source": "model"}
    call(ctx, ws, "set_source_attributes", sampling="probability", **args)
    assert ws.get("source_attributes")["represents"] == "unknown"
    call(
        ctx,
        ws,
        "set_source_attributes",
        sampling="probability",
        larger_set="all adults in the country",
        represents="yes",
        **args,
    )
    stored = ws.get("source_attributes")
    assert (stored["larger_set"], stored["represents"]) == ("all adults in the country", "yes")
    with as_researcher():
        call(ctx, ws, "confirm_source_attributes")
    stored = ws.get("source_attributes")
    assert stored["source_marks"]["larger_set"] == "researcher"
    assert stored["source_marks"]["represents"] == "researcher"


def test_a_self_selected_sample_is_refused_when_it_is_said_to_represent_the_larger_set(state):
    ctx, ws = state
    args = {
        "measurement": "self_report",
        "design": "cross_section",
        "sampling": "self_selected",
        "larger_set": "all developers",
        "source": "model",
    }
    refused(call(ctx, ws, "set_source_attributes", represents="yes", **args), "cannot be said")
    assert ws.get("source_attributes") is None
    assert call(ctx, ws, "set_source_attributes", represents="unknown", **args)["ok"]


def test_the_survey_design_is_the_researchers_recorded_reply(state):
    ctx, ws = state
    assert ws.get("survey_design") is None
    assert call(ctx, ws, "set_survey_design", column="Pay", role="weight")["confirmed"] is False
    assert ws.get("survey_design") is None
    with as_researcher():
        assert call(ctx, ws, "set_survey_design", column="Pay", role="weight")["ok"]
        assert call(ctx, ws, "set_survey_design", column="Education", role="cluster")["ok"]
    assert ws.get("survey_design")["answers"] == {"Pay": "weight", "Education": "cluster"}
    assert survey_design(ws) == {"weight": "Pay", "cluster": "Education"}
    with as_researcher():
        call(ctx, ws, "set_survey_design", column="Pay", role="none")
    assert survey_design(ws) == {"cluster": "Education"}


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ({"column": "Nope", "role": "weight"}, "not in the dictionary"),
        ({"column": "RemoteWork", "role": "weight"}, "not a scale variable"),
    ],
)
def test_set_survey_design_refusals_leave_no_design(state, args, fragment):
    ctx, ws = state
    refused(call(ctx, ws, "set_survey_design", **args), fragment)
    assert ws.get("survey_design") is None


def test_a_count_column_may_be_the_weight_of_the_design(state):
    """The analysis frame reads a count as a number too, so a count weight is a valid design."""
    ctx, ws = state
    rows = [{**r, "measure": "count"} if r["column"] == "Pay" else r for r in dictionary_of(ws)]
    put(ws, "dictionary", rows)
    with as_researcher():
        assert call(ctx, ws, "set_survey_design", column="Pay", role="weight")["ok"]
    assert survey_design(ws) == {"weight": "Pay"}


def test_two_columns_cannot_hold_the_same_design_role(state):
    ctx, ws = state
    with as_researcher():
        call(ctx, ws, "set_survey_design", column="Education", role="strata")
        refused(
            call(ctx, ws, "set_survey_design", column="Employment", role="strata"), "already has"
        )
    assert survey_design(ws) == {"strata": "Education"}


def test_the_survey_design_is_a_pinned_question_the_agent_cannot_answer_alone():
    from logos_dataset.checkpoints import CHECKPOINTS
    from logos_dataset.tools import ACTIONS

    action = ACTIONS["dataset.set_survey_design"]
    assert action.floor is Level.must_ask
    assert "dataset.set_survey_design" in CHECKPOINTS


# -- checks and recipe --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ({"kind": "range", "columns": ["Nope"], "params": {"min": 1}}, "not in the primary"),
        ({"kind": "range", "columns": ["Pay", "JobSat"], "params": {"min": 1}}, "exactly one"),
        ({"kind": "not_greater", "columns": ["Pay"]}, "2 column"),
        ({"kind": "range", "columns": ["Pay"]}, "min and/or max"),
        ({"kind": "levels", "columns": ["Pay"]}, "allowed"),
        ({"kind": "not_missing", "columns": ["Pay"], "source_mark": "codebook"}, "no codebook"),
    ],
)
def test_propose_check_refusals(state, args, fragment):
    ctx, ws = state
    refused(one_check(ctx, ws, **{"source_mark": "model", **args}), fragment)


def _outcome_words(ws, column: str = "JobSat") -> str:
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.question import OutcomeArgs

    held = next(t for t in dataset_tools() if t.tool.name == "define_outcome")
    with bound_workspace(ws):
        return held.describe(OutcomeArgs(column=column))


def _outcome_summary(ws) -> dict:
    card = ws.get("data_card")
    return next(v for v in card["variables"] if v["name"] == "JobSat")["summary"]


def test_the_outcome_question_shows_the_meaning_and_the_rows_of_the_column(state):
    _, ws = state
    with_row(ws, "JobSat", meaning="Satisfaction from 0 to 10")
    text = _outcome_words(ws)
    summary = _outcome_summary(ws)
    filled, total = summary["n_valid"], summary["n_valid"] + summary["n_missing"]
    assert text.startswith("JobSat") and "Satisfaction from 0 to 10" in text
    assert f"{filled} of {total} rows" in text


def test_the_outcome_question_says_who_wrote_the_meaning(state):
    _, ws = state
    row = next(r for r in dictionary_of(ws) if r["column"] == "JobSat")
    marks = {**row["source_marks"], "meaning": "model"}
    with_row(ws, "JobSat", meaning="Satisfaction", source_marks=marks)
    assert "the assistant's reading" in _outcome_words(ws)
    with_row(ws, "JobSat", source_marks={**marks, "meaning": "codebook"})
    assert "the assistant's reading" not in _outcome_words(ws)


def test_the_outcome_question_withholds_a_small_count_of_rows(state):
    _, ws = state
    card = ws.get("data_card")
    total = _outcome_summary(ws)["n_valid"] + _outcome_summary(ws)["n_missing"]
    summary = next(v for v in card["variables"] if v["name"] == "JobSat")["summary"]
    summary.update(n_valid=3, n_missing=total - 3)
    put(ws, "data_card", card)
    text = _outcome_words(ws)
    assert f"3 of {total}" not in text and "Too few" in text


def test_the_outcome_question_of_an_unknown_column_still_names_it(state):
    _, ws = state
    assert "Nope" in _outcome_words(ws, "Nope")


def test_the_outcome_question_of_a_proposed_question_states_that_question(state):
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.question import OutcomeArgs, _describe_outcome

    _, ws = state
    put(ws, "questions", {"questions": [{"id": "q1", "text": "Does pay track satisfaction?"}]})
    with bound_workspace(ws):
        text = _describe_outcome(OutcomeArgs(column="JobSat", question_id="q1"))
    assert text.startswith("For the question: Does pay track satisfaction?")


def _levels_args(values: list, **more) -> dict:
    return {
        "kind": "levels",
        "columns": ["RemoteWork"],
        "params": {"allowed": values},
        "source_mark": "model",
        **more,
    }


def test_a_level_the_column_does_not_hold_is_refused_and_the_held_values_named(state):
    ctx, ws = state
    held = held_values(ws, "RemoteWork")
    result = one_check(ctx, ws, **_levels_args([*held, "Not an answer of this file"]))
    refused(result, "Not an answer of this file")
    refused(result, held[0])
    assert not ws.get("data_checks")["checks"] or all(
        c["id"] != "levels:RemoteWork" for c in ws.get("data_checks")["checks"]
    )


def test_the_levels_the_column_holds_are_accepted(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_levels_args(held_values(ws, "RemoteWork")))["accepted"]


def test_a_level_a_codebook_states_and_nobody_chose_is_kept(state):
    ctx, ws = state
    levels = [*held_values(ws, "RemoteWork"), "Unused"]
    quote = stated(ws, *levels)
    args = _levels_args(levels, source_mark="codebook", quote=quote)
    assert one_check(ctx, ws, **args)["accepted"]


def test_a_level_hidden_among_merged_values_cannot_be_called_absent(state):
    ctx, ws = state
    card = ws.get("data_card")
    found = next(v for v in card["variables"] if v["name"] == "RemoteWork")
    found["values"].append({"value": "<2 levels below min_cell>", "count": 12})
    put(ws, "data_card", card)
    assert one_check(ctx, ws, **_levels_args([*held_values(ws, "RemoteWork"), "Rare"]))["accepted"]


def test_a_check_runs_once_and_its_id_is_taken(state):
    ctx, ws = state
    args = {"kind": "not_greater", "columns": ["WorkExp", "YearsCode"], "source_mark": "model"}
    first = one_check(ctx, ws, id="order", **args)
    assert first["ok"] and first["accepted"][0]["status"]
    refused(one_check(ctx, ws, id="order", **args), "exists")


def test_a_small_failing_count_is_hidden_from_the_agent(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"min_cell": 10})
    result = one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"max": 1_000_000},
        source_mark="model",
    )
    [kept] = result["accepted"]
    assert result["ok"] and kept["above"] is None and kept["failing"] is None
    assert ws.get("data_checks")["runs"]["range:Pay"]["failing"] == 6


def test_a_step_that_selects_rows_is_refused_and_records_nothing(state):
    ctx, ws = state
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"max": 1_000_000},
        source_mark="model",
    )
    result = call(
        ctx, ws, "write_recipe_step", kind="select_rows", column="Pay", cites="check:range:Pay"
    )
    refused(result, "never selects rows")
    assert not ws.get("plan_requirements")
    assert ws.get("cleaning_recipe")["steps"] == []


def test_recipe_step_refusals(state):
    ctx, ws = state
    refused(
        call(ctx, ws, "write_recipe_step", kind="cast", column="Nope", cites="x"), "not a column"
    )
    refused(
        call(
            ctx, ws, "write_recipe_step", kind="normalise_text", column="Education", cites="nothing"
        ),
        "does not exist",
    )


def test_a_recipe_step_replays_to_the_same_hash(state):
    ctx, ws = state
    result = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="normalise_text",
        column="Education",
        cites="text:Education",
    )
    assert result["ok"] and result["replay_hash_equal"]
    recipe = ws.get("cleaning_recipe")
    assert recipe["hash"] == recipe["replayed_hash"] and len(recipe["steps"]) == 1


# -- question map and outcome -------------------------------------------------------------------


def test_map_question_refusals(state):
    ctx, ws = state
    asks(ws, "How does remote work relate to pay?")
    gap_with_column = [{"label": "a", "kind": "exposure", "columns": ["Pay"], "coverage": "gap"}]
    refused(
        call(
            ctx,
            ws,
            "map_question",
            question="How does remote work relate to pay?",
            requirements=gap_with_column,
        ),
        "gap has no column",
    )
    uncovered = [{"label": "a", "kind": "exposure", "columns": [], "coverage": "exact"}]
    refused(
        call(
            ctx,
            ws,
            "map_question",
            question="How does remote work relate to pay?",
            requirements=uncovered,
        ),
        "name the columns",
    )
    unknown = [{"label": "a", "kind": "exposure", "columns": ["Nope"], "coverage": "exact"}]
    refused(
        call(
            ctx,
            ws,
            "map_question",
            question="How does remote work relate to pay?",
            requirements=unknown,
        ),
        "not in the dictionary",
    )
    twice = [
        {"label": "a", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"},
        {"label": "a", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
    ]
    refused(
        call(
            ctx,
            ws,
            "map_question",
            question="How does remote work relate to pay?",
            requirements=twice,
        ),
        "distinct",
    )


def _step_on_pay(ws, kind: str) -> None:
    step = {"kind": kind, "column": "Pay", "cites": "code:Pay:2000000", "codes": []}
    put(ws, "cleaning_recipe", {**ws.get("cleaning_recipe"), "steps": [step]})


def _pay_as_exposure(ctx, ws):
    requirement = {"label": "e", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"}
    asks(ws, "How does pay relate to job satisfaction?")
    return call(
        ctx,
        ws,
        "map_question",
        question="How does pay relate to job satisfaction?",
        requirements=[requirement],
    )


@pytest.mark.parametrize("kind", ["set_missing_codes", "set_invalid_missing", "cast"])
def test_a_column_a_step_can_empty_cannot_become_a_question_variable(state, kind):
    ctx, ws = state
    meanings(ws)
    _step_on_pay(ws, kind)
    refused(_pay_as_exposure(ctx, ws), "already cuts values of Pay")
    refused(_pay_as_exposure(ctx, ws), "with withdraw true")
    refused(call(ctx, ws, "define_outcome", column="Pay"), "already cuts values of Pay")
    refused(one_row(ctx, ws, column="Pay", role="exposure"), "Pay")


def _cast_of_pay(ws) -> dict:
    doubt = {"id": "format:Pay", "kind": "text_variants", "columns": ["Pay"], "source": "code"}
    put_anomalies(ws, [doubt])
    return {"kind": "cast", "column": "Pay", "cites": "format:Pay", "type": "float"}


def test_a_cast_withdrawn_leaves_the_recipe_and_frees_its_column(state):
    ctx, ws = state
    meanings(ws)
    step = _cast_of_pay(ws)
    before = ws.get("cleaning_recipe")["hash"]
    assert call(ctx, ws, "write_recipe_step", **step)["ok"]
    refused(_pay_as_exposure(ctx, ws), "with withdraw true")
    found = call(ctx, ws, "write_recipe_step", **step, withdraw=True)
    assert found["ok"] and "keeps the type" in found["withdrawn"]
    assert "values are back" not in found["withdrawn"]
    assert ws.get("cleaning_recipe")["steps"] == []
    assert ws.get("cleaning_recipe")["hash"] == before
    assert _pay_as_exposure(ctx, ws)["ok"]


def test_a_cast_sent_again_without_withdraw_is_refused_and_stays(state):
    ctx, ws = state
    step = _cast_of_pay(ws)
    assert call(ctx, ws, "write_recipe_step", **step)["ok"]
    refused(call(ctx, ws, "write_recipe_step", **step), "already in the recipe")
    assert len(ws.get("cleaning_recipe")["steps"]) == 1


def test_withdrawing_a_step_that_is_not_in_the_recipe_changes_nothing(state):
    ctx, ws = state
    step = _cast_of_pay(ws)
    version = len(ws.versions("cleaning_recipe"))
    refused(call(ctx, ws, "write_recipe_step", **step, withdraw=True), "not in the recipe")
    assert len(ws.versions("cleaning_recipe")) == version


def test_the_question_about_a_withdrawal_says_the_step_is_taken_back(state):
    _ctx, ws = state
    step = _cast_of_pay(ws)
    args = cleaning.StepArgs(**step, withdraw=True)
    with bound_workspace(ws):
        said = cleaning._describe_step(args)
    assert said.startswith("Take this step out of the cleaning recipe") and "Pay" in said
    assert "keeps the type" in said
    # positive control: the same step without the argument is an addition
    assert cleaning._describe_step(cleaning.StepArgs(**step)).startswith("Read Pay as float")


def test_the_checkpoint_of_a_recipe_step_is_true_of_a_step_taken_back():
    words = CHECKPOINTS["dataset.write_recipe_step"]
    assert "take it back" in words.decides and "taken back leaves" in words.if_approved


def test_a_column_that_is_only_tidied_can_become_a_question_variable(state):
    ctx, ws = state
    meanings(ws)
    _step_on_pay(ws, "normalise_text")
    assert _pay_as_exposure(ctx, ws)["ok"]


def test_map_question_sets_roles_of_unassigned_columns_only(state):
    ctx, ws = state
    mapped(ctx, ws)
    assert row(ws, "RemoteWork")["role"] == "exposure" and row(ws, "JobSat")["role"] == "outcome"
    assert row(ws, "ResponseId")["role"] == "key"


def test_define_outcome_guard_and_tool(state):
    ctx, ws = state
    action = ActionType(name=DEFINE_OUTCOME, group=ActionGroup.content_judgment)
    with bound_workspace(ws):
        assert "not in the dictionary" in outcome_guard(
            action, {"column": "Nope", "question_id": None}
        )
        assert outcome_guard(action, {"column": "JobSat", "question_id": "Q1"}) == (
            "this run has its own question; leave question_id empty"
        )
        assert outcome_guard(action, {"column": "JobSat", "question_id": None}) is None
        other = ActionType(name="dataset.other", group=ActionGroup.content_judgment)
        assert outcome_guard(other, {"column": "Nope"}) is None
    meanings(ws)
    asks(ws, "How does remote work relate to pay?")
    call(
        ctx,
        ws,
        "map_question",
        question="How does remote work relate to pay?",
        requirements=[
            {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
            {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
        ],
    )
    refused(call(ctx, ws, "define_outcome", column="Pay"), "not an outcome column")
    result = call(ctx, ws, "define_outcome", column="JobSat")
    assert result["ok"] and ws.get("outcome")["column"] == "JobSat"
    assert ws.get("leakage")["outcome"] == "JobSat"


def test_a_column_that_repeats_the_outcome_is_flagged_as_leakage(tmp_path):
    from tests.fixtures import pair

    frame = pair.primary_frame()
    frame["Twin"] = frame["JobSat"]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    asks(ws, "How does remote work relate to pay?")
    call(
        ctx,
        ws,
        "map_question",
        question="How does remote work relate to pay?",
        requirements=[
            {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
            {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
        ],
    )
    result = call(ctx, ws, "define_outcome", column="JobSat")
    assert "Twin" in str(result["leakage_flags"])


def test_propose_questions_refuses_when_the_run_has_its_own(state):
    ctx, ws = state
    refused(call(ctx, ws, "propose_questions"), "its own question")


# -- joins --------------------------------------------------------------------------------------


def test_join_guard_refuses_unknown_sources_and_validation_sources(state):
    ctx, ws = state
    action = ActionType(name=JOIN_PUBLIC_DATA, group=ActionGroup.content_judgment)
    with bound_workspace(ws):
        assert "unknown source" in join_guard(action, {"left": "primary", "right": "x", "key": "k"})
        assert "different sources" in join_guard(
            action, {"left": "primary", "right": "primary", "key": "ResponseId"}
        )
        reason = join_guard(action, {"left": "primary", "right": "validation", "key": "ResponseId"})
        assert reason
        other = ActionType(name="dataset.other", group=ActionGroup.content_judgment)
        assert join_guard(other, {}) is None
    refused(
        call(ctx, ws, "propose_join", left="primary", right="validation", key="ResponseId"),
        "a validation source is never joined",
    )
    assert ws.get("table_model")["joins"] == []


# -- harmonisation ------------------------------------------------------------------------------


def test_harmonise_pair_is_refused_with_the_reason_a_table_cannot_be_built(state, monkeypatch):
    ctx, ws = state
    monkeypatch.setattr(sources.tables, "ask_one", lambda *a, **k: {"error": "the recipe broke"})
    pair = {"primary_column": "RemoteWork", "validation_column": "WorkSetting"}
    refused(call(ctx, ws, "harmonise_pair", **pair), "the recipe broke")


def test_harmonise_pair_records_overlap_a_value_map_and_an_absence(state):
    ctx, ws = state
    done = call(
        ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="WorkSetting"
    )
    assert done["ok"]
    absent = call(
        ctx,
        ws,
        "harmonise_pair",
        primary_column="Pay",
        validation_column=None,
        note="not asked in 2026",
    )
    assert absent["ok"]
    stored = ws.get("harmonisation")
    assert {p["primary_column"] for p in stored["pairs"]} >= {"RemoteWork"}
    assert any(a["column"] == "Pay" for a in stored["absent"])


def test_harmonisation_lists_the_validation_columns_so_renamed_ones_can_be_paired(state):
    _, ws = state
    stored = ws.get("harmonisation")
    assert "WorkSetting" in stored["validation_columns"]
    assert "WorkSetting" not in stored["same_name"]


def test_code_pairs_a_column_of_the_same_name_only_when_its_levels_overlap(state):
    _, ws = state
    stored = ws.get("harmonisation")
    pairs = {p["primary_column"]: p for p in stored["pairs"]}
    assert pairs
    assert set(pairs) <= set(stored["same_name"])
    floor = ws.get("limits")["harmonise_min_overlap"]
    assert all(p["validation_column"] == name for name, p in pairs.items())
    assert all(p["overlap"] >= floor for p in pairs.values())
    assert "RemoteWork" not in pairs  # another name in the validation source: the agent's call


def test_a_value_map_that_merges_levels_needs_a_stated_reason(state):
    ctx, ws = state
    held = held_values(ws, "RemoteWork")
    pair = {"primary_column": "RemoteWork", "validation_column": "WorkSetting"}
    one = {level: "Remote" for level in held}
    refused(call(ctx, ws, "harmonise_pair", **pair, value_map=one), "merges")
    assert "RemoteWork" not in {p["primary_column"] for p in ws.get("harmonisation")["pairs"]}
    said = call(ctx, ws, "harmonise_pair", **pair, value_map=one, note="both mean off site")
    assert said["ok"]
    pairs = ws.get("harmonisation")["pairs"]
    stored = next(p for p in pairs if p["primary_column"] == "RemoteWork")
    assert stored["note"] == "both mean off site"


def test_a_value_map_cannot_swap_two_levels_the_validation_source_holds(state):
    ctx, ws = state
    swap = {"1": "10", "10": "1"}
    pair = {"primary_column": "JobSat", "validation_column": "JobSat"}
    for note in ("", "the scales run the other way"):
        refused(call(ctx, ws, "harmonise_pair", **pair, value_map=swap, note=note), "swap")
    shift = {"1": "2", "2": "3"}
    refused(call(ctx, ws, "harmonise_pair", **pair, value_map=shift, note="shifted"), "swaps")
    stored = ws.get("harmonisation")["pairs"]
    assert not any(p["primary_column"] == "JobSat" and p["value_map"] for p in stored)
    # positive control: a map that keeps every level the validation source holds still passes
    same = {"1": "1", "10": "10"}
    assert call(ctx, ws, "harmonise_pair", **pair, value_map=same)["ok"]


def test_harmonise_pair_refuses_unknown_columns(state):
    ctx, ws = state
    missing = "Nope is not a column of"
    refused(
        call(ctx, ws, "harmonise_pair", primary_column="Nope", validation_column="WorkSetting"),
        missing,
    )
    refused(
        call(ctx, ws, "harmonise_pair", primary_column="Pay", validation_column="Nope"), missing
    )


# -- fitness ------------------------------------------------------------------------------------


def test_accept_fitness_waits_for_its_inputs(state):
    ctx, ws = state
    refused(call(ctx, ws, "accept_fitness"), "needs the question map")


def test_accept_fitness_level_follows_the_verdict(state):
    ctx, ws = state
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="instrument",
        design="panel",
        sampling="census",
        source="model",
    )
    (held,) = fitness_tools()
    with bound_workspace(ws):
        computed = derived.verdict(ws)
        expected = {"fit": None, "fit_with_limits": None, "not_fit": Level.must_ask}
        assert held.hint(None) == expected[computed[0].value]


def test_the_hint_is_none_before_the_verdict_exists(state):
    ctx, ws = state
    (held,) = fitness_tools()
    with bound_workspace(ws):
        assert held.hint(None) is None


def test_a_pair_below_the_overlap_floor_returns_the_validation_labels(state):
    ctx, ws = state
    put(ws, "limits", {**ws.get("limits"), "min_cell": 1})
    done = call(ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="JobSat")
    assert done["overlap"] == 0.0 and done["validation_levels"]
    assert all(isinstance(label, str) for label in done["validation_levels"])
    good = call(
        ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="WorkSetting"
    )
    assert "validation_levels" not in good


def test_no_bound_is_refused_for_a_question_variable(state):
    ctx, ws = state
    mapped(ctx, ws)
    refused(
        one_no_rule(ctx, ws, kind="no_bound", columns=["JobSat"], reason="subjective"),
        "plausible range",
    )
    assert not ws.get("check_waivers")


@pytest.mark.parametrize(
    ("step", "why"),
    [
        ({"kind": "set_missing_codes", "codes": ["2000000"]}, "the values stay"),
        ({"kind": "cast", "type": "int"}, "the values stay"),
    ],
    ids=["missing_code", "cast"],
)
def test_a_missing_code_or_cast_on_the_outcome_is_refused_and_records_nothing(state, step, why):
    ctx, ws = state
    rows = [{**r, "role": "outcome"} if r["column"] == "Pay" else r for r in dictionary_of(ws)]
    put(ws, "dictionary", rows)
    result = call(ctx, ws, "write_recipe_step", column="Pay", cites="code:Pay:2000000", **step)
    refused(result, why)
    assert not ws.get("plan_requirements")
    assert ws.get("cleaning_recipe")["steps"] == []


def _held_levels(ws) -> tuple[str, list[dict]]:
    """A column whose card lists several values, with those values."""
    card = ws.get("data_card")
    found = next(
        v
        for v in card["variables"]
        if len([x for x in v["values"] if not x.get("missing")]) >= 2 and v["kind"] != "identifier"
    )
    return found["name"], [x for x in found["values"] if not x.get("missing")]


def _codebook_levels(ctx, ws, column, allowed):
    check = {"kind": "levels", "columns": [column], "params": {"allowed": allowed}, "id": "book"}
    return one_check(ctx, ws, **check, source_mark="codebook", quote=stated(ws, *allowed))


def test_a_codebook_rule_that_names_labels_for_values_is_refused(state):
    ctx, ws = state
    column, held = _held_levels(ws)
    card = ws.get("data_card")
    labelled = [
        {**x, "label": f"label {i}"} if not x.get("missing") else x
        for i, x in enumerate(next(v for v in card["variables"] if v["name"] == column)["values"])
    ]
    put(
        ws,
        "data_card",
        {
            **card,
            "variables": [
                {**v, "values": labelled} if v["name"] == column else v for v in card["variables"]
            ],
        },
    )
    refused(_codebook_levels(ctx, ws, column, ["label 0", "label 1"]), "as the file spells")
    refused(_codebook_levels(ctx, ws, column, [held[0]["value"], "label 1"]), "as the file spells")


def test_a_codebook_rule_that_matches_no_value_the_card_lists_is_refused(state):
    ctx, ws = state
    column, _ = _held_levels(ws)
    refused(_codebook_levels(ctx, ws, column, ["Male", "Female"]), "as the file spells")


def test_levels_marked_file_must_list_every_value_the_file_holds(state):
    ctx, ws = state
    column, values = _held_levels(ws)
    before = dictionary_of(ws)
    refused(
        one_row(ctx, ws, column=column, levels=[values[0]["value"]], rule_source="file"),
        "the file also holds",
    )
    assert dictionary_of(ws) == before
    result = one_row(
        ctx, ws, column=column, levels=[x["value"] for x in values], rule_source="file"
    )
    assert "error" not in result  # positive control: the whole list is a true statement


@pytest.mark.parametrize(
    "values",
    [[], [{"value": "<3 levels below min_cell>", "count": 40}]],
    ids=["no_values_listed", "only_a_merged_entry"],
)
def test_levels_marked_file_are_refused_when_the_card_cannot_show_every_value(state, values):
    ctx, ws = state
    column, held = _held_levels(ws)
    card = ws.get("data_card")
    listed = [*held[:1], *values] if values else []
    put(
        ws,
        "data_card",
        {
            **card,
            "variables": [
                {**v, "values": listed} if v["name"] == column else v for v in card["variables"]
            ],
        },
    )
    refused(
        one_row(ctx, ws, column=column, levels=[held[0]["value"]], rule_source="file"),
        "does not list every value",
    )


def test_levels_that_leave_out_most_rows_are_refused_and_a_rare_value_may_be_ruled_out(state):
    ctx, ws = state
    column, values = _held_levels(ws)
    by_count = sorted(values, key=lambda x: x["count"])
    smallest, others = by_count[0], [x["value"] for x in by_count[1:]]
    refused(
        one_row(ctx, ws, column=column, levels=[smallest["value"]], rule_source="model"),
        "leave out most rows",
    )
    assert "error" not in one_row(ctx, ws, column=column, levels=others, rule_source="model")


def test_a_levels_check_from_the_model_that_misses_most_rows_is_refused_with_the_held_levels(
    state,
):
    ctx, ws = state
    column, _ = _held_levels(ws)
    held = held_values(ws, column)
    guessed = {"kind": "levels", "columns": [column], "params": {"allowed": ["A", "B", "C", "D"]}}
    assert not set(guessed["params"]["allowed"]) & set(held)
    result = one_check(ctx, ws, source_mark="model", **guessed)
    refused(result, "leave out most rows")
    assert "as missing" not in result["error"]  # no analysis reads a dictionary rule's levels
    assert all(value in result["error"] for value in held), result["error"]
    assert not (ws.get("data_checks") or {}).get("checks")
    # the levels the file holds make a check worth running
    kept = one_check(
        ctx,
        ws,
        source_mark="model",
        kind="levels",
        columns=[column],
        id="held",
        params={"allowed": held},
    )
    assert kept["ok"] and kept["accepted"][0]["check_id"] == "held"
    # a codebook may rule out most of a column, by naming a value the file holds
    most_out = {**guessed, "params": {"allowed": ["A", "B", "C", held[-1]]}}
    quote = stated(ws, "A", "B", "C", held[-1])
    assert one_check(ctx, ws, source_mark="codebook", id="book", quote=quote, **most_out)["ok"]


def test_a_check_that_reads_no_row_is_not_kept_and_the_rest_of_its_batch_is(state):
    ctx, ws = state
    result = call(
        ctx,
        ws,
        "propose_check",
        checks=[
            {"kind": "range", "columns": ["RemoteWork"], "params": {"min": 0, "max": 1},
             "source_mark": "model", "id": "blind"},
            {"kind": "range", "columns": ["Pay"], "params": {"min": 0, "max": 10_000_000},
             "source_mark": "model", "id": "pay"},
        ],
    )  # fmt: skip
    assert [a["check_id"] for a in result["accepted"]] == ["pay"]
    assert "reads no row" in str(result["refused"])
    stored = ws.get("data_checks")
    assert [c["id"] for c in stored["checks"] if c["origin"] == "proposed"] == ["pay"]
    assert "blind" not in stored["runs"]


def _pay_summary(ws) -> dict:
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")["summary"]


def test_a_range_that_leaves_out_most_of_a_column_is_refused(state):
    ctx, ws = state
    median = _pay_summary(ws)["median"]
    refused(
        one_row(ctx, ws, column="Pay", max=median / 2, rule_source="model"), "leaves out most rows"
    )
    refused(
        one_row(ctx, ws, column="Pay", min=median * 2, rule_source="file"), "leaves out most rows"
    )
    assert "max" not in row(ws, "Pay") or row(ws, "Pay")["max"] is None
    # positive control: a range holding the middle of the column is a rule worth checking
    assert one_row(ctx, ws, column="Pay", max=median * 2, rule_source="model")["ok"]


def test_a_check_that_most_rows_fail_is_not_cut_and_a_rare_failure_is(state):
    ctx, ws = state
    summary = _pay_summary(ws)
    wrong = {"kind": "range", "columns": ["Pay"], "params": {"max": summary["min"]}}
    right = {"kind": "range", "columns": ["Pay"], "params": {"max": summary["max"] - 1}}
    refused(one_check(ctx, ws, **wrong, id="wrong", source_mark="model"), "leaves out most rows")
    # only a codebook may state a range that most rows break
    quote = stated(ws, wrong["params"]["max"])
    assert one_check(ctx, ws, **wrong, id="wrong", source_mark="codebook", quote=quote)["ok"]
    confirmed(ctx, ws, "wrong")
    assert one_check(ctx, ws, **right, id="right", source_mark="model")["ok"]
    step = {"kind": "set_invalid_missing", "column": "Pay"}
    result = call(ctx, ws, "write_recipe_step", **step, cites="check:wrong", check_id="wrong")
    refused(result, "correct the rule")
    assert not ws.get("cleaning_recipe") or not ws.get("cleaning_recipe").get("steps")
    result = call(ctx, ws, "write_recipe_step", **step, cites="check:right", check_id="right")
    assert "correct the rule" not in str(result)


def test_the_values_of_a_key_column_are_never_cut(state):
    ctx, ws = state
    with_codebook(ws)
    high = _pay_summary(ws)["max"] - 1
    with as_researcher():  # code found no identifier in Pay; only the researcher calls it a key
        assert one_row(ctx, ws, column="Pay", role="key", key_scope="within_source")["ok"]
    check = {"kind": "range", "columns": ["Pay"], "params": {"max": high}, "id": "top"}
    quote = stated(ws, high)
    call(ctx, ws, "propose_check", checks=[{**check, "source_mark": "codebook", "quote": quote}])
    confirmed(ctx, ws, "top")
    refused(
        call(
            ctx,
            ws,
            "write_recipe_step",
            kind="set_invalid_missing",
            column="Pay",
            cites="check:top",
            check_id="top",
        ),
        "is a key",
    )


def _accept_with_verdict(ctx, ws, min_rows: int | None):
    if min_rows is not None:
        put(ws, "limits", {**ws.get("limits"), "split_min_rows": min_rows})
    mapped(ctx, ws)
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="instrument",
        design="panel",
        sampling="census",
        source="model",
    )
    with bound_workspace(ws):
        kind = derived.verdict(ws)[0]
    call(ctx, ws, "accept_fitness")
    return kind


def test_a_not_fit_verdict_puts_a_dataset_fitness_signal_in_the_ledger(state):
    ctx, ws = state
    kind = _accept_with_verdict(ctx, ws, 10**9)
    assert kind.value == "not_fit"
    (found,) = open_signals(ws)
    assert found.kind is SignalKind.dataset_fitness and found.stage == "dataset"
    assert found.refs.object == "fitness" and found.refs.columns == ["JobSat"]
    assert found.detail


def test_a_not_fit_verdict_that_changes_takes_its_signal_out_of_the_ledger(state):
    ctx, ws = state
    _accept_with_verdict(ctx, ws, 10**9)
    assert open_signals(ws)  # positive control: the not_fit verdict raised it
    put(ws, "split", {**ws.get("split"), "code": None})
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    assert ws.get("fitness")["verdict"] != "not_fit"
    assert signals_of(ws) == []


def test_a_verdict_that_is_not_not_fit_leaves_the_ledger_empty(state):
    ctx, ws = state
    kind = _accept_with_verdict(ctx, ws, None)
    assert kind.value != "not_fit"
    assert signals_of(ws) == []


@pytest.mark.parametrize("source", ["model", "codebook"])
def test_a_dictionary_range_on_a_text_column_is_refused_so_no_check_is_stuck_red(state, source):
    ctx, ws = state
    with_codebook(ws)
    quote = {"quote": stated(ws, 0, 9)} if source == "codebook" else {}
    found = one_row(ctx, ws, column="RemoteWork", min=0, max=9, rule_source=source, **quote)
    assert "reads no row" in str(found["refused"])
    assert "range:RemoteWork" not in ws.get("data_checks")["runs"]


def test_a_range_on_numbers_written_as_text_with_a_few_labels_reads_the_numbers(tmp_path):
    from tests.fixtures import pair

    years = ["Less than 1 year", "More than 50 years", *(str(n) for n in range(1, 21))]
    frame = pair.primary_frame()
    frame["YearsPro"] = [years[i % len(years)] for i in range(len(frame))]
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    card = next(v for v in ws.get("data_card")["variables"] if v["name"] == "YearsPro")
    assert card["summary"].get("median") is None  # control: the profile read the column as text
    found = one_row(ctx, ws, column="YearsPro", min=0, max=50, rule_source="model")
    assert not found.get("refused"), found
    run = ws.get("data_checks")["runs"]["range:YearsPro"]
    assert run["rows_checked"] > 0 and run["failing"] == 0


@pytest.mark.parametrize(
    ("kind", "params", "reason"),
    [
        ("range", {"min": None, "max": None}, "min and/or max"),
        ("levels", {"allowed": "Male"}, "a list"),
        ("levels", {"allowed": 5}, "a list"),
    ],
    ids=["null_bounds", "text_levels", "number_levels"],
)
def test_a_check_whose_params_state_no_rule_is_refused(state, kind, params, reason):
    ctx, ws = state
    column = "Pay" if kind == "range" else "RemoteWork"
    found = one_check(ctx, ws, kind=kind, columns=[column], params=params, source_mark="model")
    assert reason in str(found["refused"])
