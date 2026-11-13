"""Who a question column is, what a confirmation means and what a model's reading may not change."""

import pytest
from logos_engine.harness import bound_workspace

from logos_dataset import engine, handoff, mapping, rules
from logos_dataset.tools import dictionary as dictionary_tools
from logos_dataset.tools import public, question
from logos_dataset.workspace import dictionary_of, limits_of, put, row_of
from tests.support import (
    as_researcher,
    call,
    meanings,
    one_row,
    per_batch,
    prepared,
    stated,
    with_row,
)


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    meanings(ws)
    return ctx, ws


def _spare(ws):
    taken = ("RemoteWork", "JobSat")
    return next(
        r["column"] for r in dictionary_of(ws) if r["role"] != "key" and r["column"] not in taken
    )


def _map(ctx, ws, *extra):
    return call(
        ctx,
        ws,
        "map_question",
        question="How does the work setting relate to job satisfaction?",
        requirements=[
            {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
            {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"},
            *extra,
        ],
    )


def _covariate(column):
    return {"label": "c", "kind": "covariate", "columns": [column], "coverage": "exact"}


OWN = "How does the work setting relate to job satisfaction?"
OTHER = "Among developers, is remote work associated with pay?"
OTHER_MAP = [
    {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"},
    {"label": "o", "kind": "outcome", "columns": ["Pay"], "coverage": "exact"},
]


def test_the_researchers_own_question_is_mapped_word_for_word(state):
    ctx, ws = state
    found = call(ctx, ws, "map_question", question=OTHER, requirements=OTHER_MAP)
    assert found["error"].endswith(f"map it as the researcher wrote it: {OWN}")
    assert not ws.get("question_map")  # nothing of the other question is stored
    # control: case, spacing and punctuation leave the researcher's words as they are
    same = "  how does the WORK setting relate to job satisfaction "
    assert call(ctx, ws, "map_question", question=same, requirements=OTHER_MAP)["ok"]


def test_a_run_that_explores_the_dataset_maps_the_question_it_chose(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False, kind="explore_dataset")
    meanings(ws)
    assert call(ctx, ws, "map_question", question=OTHER, requirements=OTHER_MAP)["ok"]


def test_a_mapped_column_takes_the_role_of_its_requirement_over_an_earlier_one(state):
    ctx, ws = state
    with_row(ws, "RemoteWork", role="covariate")
    assert _map(ctx, ws)["ok"]
    assert row_of(ws, "RemoteWork")["role"] == "exposure"


def test_a_column_a_new_map_drops_loses_the_role_the_old_map_gave_it(state):
    ctx, ws = state
    spare = _spare(ws)
    _map(ctx, ws, _covariate(spare))
    assert row_of(ws, spare)["role"] == "covariate"
    _map(ctx, ws)
    assert row_of(ws, spare)["role"] == "other"


def test_a_mapped_exposure_cannot_be_given_a_lesser_role(state):
    ctx, ws = state
    _map(ctx, ws)
    result = one_row(ctx, ws, column="RemoteWork", role="covariate")
    assert "question map" in result["refused"][0]["error"]
    assert row_of(ws, "RemoteWork")["role"] == "exposure"


def test_an_outcome_outside_the_chosen_question_is_refused(tmp_path):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    put(
        ws,
        "questions",
        {"questions": [{"id": "Q1", "text": "a question text", "variables": ["RemoteWork"]}]},
    )
    reason = question.outcome_refusal(ws, {"column": "JobSat", "question_id": "Q1"})
    assert "not a variable of Q1" in reason


def _fake_questions(monkeypatch, counts):
    monkeypatch.setattr(
        question.propose,
        "ask_questions",
        lambda *a: (
            [{"id": "Q1", "text": "How does work relate?", "variables": ["RemoteWork", "JobSat"]}],
            {},
        ),
    )
    seen = []

    def ask_one(ctx, ws, source, op, recipe=None, **args):
        seen.append(recipe)
        return {"complete": counts, "rows": 1000}

    monkeypatch.setattr(question.tables, "ask_one", ask_one)
    monkeypatch.setattr(question, "with_lead_feedback", lambda notes, ctx: notes)
    return seen


def test_questions_cannot_be_renumbered_under_a_chosen_outcome(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [100])
    put(ws, "outcome", {"column": "JobSat", "question_id": "Q1", "concerns": []})
    assert "already chosen" in call(ctx, ws, "propose_questions")["error"]


def test_questions_are_refused_with_the_reason_a_table_cannot_be_built(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [100])
    monkeypatch.setattr(question.tables, "ask_one", lambda *a, **k: {"error": "the recipe broke"})
    assert "the recipe broke" in call(ctx, ws, "propose_questions")["error"]


def test_the_prompt_does_not_say_a_value_outside_the_levels_is_dropped():
    assert "counts as missing" not in _phrase(engine.SYSTEM_PROMPT)


def test_a_small_complete_count_is_not_shown_or_stored(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [3])
    result = call(ctx, ws, "propose_questions")
    assert result["questions"][0]["n_complete"] is None
    assert ws.get("questions")["questions"][0]["n_complete"] is None


def test_a_proposed_question_shows_no_small_count_in_its_concerns(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    card = ws.get("data_card")
    variables = [
        {
            **v,
            "summary": {**v["summary"], "n_valid": 3, "n_missing": 597},
            "flags": [*v["flags"], "high_missing"],
        }
        if v["name"] == "JobSat"
        else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    _fake_questions(monkeypatch, [100])
    concerns = call(ctx, ws, "propose_questions")["questions"][0]["concerns"]
    assert "JobSat is missing in most of its rows" in concerns
    assert not any("597" in c for c in concerns)


def test_a_complete_count_that_leaves_few_rows_out_is_not_shown(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    _fake_questions(monkeypatch, [997])
    assert call(ctx, ws, "propose_questions")["questions"][0]["n_complete"] is None


def test_complete_counts_of_questions_read_the_cleaned_table(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, kind="explore_dataset", validation=False)
    meanings(ws)
    recipe = object()
    monkeypatch.setattr(question.derived, "recipe_of", lambda _ws: recipe)
    seen = _fake_questions(monkeypatch, [100])
    call(ctx, ws, "propose_questions")
    assert seen == [recipe]


def test_a_failed_leakage_screen_leaves_no_outcome(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    monkeypatch.setattr(question.tables, "ask_one", lambda *a, **k: {"error": "broken"})
    before = row_of(ws, "JobSat")
    assert "cannot be built" in call(ctx, ws, "define_outcome", column="JobSat")["error"]
    assert ws.get("outcome") is None and row_of(ws, "JobSat") == before


def test_the_dictionary_meaning_is_what_the_card_publishes(state):
    ctx, ws = state
    card = ws.get("data_card")
    variables = [
        {**v, "description": "monthly income"} if v["name"] == "JobSat" else v
        for v in card["variables"]
    ]
    put(ws, "data_card", {**card, "variables": variables})
    with_row(ws, "JobSat", meaning="annual income")
    published = handoff.build_data_card(ws)
    assert (
        next(v for v in published["variables"] if v["name"] == "JobSat")["description"]
        == "annual income"
    )


def test_a_column_of_role_other_has_no_role_on_the_card(state):
    ctx, ws = state
    card = ws.get("data_card")
    variables = [{**v, "role": "target"} if v["name"] == "JobSat" else v for v in card["variables"]]
    put(ws, "data_card", {**card, "variables": variables})
    with_row(ws, "JobSat", role="other")
    published = handoff.build_data_card(ws)
    assert next(v for v in published["variables"] if v["name"] == "JobSat")["role"] == "none"


def test_a_type_that_contradicts_the_numbers_of_the_file_is_refused(state):
    ctx, ws = state
    numeric = next(
        v["name"]
        for v in ws.get("data_card")["variables"]
        if v["type"] == "numeric" and v["kind"] != "identifier"
    )
    result = one_row(ctx, ws, column=numeric, type="categorical")
    assert "holds numbers" in result["refused"][0]["error"]


def test_an_entry_of_only_nulls_is_refused(state):
    ctx, ws = state
    result = one_row(ctx, ws, column="JobSat", meaning=None)
    assert "at least one field" in result["refused"][0]["error"]


def test_a_max_below_the_min_the_row_holds_is_refused(state):
    ctx, ws = state
    numeric = next(v["name"] for v in ws.get("data_card")["variables"] if v["type"] == "numeric")
    with_row(ws, numeric, min=18)
    result = one_row(ctx, ws, column=numeric, max=5, rule_source="model")
    assert "min is above max" in result["refused"][0]["error"]


def test_a_codebook_mark_for_uniqueness_needs_a_passage_that_says_so(state):
    ctx, ws = state
    key = "ResponseId"
    quote = stated(ws, "various codes")
    result = one_row(ctx, ws, column=key, unique=True, rule_source="codebook", quote=quote)
    assert "unique" in result["accepted"][0]["note"]
    assert row_of(ws, key)["source_mark"] == "model"


def test_both_notes_of_an_entry_reach_the_agent(state):
    ctx, ws = state
    quote = "A passage about nothing in this table, long enough."
    stated(ws, 1)
    held = ws.get("documents")
    put(ws, "documents", [{**held[0], "text": held[0]["text"] + " " + quote}])
    result = one_row(
        ctx,
        ws,
        column="JobSat",
        min=0,
        rule_source="codebook",
        quote=stated(ws, 0),
        time_axis="before",
        time_quote=quote,
    )
    assert "not kept as its evidence" in result["accepted"][0]["note"]
    lowered = one_row(
        ctx,
        ws,
        column="ResponseId",
        unique=True,
        rule_source="codebook",
        quote=quote,
        time_axis="before",
        time_quote=quote,
    )
    note = lowered["accepted"][0]["note"]
    assert "stays marked model" in note and "not kept as its evidence" in note


def test_the_key_question_shows_the_meaning_to_confirm(state):
    ctx, ws = state
    held = next(
        t for t in dictionary_tools.dictionary_tools() if t.tool.name == "confirm_key_meaning"
    )
    with_row(ws, "JobSat", meaning="what the code is")
    with bound_workspace(ws):
        shown = held.describe(dictionary_tools.ConfirmArgs(column="JobSat"))
    assert "what the code is" in shown


ATTRIBUTES = {
    "measurement": "self_report",
    "design": "cross_section",
    "sampling": "unknown",
    "larger_set": "all developers worldwide",
    "represents": "unknown",
    "source": "model",
}


def test_approving_a_not_known_sample_confirms_only_what_is_known(state):
    ctx, ws = state
    call(ctx, ws, "set_source_attributes", **ATTRIBUTES)
    with as_researcher():
        result = call(ctx, ws, "confirm_source_attributes")
    stored = ws.get("source_attributes")
    assert result["confirmed"] is False and stored["confirmed"] is False
    assert stored["source_marks"]["measurement"] == "researcher"
    assert stored["source_marks"]["larger_set"] == "model"


def test_a_statement_stays_the_agents_until_the_researcher_answers(state):
    ctx, ws = state
    quote = stated(ws, "a survey")
    call(ctx, ws, "set_source_attributes", **{**ATTRIBUTES, "source": "codebook", "quote": quote})
    stored = ws.get("source_attributes")
    assert set(stored["source_marks"].values()) == {"model"} and stored["evidence"]["quote"]
    held = next(
        t for t in dictionary_tools.dictionary_tools() if t.tool.name == "confirm_source_attributes"
    )
    with bound_workspace(ws):
        assert quote[:30] in held.describe(dictionary_tools.ConfirmAttributesArgs())


def _gap_map(ctx, ws):
    return _map(ctx, ws, {"label": "income", "kind": "covariate", "columns": [], "coverage": "gap"})


def test_a_failed_search_does_not_count_and_reaches_the_card(state):
    from logos_dataset import items

    ctx, ws = state
    _gap_map(ctx, ws)
    put(
        ws,
        "public_data",
        {
            "searches": [
                {
                    "id": "S1",
                    "reason": "coverage_gap",
                    "gaps": ["income"],
                    "candidates": None,
                    "error": "the search could not start",
                }
            ],
            "imported": None,
        },
    )
    assert any("income" in gap for gap in public.search_gaps(ws))
    passes = limits_of(ws).discover_passes
    assert items.check_gap_search(ws).ok is (passes <= 1)
    assert any("income" in gap for gap in handoff.build_data_card(ws)["gaps"])


def _phrase(text):
    return " ".join(text.split())


def test_the_prompt_says_only_a_confirmed_rule_cuts_a_value():
    prompt = _phrase(engine.SYSTEM_PROMPT)
    assert "only a rule the researcher confirmed with confirm_rule can cut a value" in prompt
    assert "only a rule marked codebook" not in prompt
    assert "codebook range that rules it out cuts it" not in prompt


def test_the_prompt_promises_nothing_no_tool_can_do():
    prompt = _phrase(engine.SYSTEM_PROMPT)
    assert "confirm or change the measure" not in prompt
    assert "(fit, fit_with_limits or not_fit)" not in prompt
    assert "ask the researcher when you cannot tell" not in prompt


def test_each_engine_rule_names_the_code_that_enforces_it():
    checks = {_phrase(r.phrase): r.check for r in rules.ENGINE}
    assert checks["It never cuts or selects rows"] == "tools.cleaning:_write_recipe_step"
    assert checks["A set_invalid_missing step on a key column"] == "data.recipe:recipe_refusal"
    assert (
        checks["A join of an enrichment source needs the researcher's approval."]
        == "tools.sources:JOIN_PUBLIC_DATA"
    )
    hash_row = next(b for b in rules.BOUNDARIES if b.field == "cleaning_recipe.hash")
    assert hash_row.detail == "tools.cleaning:_store_recipe"


def test_descriptions_kept_from_a_stopped_call_record_the_models_access(state, monkeypatch):
    from logos_dataset import describe

    ctx, ws = state
    column = "JobSat"
    with_row(ws, column, meaning="")

    def kept_only(ctx, client, card, names, notes, log):
        for v in card["variables"]:
            if v["name"] in names:
                v["description"] = f"what {v['name']} holds"
                log.answered.add(v["name"])

    monkeypatch.setattr(mapping, "draft", lambda c, w: None)  # the map draft is a model call
    monkeypatch.setattr(describe, "describe_batches", per_batch(kept_only))
    monkeypatch.setattr(dictionary_tools, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    card = ws.get("data_card")
    put(ws, "data_card", {**card, "unit_of_observation": "one respondent", "access": []})
    call(ctx, ws, "describe_columns", columns=[column])
    assert describe.ACCESS in ws.get("data_card")["access"]


def test_the_researcher_is_told_only_what_the_tools_do():
    from logos_dataset.checkpoints import CHECKPOINTS

    step = CHECKPOINTS["dataset.write_recipe_step"]
    assert "undone" not in step.if_approved
    no_rule = CHECKPOINTS["dataset.record_no_rule"]
    assert "exposure or outcome always needs a range" in no_rule.why
    held = next(t for t in dictionary_tools.dictionary_tools() if t.tool.name == "describe_columns")
    assert "a time axis" in held.tool.description
    assert "the unit of a numeric column" in held.tool.description


def test_a_column_described_now_loses_its_old_describe_gap(state, monkeypatch):
    from logos_dataset import describe

    ctx, ws = state
    column = "JobSat"
    with_row(ws, column, meaning="")

    def answered(ctx, client, card, names, notes, log):
        for v in card["variables"]:
            if v["name"] in names:
                v["description"] = f"what {v['name']} holds"
                log.answered.add(v["name"])

    monkeypatch.setattr(mapping, "draft", lambda c, w: None)  # the map draft is a model call
    monkeypatch.setattr(describe, "describe_batches", per_batch(answered))
    monkeypatch.setattr(dictionary_tools, "with_lead_feedback", lambda notes, ctx: notes)
    ctx.llm = lambda role: None
    card = ws.get("data_card")
    old = f"describe: {column}: not described"
    put(ws, "data_card", {**card, "unit_of_observation": "one respondent", "gaps": [old]})
    call(ctx, ws, "describe_columns", columns=[column])
    assert old not in ws.get("data_card")["gaps"]


def _serve_leakage(monkeypatch, seen: list) -> None:
    """Every table question goes on as it is; the leakage screen is recorded and answers none."""
    real = question.tables.ask_one

    def served(ctx, ws, source_id, op, *args, **more):
        if op != "leakage":
            return real(ctx, ws, source_id, op, *args, **more)
        seen.append(more)
        return {"flags": []}

    monkeypatch.setattr(question.tables, "ask_one", served)


def test_the_leakage_flags_of_an_outcome_read_the_exploration_rows_only(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    seen: list = []
    _serve_leakage(monkeypatch, seen)
    answer = call(ctx, ws, "define_outcome", column="JobSat")
    [asked] = seen
    stored = ws.get("split")
    assert asked["rows"]["fractions"] == stored["fractions"] and stored["fractions"]["exploration"]
    assert asked["rows"]["parts"] == ["exploration"]
    assert answer["leakage_flags"] == [] and ws.get("leakage")["judged"] is True


def test_with_no_split_the_leakage_flags_are_not_judged_and_the_model_gets_none(state, monkeypatch):
    ctx, ws = state
    _map(ctx, ws)
    put(ws, "split", None)
    seen: list = []
    _serve_leakage(monkeypatch, seen)
    answer = call(ctx, ws, "define_outcome", column="JobSat")
    assert not seen  # nothing was read
    assert answer["leakage_flags"] is None and "not judged" in answer["leakage_note"]
    assert ws.get("leakage")["judged"] is False
