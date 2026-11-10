"""Who may change a value: a rule with an authority behind it can cut one, a statistical suspicion
keeps it and asks for a sensitivity analysis, and a rule that only a model states is a finding."""

import copy

import pandas as pd
import pytest
from logos_contract.handoff_dataset import Finding
from logos_engine.harness import bound_workspace

from logos_dataset import derived, items, tables
from logos_dataset.guards import withdraw_guard
from logos_dataset.handoff import build_snapshot
from logos_dataset.tools.cleaning import WRITE_RECIPE_STEP
from logos_dataset.tools.question import MAP_QUESTION
from logos_dataset.workspace import PRIMARY, limits_of, put, put_anomalies, put_findings
from tests.fixtures import pair
from tests.support import (
    as_researcher,
    call,
    confirmed,
    held_values,
    mapped,
    meanings,
    one_check,
    one_row,
    prepared,
    stated,
)


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def _pay(ws) -> dict:
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")["summary"]


def _range(top, name, source="codebook", column="Pay"):
    return {
        "kind": "range",
        "columns": [column],
        "params": {"max": top},
        "id": name,
        "source_mark": source,
    }


def _cut(ctx, ws, cites, check_id, column="Pay"):
    return call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_invalid_missing",
        column=column,
        cites=cites,
        check_id=check_id,
    )


def _require(ctx, ws, cites, column="Pay"):
    return call(ctx, ws, "record_requirement", column=column, cites=cites)


def _failing_range(ws, name, source):
    top = _pay(ws)["max"] - 1
    return {
        **_range(top, name, source),
        **({"quote": stated(ws, top)} if source == "codebook" else {}),
    }


def _hash(ws):
    return ws.get("cleaning_recipe")["hash"]


def _rule_findings(ws) -> list[dict]:
    """The findings of a rule with no source that may cut; a rule that may cut has its anomaly's."""
    return [
        f
        for f in ws.get("findings")
        if f["id"].startswith("check:") and f["check_id"] != "validity"
    ]


def test_a_replaced_check_cannot_be_cited_to_cut_values(state):
    ctx, ws = state
    summary = _pay(ws)
    low, high = summary["median"] - 1, summary["max"] - 1
    assert one_check(ctx, ws, **_range(low, "wrong"), quote=stated(ws, low))["ok"]
    right = {**_range(high, "right"), "quote": stated(ws, high)}
    with as_researcher():  # a codebook rule that fails is the researcher's to change
        replaced = call(ctx, ws, "replace_check", replaces="wrong", check=right)
    assert replaced["ok"] and ws.get("data_checks")["runs"]["right"]["failing"]
    confirmed(ctx, ws, "right")
    before = ws.get("cleaning_recipe")["hash"]
    result = _cut(ctx, ws, "check:right", "wrong")
    assert "error" in result and "wrong" in result["error"]
    assert ws.get("cleaning_recipe")["hash"] == before


def test_a_rule_only_a_model_states_is_a_finding_and_changes_no_value(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "guess", "model"))["ok"]
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == "check:guess")
    assert anomaly["kind"] == "plausibility"
    published = build_snapshot(ws).model_dump()["findings"]
    assert [(f["id"], f["category"]) for f in published if f["id"].startswith("check:")] == [
        ("check:guess", "plausibility")
    ]
    (rule,) = [f for f in published if f["id"] == "check:guess"]
    assert anomaly["text"] and rule["text"] == anomaly["text"]
    before = _hash(ws)
    assert "the values stay" in _cut(ctx, ws, "check:guess", "guess")["error"]
    assert "the values stay" in _require(ctx, ws, "check:guess")["error"]
    assert _hash(ws) == before and not ws.get("plan_requirements")


def test_a_codebook_rule_is_a_proposal_until_the_researcher_confirms_it(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "book", "codebook"))["ok"]
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == "check:book")
    assert anomaly["kind"] == "unconfirmed_rule" and "not confirmed" in anomaly["text"]
    assert [f["id"] for f in _rule_findings(ws)] == ["check:book"]
    before = _hash(ws)
    assert "the values stay" in _cut(ctx, ws, "check:book", "book")["error"]
    assert "the values stay" in _require(ctx, ws, "check:book")["error"]
    assert _hash(ws) == before and not ws.get("plan_requirements")
    # positive control: only the researcher's answer differs
    with as_researcher():
        assert call(ctx, ws, "confirm_rule", check_id="book")["confirmed"] is True
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:book")["kind"] == "validity"
    assert _cut(ctx, ws, "check:book", "book")["ok"]
    assert _hash(ws) != before


def test_a_codebook_rule_with_no_researcher_is_a_limit_and_asks_for_both_analyses(state):
    ctx, ws = state
    _with_covariate(ctx, ws, "Pay")
    put(ws, "source_attributes", {"sampling": "census", "represents": "yes"})
    rule = _failing_range(ws, "book", "codebook")
    assert one_check(ctx, ws, **rule)["ok"]
    assert call(ctx, ws, "confirm_rule", check_id="book")["confirmed"] is False
    (asked,) = [r for r in derived.sensitivity_requests(ws) if r.kind == "unconfirmed_rule"]
    assert (asked.column, asked.anomaly_id) == ("Pay", "check:book")
    assert asked.rule == {"kind": "range", "params": rule["params"]}
    _, reasons, rules = derived.verdict(ws)
    assert "unconfirmed_rule" in rules and any("not confirmed" in r for r in reasons)


def test_a_rule_only_a_model_states_on_a_question_column_asks_for_no_second_analysis(state):
    """Positive control of the test above: only the source of the rule differs."""
    ctx, ws = state
    _with_covariate(ctx, ws, "Pay")
    assert one_check(ctx, ws, **_failing_range(ws, "guess", "model"))["ok"]
    assert not [r for r in derived.sensitivity_requests(ws) if r.kind == "unconfirmed_rule"]


CODE_IDS = [
    "positivity",
    "cluster_icc",
    "floor_ceiling",
    "missing_model",
    "leakage",
    "near_copy",
    "mixed_unit",
    "blank_meaning",
    "suspect_code",
    "shapes",
    "screening",
]


@pytest.mark.parametrize("name", CODE_IDS)
def test_a_rule_of_the_model_cannot_take_the_name_of_a_check_of_code(state, name):
    ctx, ws = state
    refused = one_check(ctx, ws, **_failing_range(ws, name, "model"))
    assert "a check of code" in str(refused["refused"]) and not refused.get("accepted")
    assert name not in ws.get("data_checks")["runs"]
    # code may have a finding of that name itself; the rule of the model has none
    assert not [f for f in ws.get("findings") if f["id"] == f"check:{name}"]


def test_a_rule_of_the_model_with_its_own_name_is_a_finding_under_that_name(state):
    """Positive control of the test above: only the name differs."""
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "pay_cap", "model"))["ok"]
    assert [f["check_id"] for f in ws.get("findings") if f["id"] == "check:pay_cap"] == ["pay_cap"]


def test_a_replacement_cannot_take_the_name_of_a_check_of_code(state):
    ctx, ws = state
    summary = _pay(ws)
    low, high = summary["median"] - 1, summary["max"] - 1
    assert one_check(ctx, ws, **_range(low, "first"), quote=stated(ws, low))["ok"]
    named = {**_range(high, "positivity"), "quote": stated(ws, high)}
    with as_researcher():
        result = call(ctx, ws, "replace_check", replaces="first", check=named)
    assert "a check of code" in result["error"]
    assert "positivity" not in ws.get("data_checks")["runs"]
    assert "first" in ws.get("data_checks")["runs"]
    fresh = {**_range(high, "second"), "quote": stated(ws, high)}
    with as_researcher():
        assert call(ctx, ws, "replace_check", replaces="first", check=fresh)["ok"]


def test_a_rule_marked_file_cuts_nothing(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "said", "file"))["ok"]
    before = _hash(ws)
    assert "error" in _cut(ctx, ws, "check:said", "said")
    assert _hash(ws) == before


def test_a_finding_disappears_when_its_rule_passes_again(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "guess", "model"))["ok"]
    assert _rule_findings(ws)
    new = _range(_pay(ws)["max"] + 1, "wide", "model")
    assert call(ctx, ws, "replace_check", replaces="guess", check=new)["ok"]
    assert not [f for f in ws.get("findings") if f["id"].startswith("check:")]


def test_small_counts_of_a_finding_are_hidden(state):
    _, ws = state
    limit = limits_of(ws).min_cell
    finding = Finding(
        id="f", check_id="c", category="plausibility", counts={"failing": limit - 1, "ok": limit}
    )
    put_findings(ws, [finding])
    held = next(f for f in ws.get("findings") if f["id"] == "f")
    assert held["counts"] == {"failing": None, "ok": limit}


def test_a_small_count_of_levels_or_patterns_is_recorded_because_it_counts_no_rows(state):
    _, ws = state
    finding = Finding(
        id="f", check_id="c", category="plausibility", counts={"n_levels": 3, "n_rows": 3}
    )
    put_findings(ws, [finding])
    held = next(f for f in ws.get("findings") if f["id"] == "f")
    assert held["counts"] == {"n_levels": 3, "n_rows": None}


def _suspect(ws, column="Pay"):
    anomaly = {
        "id": f"code:{column}:-99",
        "kind": "suspect_code",
        "columns": [column],
        "value": "-99",
        "counts": {"n_rows": 20},
        "text": "t",
        "source": "code",
    }
    put_anomalies(ws, [anomaly])
    return anomaly["id"]


def test_a_statistical_doubt_keeps_the_value_and_asks_for_a_sensitivity_analysis(state):
    ctx, ws = state
    mapped(ctx, ws)
    cited = _suspect(ws, "JobSat")
    before = _hash(ws)
    result = call(
        ctx,
        ws,
        "write_recipe_step",
        kind="set_missing_codes",
        column="JobSat",
        cites=cited,
        codes=["-99"],
    )
    assert "the values stay" in result["error"] and _hash(ws) == before
    assert "the values stay" in _require(ctx, ws, cited, column="JobSat")["error"]
    requested = build_snapshot(ws).model_dump()["sensitivity_requests"]
    assert (cited, "suspect_code") in {(r["anomaly_id"], r["kind"]) for r in requested}


def _extreme(ws, column, rows):
    anomaly = {
        "id": f"extreme:{column}",
        "kind": "extreme_values",
        "columns": [column],
        "counts": {"n_rows": rows},
        "skew": 0.9,
        "text": "t",
        "source": "code",
    }
    put_anomalies(ws, [anomaly])
    return anomaly["id"]


def test_a_column_with_no_far_value_asks_for_no_fork_and_stays_a_finding(state):
    ctx, ws = state
    mapped(ctx, ws)
    lopsided = _extreme(ws, "JobSat", 0)  # a lopsided middle: no row for a fork to leave out
    far = _extreme(ws, "RemoteWork", 7)
    asked = {r.anomaly_id for r in derived.sensitivity_requests(ws)}
    assert lopsided not in asked
    assert far in asked  # positive control: a column with far values does ask
    assert lopsided in {f["id"] for f in ws.get("findings")}
    assert lopsided in {a["id"] for a in ws.get("anomalies")}
    hidden = _extreme(ws, "JobSat", None)  # one to min_cell - 1 rows: the count is hidden
    assert hidden in {r.anomaly_id for r in derived.sensitivity_requests(ws)}


def test_a_request_states_the_code_and_the_distance_the_later_stage_needs(state):
    ctx, ws = state
    mapped(ctx, ws)
    code = _suspect(ws, "JobSat")
    far = _extreme(ws, "RemoteWork", 7)
    requests = {r.anomaly_id: r for r in derived.sensitivity_requests(ws)}
    assert requests[code].value == "-99" and requests[code].distance is None
    assert requests[far].distance == limits_of(ws).outlier_distance
    assert requests[far].value is None
    # positive control: a request of the missing-cell kind carries neither
    asked = [r for r in derived.sensitivity_requests(ws) if r.kind == "missing_not_at_random"]
    assert asked and (asked[0].value, asked[0].distance) == (None, None)


def test_a_doubt_about_a_column_outside_the_question_asks_for_nothing(state):
    ctx, ws = state
    mapped(ctx, ws)
    cited = _suspect(ws, "Pay")
    assert cited not in {r.anomaly_id for r in derived.sensitivity_requests(ws)}


def test_a_doubt_a_recipe_step_answered_asks_for_no_fork(state):
    ctx, ws = state
    mapped(ctx, ws)
    cited = _suspect(ws, "JobSat")
    assert cited in {r.anomaly_id for r in derived.sensitivity_requests(ws)}  # positive control
    step = {"kind": "set_missing_codes", "column": "JobSat", "cites": cited, "codes": ["-99"]}
    put(ws, "cleaning_recipe", {"steps": [step]})
    assert cited not in {r.anomaly_id for r in derived.sensitivity_requests(ws)}


def test_an_empty_cell_lost_to_rounding_still_asks_for_a_fork_when_no_count_is_stored(state):
    ctx, ws = state
    mapped(ctx, ws)
    put(ws, "pair_complete", None)

    def with_missing(n_missing: int) -> None:
        card = copy.deepcopy(ws.get("data_card"))
        for v in card["variables"]:
            if v["name"] == "JobSat":
                v["summary"]["n_missing"] = n_missing
        put(ws, "data_card", card)

    profile = copy.deepcopy(ws.get("profile"))
    profile["primary"]["columns"]["JobSat"]["completeness"] = {"value": 1.0}
    put(ws, "profile", profile)
    with_missing(1)
    assert "JobSat" in _empty_requests(ws)
    with_missing(0)
    assert "JobSat" not in _empty_requests(ws)  # positive control


def _empty_requests(ws) -> set[str]:
    return {r.column for r in derived.sensitivity_requests(ws) if r.kind == "missing_not_at_random"}


def _primary_with(column, every, value) -> bytes:
    """The primary table with ``value`` in every ``every``-th row of ``column``."""
    frame = pair.primary_frame()
    frame.loc[frame.index % every == 0, column] = value
    return frame.to_csv(index=False).encode("utf-8")


def _with_covariate(ctx, ws, column):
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
            {"label": "control", "kind": "covariate", "columns": [column], "coverage": "exact"},
        ],
    )
    derived.refresh_split(ctx, ws)


def test_a_question_column_with_blank_answers_has_a_request_and_a_routed_one_has_none(state):
    ctx, ws = state
    mapped(ctx, ws)
    # the file leaves JobSat empty on 35 rows of every kind, and RemoteWork on the 120 rows that
    # are not employed, where no row has a value of it
    kinds = {
        f["columns"][0]: f["counts"] for f in ws.get("findings") if f["check_id"] == "blank_kinds"
    }
    assert kinds["RemoteWork"]["n_not_asked"] == kinds["RemoteWork"]["n_missing"] == 120
    assert kinds["JobSat"]["n_left_blank"] == 35
    assert _empty_requests(ws) == {"JobSat"}


def test_a_value_the_recipe_cut_has_a_request_though_the_file_held_it(state):
    ctx, ws = state
    _with_covariate(ctx, ws, "Pay")
    assert "Pay" not in _empty_requests(ws)  # positive control: the file holds every value of Pay
    assert one_check(ctx, ws, **_failing_range(ws, "book", "codebook"))["ok"]
    confirmed(ctx, ws, "book")
    assert _cut(ctx, ws, "check:book", "book")["ok"]
    assert "Pay" in _empty_requests(ws)


def test_a_word_kept_as_an_answer_is_not_an_empty_cell(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_primary_with("Education", 40, "None"))
    _with_covariate(ctx, ws, "Education")
    assert "Education" in _empty_requests(ws)  # positive control: the word was read as missing
    word = next(a for a in ws.get("anomalies") if a["kind"] == "token_as_missing")
    with as_researcher():
        kept = call(
            ctx,
            ws,
            "write_recipe_step",
            kind="keep_word_as_level",
            column="Education",
            cites=word["id"],
            codes=["None"],
        )
    assert kept["ok"]
    assert "Education" not in _empty_requests(ws)


def test_record_requirement_writes_what_a_cut_on_a_question_column_needs(state):
    ctx, ws = state
    mapped(ctx, ws)
    book = {
        "kind": "levels",
        "columns": ["JobSat"],
        "params": {"allowed": held_values(ws, "JobSat")[1:]},
        "id": "book",
        "source_mark": "codebook",
        "quote": stated(ws, *held_values(ws, "JobSat")[1:]),
    }
    assert one_check(ctx, ws, **book)["ok"]
    confirmed(ctx, ws, "book")
    assert "record_requirement" in _cut(ctx, ws, "check:book", "book", "JobSat")["error"]
    assert not ws.get("plan_requirements")
    assert _require(ctx, ws, "check:book", column="JobSat")["ok"]
    assert [(p["column"], p["what"], p["anomaly_id"]) for p in ws.get("plan_requirements")] == [
        ("JobSat", "set_invalid_missing on JobSat", "check:book")
    ]


def test_only_the_researcher_gives_a_rule_the_authority_to_cut(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "guess", "model"))["ok"]
    assert call(ctx, ws, "confirm_rule", check_id="guess")["confirmed"] is False
    assert "error" in _cut(ctx, ws, "check:guess", "guess")
    with as_researcher():
        assert call(ctx, ws, "confirm_rule", check_id="guess")["confirmed"] is True
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:guess")["kind"] == "validity"
    assert not _rule_findings(ws)
    assert _cut(ctx, ws, "check:guess", "guess")["ok"]


def _cast(ctx, ws, column, cites, kind):
    return call(ctx, ws, "write_recipe_step", kind="cast", column=column, cites=cites, type=kind)


def _format_doubt(ws, column) -> str:
    """The id of an anomaly about how a column is written, which a cast may answer."""
    cites = f"format:{column}"
    doubt = {"id": cites, "kind": "text_variants", "columns": [column], "source": "code"}
    put_anomalies(ws, [doubt])
    return cites


def test_a_cast_that_would_empty_cells_is_refused_and_a_lossless_one_is_kept(state):
    ctx, ws = state
    assert (
        "cannot parse"
        in _cast(ctx, ws, "RemoteWork", _format_doubt(ws, "RemoteWork"), "float")["error"]
    )
    assert _cast(ctx, ws, "Pay", _format_doubt(ws, "Pay"), "float")["ok"]


def test_a_date_cast_of_a_numeric_column_is_refused(state):
    ctx, ws = state
    assert "holds numbers" in _cast(ctx, ws, "Pay", _format_doubt(ws, "Pay"), "datetime")["error"]
    assert derived.recipe_steps(ws) == []


def test_a_cut_by_a_rule_sent_again_stays_in_the_recipe(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    assert "already in the recipe" in _cut(ctx, ws, "check:book", "book")["error"]
    assert len(derived.recipe_steps(ws)) == 1


def _filled_pay(ctx, ws) -> int:
    answer = tables.ask_one(ctx, ws, PRIMARY, "complete", derived.recipe_of(ws), groups=[["Pay"]])
    return answer["complete"][0]


def _confirmed_cut(ctx, ws, name="book"):
    """A confirmed rule on Pay that its largest values fail, and the step that cuts them."""
    assert one_check(ctx, ws, **_failing_range(ws, name, "codebook"))["ok"]
    confirmed(ctx, ws, name)
    assert _cut(ctx, ws, f"check:{name}", name)["ok"]


def test_a_step_leaves_the_recipe_when_the_check_it_cuts_by_is_replaced(state):
    ctx, ws = state
    empty = _hash(ws)
    _confirmed_cut(ctx, ws)
    assert _hash(ws) != empty
    wide = _range(_pay(ws)["max"] + 1, "wide", "model")
    assert "researcher owns" in call(ctx, ws, "replace_check", replaces="book", check=wide)["error"]
    assert len(derived.recipe_steps(ws)) == 1 and _hash(ws) != empty
    with as_researcher():
        replaced = call(ctx, ws, "replace_check", replaces="book", check=wide)
    assert replaced["ok"] and "withdrawn" in replaced
    assert ws.get("cleaning_recipe")["steps"] == [] and _hash(ws) == empty


def test_a_replaced_check_does_not_shadow_a_new_check_that_takes_its_name(state):
    ctx, ws = state
    summary = _pay(ws)
    first = {**_range(summary["median"] - 1, None), "quote": stated(ws, summary["median"] - 1)}
    assert one_check(ctx, ws, **first)["ok"]  # range:Pay, a wrong rule
    right = {**_range(summary["max"] + 1, None), "quote": stated(ws, summary["max"] + 1)}
    with as_researcher():
        assert call(ctx, ws, "replace_check", replaces="range:Pay", check=right)["ok"]
    top = summary["max"] - 1
    again = {**_range(top, None), "quote": stated(ws, top)}
    assert one_check(ctx, ws, **again)["ok"]  # a new range:Pay
    confirmed(ctx, ws, "range:Pay")
    failing = ws.get("data_checks")["runs"]["range:Pay"]["failing"]
    before = _filled_pay(ctx, ws)
    assert _cut(ctx, ws, "check:range:Pay", "range:Pay")["ok"]
    assert _filled_pay(ctx, ws) == before - failing


def test_a_step_leaves_the_recipe_when_the_dictionary_rule_it_cuts_by_changes(state):
    ctx, ws = state
    top = _pay(ws)["max"] - 1
    assert one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=stated(ws, top))[
        "ok"
    ]
    confirmed(ctx, ws, "range:Pay")
    empty = _hash(ws)
    assert _cut(ctx, ws, "check:range:Pay", "range:Pay")["ok"]
    lower = top - 1
    narrower = {"max": lower, "rule_source": "codebook", "quote": stated(ws, lower)}
    assert "researcher owns" in one_row(ctx, ws, column="Pay", **narrower)["error"]
    assert len(derived.recipe_steps(ws)) == 1
    with as_researcher():
        assert one_row(ctx, ws, column="Pay", **narrower)["ok"]
    assert ws.get("cleaning_recipe")["steps"] == [] and _hash(ws) == empty
    # the new rule is a proposal again: its values stay until the researcher confirms it
    kind = next(a for a in ws.get("anomalies") if a["id"] == "check:range:Pay")["kind"]
    assert kind == "unconfirmed_rule"


def test_a_step_leaves_the_recipe_when_its_rule_loses_the_researcher(state):
    ctx, ws = state
    top = _pay(ws)["max"] - 1
    assert one_row(ctx, ws, column="Pay", max=top, rule_source="codebook", quote=stated(ws, top))[
        "ok"
    ]
    confirmed(ctx, ws, "range:Pay")
    assert _cut(ctx, ws, "check:range:Pay", "range:Pay")["ok"]
    refused = one_row(ctx, ws, column="Pay", max=top, rule_source="model")
    assert "researcher owns" in refused["error"]
    assert len(derived.recipe_steps(ws)) == 1
    with as_researcher():
        assert one_row(ctx, ws, column="Pay", max=top, rule_source="model")["ok"]
    assert ws.get("cleaning_recipe")["steps"] == []


def test_a_failing_codebook_rule_is_replaced_only_by_the_researcher(state):
    ctx, ws = state
    _with_covariate(ctx, ws, "Pay")
    book = _failing_range(ws, "book", "codebook")
    assert one_check(ctx, ws, **book)["ok"]

    def asked():
        return [r.kind for r in derived.sensitivity_requests(ws)]

    assert "unconfirmed_rule" in asked()
    wide = _range(_pay(ws)["max"] + 1, "wide", "model")
    assert "researcher owns" in call(ctx, ws, "replace_check", replaces="book", check=wide)["error"]
    assert "unconfirmed_rule" in asked()
    assert any(a["id"] == "check:book" for a in ws.get("anomalies"))
    with as_researcher():
        assert call(ctx, ws, "replace_check", replaces="book", check=wide)["ok"]
    assert "unconfirmed_rule" not in asked()


def test_a_rule_the_model_proposed_is_still_replaced_by_the_model(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "mine", "model"))["ok"]
    wide = _range(_pay(ws)["max"] + 1, "wide", "model")
    assert call(ctx, ws, "replace_check", replaces="mine", check=wide)["ok"]


def test_a_cut_suspect_code_leaves_the_recipe_when_no_confirmed_rule_rules_it_out(state):
    ctx, ws = state
    cited = _suspect(ws, "Pay")
    top = _pay(ws)["max"] - 1
    held = str(int(_pay(ws)["max"]))  # as the file spells it, so the step changes cells
    put_anomalies(
        ws,
        [
            {
                **next(a for a in ws.get("anomalies") if a["id"] == cited),
                "value": held,
            }
        ],
    )
    assert one_check(ctx, ws, **_failing_range(ws, "book", "codebook"))["ok"]
    confirmed(ctx, ws, "book")
    code = {"kind": "set_missing_codes", "column": "Pay", "codes": [held]}
    assert call(ctx, ws, "write_recipe_step", cites=cited, **code)["ok"]
    wide = _range(top + 10, "wide", "model")
    with as_researcher():
        assert call(ctx, ws, "replace_check", replaces="book", check=wide)["ok"]
    assert ws.get("cleaning_recipe")["steps"] == []


_BOOK_CUT = {
    "kind": "set_invalid_missing",
    "column": "Pay",
    "cites": "check:book",
    "check_id": "book",
}


def test_a_step_whose_anomaly_is_gone_leaves_the_recipe_when_withdrawn(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    put(ws, "anomalies", [a for a in ws.get("anomalies") if a["id"] != "check:book"])
    assert "withdraw it" in (items.check_cleaning_recipe(ws).reason or "")
    found = call(ctx, ws, "write_recipe_step", **_BOOK_CUT, withdraw=True)
    assert found.get("ok") and "withdrawn" in found
    assert ws.get("cleaning_recipe")["steps"] == []


def test_a_cut_that_still_stands_on_its_rule_cannot_be_withdrawn(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    found = call(ctx, ws, "write_recipe_step", **_BOOK_CUT, withdraw=True)
    assert "the rule it cuts by is corrected" in found["error"]
    assert len(derived.recipe_steps(ws)) == 1


def _disorder_state(tmp_path):
    frame = pd.DataFrame({"disorder": ["None"] * 400 + ["Insomnia"] * 350 + ["Apnea"] * 250})
    return prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())


_KEEP_NONE = {
    "kind": "keep_word_as_level",
    "column": "disorder",
    "cites": "token_as_missing:None",
}


def test_a_kept_word_cannot_be_withdrawn_by_changing_its_spelling(tmp_path):
    ctx, ws = _disorder_state(tmp_path)
    with as_researcher():
        assert call(ctx, ws, "write_recipe_step", **_KEEP_NONE, codes=["None"])["ok"]
    found = call(ctx, ws, "write_recipe_step", **_KEEP_NONE, codes=["None "], withdraw=True)
    assert "this step stands" in found["error"]
    assert len(derived.recipe_steps(ws)) == 1


def _guarded(ws, **step):
    with bound_workspace(ws):
        return withdraw_guard(WRITE_RECIPE_STEP, step)


def test_a_withdrawal_code_refuses_is_refused_before_the_researcher_is_asked(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    assert "the rule it cuts by is corrected" in _guarded(ws, **_BOOK_CUT, withdraw=True)
    absent = {**_BOOK_CUT, "check_id": "another"}
    assert "not in the recipe" in _guarded(ws, **absent, withdraw=True)


def test_the_withdrawal_guard_lets_through_what_may_be_withdrawn_and_any_other_call(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    assert _guarded(ws, **_BOOK_CUT, withdraw=False) is None
    with bound_workspace(ws):
        assert withdraw_guard(MAP_QUESTION, {**_BOOK_CUT, "withdraw": True}) is None
    recipe = ws.get("cleaning_recipe")
    put(ws, "cleaning_recipe", {**recipe, "rules": {"book": {"params": {"max": 0}}}})
    assert _guarded(ws, **_BOOK_CUT, withdraw=True) is None  # its rule changed


def test_a_cut_whose_rule_changed_can_be_withdrawn(state):
    ctx, ws = state
    _confirmed_cut(ctx, ws)
    recipe = ws.get("cleaning_recipe")
    put(ws, "cleaning_recipe", {**recipe, "rules": {"book": {"params": {"max": 0}}}})
    assert derived.stale_steps(ws)  # positive control: the rule it was written on is not this one
    assert call(ctx, ws, "write_recipe_step", **_BOOK_CUT, withdraw=True).get("ok")
    assert ws.get("cleaning_recipe")["steps"] == []


def test_the_cut_share_counts_every_step_on_the_column(state):
    ctx, ws = state
    pay = pd.to_numeric(tables.read_table(ctx, PRIMARY)["Pay"], errors="coerce").dropna()
    low, high = float(pay.quantile(0.17)), float(pay.quantile(0.83))
    for name, params in (("floor", {"min": low}), ("cap", {"max": high})):
        rule = {"kind": "range", "columns": ["Pay"], "params": params, "id": name}
        assert one_check(ctx, ws, **rule, source_mark="codebook", quote=stated(ws, low, high))["ok"]
        confirmed(ctx, ws, name)
    assert _cut(ctx, ws, "check:floor", "floor")["ok"]
    second = _cut(ctx, ws, "check:cap", "cap")
    assert "numeric column" in second["error"]
    assert len(ws.get("cleaning_recipe")["steps"]) == 1


def test_a_plan_requirement_leaves_with_the_anomaly_it_answers(state):
    ctx, ws = state
    mapped(ctx, ws)
    held = held_values(ws, "JobSat")
    book = {"kind": "levels", "columns": ["JobSat"], "params": {"allowed": held[1:]}, "id": "book"}
    assert one_check(ctx, ws, **book, source_mark="codebook", quote=stated(ws, *held[1:]))["ok"]
    confirmed(ctx, ws, "book")
    assert _require(ctx, ws, "check:book", column="JobSat")["ok"]
    every = {**book, "params": {"allowed": held}, "id": "every", "source_mark": "model"}
    with as_researcher():
        assert call(ctx, ws, "replace_check", replaces="book", check=every)["ok"]
    assert ws.get("plan_requirements") == []


def test_the_question_of_a_dictionary_rule_shows_every_rule_its_yes_confirms(state):
    from logos_engine.harness import bound_workspace

    from logos_dataset.tools.cleaning import ConfirmRuleArgs, _describe_confirm_rule

    ctx, ws = state
    held = held_values(ws, "JobSat")
    assert one_row(ctx, ws, column="JobSat", min=1, max=10, levels=held, rule_source="model")["ok"]
    with bound_workspace(ws):
        asked = _describe_confirm_rule(ConfirmRuleArgs(check_id="range:JobSat"))
    assert "valid from 1" in asked and "only these values" in asked


def test_a_hidden_count_of_a_check_cannot_be_read_back_from_the_others():
    from logos_dataset.tools.cleaning import shown_run

    run = {"rows_checked": 600, "failing": 7, "below": 2, "above": 5, "status": "fail"}
    assert shown_run(run, 5) == {**run, "below": None, "above": None}
    # positive control: with no hidden count every count shows
    wide = {**run, "failing": 12, "below": 6, "above": 6}
    assert shown_run(wide, 5) == wide


def test_a_count_of_rows_that_leaves_few_rows_is_said_in_words():
    from logos_dataset.derived import _held

    assert _held(498, 500, 5) == "almost all of the 500 rows checked"
    assert _held(3, 500, 5) == "some of the 500 rows checked"
    assert _held(200, 500, 5) == "200 of the 500 rows checked"  # positive control


def test_a_refusal_states_no_share_of_a_small_cut(tmp_path):
    from logos_dataset.tools.cleaning import _share_refusal
    from tests.support import prepared

    _, ws = prepared(tmp_path)
    column = next(r["column"] for r in ws.get("dictionary") if r.get("type") != "numeric")
    refused = _share_refusal(ws, column, "this step", 2, 30)
    assert refused is not None and "%" not in refused.split("more than the")[0]
    wide = _share_refusal(ws, column, "this step", 15, 30)
    assert wide is not None and "50%" in wide  # positive control


def test_a_word_nobody_answered_gets_no_plan_requirement_and_an_answered_one_gets_its_own_reason(
    tmp_path,
):
    frame = pair.primary_frame().copy()
    words = frame.Employment.astype(object).copy()
    words.iloc[:40] = "NA"
    frame["Employment"] = words
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode(), fresh=True)
    mapped(ctx, ws)
    word = {"column": "Employment", "cites": "token_as_missing:NA"}
    refused = call(ctx, ws, "record_requirement", **word)  # code settled the word; nobody asked
    assert "answer_word" in refused["error"] and not ws.get("plan_requirements")
    anomaly = next(a for a in ws.get("anomalies") if a["id"] == word["cites"])
    put_anomalies(ws, [{**anomaly, "open_columns": ["Employment"]}])
    assert "answer_word" in call(ctx, ws, "record_requirement", **word)["error"]
    with as_researcher():
        assert call(ctx, ws, "answer_word", word="NA", answer="missing")["confirmed"] is True
    assert call(ctx, ws, "record_requirement", **word)["ok"]
    (kept,) = ws.get("plan_requirements")
    assert kept["what"] == "set_missing_codes on Employment"
    assert "researcher confirmed" not in kept["reason"]
