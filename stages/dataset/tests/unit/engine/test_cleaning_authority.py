"""Who may change a value: a rule with an authority behind it can cut one, a statistical suspicion
keeps it and asks for a sensitivity analysis, and a rule that only a model states is a finding."""

import copy

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset import derived
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import limits_of, put, put_anomalies, put_findings
from tests.fixtures import pair
from tests.support import (
    as_researcher,
    call,
    held_values,
    mapped,
    meanings,
    one_check,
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
    replaced = call(ctx, ws, "replace_check", replaces="wrong", check=right)
    assert replaced["ok"] and ws.get("data_checks")["runs"]["right"]["failing"]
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


def test_the_same_rule_from_a_codebook_changes_the_value(state):
    """Positive control of the test above: only the source of the rule differs."""
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "book", "codebook"))["ok"]
    assert next(a for a in ws.get("anomalies") if a["id"] == "check:book")["kind"] == "validity"
    assert not _rule_findings(ws)
    before = _hash(ws)
    assert _cut(ctx, ws, "check:book", "book")["ok"]
    assert _hash(ws) != before


CODE_IDS = [
    "positivity",
    "cluster_icc",
    "floor_ceiling",
    "missing_model",
    "leakage",
    "near_copy",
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
    result = call(ctx, ws, "replace_check", replaces="first", check=named)
    assert "a check of code" in result["error"]
    assert "positivity" not in ws.get("data_checks")["runs"]
    assert "first" in ws.get("data_checks")["runs"]
    fresh = {**_range(high, "second"), "quote": stated(ws, high)}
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


def test_a_question_column_with_empty_cells_always_has_a_request(state):
    ctx, ws = state
    mapped(ctx, ws)
    # the file leaves cells of both columns empty
    assert _empty_requests(ws) == {"JobSat", "RemoteWork"}


def test_a_value_the_recipe_cut_has_a_request_though_the_file_held_it(state):
    ctx, ws = state
    _with_covariate(ctx, ws, "Pay")
    assert "Pay" not in _empty_requests(ws)  # positive control: the file holds every value of Pay
    assert one_check(ctx, ws, **_failing_range(ws, "book", "codebook"))["ok"]
    assert _cut(ctx, ws, "check:book", "book")["ok"]
    assert "Pay" in _empty_requests(ws)


def test_a_word_kept_as_an_answer_is_not_an_empty_cell(tmp_path):
    ctx, ws = prepared(tmp_path, primary=_primary_with("Education", 40, "None"))
    _with_covariate(ctx, ws, "Education")
    assert "Education" in _empty_requests(ws)  # positive control: the word was read as missing
    word = next(a for a in ws.get("anomalies") if a["kind"] == "token_as_missing")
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


def test_a_cast_that_would_empty_cells_is_refused_and_a_lossless_one_is_kept(state):
    ctx, ws = state
    levels = {
        "kind": "levels",
        "columns": ["RemoteWork"],
        "params": {"allowed": held_values(ws, "RemoteWork")[1:]},
        "id": "work",
        "source_mark": "model",
    }
    assert one_check(ctx, ws, **levels)["ok"]
    assert "cannot parse" in _cast(ctx, ws, "RemoteWork", "check:work", "float")["error"]
    assert one_check(ctx, ws, **_failing_range(ws, "guess", "model"))["ok"]
    assert _cast(ctx, ws, "Pay", "check:guess", "float")["ok"]
