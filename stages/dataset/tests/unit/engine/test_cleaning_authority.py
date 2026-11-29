"""Who may change a value: a rule with an authority behind it can cut one, a statistical suspicion
keeps it and asks for a sensitivity analysis, and a rule that only a model states is a finding."""

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset import derived
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import limits_of, put_anomalies, put_findings
from tests.support import (
    as_researcher,
    call,
    confirmed,
    mapped,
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


def test_a_rule_marked_file_cuts_nothing(state):
    ctx, ws = state
    assert one_check(ctx, ws, **_failing_range(ws, "said", "file"))["ok"]
    before = _hash(ws)
    assert "error" in _cut(ctx, ws, "check:said", "said")
    assert _hash(ws) == before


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


def test_a_hidden_count_of_a_check_cannot_be_read_back_from_the_others():
    from logos_dataset.tools.cleaning import shown_run

    run = {"rows_checked": 600, "failing": 7, "below": 2, "above": 5, "status": "fail"}
    assert shown_run(run, 5) == {**run, "below": None, "above": None}
    # positive control: with no hidden count every count shows
    wide = {**run, "failing": 12, "below": 6, "above": 6}
    assert shown_run(wide, 5) == wide


@pytest.mark.parametrize(
    ("bound", "source", "taken"),
    [
        ("min", "model", ["min"]),  # the lowest value the file holds is no rule
        ("max", "file", ["max"]),
        ("below_the_top", "model", []),  # control: a bound that rules a row out is a check
    ],
)
def test_a_bound_read_off_the_data_is_labelled_and_is_no_passed_check(state, bound, source, taken):
    ctx, ws = state
    mapped(ctx, ws)
    summary = _pay(ws)
    param = {"min": summary["min"], "max": summary["max"], "below_the_top": summary["max"] * 0.99}
    key = "min" if bound == "min" else "max"
    told = one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={key: param[bound]},
        source_mark=source,
        id="from_data",
    )
    stored = next(c for c in build_snapshot(ws).data_checks if c["id"] == "from_data")
    assert stored.get("bound_from_data", []) == taken
    [entry] = told["accepted"]
    assert told["ok"] and entry.get("bound_from_data", []) == taken
