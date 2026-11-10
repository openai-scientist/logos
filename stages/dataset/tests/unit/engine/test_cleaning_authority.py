"""Who may change a value: a rule with an authority behind it can cut one, a statistical suspicion
keeps it and asks for a sensitivity analysis, and a rule that only a model states is a finding."""

import pytest
from logos_contract.handoff_dataset import Finding

from logos_dataset import derived
from logos_dataset.handoff import build_snapshot
from logos_dataset.workspace import limits_of, put, put_anomalies, put_findings
from tests.support import as_researcher, call, held_values, mapped, one_check, prepared, stated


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


def test_a_doubt_about_a_column_outside_the_question_asks_for_nothing(state):
    ctx, ws = state
    mapped(ctx, ws)
    cited = _suspect(ws, "Pay")
    assert cited not in {r.anomaly_id for r in derived.sensitivity_requests(ws)}


def _completeness(ws, column, value):
    profile = dict(ws.get("profile"))
    columns = dict(profile["primary"]["columns"])
    columns[column] = {**columns[column], "completeness": {"value": value}}
    profile["primary"] = {**profile["primary"], "columns": columns}
    put(ws, "profile", profile)


def test_a_question_column_with_empty_cells_always_has_a_request(state):
    ctx, ws = state
    mapped(ctx, ws)
    _completeness(ws, "JobSat", 0.9)
    _completeness(ws, "RemoteWork", 1.0)
    requests = [r for r in derived.sensitivity_requests(ws) if r.kind == "missing_not_at_random"]
    assert [r.column for r in requests] == ["JobSat"]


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
