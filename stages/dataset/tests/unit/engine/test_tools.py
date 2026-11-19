"""The tools and guards: every refusal leaves the workspace as it was and names what to fix."""

from __future__ import annotations

import pytest
from logos_contract.actions import Level
from logos_contract.artifacts import SignalKind
from logos_engine.harness import bound_workspace, open_signals

from logos_dataset import derived
from logos_dataset.tools.fitness import fitness_tools
from logos_dataset.workspace import dictionary_of, put
from tests.support import (
    as_researcher,
    asks,
    call,
    confirmed,
    mapped,
    meanings,
    one_check,
    one_row,
    prepared,
    stated,
    with_codebook,
)


@pytest.fixture
def state(tmp_path):
    return prepared(tmp_path)


def refused(result, fragment: str) -> None:
    assert "error" in result and fragment in result["error"], result


def row(ws, column: str) -> dict:
    return next(r for r in dictionary_of(ws) if r["column"] == column)


# -- dictionary ---------------------------------------------------------------------------------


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


def test_a_confirmation_without_the_researchers_answer_stays_a_proposal(state):
    ctx, ws = state
    args = {"measurement": "instrument", "design": "panel", "sampling": "census", "source": "model"}
    call(ctx, ws, "set_source_attributes", **args)
    result = call(ctx, ws, "confirm_source_attributes")
    stored = ws.get("source_attributes")
    assert result["confirmed"] is False and stored["confirmed"] is False
    assert set(stored["source_marks"].values()) == {"model"}


# -- checks and recipe --------------------------------------------------------------------------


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


# -- joins --------------------------------------------------------------------------------------


# -- harmonisation ------------------------------------------------------------------------------


# -- fitness ------------------------------------------------------------------------------------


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


def _pay_summary(ws) -> dict:
    return next(v for v in ws.get("data_card")["variables"] if v["name"] == "Pay")["summary"]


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


def _accept_with_verdict(ctx, ws, *, min_cell: int | None = None):
    if min_cell is not None:
        put(ws, "limits", {**ws.get("limits"), "min_cell": min_cell})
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
    kind = _accept_with_verdict(ctx, ws, min_cell=10**9)
    assert kind.value == "not_fit"
    (found,) = open_signals(ws)
    assert found.kind is SignalKind.dataset_fitness and found.stage == "dataset"
    assert found.refs.object == "fitness" and found.refs.columns == ["JobSat"]
    assert found.detail
