"""Small deterministic checks for the exploration tree's non-IO helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from logos_execution import explore, search, tree
from logos_execution.workspace import put
from tests.support import world


def test_explore_error_text_names_phase_line_message_and_missing_module():
    error = {
        "type": "ModuleNotFoundError",
        "phase": "analyze",
        "line": 7,
        "message": "missing package",
        "module": "pandas",
    }
    text = explore._error_text(error)
    assert "ModuleNotFoundError in the analyze phase at line 7" in text
    assert "module pandas is not in the sandbox image" in text
    assert "missing package" in text
    assert "fit hooks" in explore._error_text(error, scoring=True)


def test_explore_records_or_rejects_estimates_and_marks_failed_nodes():
    node = {}
    explore._record_estimate(
        node,
        {"value": 1.2, "ci_low": 0.2, "ci_high": 2.2, "n_used": 20, "metric": "slope"},
        None,
    )
    assert node["ok"] is True
    assert node["estimate"]["metric"] == "slope"
    assert node["p_raw"] > 0
    bad = {}
    explore._record_estimate(bad, {"value": 1.0}, 0.05)
    assert bad == {"ok": False, "error": "no usable estimate", "reason": None, "cause": None}
    failed = {"ok": True}
    explore._fail(failed, "broken", "runner")
    assert failed == {"ok": False, "error": "broken", "reason": "runner", "cause": None}


@pytest.mark.parametrize(
    ("ran", "expected_reason"),
    [
        ({"status": search.ERROR, "error": {"type": "ValueError", "phase": "fit"}}, None),
        ({"status": search.BUSY}, tree.NOT_COMPUTED + "sandbox_unavailable"),
        (
            {"status": search.NOT_COMPUTED, "reason": explore.NO_RUNNER_REASON},
            tree.NOT_COMPUTED + explore.NO_RUNNER_REASON,
        ),
        (
            {"status": search.NOT_COMPUTED, "reason": "too few", "missing": ["age"]},
            tree.NOT_COMPUTED + "too few",
        ),
    ],
)
def test_explore_job_statuses_become_node_errors_or_not_computed_reasons(ran, expected_reason):
    node = {}
    assert explore._job_failed(node, ran) is True
    assert node["ok"] is False
    assert node["reason"] == expected_reason
    if ran["status"] == search.ERROR:
        assert "ValueError" in node["error"]
    if ran["status"] == search.NOT_COMPUTED and ran.get("missing"):
        assert "no column age" in node["error"]


def test_explore_parsing_and_known_columns_are_concrete():
    fake_ws = SimpleNamespace(
        get=lambda key: {
            "snapshot": {
                "dictionary": [
                    {"column": "age", "meaning": "A" * 100},
                    {"column": "", "meaning": "ignored"},
                ]
            }
        }.get(key)
    )
    assert explore._parses("x = 1") is True
    assert explore._parses("if (") is False
    assert explore._columns_known(fake_ws) == {"age": "A" * explore._MAX_MEANING}


def test_explore_stop_and_no_runner_limits_are_written_once(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    explore.state_stop(ws, "The search stopped ({{ref:node}}) because ()")
    explore.state_stop(ws, "a second note")
    limits = tree.state(ws)["limits"]
    assert limits.count(explore.STOPPED + ": The search stopped because") == 1
    assert explore.NO_RUNNER_LIMIT not in limits
    explore._state_no_runner(ws)
    explore._state_no_runner(ws)
    assert tree.state(ws)["limits"].count(explore.NO_RUNNER_LIMIT) == 1


def test_explore_output_wrappers_route_by_round_state():
    calls = []

    def confirm(ctx, ws):
        calls.append("confirm")

    wrapped = explore.confirm_only(confirm)
    confirm_ws = {"row_mode": "confirm"}
    wrapped(None, confirm_ws)
    assert calls == ["confirm"]
    assert explore.gaps_for(lambda ws: "confirm")(confirm_ws) == "confirm"
    builder = explore.output_for(lambda ws: "confirm", lambda ws: "explore")
    assert builder(confirm_ws) == "confirm"


def test_explore_estimate_seed_is_stable_and_finding_choice_is_labelled(tmp_path):
    ctx, ws = world.prepared(world.build(tmp_path))
    put(
        ws,
        "finding_choice",
        {"proposal": {"reasons": "the result is exploratory", "next_step": "collect more rows"}},
    )
    labelled = explore._labelled("Results\nbody", ws)
    assert "Results" in labelled
    assert "exploratory" in labelled and "collect more rows" in labelled
    assert explore._seed("node-1") == explore._seed("node-1")
