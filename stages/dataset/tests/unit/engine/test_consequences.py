"""The consequences of the findings that matter most, phrased for the question: code keeps a
sentence only when it names a finding it was given and holds no number."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from logos_dataset import consequences, impact
from logos_dataset.workspace import put
from tests.support import meanings, prepared

IDS = {"screen:leakage:YearsCode", "screen:cluster_icc:Team"}
GOOD = {
    "finding": "screen:leakage:YearsCode",
    "text": "Using this column may just repeat the outcome.",
}


def test_a_sentence_for_a_given_finding_without_a_number_is_kept():
    assert consequences.problems(IDS, GOOD) == []


def test_each_way_to_say_more_than_the_table_is_refused():
    assert consequences.problems(IDS, {**GOOD, "finding": "screen:other"})
    assert consequences.problems(IDS, {**GOOD, "text": "It holds in 40 rows."})
    assert consequences.problems(IDS, {**GOOD, "text": "It may repeat the outcome"})
    assert consequences.problems(IDS, {**GOOD, "text": "x" * 300 + "."})
    assert consequences.problems(IDS, {**GOOD, "text": "It may... repeat the outcome."})
    assert consequences.problems(IDS, "text")


def _finding(check_id: str, column: str) -> dict[str, Any]:
    return {
        "id": f"screen:{check_id}:{column}",
        "check_id": check_id,
        "category": "conformance",
        "columns": [column],
        "text": f"A sentence about {column}.",
    }


def test_the_card_prints_the_phrased_sentence_and_the_table_line_when_there_is_none():
    found = [_finding("leakage", "YearsCode"), _finding("cluster_icc", "Team")]
    points = impact.key_points(found, ["YearsCode"], 5, {"screen:leakage:YearsCode": "Phrased."})
    by_id = {p["finding"]: p["consequence"] for p in points}
    assert by_id["screen:leakage:YearsCode"] == "Phrased."
    assert by_id["screen:cluster_icc:Team"] == impact.CONSEQUENCES["cluster_icc"]


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(ws, "findings", [_finding("leakage", "YearsCode")])
    put(ws, "fitness", {"verdict": "usable"})
    return ctx, ws


def test_the_sentences_are_written_once_for_the_same_points_and_dropped_when_they_fail(
    state, monkeypatch
):
    ctx, ws = state
    ctx.settings = ctx.settings.model_copy(update={"phrase_consequences": True})
    answers = [{"finding": "screen:leakage:YearsCode", "text": "It may repeat the outcome."}]
    calls = []

    def run_call_blocking(ctx: Any, spec: Any, **kwargs: Any):
        calls.append(1)
        output, problems = kwargs["finish"].validate(
            {"consequences": answers}, SimpleNamespace(final=True)
        )
        assert problems == []
        return SimpleNamespace(output=output)

    monkeypatch.setattr(consequences, "call_blocking", run_call_blocking)
    monkeypatch.setattr(consequences, "nonce_for", lambda ctx, label: "n")
    ws_question = (ws.get("intent") or {}).get("objective")
    assert ws_question  # the run has its own question
    consequences.phrase(ctx, ws)
    stored = ws.get(consequences.NOTES)
    assert stored["notes"] == {"screen:leakage:YearsCode": "It may repeat the outcome."}
    consequences.phrase(ctx, ws)
    assert len(calls) == 1  # the same points: nothing is written again
    put(ws, "findings", [_finding("leakage", "YearsCode"), _finding("cluster_icc", "Team")])
    answers[:] = [{"finding": "screen:cluster_icc:Team", "text": "It has 3 numbers."}]
    consequences.phrase(ctx, ws)
    assert len(calls) == 2 and ws.get(consequences.NOTES)["notes"] == {}  # fails: table's lines


def test_nothing_is_written_with_the_setting_off_or_before_the_verdict(state):
    ctx, ws = state
    on = SimpleNamespace(settings=SimpleNamespace(phrase_consequences=True))
    assert consequences.due(on, ws) is True
    off = SimpleNamespace(settings=SimpleNamespace(phrase_consequences=False))
    assert consequences.due(off, ws) is False
    put(ws, "fitness", None)
    assert consequences.due(on, ws) is False


def test_the_sentences_are_written_by_the_hand_off_step_not_by_the_settle_before_each_tool():
    from logos_dataset import engine, plain

    assert engine.harness_spec().before_handoff is consequences.phrase
    assert plain.CALL.timeout_s <= 10  # a rewrite that is slow leaves the words of code
