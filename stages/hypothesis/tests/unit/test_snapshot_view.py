"""What a model reads of the dataset snapshot: what each column is and what the question asks,
never a statistic of a column."""

from __future__ import annotations

import json
from typing import Any

import pytest
from logos_contract.handoff_dataset import LEAKAGE_FLAG

from logos_hypothesis import snapshot_view
from logos_hypothesis.engine import build_harness

#: Numbers planted where the snapshot keeps statistics of a column.
RANGE_MAX = "4217.5"
FINDING_SHARE = "0.6183"
PAIR_EVENTS = "37 events"
ORDER_TEXT = "usually lower than"


def _snapshot() -> dict[str, Any]:
    return {
        "id": "snap",
        "version": 1,
        "dictionary": [
            {
                "column": "pay",
                "type": "number",
                "role": "outcome",
                "meaning": "yearly pay in dollars",
                "min": 0.0,
                "max": float(RANGE_MAX),
                "unique": 812,
            },
            {"column": "remote", "type": "category", "role": "exposure"},
        ],
        "question_map": [
            {
                "kind": "outcome",
                "column": "pay",
                "requirement": "yearly pay",
                "coverage": "direct",
                "defined_outcome": True,
                "note": f"max {RANGE_MAX}",
            },
            {"kind": "exposure", "column": None, "requirement": "tenure", "coverage": "gap"},
        ],
        "table_limits": ["One cross-section: no order in time."],
        "findings": [
            {
                "check_id": "floor_ceiling",
                "columns": ["pay"],
                "statistic": {"name": "share", "value": float(FINDING_SHARE)},
            },
            {"check_id": "order_candidate", "columns": ["remote", "pay"], "note": ORDER_TEXT},
        ],
        "pair_fitness": [
            {"exposure": "remote", "sample_strength": {"reason": PAIR_EVENTS, "status": "limited"}}
        ],
        "data_checks": [{"kind": LEAKAGE_FLAG, "columns": ["bonus"]}],
    }


@pytest.mark.parametrize("planted", [RANGE_MAX, FINDING_SHARE, PAIR_EVENTS, ORDER_TEXT])
def test_a_statistic_in_the_snapshot_does_not_reach_the_view(planted):
    snapshot = _snapshot()
    assert planted in json.dumps(snapshot)  # positive control: the matcher finds it when present
    assert planted not in json.dumps(snapshot_view.agent_view(None, snapshot))


def test_the_view_says_what_each_column_is_and_what_the_question_asks():
    view = snapshot_view.agent_view(None, _snapshot())
    assert view["dictionary"][0] == {
        "column": "pay",
        "type": "number",
        "role": "outcome",
        "meaning": "yearly pay in dollars",
        "time_status": "unknown",
    }
    assert view["question_map"][0] == {
        "kind": "outcome",
        "column": "pay",
        "requirement": "yearly pay",
        "coverage": "direct",
        "defined_outcome": True,
    }
    assert view["question_map"][1] == {
        "kind": "exposure",
        "requirement": "tenure",
        "coverage": "gap",
    }
    assert view["table_limits"] == ["One cross-section: no order in time."]


def test_the_engine_shows_a_model_the_view_and_not_the_stored_snapshot():
    assert build_harness().agent_views["snapshot"] is snapshot_view.agent_view


def test_a_guard_still_reads_what_the_view_leaves_out():
    snapshot = _snapshot()
    assert snapshot_view.leaking(snapshot) == {"bonus"}
    assert snapshot_view.dictionary(snapshot)["pay"]["unique"] == 812
    copy = {"findings": [{"check_id": "near_copy", "columns": ["followup", "pay"]}]}
    assert snapshot_view.near_copies(copy, ["pay"]) == {"followup": "pay"}
