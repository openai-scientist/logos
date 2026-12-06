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
TIMING_REASON = "no column says which came first"
MDE = 0.4417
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
            {
                "exposure": "remote",
                "outcome": "pay",
                "timing": {"status": "unknown", "reason": TIMING_REASON},
                "sample_strength": {"reason": PAIR_EVENTS, "status": "limited"},
                "claim_ceiling": "association",
                "mde": MDE,
            }
        ],
        "data_checks": [{"kind": LEAKAGE_FLAG, "columns": ["bonus"]}],
    }


@pytest.mark.parametrize("planted", [RANGE_MAX, FINDING_SHARE, ORDER_TEXT, str(MDE)])
def test_a_statistic_in_the_snapshot_does_not_reach_the_view(planted):
    snapshot = _snapshot()
    assert planted in json.dumps(snapshot)  # positive control: the matcher finds it when present
    assert planted not in json.dumps(snapshot_view.agent_view(None, snapshot))


def test_the_view_holds_each_dimension_of_a_pair_its_ceiling_and_the_findings_without_numbers():
    view = snapshot_view.agent_view(None, _snapshot())
    assert view["pair_fitness"] == [
        {
            "exposure": "remote",
            "outcome": "pay",
            "claim_ceiling": "association",
            "timing": {"status": "unknown", "reason": TIMING_REASON},
            "sample_strength": {"status": "limited", "reason": PAIR_EVENTS},
        }
    ]
    # a finding shows which check found something on which columns, never its statistic or note
    assert view["findings"] == [
        {"check_id": "floor_ceiling", "columns": ["pay"]},
        {"check_id": "order_candidate", "columns": ["remote", "pay"]},
    ]


def test_an_open_snapshot_shows_scoped_timing_and_exploration_evidence():
    snapshot = _snapshot()
    snapshot["question_map"] = []
    snapshot["pair_fitness"][0]["exploratory_lead_id"] = "lead:pay:remote"
    snapshot["timeline"] = {
        "tiers": ["before", "concurrent", "after"],
        "measurement_timing": [
            {
                "reference": "remote",
                "asked": True,
                "columns": {
                    "pay": {"value": "after", "source": "researcher", "status": "confirmed"}
                },
                "answer_ref": "gate:42",
            }
        ],
    }
    snapshot["data_checks"] = [
        {
            "id": "no_bound:pay",
            "kind": "no_bound",
            "columns": ["pay"],
            "source_mark": "model",
            "reason": "The score scale is undocumented.",
        }
    ]
    view = snapshot_view.agent_view(None, snapshot)
    assert view["pair_fitness"][0]["exploratory_lead_id"] == "lead:pay:remote"
    assert view["measurement_timing"] == [
        {
            "reference": "remote",
            "asked": True,
            "columns": {"pay": {"value": "after", "source": "researcher", "status": "confirmed"}},
        }
    ]
    assert view["data_checks"] == snapshot["data_checks"]
    assert snapshot_view.feasibility(snapshot, "pay", "remote")[0] == snapshot_view.NOT_ANSWERABLE


def test_the_engine_shows_a_model_the_view_and_not_the_stored_snapshot():
    assert build_harness().agent_views["snapshot"] is snapshot_view.agent_view


def test_the_agent_reads_only_objects_that_have_a_view():
    spec = build_harness()
    assert spec.views_only
    assert {"question", "research_ledger", "cards", "brief"} <= set(spec.agent_views)


def test_the_dictionary_view_carries_the_measure_and_the_order_the_dataset_stage_coded():
    snapshot = _snapshot()
    snapshot["dictionary"].append(
        {
            "column": "age_band",
            "type": "string",
            "measure": "nominal",
            "semantic_type": "ordered_labels",
            "order_coding": {
                "status": "proposed",
                "labels": [
                    {"label": "old", "value": 3.0},
                    {"label": "new", "value": 1.0},
                    {"label": "mid", "value": 2.0},
                ],
                "range": {"min": 1.0, "max": 3.0},
            },
        }
    )
    row = next(r for r in snapshot_view.dictionary_rows(snapshot) if r["column"] == "age_band")
    assert (row["measure"], row["semantic_type"]) == ("nominal", "ordered_labels")
    assert row["order_coding"] == {"status": "proposed", "levels_in_order": ["new", "mid", "old"]}
