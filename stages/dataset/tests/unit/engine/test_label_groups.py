"""The agent proposes groups for the many labels of a column; code keeps the table only when every
label is in one group and every group is large enough, and the card shows it as a proposal."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from logos_dataset import label_groups
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.label_groups import _schema
from logos_dataset.workspace import put
from tests.support import call, mapped, meanings, pair, prepared

LABELS = ["France", "Spain", "Italy", "Japan", "India", "China", "Peru", "Chile", "Brazil"]
GOOD = [
    {"name": "Europe", "labels": ["France", "Spain", "Italy"]},
    {"name": "Asia", "labels": ["Japan", "India", "China"]},
    {"name": "Latin America", "labels": ["Peru", "Chile", "Brazil"]},
]


@pytest.fixture
def state(tmp_path):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame["Country"] = [LABELS[i % len(LABELS)] for i in range(len(frame))]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    put(ws, "question_map", [{"column": "Country", "kind": "exposure"}])
    return ctx, ws


def group(state, **args):
    ctx, ws = state
    return call(ctx, ws, "group_labels", **{"column": "Country", "groups": GOOD, **args})


def test_the_description_holds_every_rule_word_for_word_and_the_column_is_an_enum(state):
    held = next(t for t in dataset_tools() if t.tool.name == "group_labels")
    for rule in label_groups.RULES:
        assert f"- {rule.text}" in held.tool.description
    assert _schema(state[1])["properties"]["column"]["enum"] == ["Country"]


def test_a_grouping_that_covers_every_label_once_is_kept_with_counts_code_made(state):
    _, ws = state
    assert label_groups.check_label_groups(ws).ok is False
    assert group(state)["check"] == "accepted"
    kept = label_groups.proposals(ws)["Country"]["groups"]
    assert [g["rows"] for g in kept] == [201, 201, 198]
    (line,) = label_groups.lines(label_groups.proposals(ws))
    assert "proposal, no column was made" in line
    assert label_groups.check_label_groups(ws).ok is True


def test_each_way_to_break_a_grouping_comes_back_with_the_rule_and_the_fix(state):
    broken = {
        "a column that is not offered": {"column": "Bonus"},
        "a label in no group": {"groups": GOOD[:2]},
        "a label in two groups": {
            "groups": [GOOD[0], {**GOOD[1], "labels": [*GOOD[1]["labels"], "Peru"]}, GOOD[2]]
        },
        "a new label": {"groups": [{**GOOD[0], "labels": [*GOOD[0]["labels"], "Mars"]}, *GOOD[1:]]},
        "one group only": {"groups": [{"name": "All", "labels": LABELS}]},
        "no merge": {"groups": [{"name": x, "labels": [x]} for x in LABELS]},
        "two groups of one name": {"groups": [GOOD[0], {**GOOD[1], "name": "Europe"}, GOOD[2]]},
    }
    for label, args in broken.items():
        result = group(state, **args)
        assert "error" in result and result["check"] and result["next"], label
    assert label_groups.proposals(state[1]) == {}


def test_a_group_below_the_floor_is_refused_with_the_group_named(state):
    _, ws = state
    put(ws, "limits", {**(ws.get("limits") or {}), "min_cell": 200})
    result = group(state)
    assert "these groups hold fewer than 200 rows" in result["error"]
    assert label_groups.proposals(ws) == {}


def test_a_column_with_few_labels_needs_no_proposal(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(ws, "question_map", [{"column": "Employment", "kind": "exposure"}])
    check = label_groups.check_label_groups(ws)
    assert check.ok and check.not_applicable


def test_the_card_carries_the_proposal_under_its_own_heading(tmp_path):
    from logos_dataset import handoff

    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    assert "Proposed groups of labels" not in handoff.build_data_card_markdown(ws)
    label_groups.record(ws, "Employment", GOOD, {"Europe": 7, "Asia": 7, "Latin America": 7})
    assert "Proposed groups of labels" in handoff.build_data_card_markdown(ws)
