"""An agent codes the ordered text labels of a column of the question as numbers; code keeps the
coding only when every label is coded once, the numbers rise and agree with the numbers of each
label, and the card and the snapshot show it as a proposal with its range."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from logos_dataset import handoff, kinds, orders
from logos_dataset.card import listed_levels, rare_levels
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.orders import _schema
from logos_dataset.workspace import put
from tests.support import call, meanings, pair, prepared

LABELS = ["Less than 1 year", "1", "2", "3", "More than 50 years"]
GOOD = [
    {"label": "Less than 1 year", "value": 0.5},
    {"label": "1", "value": 1},
    {"label": "2", "value": 2},
    {"label": "3", "value": 3},
    {"label": "More than 50 years", "value": 50},
]


@pytest.fixture
def state(tmp_path):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame["YearsCodePro"] = [LABELS[i % len(LABELS)] for i in range(len(frame))]
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    row = {"requirement": "experience", "kind": "exposure", "coverage": "exact"}
    put(ws, "question_map", [{**row, "column": "YearsCodePro"}])
    kinds.store(ctx, ws, {"YearsCodePro": "ordered_labels"})
    return ctx, ws


def encode(state, **args):
    ctx, ws = state
    return call(ctx, ws, "encode_order", **{"column": "YearsCodePro", "labels": GOOD, **args})


def test_the_description_holds_every_rule_and_the_column_is_an_enum(state):
    held = next(t for t in dataset_tools() if t.tool.name == "encode_order")
    for rule in orders.RULES:
        assert f"- {rule.text}" in held.tool.description
    assert _schema(state[1])["properties"]["column"]["enum"] == ["YearsCodePro"]


def test_a_coding_that_checks_is_kept_as_a_proposal_with_its_range_and_cut_offs(state):
    _, ws = state
    assert orders.check_order_encodings(ws).ok is False
    assert encode(state)["check"] == "accepted"
    assert orders.check_order_encodings(ws).ok is True
    kept = orders.encodings(ws)["YearsCodePro"]
    assert kept["status"] == "proposed"
    assert [x["bound"] for x in kept["labels"]] == ["below", None, None, None, "above"]
    row = next(r for r in handoff.build_snapshot(ws).dictionary if r["column"] == "YearsCodePro")
    assert row["order_coding"]["range"] == {"min": 0.5, "max": 50}
    assert row["semantic_type"] == "ordered_labels"
    (line,) = orders.lines(ws)
    assert "until the researcher confirms it" in line and "More than 50 years = 50" in line


def test_each_way_to_break_a_coding_comes_back_with_the_rule_and_the_fix(state):
    broken = {
        "a column that is not offered": {"column": "Employment"},
        "a label left out": {"labels": GOOD[:-1]},
        "a new label": {"labels": [*GOOD, {"label": "Ten", "value": 60}]},
        "numbers that fall": {"labels": [GOOD[0], GOOD[2], GOOD[1], *GOOD[3:]]},
        "a number against its label": {"labels": [*GOOD[:3], {"label": "3", "value": 4}, GOOD[4]]},
        "a less-than label above its number": {
            "labels": [{"label": "Less than 1 year", "value": 1.5}, *GOOD[1:]]
        },
        "a more-than label below its number": {
            "labels": [*GOOD[:4], {"label": "More than 50 years", "value": 40}]
        },
    }
    for label, args in broken.items():
        result = encode(state, **args)
        assert "error" in result and result["check"] and result["next"], label
    assert orders.encodings(state[1]) == {}


def test_a_column_named_another_kind_needs_no_coding(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    put(ws, "question_map", [{"column": "Employment", "kind": "exposure"}])
    check = orders.check_order_encodings(ws)
    assert check.ok and check.not_applicable


@pytest.mark.parametrize("rare", ["48", "More than 50 years"])
def test_a_label_too_rare_to_list_is_left_out_of_the_coding_and_said_so(tmp_path, rare):
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    common = [x for x in [*LABELS, "48"] if x != rare]
    frame["YearsCodePro"] = [common[i % len(common)] for i in range(len(frame))]
    frame.loc[0, "YearsCodePro"] = rare  # one row: below min_cell, so the card never names it
    ctx, ws = prepared(tmp_path, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    row = {"requirement": "experience", "kind": "exposure", "coverage": "exact"}
    put(ws, "question_map", [{**row, "column": "YearsCodePro"}])
    kinds.store(ctx, ws, {"YearsCodePro": "ordered_labels"})
    entry = next(v for v in ws.get("data_card")["variables"] if v["name"] == "YearsCodePro")
    hidden = rare_levels(entry)
    assert rare not in listed_levels(entry) and hidden >= 1
    numbers = {x["label"]: x["value"] for x in GOOD} | {"48": 48}
    listed = sorted(
        ({"label": x, "value": numbers[x]} for x in listed_levels(entry)), key=lambda x: x["value"]
    )
    # a model cannot code the rare label: it never sees it, and naming it is a new label
    named = [*listed, {"label": rare, "value": 49}]
    assert call(ctx, ws, "encode_order", column="YearsCodePro", labels=named)["check"] != "accepted"
    assert (
        call(ctx, ws, "encode_order", column="YearsCodePro", labels=listed)["check"] == "accepted"
    )
    assert orders.encodings(ws)["YearsCodePro"]["rare_levels"] == hidden
    (line,) = orders.lines(ws)
    assert f"{hidden} labels too rare to list are not coded" in line and "coded labels only" in line
    snap = next(r for r in handoff.build_snapshot(ws).dictionary if r["column"] == "YearsCodePro")
    assert snap["order_coding"]["rare_levels"] == hidden


def test_a_column_with_no_rare_label_says_nothing_of_rare_labels(state):
    encode(state)
    assert orders.encodings(state[1])["YearsCodePro"]["rare_levels"] == 0
    (line,) = orders.lines(state[1])
    assert "too rare" not in line


def test_a_label_with_a_comparison_sign_and_a_thousand_letter_can_be_coded():
    # two labels cut at one number, written with signs: the lower takes a number at or below it,
    # the upper one above it, so the pair can rise
    assert orders.agrees("<=50K", 50) and orders.agrees(">50K", 51)
    assert orders.bound("<=50K") == "below" and orders.bound(">50K") == "above"
    # the thousand letter may be read out
    assert orders.agrees("<=50K", 50000) and orders.agrees(">50K", 50001)
    assert orders.agrees("100K-150K", 125) and orders.agrees("100K-150K", 125000)
    # positive control: a number on the wrong side of the cut still disagrees, in either reading
    assert not orders.agrees("<=50K", 60000) and not orders.agrees("<=50", 60)
    assert not orders.agrees(">50K", 40) and not orders.agrees("100K-150K", 200)
    assert not orders.agrees("18-24 years", 30)
