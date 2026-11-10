"""A model reads data rows only for public data on the platform, from the exploration part, never
an identifier, and a row it read must not be copied into a published file."""

from __future__ import annotations

import json

import pytest

from logos_dataset import sample
from logos_dataset.handoff import build_data_card, build_data_card_markdown, build_snapshot
from logos_dataset.items import check_disclosure
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.sample import _schema
from logos_dataset.workspace import put, sources_of
from tests.support import call, mapped, prepared


def _open(ws, licence="CC0-1.0", location="platform"):
    put(
        ws,
        "sources",
        [{**s, "licence": licence, "location": location} for s in sources_of(ws)],
    )


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _open(ws)
    return ctx, ws


def read(state, **args):
    ctx, ws = state
    return call(
        ctx, ws, "read_sample", **{"columns": ["Employment", "RemoteWork"], "rows": 5, **args}
    )


def test_the_description_holds_every_rule_word_for_word_and_the_columns_are_an_enum(state):
    held = next(t for t in dataset_tools() if t.tool.name == "read_sample")
    for rule in sample.RULES:
        assert f"- {rule.text}" in held.tool.description
    offered = _schema(state[1])["properties"]["columns"]["items"]["enum"]
    assert "Employment" in offered and "ResponseId" not in offered


def test_rows_come_from_the_exploration_part_and_are_remembered(state):
    _, ws = state
    result = read(state)
    assert result["check"] == "accepted" and len(result["rows"]) == 5
    assert set(result["rows"][0]) == {"Employment", "RemoteWork"}
    assert len(ws.get(sample.SHOWN)) == 5
    assert read(state)["rows"] == result["rows"]  # the draw is the seed's, not chance


def test_each_way_to_ask_for_more_than_the_rules_allow_is_refused_with_the_fix(state):
    ctx, ws = state
    refused = {
        "an identifier": read(state, columns=["ResponseId"]),
        "too many rows": read(state, rows=21),
        "no row": read(state, rows=0),
    }
    for label, result in refused.items():
        assert "error" in result and result["check"] and result["next"], label
    for licence, location in (
        ("proprietary", "platform"),
        (None, "platform"),
        ("CC0-1.0", "local"),
    ):
        _open(ws, licence, location)
        assert "error" in read(state), (licence, location)
    assert ws.get(sample.SHOWN) is None


def test_no_split_no_rows(tmp_path):
    ctx, ws = prepared(tmp_path)
    _open(ws)
    assert (
        "exploration part is not decided"
        in call(ctx, ws, "read_sample", columns=["Employment"], rows=3)["error"]
    )


def test_a_row_copied_into_a_published_file_is_found_and_the_real_files_are_clean(state):
    _, ws = state
    shown = read(state)["rows"]
    assert check_disclosure(ws).ok is True
    for text in (
        build_data_card_markdown(ws),
        json.dumps(build_data_card(ws), default=str),
        json.dumps(build_snapshot(ws).model_dump(mode="json")),
    ):
        assert sample.leaks(ws, text) == 0
    # positive control: the matcher finds the row when it is there, in each way a row is copied
    row = list(shown[0].values())
    for copy in (
        json.dumps(row),
        ",".join(map(str, row)),
        " | ".join(map(str, row)),
    ):
        assert sample.leaks(ws, f"a line of text\n{copy}\nnext") >= 1, copy
    card = ws.get("data_card")
    put(ws, "data_card", {**card, "gaps": [*card.get("gaps", []), ",".join(map(str, row))]})
    refused = check_disclosure(ws)
    assert refused.ok is False and "copied into a published file" in refused.reason
