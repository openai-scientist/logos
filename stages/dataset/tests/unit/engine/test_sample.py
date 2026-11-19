"""A model reads data rows only for public data on the platform, from the exploration part, never
an identifier, and a row it read must not be copied into a published file."""

from __future__ import annotations

import json

import pytest

from logos_dataset import sample
from logos_dataset.handoff import build_data_card, build_data_card_markdown, build_snapshot
from logos_dataset.items import check_disclosure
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


def test_rows_come_from_the_exploration_part_and_are_remembered(state):
    _, ws = state
    result = read(state)
    assert result["check"] == "accepted" and len(result["rows"]) == 5
    assert set(result["rows"][0]) == {"Employment", "RemoteWork"}
    assert len(ws.get(sample.SHOWN)) == 5
    assert read(state)["rows"] == result["rows"]  # the draw is the seed's, not chance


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
