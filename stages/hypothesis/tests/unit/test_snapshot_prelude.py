"""The first read of the dataset snapshot: a snapshot that states no split is a valid table (a small
one is explored blind and confirmed on every row), and only a snapshot that cannot be read stops the
run, with a plain message, before any model call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from logos_engine import StepError
from logos_engine.harness import Actor

from logos_hypothesis import exploration
from logos_hypothesis.engine import INVALID_PARAMS, SNAPSHOT_SCHEMA, _prelude_snapshot
from logos_hypothesis.settings import HypothesisSettings

SPLIT = {"kind": "none", "fractions": {"confirmation": 1.0}, "reason": "too few complete rows"}


class _Workspace:
    def __init__(self) -> None:
        self.objects: dict[str, object] = {}

    def get(self, name: str) -> object:
        return self.objects.get(name)

    def put(self, name: str, value: object, actor: Actor) -> None:
        self.objects[name] = value


def _ctx(tmp_path, *, body: dict | bytes) -> SimpleNamespace:
    path = tmp_path / "snapshot.json"
    path.write_bytes(body if isinstance(body, bytes) else json.dumps(body).encode())
    found = SimpleNamespace(path=path)
    return SimpleNamespace(input=lambda schema: found if schema == SNAPSHOT_SCHEMA else None)


def _snapshot(split: dict) -> dict:
    return {"id": "snap", "version": 1, "fitness": "fit", "split": split}


def test_a_snapshot_with_no_split_goes_on_and_is_stored(tmp_path):
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, body=_snapshot({})), ws)  # type: ignore[arg-type]
    assert ws.objects["snapshot"]["id"] == "snap"  # type: ignore[index]
    assert ws.objects["snapshot"]["split"] == {}  # type: ignore[index]


def test_a_snapshot_that_decided_no_split_goes_on_as_before(tmp_path):
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, body=_snapshot(SPLIT)), ws)  # type: ignore[arg-type]
    assert ws.objects["snapshot"]["split"]["kind"] == "none"  # type: ignore[index]


@pytest.mark.parametrize("body", [b"not json at all", json.dumps({"id": "snap"}).encode()])
def test_a_snapshot_that_cannot_be_read_still_stops_the_run(tmp_path, body):
    ws = _Workspace()
    with pytest.raises(StepError) as raised:
        _prelude_snapshot(_ctx(tmp_path, body=body), ws)  # type: ignore[arg-type]
    assert raised.value.code == INVALID_PARAMS
    assert "the dataset snapshot is not valid" in str(raised.value)
    assert ws.objects == {}


def test_the_scan_of_a_snapshot_with_no_split_says_no_exploration_rows_once(tmp_path):
    ctx = SimpleNamespace(settings=HypothesisSettings(), params={}, inputs=[])
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, body=_snapshot({})), ws)  # type: ignore[arg-type]
    exploration.exploration_scan(ctx, ws)  # type: ignore[arg-type]
    exploration.exploration_scan(ctx, ws)  # type: ignore[arg-type]
    (gap,) = exploration.scan_gaps(ws)  # type: ignore[arg-type]
    assert "no_exploration_rows" in gap and "no split" in gap
    assert exploration.EXPLORATION_SCANS not in ws.objects  # no row of the table was read


def test_a_decided_split_with_no_exploration_part_adds_no_gap(tmp_path):
    ctx = SimpleNamespace(settings=HypothesisSettings(), params={}, inputs=[])
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, body=_snapshot(SPLIT)), ws)  # type: ignore[arg-type]
    exploration.exploration_scan(ctx, ws)  # type: ignore[arg-type]
    assert exploration.scan_gaps(ws) == []  # type: ignore[arg-type]
