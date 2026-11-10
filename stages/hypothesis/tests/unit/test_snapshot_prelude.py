"""The first read of the dataset snapshot: a snapshot whose dataset stage decided no split stops the
run with a plain message, before any model call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from logos_engine import StepError
from logos_engine.harness import Actor

from logos_hypothesis.engine import SNAPSHOT_SCHEMA, SNAPSHOT_WITHOUT_SPLIT, _prelude_snapshot

SPLIT = {"kind": "none", "fractions": {"confirmation": 1.0}, "reason": "too few complete rows"}


class _Workspace:
    def __init__(self) -> None:
        self.objects: dict[str, object] = {}

    def put(self, name: str, value: object, actor: Actor) -> None:
        self.objects[name] = value


def _ctx(tmp_path, *, fitness: str, split: dict) -> SimpleNamespace:
    path = tmp_path / "snapshot.json"
    path.write_text(
        json.dumps({"id": "snap", "version": 1, "fitness": fitness, "split": split}),
        encoding="utf-8",
    )
    found = SimpleNamespace(path=path)
    return SimpleNamespace(input=lambda schema: found if schema == SNAPSHOT_SCHEMA else None)


def test_a_not_fit_snapshot_with_no_split_ends_the_run_in_plain_words(tmp_path):
    ws = _Workspace()
    with pytest.raises(StepError) as raised:
        _prelude_snapshot(_ctx(tmp_path, fitness="not_fit", split={}), ws)  # type: ignore[arg-type]
    assert raised.value.code == SNAPSHOT_WITHOUT_SPLIT
    message = str(raised.value)
    assert "ended before it decided a split" in message
    assert "run the dataset stage again" in message and "open items" in message
    assert ws.objects == {}


def test_a_not_fit_snapshot_with_a_split_goes_on_because_not_fit_is_a_finding(tmp_path):
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, fitness="not_fit", split=SPLIT), ws)  # type: ignore[arg-type]
    assert ws.objects["snapshot"]["fitness"] == "not_fit"  # type: ignore[index]


def test_a_snapshot_that_decided_no_split_goes_on(tmp_path):
    ws = _Workspace()
    _prelude_snapshot(_ctx(tmp_path, fitness="fit_with_limits", split=SPLIT), ws)  # type: ignore[arg-type]
    assert ws.objects["snapshot"]["split"]["kind"] == "none"  # type: ignore[index]
    other = _Workspace()  # positive control: an empty split of a fit snapshot is not this failure
    _prelude_snapshot(_ctx(tmp_path, fitness="fit", split={}), other)  # type: ignore[arg-type]
    assert "snapshot" in other.objects
