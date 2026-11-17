"""The first read of the dataset snapshot: a snapshot that states no split is a valid table (a small
one is explored blind and confirmed on every row), and only a snapshot that cannot be read stops the
run, with a plain message, before any model call."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from logos_engine import StepError
from logos_engine.harness import Actor

from logos_hypothesis.engine import INVALID_PARAMS, SNAPSHOT_SCHEMA, _prelude_snapshot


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


@pytest.mark.parametrize("body", [b"not json at all", json.dumps({"id": "snap"}).encode()])
def test_a_snapshot_that_cannot_be_read_still_stops_the_run(tmp_path, body):
    ws = _Workspace()
    with pytest.raises(StepError) as raised:
        _prelude_snapshot(_ctx(tmp_path, body=body), ws)  # type: ignore[arg-type]
    assert raised.value.code == INVALID_PARAMS
    assert "the dataset snapshot is not valid" in str(raised.value)
    assert ws.objects == {}
