"""The results of a data Workspace are made again whenever its record holds anything new."""

import uuid
from types import SimpleNamespace

from management.workspace.data import reading

WS = SimpleNamespace(id=uuid.uuid4())
ROWS = [{"id": "a", "seq": 1, "status": "kept", "version": 1}]


def test_the_state_read_moves_with_anything_new_in_the_record():
    same = reading._state_of(WS, [dict(r) for r in ROWS], None)
    assert reading._state_of(WS, ROWS, None) == same
    new_version = [*ROWS, {"id": "clean-2", "seq": 2, "status": "kept", "version": 1}]
    opened = [*ROWS, {"id": "prediction-1", "seq": 2, "status": "kept", "version": 1}]
    changed = [{**ROWS[0], "status": "superseded"}]
    bumped = [{**ROWS[0], "version": 2}]
    states = {reading._state_of(WS, rows, None) for rows in (new_version, opened, changed, bumped)}
    assert same not in states and len(states) == 4
    assert reading._state_of(WS, ROWS, {"id": "critique-1"}) != same
