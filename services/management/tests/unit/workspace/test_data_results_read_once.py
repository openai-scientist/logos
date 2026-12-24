"""The results of a data Workspace are made once for each state of its record: anything new in
the record (a clean version, the gate opened, a status changed in place, a new critique) makes
them again, and a reader never changes what the next one is given."""

import threading
import uuid
from collections import OrderedDict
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


class _LoopOnly(OrderedDict):
    """The kept results, read and written only on the thread of the event loop."""

    def __init__(self, *args):
        self.threads = set()
        super().__init__(*args)
        self.threads.clear()

    def items(self):
        self.threads.add(threading.get_ident())
        return super().items()

    def __setitem__(self, key, value):
        self.threads.add(threading.get_ident())
        super().__setitem__(key, value)

    def __getitem__(self, key):
        self.threads.add(threading.get_ident())
        return super().__getitem__(key)


async def test_the_kept_results_are_touched_only_on_the_loop_and_come_back_whole(monkeypatch):
    made = {"overview": {"first_screen": {"what_it_is": "x"}, "analyses": []}, "phases": {}}
    taken = SimpleNamespace(tables=None)
    kept = _LoopOnly({"k": (taken, None)})

    async def took(*_):
        return taken

    monkeypatch.setattr(reading, "_READ", kept)
    monkeypatch.setattr(reading, "_taken", took)
    monkeypatch.setattr(reading.results, "key_of", lambda tables: "t")
    monkeypatch.setattr(reading.results, "analyses_of", lambda tables: [])
    monkeypatch.setattr(reading.results, "finish", lambda taken: made)
    first = await reading.gathered(None, WS, None)
    first["overview"].pop("first_screen")
    again = await reading.gathered(None, WS, None)
    assert again["overview"]["first_screen"] == {"what_it_is": "x"}
    assert kept.threads == {threading.get_ident()}
