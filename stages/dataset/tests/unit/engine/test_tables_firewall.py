"""An answer computed in the engine passes the output firewall before a model can see it."""

import json

from logos_tables import ops
from logos_tables.firewall import WITHHELD

from logos_dataset import tables
from logos_dataset.workspace import PRIMARY
from tests.support import prepared

TOKEN = "Zq7-cell-token-4417"


def test_a_clean_answer_passes_unchanged(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    found = tables.ask_one(ctx, ws, PRIMARY, "hash")
    assert "hash" in found and WITHHELD not in json.dumps(found)


def test_an_answer_that_holds_a_cell_is_withheld(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path, validation=False)
    leaking = {"rows": 3, "first": TOKEN}
    monkeypatch.setitem(ops.OPS, "hash", lambda _frame, _args: leaking)
    # positive control: the token is in the raw answer the op writes
    assert TOKEN in json.dumps(ops.OPS["hash"](None, {}))
    found = tables.ask_one(ctx, ws, PRIMARY, "hash")
    assert found == {"error": WITHHELD}
    assert TOKEN not in json.dumps(found)
