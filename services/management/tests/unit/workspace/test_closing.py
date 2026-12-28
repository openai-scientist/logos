"""The page a study ends with says no more than its record holds."""

from __future__ import annotations

import json
from types import SimpleNamespace

from management.workspace import closing

RUN = {"id": "r", "number": 1, "title": "Video", "status": "stopped", "reason": "Enough for me."}


def _question(**given) -> dict:
    main = {"id": "h1", "main": True, "statement": "The gap is below 250.", "sesoi": 250.0,
            "sesoi_metric": "USD per stone", "expected": 18.7, "expected_low": -5.5,
            "expected_high": 43.0, "expected_run": "run-1", **given}  # fmt: skip
    return {"question": {"phases": [], "overview": {
        "headline": {"question": "Does video sell for more?"},
        "analyses": [{"key": "hypotheses", "rows": [main]}],
    }}}  # fmt: skip


def test_a_number_no_run_made_is_no_answer():
    page = closing.build(RUN, _question(expected_run=None), [])
    assert not page["answered"] and page["numbers"] == [] and "18.7" not in page["answer"]


def test_every_other_look_is_listed_with_its_number_and_none_is_picked():
    ran = {"id": "run-2", "reads_outcome": True, "output_status": "shown",
           "output": {"gap": 1234.5678}}  # fmt: skip
    look = SimpleNamespace(
        kind=closing.COMPUTE, object_kind=None, object_id=None,
        payload={"succeeded": True, "summary": "by size", "core": json.dumps({"object": ran})},
    )  # fmt: skip
    page = closing.build(RUN, _question(), [look])
    assert page["other_looks"][0]["output"] == {"gap": 1234.5678}
    assert "1 more looks" in page["answer"] and "latest" not in page["answer"]
