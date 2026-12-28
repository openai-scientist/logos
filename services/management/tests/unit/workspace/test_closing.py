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


def test_the_first_look_is_told_as_one_with_the_run_it_came_from():
    page = closing.build(RUN, _question(), [])
    assert page["answer"].startswith("A first look, not a test.")
    assert "18.7 (-5.5 to 43), in USD per stone" in page["answer"]
    assert page["level"] == "exploration"
    assert page["numbers"][0]["source"]["run"] == "run-1"


def test_a_number_no_run_made_is_no_answer():
    page = closing.build(RUN, _question(expected_run=None), [])
    assert not page["answered"] and page["numbers"] == [] and "18.7" not in page["answer"]


def test_the_latest_look_is_told_with_its_number():
    ran = {"id": "run-2", "reads_outcome": True, "output_status": "shown",
           "output": {"gap": 1234.5678}}  # fmt: skip
    look = SimpleNamespace(
        kind=closing.COMPUTE, object_kind=None, object_id=None,
        payload={"succeeded": True, "summary": "by size", "core": json.dumps({"object": ran})},
    )  # fmt: skip
    page = closing.build(RUN, _question(), [look])
    assert 'The latest ("by size", run-2) gave gap 1,23' in page["answer"]
