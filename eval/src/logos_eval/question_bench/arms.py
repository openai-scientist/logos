"""The systems the Question bench compares. Each takes a case and returns a handoff, or None.

``sheet`` is the control with no model: the topic's row of the original spreadsheet handed on as
it is written, the topic as the question and its note as the limitation. It is a control only for
"the right kind of question" and "answerable with the data": what the spreadsheet alone scores.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Doc = dict[str, Any]


def sheet(case: Doc) -> Doc:
    return {
        "data_version": None,
        "outcome": "handed",
        "question": {
            "text": case["topic"],
            "done_when": case["metrics"],
            "why_it_matters": case["design"],
            "unit": "",
            "population": "",
            "targets": {},
            "ceiling": "",
            "feasibility": [],
        },
        "stopped": None,
        "hypotheses": [],
        "considered": [{"kind": "question", "text": case["topic"], "kept": True}],
        "evidence": {"cards": []},
        "limitations": [case["qa"]] if case["qa"] else [],
    }


#: system -> (what it runs, the model it uses)
SYSTEMS: dict[str, tuple[Callable[[Doc], Doc | None], str]] = {
    "sheet": (sheet, "none (the topic's spreadsheet row, no model)"),
}
