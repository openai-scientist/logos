"""The systems S2 runs. Each takes a case and returns a handoff document, or None.

``question_checks`` runs the platform with no agent (``platform``).
``sheet`` is the baseline with no model: the workbook's row handed on as it is written, the
topic as the question and the QA note as its limitation. It shows what the workbook alone scores.
``plain`` is the baseline agent: the same model with a literature search and nothing else.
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


def question_checks(case: Doc) -> Doc:
    from logos_eval.s2.platform import question_checks as run  # needs a running platform

    return run(case)


def logos(case: Doc) -> Doc:
    from logos_eval.s2.platform import logos as run  # needs a running platform and its models

    return run(case)


def plain(case: Doc) -> Doc:
    from logos_eval.s2.plain import plain as run  # needs the platform's model settings

    return run(case)


#: system -> (what it runs, the model it uses)
SYSTEMS: dict[str, tuple[Callable[[Doc], Doc | None], str]] = {
    "sheet": (sheet, "none (the workbook's row, no model)"),
    "question_checks": (question_checks, "none (the platform's checks, no agent turn)"),
    "logos": (logos, "the platform's agent and critic (models in each row's run)"),
    "plain": (plain, "the platform's model, one literature search tool, no platform"),
}
