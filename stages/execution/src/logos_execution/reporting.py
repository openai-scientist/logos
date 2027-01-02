"""What a reporting guideline asks of the study, read from the package's contents.

Each topic names the module of REFORMS (Kapoor et al. 2024) and the item of STROBE (von Elm et al.
2007) that ask for it, and where the contents hold it. Code reads whether it is held, never
whether it is well said: that is a reader's judgement. TRIPOD+AI (Collins et al. 2024), for a
prediction model, is named beside the study but not mapped item by item. What no stage records
(who paid for the study) is said to be missing, for the researcher to add."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

HELD, MISSING = "held", "missing"


def _designs(*keys: str) -> Callable[[dict], bool]:
    """Every design holds each of ``keys``."""
    return lambda c: bool(c["designs"]) and all(d.get(k) for d in c["designs"] for k in keys)


#: topic, its REFORMS module, its STROBE item, the part of the contents, how code reads it
TOPICS: tuple[tuple[str, str | None, str | None, str, Callable[[dict], bool]], ...] = (
    ("The question and what would answer it", "1", "3", "designs[].question, designs[].rule",
     _designs("question", "rule")),
    ("The population the claim is about", "1", "6", "designs[].estimand", _designs("estimand")),
    ("Why the question is asked: the papers behind it", "1", "2", "question.papers",
     lambda c: bool((c["question"] or {}).get("papers"))),
    ("The code, the plan and the environment of each run", "2", None, "code/, plans/, trace.runs",
     lambda c: bool((c["trace"] or {}).get("runs"))),
    ("Where the data come from", "3", "8", "data.context",
     lambda c: bool((c["data"] or {}).get("context"))),
    ("The rows used, and those kept aside", "3", "13", "data.rows, data.sealed",
     lambda c: bool((c["data"] or {}).get("rows"))),
    ("Each variable and its role", "3", "7", "designs[].variables", _designs("variables")),
    ("What was done to missing values", "4", "12", "designs[].missing", _designs("missing")),
    ("The size of the study", None, "10", "designs[].sample_size, designs[].diagnosis",
     lambda c: bool(c["designs"])
     and all(d.get("sample_size") or d.get("diagnosis") for d in c["designs"])),
    ("The method, step by step", "5", "12", "designs[].estimator, designs[].validation",
     _designs("estimator", "validation")),
    ("The leakage checks", "6", None, "designs[].leakage", _designs("leakage")),
    ("Each result with its uncertainty", "7", "16", "results[]",
     lambda c: bool(c["results"]) and all(r.get("low") is not None for r in c["results"])),
    ("Every other analysis, planned or not", None, "17", "promises, explorations",
     lambda c: bool(c["promises"]) and all(
         p["state"] != "missing" for p in c["promises"] if p["kind"] == "fork")),
    ("What limits the study", "8", "19", "limitations", lambda c: bool(c["limitations"])),
    ("What the researcher concludes", None, "20", "conclusions",
     lambda c: bool(c["conclusions"])),
    ("Who paid for the study, and their part in it", None, "22", "",
     lambda c: False),
)  # fmt: skip


def checklist(contents: dict[str, Any]) -> list[dict[str, Any]]:
    """Each topic the study's guidelines ask for: held, and where, or missing."""
    asked = set(contents["guidelines"])
    out = []
    for topic, reforms, strobe, where, held in TOPICS:
        items = {
            name: item
            for name, item in (("REFORMS", reforms), ("STROBE", strobe))
            if item is not None and name in asked
        }
        if items:
            state = HELD if held(contents) else MISSING
            out.append(
                {
                    "topic": topic,
                    "asked_by": items,
                    "state": state,
                    "where": where if state == HELD else None,
                    "why": None if state == HELD else _why_missing(contents, where),
                }
            )
    return out


def _why_missing(contents: dict[str, Any], where: str) -> str:
    """Why an item is missing: the earlier Workspace's hand-off is not in the package, with the
    reason the contents give, or no stage records it."""
    head = where.split(",")[0].strip().split("[", 1)[0].split(".", 1)[0]
    section = contents.get(head)
    if isinstance(section, dict) and section.get("why"):
        reason = str(section["why"]).replace("_", " ")
        return f"the {head} Workspace's hand-off is not in this package: {reason}"
    return "no Workspace records it: for the researcher to add"
