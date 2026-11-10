"""Whether the timing of the planned set of a hypothesis is confirmed, and the words the plan prints
for it.

The plan adjusts for the columns the dictionary marks ``before``. That mark is a reading of which
columns the exposure could not have changed, and the data cannot confirm it. Only the researcher's
recorded reply (``tools.timing``), or a time axis that the data file or a codebook gave on every
column of the planned set, confirms it. A mark of a model confirms nothing."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design.families import ADJUSTING
from logos_experiment_design.workspace import hypotheses_of, mapping, variables_of

#: The workspace object that holds the researcher's reply.
KEY = "timing"
#: The sources of ``timing_source`` in the plan.
RESEARCHER, FILE_OR_CODEBOOK, NOT_CONFIRMED = "researcher", "file_or_codebook", "not_confirmed"
#: The marks of a time axis that a person or a document gave, not a model.
GIVEN_MARKS = ("file", "codebook")
#: What the plan says when the timing is not confirmed; a limitation of every verdict that adjusts.
UNCONFIRMED_NOTE = (
    "The timing of the columns is not confirmed. The plan keeps the dictionary's reading of which "
    "columns came before the exposure, and the data cannot tell a confounder from a mediator or "
    "a collider. A verdict that the comparison without adjustment or the wide comparison does "
    "not bear out becomes inconclusive."
)
CONFIRMED_NOTES = {
    RESEARCHER: (
        "The researcher confirmed the timing of the columns, so the comparison without "
        "adjustment does not limit the verdict. The wide comparison still does."
    ),
    FILE_OR_CODEBOOK: (
        "The data file or a codebook gave the timing of every column of the planned set, so the "
        "comparison without adjustment does not limit the verdict. The wide comparison still "
        "does."
    ),
}


def adjusting_ids(ws: Workspace) -> list[str]:
    """The hypotheses whose program adjusts for covariates: only their verdict depends on timing."""
    programs = mapping(ws, "programs")
    return [
        h["id"]
        for h in hypotheses_of(ws)
        if (programs.get(h["id"]) or {}).get("family") in {f.value for f in ADJUSTING}
    ]


def planned_set(ws: Workspace, hid: str) -> list[str]:
    """The covariates of the main program of ``hid``."""
    return list((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])


def timing_of(ws: Workspace, hid: str) -> tuple[bool, str]:
    """Whether the timing of the planned set of ``hid`` is confirmed, and by whom. The researcher's
    reply confirms it; so does a time axis of file or codebook on every column of a planned set
    that is not empty. A mark of a model confirms nothing."""
    stored = ws.get(KEY) or {}
    if stored.get("status") == RESEARCHER:
        return True, RESEARCHER
    planned = planned_set(ws, hid)
    known = variables_of(ws)
    if planned and all(
        (known.get(name) or {}).get("source_marks", {}).get("time_axis") in GIVEN_MARKS
        for name in planned
    ):
        return True, FILE_OR_CODEBOOK
    return False, NOT_CONFIRMED


def timing_entry(ws: Workspace, hid: str) -> dict[str, Any]:
    """The two fields the plan keeps in the robustness entry of ``hid``."""
    confirmed, source = timing_of(ws, hid)
    return {"timing_confirmed": confirmed, "timing_source": source}


def timing_words(confirmed: bool, source: str) -> str:
    """The sentence the plan prints for the timing status of one hypothesis."""
    return CONFIRMED_NOTES[source] if confirmed and source in CONFIRMED_NOTES else UNCONFIRMED_NOTE
