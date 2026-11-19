"""The independent review of the evidence bundle: the Skeptic reads the verdicts, grades, robustness
results, deviations and candidates and code confirms each finding by its quote.

The bundle is reviewed once, after the unseal and before the researcher is asked to accept a
claim, so its confirmed findings join that question while the answer can still follow them; the
review is keyed on the unseal, which does not change after it, so the end of the stage does not
review it again. Before the unseal the workspace holds receipts and no estimate, so there is
nothing to interpret and no model is called. Each confirmed finding names the decision record it
bears on and is a challenge the agent answers before the question. Every result is computed and
locked, so no repair exists: a confirmed blocking finding is kept as a known risk and published
as a gap."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_execution.handoff import build_bundle

OBJECT = "bundle"
#: The workspace object whose version the review before the claim question is keyed on: the
#: bundle is built on demand and never stored, and it holds results only once the unseal exists.
BEFORE_CLAIM = "unseal"
#: The most characters of the bundle the reviewer is shown; the parts it judges come first.
MAX_CHARS = 60_000
DUTY = (
    "Check that the interpretation words (the statement of each verdict) are no stronger than the "
    "verdict and the grade that code gave; that every deviation and every robustness check that "
    "failed or could not be computed is disclosed in the deviation log or the robustness list "
    "and not passed over; and that a candidate from the exploration, which is a hypothesis and "
    "not a result, is not described as confirmed unless its tier says so."
)
_ORDER = (
    "verdicts",
    "grade",
    "next_step",
    "confirmatory_results",
    "robustness",
    "diagnostics",
    "deviation_log",
    "candidates",
    "tried_ledger",
    "replicator_report",
)


def reviewed(ws: Workspace) -> dict[str, Any] | None:
    """The bundle's judged parts; ``None`` before the unseal."""
    if ws.get("unseal") is None:
        return None
    bundle = build_bundle(ws)
    built = bundle.model_dump(mode="json")
    return {key: built[key] for key in _ORDER}


def decisions_of(ws: Workspace) -> list[Any]:
    """The records the reviewer is shown by id: the bundle's; none before the unseal."""
    return list(build_bundle(ws).decisions) if ws.get("unseal") is not None else []


SKEPTIC = object_guard(
    "the Skeptic",
    {"interpretation", "overclaim", "robustness", "deviation"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
    addresses=decisions_of,
)
