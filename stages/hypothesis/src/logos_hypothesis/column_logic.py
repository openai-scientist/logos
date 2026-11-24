"""The column logic of a hypothesis: which dataset columns may stand as its exposure.

Code reads only the dictionary (names, roles, meanings), the timeline and the leakage flags of the
snapshot, never a value. ``refusals`` are errors of the claim itself. ``risks`` are real concerns a
person can still accept: the first proposal that has one is sent back, and a repeat is kept with
the risk written on it."""

from __future__ import annotations

from typing import Any

from logos_contract.handoff_dataset import NO_TIMELINE, Timeline

LEAKAGE = "leakage"


def refusals(
    variables: dict[str, list[str]],
    dictionary: dict[str, dict[str, Any]],
    timeline: Timeline = NO_TIMELINE,
) -> list[str]:
    """Why the exposure columns cannot be the exposure of the claim (empty when they can). Only a
    confirmed order refuses."""
    problems: list[str] = []
    exposure, outcome = variables["exposure"], variables["outcome"]
    if after := [c for c in exposure if timeline.after_any(c, outcome)]:
        problems.append(
            f"these exposure columns are measured after the outcome, so they cannot be its "
            f"cause: {after}"
        )
    if same := [c for c in exposure if c in outcome]:
        problems.append(f"these columns are both the exposure and the outcome: {same}")
    if keys := [c for c in exposure if dictionary.get(c, {}).get("role") == "key"]:
        problems.append(
            f"these exposure columns are keys, which identify rows and measure nothing: {keys}"
        )
    if both := [c for c in variables["covariates"] if c in exposure or c in outcome]:
        problems.append(f"these covariates are also the exposure or the outcome: {both}")
    return problems


#: The dictionary type no analysis takes as an exposure or an outcome. A string column is usable:
#: the dictionary types a category as a string, and it does not tell free text apart.
_UNUSABLE_TYPE = "date"


def table_refusals(
    variables: dict[str, list[str]], dictionary: dict[str, dict[str, Any]]
) -> list[str]:
    """Why the table cannot test the claim, from the dictionary alone: an outcome column that is a
    key, or an exposure or outcome column of a type no analysis takes."""
    problems: list[str] = []
    outcome = variables["outcome"]
    if keys := [c for c in outcome if dictionary.get(c, {}).get("role") == "key"]:
        problems.append(
            f"these outcome columns are keys, which identify rows and measure nothing: {keys}"
        )
    named = [*variables["exposure"], *outcome]
    if dates := [c for c in named if dictionary.get(c, {}).get("type") == _UNUSABLE_TYPE]:
        problems.append(
            "these columns are dates, which no analysis takes as an exposure or an outcome: "
            f"{dates}"
        )
    return problems


def risks(variables: dict[str, list[str]], leaking: set[str]) -> list[tuple[str, str]]:
    """``(kind, text)`` of each concern about the exposure columns that a person may accept. When
    a column was recorded is read from the timeline only (``refusals``), never from its name."""
    found: list[tuple[str, str]] = []
    if flagged := [c for c in variables["exposure"] if c in leaking]:
        found.append(
            (
                LEAKAGE,
                f"the exposure columns {flagged} are flagged as possible leakage in the dataset "
                "stage, so they may carry the outcome",
            )
        )
    return found
