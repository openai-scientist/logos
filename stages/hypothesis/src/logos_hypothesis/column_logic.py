"""The column logic of a hypothesis: which dataset columns may stand as its exposure.

Code reads only the dictionary (names, roles, meanings), the timeline and the leakage flags of the
snapshot, never a value. ``refusals`` are errors of the claim itself. ``risks`` are real concerns a
person can still accept: the first proposal that has one is sent back, and a repeat is kept with
the risk written on it."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.handoff_dataset import NO_TIMELINE, Timeline

LEAKAGE = "leakage"
REGRESSION = "regression_to_the_mean"

#: Words of a change score; the other words below are the baseline, the unit or the direction of
#: a measure and never name what is measured.
_CHANGE_WORDS = {"change", "delta", "diff", "difference", "gain", "improvement"}
_NOT_MEASURE = _CHANGE_WORDS | {
    "baseline",
    "base",
    "pre",
    "post",
    "initial",
    "start",
    "final",
    "end",
    "followup",
    "follow",
    "up",
    "after",
    "before",
    "at",
    "of",
    "in",
    "over",
    "from",
    "to",
    "the",
    "and",
    "score",
    "level",
    "value",
    "mmhg",
    "mg",
    "kg",
    "cm",
    "pct",
    "percent",
    "units",
    "unit",
    "year",
    "years",
    "month",
    "months",
    "week",
    "weeks",
    "day",
    "days",
}
_MEANING_CHANGE = re.compile(r"\b(?:change|difference|gain)\s+(?:in|of|from|between)\b", re.I)


def _words(text: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    return [w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if w]


def _measure_words(row: dict[str, Any]) -> set[str]:
    name = str(row.get("column") or "")
    return {w for w in _words(name) if w not in _NOT_MEASURE and not w.isdigit()}


def _is_change_score(row: dict[str, Any]) -> bool:
    name_words = set(_words(str(row.get("column") or "")))
    meaning = f"{row.get('label') or ''} {row.get('meaning') or ''}"
    return bool(name_words & _CHANGE_WORDS) or bool(_MEANING_CHANGE.search(meaning))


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


def risks(
    variables: dict[str, list[str]],
    dictionary: dict[str, dict[str, Any]],
    leaking: set[str],
) -> list[tuple[str, str]]:
    """``(kind, text)`` of each concern about the exposure columns that a person may accept."""
    found: list[tuple[str, str]] = []
    exposure, outcome = variables["exposure"], variables["outcome"]
    if flagged := [c for c in exposure if c in leaking]:
        found.append(
            (
                LEAKAGE,
                f"the exposure columns {flagged} are flagged as possible leakage in the dataset "
                "stage, so they may carry the outcome",
            )
        )
    for out in outcome:
        row = dictionary.get(out)
        if row is None or not _is_change_score(row):
            continue
        for column in exposure:
            shared = _measure_words(dictionary.get(column, {"column": column})) & _measure_words(
                row
            )
            if shared:
                found.append(
                    (
                        REGRESSION,
                        f"{column} and {out} measure the same thing ({', '.join(sorted(shared))}) "
                        "and the outcome is a change score: a change regressed on its own start "
                        "has a negative slope from regression to the mean even with no effect, "
                        "so a slope below zero is not evidence of one",
                    )
                )
                break
    return found
