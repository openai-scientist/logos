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
#: a measure and never name what is measured. A duration is not among the units: hours of a thing
#: are a dose of it, not a level of what it changes.
_CHANGE_WORDS = {
    "change",
    "delta",
    "diff",
    "difference",
    "gain",
    "growth",
    "improvement",
    "increase",
    "decrease",
    "reduction",
    "uplift",
}
#: Words that say a column holds the value at the start.
_START_WORDS = {"baseline", "base", "pre", "initial", "start", "before", "prior", "previous"}
#: Words of a column that names no measure of its own: alone they tell only that two columns are
#: of the same kind.
_GENERIC = {"score", "level", "value"}
_NOT_MEASURE = (_CHANGE_WORDS | _START_WORDS | _GENERIC) | {
    "post",
    "final",
    "end",
    "followup",
    "follow",
    "up",
    "after",
    "at",
    "of",
    "in",
    "over",
    "from",
    "to",
    "the",
    "and",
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
    """The name ends in a word of change (a unit or a generic word may follow it), has ``delta``,
    or says ``change in``, or the label or meaning says so. A word of change at the start of a name
    (``change_failure_rate``, ``diff_lines``) names the thing measured."""
    words = _words(str(row.get("column") or ""))
    last = next((w for w in reversed(words) if w not in _NOT_MEASURE or w in _CHANGE_WORDS), None)
    follows = any(
        w in _CHANGE_WORDS and n in ("in", "of", "from")
        for w, n in zip(words, words[1:], strict=False)
    )
    meaning = f"{row.get('label') or ''} {row.get('meaning') or ''}"
    return (
        last in _CHANGE_WORDS
        or "delta" in words
        or follows
        or bool(_MEANING_CHANGE.search(meaning))
    )


def _shared_measure(exposure_row: dict[str, Any], outcome_row: dict[str, Any]) -> set[str]:
    """The words the two columns measure in common when the exposure reads as the start of the
    change score: the same measure words, or a shared measure word on a column whose name says it
    is the start. Two names with no measure word of their own are compared on their generic
    words."""
    exposure, outcome = _measure_words(exposure_row), _measure_words(outcome_row)
    names = [set(_words(str(r.get("column") or ""))) for r in (exposure_row, outcome_row)]
    if not exposure and not outcome:
        return names[0] & names[1] & _GENERIC
    if exposure == outcome:
        return exposure
    return exposure & outcome if names[0] & _START_WORDS else set()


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
            if shared := _shared_measure(dictionary.get(column, {"column": column}), row):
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
