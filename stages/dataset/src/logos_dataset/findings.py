"""Building findings: every check of the suite has an id and a version, and every finding it
gives records them with the parameters and the seed it ran with."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from logos_data.objects import Finding, Part
from logos_data.screening.model import Found, Hit, Skip

#: The checks of the suite and their versions. A change to what a check computes raises its version.
CHECKS: dict[str, str] = {
    # pre-seal profile
    "key_candidates": "1",
    "unit_candidates": "1",
    "repeated_configuration": "1",
    # moved from the tables package, wrapped
    "co_missing": "1",
    "little_mcar": "1",
    "floor_ceiling": "2",  # 2: an end that is the column's one mode is reported
    "zero_inflation": "1",
    "rare_event": "1",
    "sparse_levels": "1",
    "mixed_types": "3",  # 2: any mixture, text columns included; 3: the words are named
    "linear_combination": "1",
    "cluster_icc": "2",
    # 3: two rows that share a lone -1 are enough, on the outcome too; 4: a value of any digits
    # that repeats apart from the rest
    "end_codes": "4",
    "cross_rules": "2",  # 2: two numbers alike by name that are almost always in one order
    # new
    "missing_words": "1",
    "exact_duplicates": "2",  # 2: also with the columns that name each row left out
    "label_variants": "3",  # 2: a stray mark at the ends of a label is a spelling; 3: a slip
    "unit_scale": "2",
    "intake_cells": "2",
    "sorted_by_outcome": "1",
    "structured_text": "3",  # 3: grouped numbers and dates only
    "far_dates": "1",
    # after the seal, reading the outcome
    "outcome_profile": "6",  # 5: the ends to the last digit; 6: the commonest values
    "outcome_relation": "2",  # 2: whole units are shuffled where a unit is declared
    "leakage": "2",  # 2: the correction pays for every column that could have decided the outcome
    "careless": "2",  # 2: the runs of one answer that chance alone would give
    # the structure the roles of the columns name (``NEEDS``)
    "time_grid": "1",
    "unit_time_order": "1",
    "attrition": "1",
    "unit_attributes": "1",
    "weights": "1",
    # run on request after the seal, never by the suite
    "label_issues": "1",
}
#: The roles (``dictionary.ROLES``) a check needs; without them it does not apply.
NEEDS: dict[str, tuple[str, ...]] = {
    "time_grid": ("time",),
    "unit_time_order": ("unit", "time"),
    "attrition": ("unit", "time"),
    "unit_attributes": ("unit",),
    "weights": ("weight",),
}


def no_role(check: str) -> str:
    """The reason a check that needs roles gives when one of them is not declared."""
    return "no_role_" + "_".join(NEEDS[check])


#: What a look at the data is: initial data analysis (``ida``), which leaves the outcome beside
#: the other columns unread; exploratory data analysis (``eda``), which reads it there; and the
#: screening for leakage, which has to read it there before any analysis: an exception to the
#: first, declared by its own name (after Heinze et al. 2024, BMC Med Res Methodol 24:178).
Analysis = Literal["ida", "eda", "leakage_screening"]
#: The checks that read the outcome against the other columns. A ``unit_scale`` on the outcome
#: reads it beside one column too, for the unit it is written in, and tells nothing of the two.
AGAINST_OUTCOME: dict[str, Analysis] = {
    "outcome_relation": "eda",
    "label_issues": "eda",
    "leakage": "leakage_screening",
}


def analysis(check: str, columns: Sequence[str] = (), reads_outcome: bool = False) -> Analysis:
    """What the look behind a finding is, by what its check reads, whatever the phase. A finding of
    the agent has no check of the library: it is read by its columns and whether it read the
    outcome."""
    if check in CHECKS:
        return AGAINST_OUTCOME.get(check, "ida")
    return "eda" if reads_outcome and len(columns) > 1 else "ida"


#: Checks the suite does not run: each is asked for on its own.
ON_REQUEST = ("label_issues",)

#: Kinds of finding that are a code among a column's values (a number or a word standing for
#: "not asked", "not known"): real information, but not a value of the measure.
CODE_KINDS = ("end_code", "missing_word")
#: the check of a value of the outcome nobody could say is real (``context.doubt``)
DOUBTED = "agent:doubted_value"

#: The Skills of the data agents: Markdown files with a frontmatter of ``name`` and ``when``.
SKILLS = Path(__file__).parent / "skills"

#: What a finding of each kind may mean, and the Skill that says how to decide. Code measures
#: where a value stands and how many rows hold it; it never chooses the meaning. Each reading stays
#: open (the finding's status ``unknown``) until a document or a person answers.
READINGS: dict[str, tuple[tuple[str, ...], str]] = {
    "ambiguous_dates": (
        ("the day comes first", "the month comes first", "the cells are written in several ways"),
        "dataset-context",
    ),
    "grouped_numbers": (
        ("amounts to cast to numbers with their decimal mark", "codes to keep as text"),
        "cleaning-decisions",
    ),
    "end_code": (
        ("a code: not asked, refused, not known or not applicable", "a real value of the measure"),
        "codes-and-zeros",
    ),
    "zero_inflation": (
        ("none: a real zero amount", "not measured or not applicable, written as 0"),
        "codes-and-zeros",
    ),
    "missing_word": (("a missing value", "a real answer of the column"), "codes-and-zeros"),
    "out_of_range": (
        (
            "an error of entry or of unit",
            "a real value the range did not foresee",
            "a code for a missing value",
        ),
        "dataset-context",
    ),
    "sparse_levels": (("a real rare level", "a typing or coding error"), "codes-and-zeros"),
    "label_variant": (
        ("other spellings of one answer", "different answers written alike"),
        "codes-and-zeros",
    ),
    "unit_scale": (
        ("rows recorded in another unit", "real values that far from the rest"),
        "dataset-context",
    ),
    "rare_event": (("a real rare event", "a typing or coding error"), "codes-and-zeros"),
    "unit_candidate": (
        ("a unit observed on several rows", "a grouping that is not a unit"),
        "unit-of-observation",
    ),
    "repeated_configuration": (
        ("the same unit measured several times", "different units that look alike"),
        "unit-of-observation",
    ),
    "cluster_icc": (
        ("rows of one group depend on each other", "a grouping that matters little"),
        "unit-of-observation",
    ),
    "little_mcar": (
        (
            "missing at random, given other columns",
            "missing not at random",
            "missing completely at random (a test can reject it, never confirm it)",
        ),
        "missing-mechanisms",
    ),
    "co_missing": (
        ("one cause empties these columns together", "a skip rule of the questionnaire"),
        "missing-mechanisms",
    ),
    "time_gaps": (
        ("times were not observed", "the series has no value at those times by design"),
        "unit-of-observation",
    ),
    "attrition": (
        ("units dropped out of the study", "units ended on purpose (the design)"),
        "missing-mechanisms",
    ),
    "unit_attribute_varies": (
        (
            "an error of entry in some units",
            "the attribute really changes (a move, a new status)",
        ),
        "unit-of-observation",
    ),
    "invalid_weights": (
        ("an error of the weights", "rows kept out of the estimate on purpose"),
        "survey-design",
    ),
}

SKIPPED = "skipped"  # the check did not judge these columns; ``statistics.reason`` says why
CLEAR = "clear"  # the check read these columns and found nothing


def make(
    check: str,
    kind: str,
    columns: list[str],
    *,
    counts: dict[str, Any] | None = None,
    statistics: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
    part: Part = "all",
    reads_outcome: bool = False,
    based_on: list[str] | None = None,
) -> Finding:
    statistics = dict(statistics or {})
    if kind in READINGS:  # the meaning stays open: every reading, and how to decide
        readings, skill = READINGS[kind]
        statistics.setdefault("readings", list(readings))
        statistics.setdefault("skill", skill)
    return Finding(
        check=check,
        check_version=CHECKS[check],
        kind=kind,
        columns=[str(c) for c in columns],
        counts=counts or {},
        statistics=statistics,
        params=params or {},
        seed=seed,
        part=part,
        reads_outcome=reads_outcome,
        based_on=based_on or [],
    )


def skipped(check: str, columns: list[str], reason: str, **more: Any) -> Finding:
    return make(check, SKIPPED, columns, statistics={"reason": reason}, **more)


def from_found(check: str, found: list[Found], **more: Any) -> list[Finding]:
    """Findings from what a moved screening check returned: a hit is a finding of the check's own
    kind, a clear and a skip are recorded as such, so no finding never reads as no look."""
    out: list[Finding] = []
    for item in found:
        if isinstance(item, Skip):
            out.append(skipped(check, item.columns, item.reason, **more))
            continue
        statistics = dict(item.statistic or {})
        if isinstance(item, Hit) and item.levels:
            statistics["levels"] = list(item.levels)
        kind = check if isinstance(item, Hit) else CLEAR
        out.append(
            make(check, kind, item.columns, counts=dict(item.counts), statistics=statistics, **more)
        )
    return out
