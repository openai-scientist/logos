"""The kinds of finding of the data checks, in the words a person reads them by.

A finding holds its kind as a code, which every stage after reads. Its words are here, once, for
each sentence that names a kind: "price: numbers that look written in another unit"."""

from __future__ import annotations

from typing import Any

#: kind → what was found, as it reads after "found"; a kind no check gives any more keeps its words
#: for the records that hold it
WORDS: dict[str, str] = {
    "ambiguous_dates": "dates that can be read in more than one way",
    "attrition": "cases that stop being recorded before the end",
    "careless_irv": "rows with nearly one answer to every question",
    "careless_longstring": "rows with one answer many times in a row",
    "careless_mahalanobis": "rows whose answers are unlike everyone else's",
    "change_point": "a sudden change along the rows",
    "clear": "nothing wrong",
    "cluster_icc": "rows of one group that are alike",
    "co_missing": "cells that are missing together",
    "cross_rule": "rows whose columns contradict each other",
    "drift": "values that drift along the rows",
    "end_code": "a number that may be a code, not an amount",
    "exact_duplicates": "rows that repeat another row exactly",
    "extreme_values": "values far from all the others",
    "floor_ceiling": "many values piled at the lowest or highest end",
    "grouped_numbers": "numbers with a mark between their thousands, read as text",
    "invalid_weights": "weights that cannot weigh a row",
    "key_candidate": "a column that may name each row",
    "label_issues": "answers that may be recorded wrongly",
    "label_variant": "one answer written in several ways",
    "leakage_reference": "how well the columns together tell the outcome",
    "leakage_signal": "a column that may give the outcome away",
    "linear_combination": "columns worked out from one another",
    "little_mcar": "missing cells that follow a pattern",
    "missing_word": "words often written for a missing value",
    "mixed_types": "numbers and words mixed in one column",
    "multivariate_outlier": "rows with an unusual mix of values",
    "noise_reference": "how strong a link luck alone can make",
    "out_of_range": "values outside what is possible",
    "outcome_association": "columns that go together with the outcome",
    "outcome_profile": "how the outcome is spread",
    "rare_event": "an answer that is very rare",
    "repeated_configuration": "rows that agree on every other column",
    "rounding": "values rounded to convenient numbers",
    "said_wrong": "values said to be wrong that nothing in the file marks",
    "scale_spread": "columns on very different scales",
    "skipped": "a check that was not made",
    "sorted_by_outcome": "a file sorted by the outcome",
    "sparse_levels": "answers that very few rows hold",
    "structured_text_candidate": "text that holds an order, a unit or a list",
    "time_gaps": "gaps between the recorded times",
    "unit_attribute_varies": "a fixed trait that changes within one case",
    "unit_candidate": "a column that may name cases seen more than once",
    "unit_scale": "numbers that look written in another unit",
    "unit_time_duplicate": "one case recorded twice at one time",
    "unit_time_unordered": "cases whose rows are not in time order",
    "zero_at_end": "zeros that may mean no value was taken",
    "zero_inflation": "a very large share of zeros",
}

#: the limitation a finding nobody settled is handed on as, one each: a doubt a plan answers
DOUBT = "finding_open"
#: a finding judged an error that no step fixed and nobody decided to keep
ERROR_LEFT = "error_left"
#: what the plan tries, or says why not
DOUBTS = (DOUBT, ERROR_LEFT)

#: kinds that are no problem of the data: a check that found nothing or did not run, what the
#: outcome looks like, what goes with it, and the bars the other checks are read against
NOT_PROBLEMS = (
    "clear",
    "skipped",
    "leakage_reference",
    "noise_reference",
    "outcome_profile",
    "outcome_association",
)

#: kinds that say the cells themselves are likely recorded wrongly, or that using them as they are
#: would mislead: what a reader looks at first
LOOK_FIRST = (
    "ambiguous_dates",
    "end_code",
    "exact_duplicates",
    "grouped_numbers",
    "invalid_weights",
    "label_variant",
    "leakage_signal",
    "mixed_types",
    "out_of_range",
    "sorted_by_outcome",
    "unit_attribute_varies",
    "unit_scale",
    "unit_time_duplicate",
)

#: kinds that describe how a column is built or spread: true of sound data too
GOOD_TO_KNOW = (
    *NOT_PROBLEMS,
    "change_point",
    "cluster_icc",
    "drift",
    "key_candidate",
    "linear_combination",
    "rounding",
    "scale_spread",
    "structured_text_candidate",
    "unit_candidate",
)

#: the order a list of findings is read in
ATTENTION = ("first", "look", "more")


def attention(kind: str, status: str = "unknown") -> str:
    """Where a finding stands in a list: ``first`` (likely wrong data, or classified an error),
    ``look`` (strange, and it may be real) or ``more`` (good to know). It orders and never hides:
    a kind an assistant named itself is one to ``look`` at."""
    if status == "error" or kind in LOOK_FIRST:
        return "first"
    return "more" if kind in GOOD_TO_KNOW else "look"


def by_attention(finding: Any) -> int:
    """The sort key of a finding; findings of one place keep the order the checks gave them."""
    return ATTENTION.index(attention(finding.kind, finding.status))


def words(kind: str) -> str:
    """``kind`` in words; a kind an assistant named itself is read as it wrote it."""
    return WORDS.get(kind, kind.replace("_", " "))


def among(where: list[dict[str, Any]] | None) -> str:
    """The rows a cleaning step keeps to, in words: " where carat is at most 0.5"; "" for all."""
    said = []
    for one in where or []:
        ends = [f"{w} {one[k]:.15g}" for k, w in (("at_least", "at least"), ("at_most", "at most"))
                if one.get(k) is not None]  # fmt: skip
        ends += [" or ".join(map(str, one["is"]))] if one.get("is") else []
        said.append(f"{one['column']} is {' and '.join(ends)}")
    return f" where {' and '.join(said)}" if said else ""
