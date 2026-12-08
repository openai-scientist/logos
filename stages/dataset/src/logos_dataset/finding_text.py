"""The sentence code writes about each finding of the screening, for the reader of the data card.

Every word comes from the check and every number from the finding, after the counts under the
minimum cell went: such a count reads as "some"."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

Entry = dict[str, Any]

_NAMED = 3  # the columns a sentence names; the others are counted
_SMALL_P = 0.001


def _names(columns: Sequence[str]) -> str:
    named = ", ".join(columns[:_NAMED])
    more = len(columns) - _NAMED
    if more <= 0:
        return named
    return f"{named} and {more} more column{'' if more == 1 else 's'}"


def _count(value: int | None) -> str:
    return "some" if value is None else f"{value:,}"


def _of_rows(entry: Entry, key: str) -> str:
    counts = entry["counts"]
    return f"{_count(counts[key])} of {_count(counts['n_rows'])} rows"


def _value(entry: Entry) -> float:
    return float(entry["statistic"]["value"])


def _share(entry: Entry) -> str:
    return f"{_value(entry):.1%}"


def _p_value(entry: Entry) -> str:
    p_value = float(entry["statistic"]["p_value"])
    return f"p below {_SMALL_P}" if p_value < _SMALL_P else f"p = {p_value:.3f}"


def _value_completeness(f: Entry) -> str:
    return (
        f"{f['columns'][0]} is empty on {_of_rows(f, 'n_missing')} ({_share(f)}): an analysis of "
        "it reads only the rows that answered."
    )


def _leakage(f: Entry) -> str:
    outcome, column = f["columns"]
    return (
        f"{column} is tied so closely to {outcome} that it may be another form of it or be known "
        f"only after it: check this before using it to explain {outcome}."
    )


def zero_left_out(outcome: str) -> str:
    """The one statement of what a 0 read as missing does: the table keeps the value, the main
    analysis of ``outcome`` leaves those rows out (the design stage sets that rule from the
    answer) and a second analysis reads them back in. Every sentence about it comes from here."""
    return (
        f"the table keeps them, but the main analysis of {outcome} leaves those rows out and a "
        "second analysis reads them back in"
    )


def zero_reading(outcome: str, status: str | None) -> str:
    """What happens to the 0s of ``outcome`` under the researcher's answer: ``keep``, ``exclude``,
    or None while no answer was given."""
    if status == "keep":
        return f"You read them as real scores: a result about {outcome} counts those rows."
    if status == "exclude":
        return f"You read them as missing: {zero_left_out(outcome)}."
    return (
        f"Nothing is recoded: until you say, a result about {outcome} counts those rows as real "
        "zeros."
    )


def _outcome_zero_missing(f: Entry) -> str:
    outcome, column = f["columns"]
    return (
        f"{outcome} is 0 on {_of_rows(f, 'n_zero')} of the exploration part (the rest stays "
        f"sealed until the lock) where {column}, measured earlier, is above 0: "
        "a 0 may mean a missing value (no measure was taken) and not the lowest score. Is a 0 of "
        f"{outcome} a real value? {zero_reading(outcome, None)}"
    )


def with_zero_answer(f: Entry, status: str | None) -> Entry:
    """The finding ``f`` with the closing sentence of an ``outcome_zero_missing`` text read from
    the researcher's answer; any other finding is unchanged."""
    if f["check_id"] != "outcome_zero_missing" or status is None:
        return f
    outcome = f["columns"][0]
    text = f["text"].removesuffix(zero_reading(outcome, None))
    return {**f, "text": text + zero_reading(outcome, status)}


#: What the researcher said a suspect code is, as the sentence after its finding.
_CODE_READING = {
    "missing": "You read it as a code for a missing answer.",
    "keep": "You read it as a real value.",
}


def with_code_answer(f: Entry, status: str | None) -> Entry:
    """The finding ``f`` of a suspect code with the researcher's reading of it after its text, so
    the card and the snapshot never say a value they read is still only a possible code; any
    other finding, or one with no answer, is unchanged."""
    if f["check_id"] != "suspect_code" or status not in _CODE_READING:
        return f
    return {**f, "text": f"{f['text'].rstrip('.')}. {_CODE_READING[status]}"}


def _order_unconfirmed(f: Entry) -> str:
    outcome, column = f["columns"]
    return (
        f"{column} is closely linked to {outcome}, and nobody has confirmed that it was fixed "
        f"before {outcome}: it may have been recorded after it. Do not take it for an exposure "
        f"of {outcome} until the time order is confirmed."
    )


def _missing_pattern(f: Entry) -> str:
    return (
        f"{_names(f['columns'])} are empty together on {_of_rows(f, 'n_pattern')} ({_share(f)}) "
        "and no other of these columns is: those rows skipped the same set of answers."
    )


def _co_missing(f: Entry) -> str:
    counts = f["counts"]
    return (
        f"{_names(f['columns'])} are empty on largely the same rows ({_count(counts['n_both'])} "
        f"rows are empty in all of them, {_count(counts['n_either'])} in at least one): read "
        "them as one gap, such as one block of a form that some people skipped."
    )


def _little_mcar(f: Entry) -> str:
    return (
        f"The empty cells of {_names(f['columns'])} do not look as if they fell completely at "
        f"random (Little's test, {_p_value(f)}): which rows are empty depends on something, so "
        "leaving them out can bias an analysis."
    )


def _missing_model(f: Entry) -> str:
    column, *by = f["columns"]
    return (
        f"{column} is empty on {_of_rows(f, 'n_missing')}, and {_names(by)} tell those rows from "
        f"the others (AUC {_value(f):.2f}): its empty cells do not fall at random, so leaving "
        "those rows out can bias an analysis."
    )


def _gated_missing(f: Entry) -> str:
    column, by = f["columns"]
    return (
        f"No row whose {by} is {_names(f['levels'])} has a value of {column}: those rows "
        f"({_count(f['counts']['n_closed'])}) are {_share(f)} of its "
        f"{_count(f['counts']['n_missing'])} empty cells. The table shows only that they are "
        "empty; the researcher says whether those people were not asked."
    )


def _break_off(f: Entry) -> str:
    return (
        f"{_of_rows(f, 'n_stopped')} ({_share(f)}) have nothing from around {f['columns'][0]} to "
        "the end of the file, as if those people left the form early. The order of the file is "
        "only a guess at the order of the questions, so check it against the questionnaire."
    )


def _blank_kinds(f: Entry) -> str:
    counts = f["counts"]
    head = f"{f['columns'][0]} is empty on {_of_rows(f, 'n_missing')}"
    if counts["n_not_asked"] is None:
        return f"{head}; one kind of empty cell holds too few rows, so the kinds are not shown."
    return (
        f"{head}: {counts['n_not_asked']:,} at levels of another column where no row has a value, "
        f"{counts['n_stopped']:,} on rows that stopped before it, and "
        f"{counts['n_left_blank']:,} on rows that went on and left it blank."
    )


def _completers(f: Entry) -> str:
    outcome, column = f["columns"]
    counts = f["counts"]
    return (
        f"The rows with {outcome} ({_count(counts['n_filled'])}) and the rows without it "
        f"({_count(counts['n_missing'])}) differ in {column} (effect {_value(f):.2f} on the scale "
        f"of a correlation): a result about {outcome} describes the people who answered it."
    )


def _zero_inflation(f: Entry) -> str:
    return (
        f"{f['columns'][0]} is 0 on {_of_rows(f, 'n_zero')} ({_share(f)}), more than its other "
        "values suggest: a 0 may mean something different from a small amount."
    )


def _floor_ceiling(f: Entry) -> str:
    if f["statistic"]["name"] == "zero_share":
        return (
            f"{f['columns'][0]} is 0 on {_of_rows(f, 'n_zero')} ({_share(f)}); an outcome is "
            "reported with its zeros whatever the share, so this is no defect: a 0 may mean "
            "something different from a small amount."
        )
    end = "lowest" if f["statistic"]["name"] == "floor_share" else "highest"
    return (
        f"{_share(f)} of the rows of {f['columns'][0]} ({_of_rows(f, 'n_at_end')}) sit at its "
        f"{end} value: the scale cannot show differences beyond that end."
    )


def _rounding(f: Entry) -> str:
    return (
        f"{f['columns'][0]} ends in 0 or 5 far more often than chance on {_of_rows(f, 'n_on_five')}"
        f" (Whipple index {_value(f):.2f}): people likely rounded it, so it is less exact than it "
        "looks."
    )


def _rare_event(f: Entry) -> str:
    return (
        f"The rarer of the two values of {f['columns'][0]} holds {_of_rows(f, 'n_minor')} "
        f"({_share(f)}): an analysis has few cases of it to learn from."
    )


def _sparse_levels(f: Entry) -> str:
    counts = f["counts"]
    return (
        f"{counts['n_sparse']} of the {counts['n_levels']} answers of {f['columns'][0]} are given "
        f"by very few rows ({_of_rows(f, 'n_in_sparse')} in all): those answers cannot be "
        "compared reliably."
    )


def _infinite_values(f: Entry) -> str:
    return (
        f"{f['columns'][0]} holds an infinite number on {_of_rows(f, 'n_infinite')}: these cells "
        "are read as empty."
    )


def _mixed_types(f: Entry) -> str:
    return (
        f"{f['columns'][0]} mixes numbers and words: the rarer kind is on "
        f"{_of_rows(f, 'n_minority')} ({_share(f)}), and those cells may be read as empty."
    )


def _unusual_text(f: Entry) -> str:
    return (
        f"{f['columns'][0]} has cells with control characters or unusually long text "
        f"({_share(f)} of its {_count(f['counts']['n_rows'])} rows): check how the file was made."
    )


def _cluster_icc(f: Entry) -> str:
    group, *columns = f["columns"]
    return (
        f"Rows with the same value of {group} ({_count(f['counts']['n_units'])} values) are alike "
        f"on {_names(columns)} (intraclass correlation up to {_value(f):.2f}): such rows are not "
        "independent, so an analysis that treats them as independent is too sure of itself."
    )


def _drift(f: Entry) -> str:
    column, *by = f["columns"]
    order = f"along {by[0]}" if by else "from the start to the end of the file"
    return (
        f"{column} changes {order} (Kolmogorov-Smirnov distance {_value(f):.2f}): what was "
        "measured or who answered may have changed while the data were collected."
    )


def _linear_combination(f: Entry) -> str:
    return (
        f"The other numeric columns almost reproduce {_names(f['columns'])} (variance inflation "
        f"up to {_value(f):.1f}): a model that uses them together cannot tell their effects apart."
    )


def _positivity(f: Entry) -> str:
    exposure, *covariates = f["columns"]
    return (
        f"On {_of_rows(f, 'n_outside')} ({_share(f)}), {_names(covariates)} nearly decide "
        f"{exposure}: for those rows the table holds almost no comparison between its values."
    )


SENTENCES: dict[str, Callable[[Entry], str]] = {
    "value_completeness": _value_completeness,
    "leakage": _leakage,
    "order_unconfirmed": _order_unconfirmed,
    "outcome_zero_missing": _outcome_zero_missing,
    "missing_pattern": _missing_pattern,
    "co_missing": _co_missing,
    "little_mcar": _little_mcar,
    "missing_model": _missing_model,
    "gated_missing": _gated_missing,
    "break_off": _break_off,
    "blank_kinds": _blank_kinds,
    "completers": _completers,
    "zero_inflation": _zero_inflation,
    "floor_ceiling": _floor_ceiling,
    "rounding": _rounding,
    "rare_event": _rare_event,
    "sparse_levels": _sparse_levels,
    "infinite_values": _infinite_values,
    "mixed_types": _mixed_types,
    "unusual_text": _unusual_text,
    "cluster_icc": _cluster_icc,
    "drift": _drift,
    "linear_combination": _linear_combination,
    "positivity": _positivity,
}


def sentence(
    entry: Entry, outcomes: Sequence[str] = (), floor_ceiling_share: float | None = None
) -> str:
    """What the finding ``entry`` says, in words a reader of the data card can follow. An end of
    the scale of an outcome that holds fewer rows than ``floor_ceiling_share`` is reported only
    because the column is an outcome, and the sentence says so."""
    text = SENTENCES[entry["check_id"]](entry)
    statistic = entry.get("statistic") or {}
    if (
        entry["check_id"] == "floor_ceiling"
        and statistic.get("name") in ("floor_share", "ceiling_share")
        and entry["columns"][0] in outcomes
        and floor_ceiling_share is not None
        and float(statistic["value"]) < floor_ceiling_share
    ):
        text += (
            " An outcome is reported at each end it holds whatever the share, so a share this "
            "small is no defect on its own."
        )
    return text
