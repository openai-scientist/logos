"""Explanations in three levels, written by templates from the numbers, never by a model:

1. ``see``: one sentence of what the chart or the finding shows;
2. ``why``: why it matters for the question asked of the data;
3. ``detail``: how it was computed and where it comes from (check, version, parameters, rows).

The words of the findings keep those the data card wrote about the same checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from logos_data.objects import Finding

_NAMED = 3  # the columns a sentence names; the others are counted
_SMALL_P = 0.001


@dataclass(frozen=True)
class Explanation:
    see: str
    why: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


# ---- words for numbers --------------------------------------------------------------------------


def names(columns: Sequence[str]) -> str:
    named = ", ".join(columns[:_NAMED])
    more = len(columns) - _NAMED
    if more <= 0:
        return named
    return f"{named} and {more} more column{'' if more == 1 else 's'}"


def count(value: Any) -> str:
    return "some" if value is None else f"{int(value):,}"


def share(value: Any) -> str:
    return "an unknown share" if value is None else f"{float(value):.1%}"


def p_text(value: Any) -> str:
    if value is None:
        return "no p value"
    p = float(value)
    return f"p below {_SMALL_P}" if p < _SMALL_P else f"p = {p:.3f}"


def rows_read(part: str) -> str:
    return "every row" if part == "all" else "the exploration part only (the rest stays sealed)"


# ---- the findings -------------------------------------------------------------------------------


#: a count of fewer rows than this is said as "fewer than" it: the rows could show one person
FEW = 5


def _of_rows(f: Finding, key: str, total: str = "n_rows") -> str:
    n = f.counts.get(key)
    said = f"fewer than {FEW}" if isinstance(n, int) and 0 < n < FEW else count(n)
    return f"{said} of {count(f.counts.get(total))} rows"


def _value(f: Finding) -> float:
    return float(f.statistics.get("value") or 0.0)


Sentence = Callable[[Finding], tuple[str, str]]


def _missing_word(f: Finding) -> tuple[str, str]:
    levels = f.counts.get("levels", {})
    words = ", ".join(f"“{w}” on {count(n)} rows" for w, n in levels.items())
    return (
        f"{f.columns[0]} writes a word for a missing value: {words}.",
        "A word for a missing value reads as a real answer unless someone says otherwise, so a "
        "summary or a model counts it as one more level.",
    )


def _end_code(f: Finding) -> tuple[str, str]:
    value = f.statistics.get("value")
    return (
        f"{f.columns[0]} holds {value:g} on {count(f.counts.get('n_rows'))} rows, far from its "
        "other values: it looks like a code, not a measure.",
        "A code read as a number pulls every mean and every fit towards it; what it stands for "
        "(not asked, not known, never contacted) is for the people who made the file to say.",
    )


def _zero_at_end(f: Finding) -> tuple[str, str]:
    return (
        f"{f.columns[0]} is 0 on {count(f.counts.get('n_rows'))} rows, below all its other values.",
        "A rare 0 below the rest may be a real zero or a value that was not taken: someone has "
        "to say which before it is analysed.",
    )


def _zero_inflation(f: Finding) -> tuple[str, str]:
    return (
        f"{f.columns[0]} is 0 on {_of_rows(f, 'n_zero')} ({share(_value(f))}), more than its "
        "other values suggest.",
        "A 0 may mean something different from a small amount (none used, not measured), so one "
        "summary of the whole column mixes two kinds of row.",
    )


def _floor_ceiling(f: Finding) -> tuple[str, str]:
    name = f.statistics.get("name")
    if name == "zero_share":
        return _zero_inflation(f)
    end = "lowest" if name == "floor_share" else "highest"
    return (
        f"{share(_value(f))} of the rows of {f.columns[0]} ({_of_rows(f, 'n_at_end')}) sit at "
        f"its {end} value.",
        "The scale cannot show differences beyond that end, so a relation with it looks flatter "
        "than it is.",
    )


def _rounding(f: Finding) -> tuple[str, str]:
    return (
        f"{f.columns[0]} ends in 0 or 5 far more often than chance on {_of_rows(f, 'n_on_five')} "
        f"(Whipple index {_value(f):.2f}).",
        "People likely rounded it, so it is less exact than it looks.",
    )


def _rare_event(f: Finding) -> tuple[str, str]:
    return (
        f"The rarer of the two values of {f.columns[0]} holds {_of_rows(f, 'n_minor')}"
        # the share of a count too small to say would give it back
        + ("." if 0 < (f.counts.get("n_minor") or 0) < FEW else f" ({share(_value(f))})."),
        "An analysis has few cases of it to learn from.",
    )


def _sparse_levels(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"{count(c.get('n_sparse'))} of the {count(c.get('n_levels'))} answers of {f.columns[0]} "
        f"are given by very few rows ({_of_rows(f, 'n_in_sparse')} in all).",
        "Those answers cannot be compared reliably.",
    )


def _ambiguous_dates(f: Finding) -> tuple[str, str]:
    formats = f.statistics.get("formats") or []
    how = (
        f"fit both {' and '.join(formats)}: no cell says which number is the day"
        if formats
        else "are written in more than one way"
    )
    return (
        f"The dates of {f.columns[0]} {how}.",
        "Read the wrong way, the rows are put in another order. Is it day first or month first? "
        "Record the answer in the column's meaning (dd/mm/yyyy or mm/dd/yyyy); until then no seal "
        "by time is recommended.",
    )


def _grouped_numbers(f: Finding) -> tuple[str, str]:
    marks = f.statistics.get("decimal_marks") or []
    how = (
        "They read as whole numbers (1,234 is 1234) or with a decimal comma (1.234): a document "
        "or the size of the others says which"
        if len(marks) > 1
        else f"Their decimal mark is '{marks[0]}'"
    )
    return (
        f"{f.columns[0]} holds numbers with a mark between their thousands, so its "
        f"{count(f.counts.get('n_rows'))} filled cells are read as text.",
        f"No mean or model reads them until they are cast to numbers (a cast step to float with "
        f"`decimal`). {how}.",
    )


def _mixed_types(f: Finding) -> tuple[str, str]:
    if "kept_as" in f.statistics:
        levels = f.counts.get("levels") or {}
        lost = f.counts["n_minority"]
        told = ", ".join(f"“{t}” on {count(n)} rows" for t, n in levels.items())
        rest = lost - sum(levels.values())
        if told and rest:
            told += f", and {count(rest) if rest >= FEW else 'a few'} in rarer texts"
        return (
            f"{f.columns[0]} is read as numbers, and {_of_rows(f, 'n_minority')} hold a text that "
            f"is no number{f': {told}' if told else ''}.",
            "Those cells are empty in the table; the file keeps their text. A bound such as <0.5 "
            "is a measured low value, not a missing one: say what each text means.",
        )
    return (
        f"{f.columns[0]} mixes numbers and words: the rarer kind is on "
        f"{_of_rows(f, 'n_minority')} ({share(_value(f))}).",
        "Those cells may be read as empty, or the whole column as text.",
    )


def _drift(f: Finding) -> tuple[str, str]:
    return (
        f"{f.columns[0]} changes from the start to the end of the file (Kolmogorov-Smirnov "
        f"distance {_value(f):.2f}).",
        "What was measured or who answered may have changed while the data were collected, or "
        "the file is sorted: a split by row order then puts unlike rows on each side.",
    )


def _linear_combination(f: Finding) -> tuple[str, str]:
    return (
        f"The other numeric columns almost reproduce {names(f.columns)} (variance inflation up "
        f"to {_value(f):.1f}).",
        "A model that uses them together cannot tell their effects apart.",
    )


def _cluster_icc(f: Finding) -> tuple[str, str]:
    group, *columns = f.columns
    return (
        f"Rows with the same value of {group} ({count(f.counts.get('n_units'))} values) are "
        f"alike on {names(columns)} (intraclass correlation up to {_value(f):.2f}).",
        "Such rows are not independent, so an analysis that treats them as independent is too "
        "sure of itself.",
    )


def _co_missing(f: Finding) -> tuple[str, str]:
    return (
        f"{names(f.columns)} are empty on largely the same rows.",
        "Read them as one gap, such as one block of a form that some people skipped.",
    )


def _little_mcar(f: Finding) -> tuple[str, str]:
    return (
        f"The empty cells of {names(f.columns)} do not look as if they fell completely at random "
        f"(Little's test, {p_text(f.statistics.get('p_value', f.statistics.get('value')))}).",
        "Which rows are empty depends on something, so leaving them out can bias an analysis.",
    )


def _change_point(f: Finding) -> tuple[str, str]:
    shares = f.statistics.get("at_share_of_rows") or []
    breaks = int(f.counts.get("n_breaks") or 0)
    places = ", ".join(f"{s:.0%}" for s in shares)
    return (
        f"The level of {f.columns[0]} shifts at {count(breaks)} place{'' if breaks == 1 else 's'} "
        f"along the file (after {places} of the rows).",
        "Rows before and after a shift may come from different times, places or ways of recording; "
        "one average over all of them mixes these.",
    )


def _multivariate_outlier(f: Finding) -> tuple[str, str]:
    learnt = f.statistics.get("fit_rows")
    how = f" What is usual was learnt from {count(learnt)} rows drawn at random." if learnt else ""
    return (
        f"{count(f.counts.get('n_flagged'))} of {count(f.counts.get('n_rows'))} rows are unusual "
        f"when {names(f.columns)} are read together.{how}",
        "Each value may be ordinary alone while their combination is rare; such rows can be "
        "errors, or the most interesting cases.",
    )


def _structured_text(f: Finding) -> tuple[str, str]:
    return (
        f"The text of {f.columns[0]} ({count(f.counts.get('n_levels'))} different answers) may "
        "hold a structure: an order, a range, or several values in one cell.",
        "Read as plain names, an order or a number written in the text is lost.",
    )


def _extreme_values(f: Finding) -> tuple[str, str]:
    apart, beyond = f.counts.get("n_apart"), f.counts.get("n_beyond")
    if not apart and not beyond:
        return (
            f"The values of {f.columns[0]} are strongly lopsided, with none far from the rest.",
            "The mean sits away from the typical value: the median says more.",
        )
    return (
        f"{f.columns[0]} has {count(apart or beyond)} values "
        + ("a gap parts from all the others." if apart else "far from the bulk of the column."),
        "A few far values can move a mean or a fitted line on their own; whether they are errors "
        "or real is for someone who knows the measure to say.",
    )


def _cross_rule(f: Finding) -> tuple[str, str]:
    family = f.statistics.get("family", "a rule")
    held = f"{names(f.columns)} follow {family} on most rows"
    if family in ("not_greater", "date_order") and len(f.columns) == 2:
        than = "later" if family == "date_order" else "larger"
        held = f"{f.columns[0]} is no {than} than {f.columns[1]} on almost every row"
    return (
        f"{held}, and "
        f"{count(f.counts.get('n_violations'))} of {count(f.counts.get('n_rows'))} rows break it.",
        "A rule that almost always holds and sometimes does not points to errors of entry or to "
        "rows of another kind.",
    )


def _key_candidate(f: Finding) -> tuple[str, str]:
    return (
        f"{f.columns[0]} is filled and different on every one of {count(f.counts.get('n_rows'))} "
        "rows: it can name a row.",
        "A key names rows; it is no measure, so it should not enter an analysis as one.",
    )


def _unit_candidate(f: Finding) -> tuple[str, str]:
    held = f.statistics.get("attributes_held")
    if held:
        varying = f.statistics.get("units_varying", {})
        fewest = min(varying, key=varying.get) if varying else None
        but = f"; {fewest} varies in {count(varying[fewest])} of them" if fewest is not None else ""
        return (
            f"{f.columns[0]} takes {count(f.counts.get('n_units'))} values over "
            f"{count(f.counts.get('n_rows'))} rows and {names(held)} is constant within each, but "
            f"the unit check needs {f.statistics.get('attributes_needed')} such columns{but}.",
            "Whether it names the unit is for someone who knows the data to say: declared the "
            "unit, its rows stay on one side of a split.",
        )
    return (
        f"{f.columns[0]} takes {count(f.counts.get('n_units'))} values over "
        f"{count(f.counts.get('n_rows'))} rows: it may name the unit measured several times.",
        "Rows of one unit are not independent: they belong on one side of a split.",
    )


def _repeated_configuration(f: Finding) -> tuple[str, str]:
    c = f.counts
    varies = f.statistics.get("varies", f.columns[0])
    return (
        f"{count(c.get('n_rows_in_repeated'))} of {count(c.get('n_rows'))} rows share their values "
        f"on every other column with another row and differ only in {varies}: "
        f"{count(c.get('n_configurations'))} configurations in all.",
        f"The same unit is measured at several {varies}: such rows are not independent, so a "
        "random split leaks one unit to both sides.",
    )


def _exact_duplicates(f: Finding) -> tuple[str, str]:
    alone = f.counts.get("n_only_in_copies")
    held = (
        f" {count(alone)} of them hold a value no other row of the table has."
        if alone is not None
        else ""
    )
    return (
        f"{count(f.counts.get('n_duplicates'))} rows repeat an earlier row exactly on every "
        f"column but the outcome, which this check does not read.{held} Whether the copies agree "
        "on the outcome is checked on the open rows, once the data is sealed.",
        "A copy counts the same case twice; whether it is a copy or two real cases that agree is "
        "for the people who made the file to say.",
    )


def _label_variant(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"{count(c.get('n_spelled_apart'))} of the {count(c.get('n_labels'))} answers of "
        f"{f.columns[0]} are written more than one way (case, spaces, a stray "
        f"mark or a typing slip); "
        f"{_of_rows(f, 'n_in_variants')} use a spelling other than the usual one.",
        "Each spelling counts as an answer of its own unless they are joined.",
    )


def _unit_scale(f: Finding) -> tuple[str, str]:
    s = f.statistics
    side = "above" if s.get("side") == "above" else "below"
    measured = ""
    if s.get("edges") and s.get("quartiles"):
        (last, first), (q1, q3) = s["edges"], s["quartiles"]
        measured = (
            f" Brought back, their median is {s.get('back_median'):g}, between the quartiles of "
            f"the rest ({q1:g} and {q3:g}); no row lies between {last:g}, the last of the rest, "
            f"and {first:g}, the first of them: a tail of real values seldom leaves such a gap."
        )
    return (
        f"{_of_rows(f, 'n_scaled')} of {f.columns[0]} sit {s.get('power'):g} times {side} the "
        f"rest, and divided by {s.get('power'):g} they sit among the others: the mark of "
        f"another unit. The values {side} {s.get('bound'):g} are those rows.{measured}",
        f"Read as they are, those rows are {s.get('power'):g} times what they would be in the "
        "column's unit.",
    )


def _scale_spread(f: Finding) -> tuple[str, str]:
    s = f.statistics
    return (
        f"The range of {f.columns[0]} ({s.get('largest_range'):g}) is {s.get('ratio'):,.0f} times "
        f"that of {f.columns[1]} ({s.get('smallest_range'):g}).",
        "A method that measures distances or penalises sizes weighs the wide column far more "
        "unless the columns are put on one scale.",
    )


def _sorted_by_outcome(f: Finding) -> tuple[str, str]:
    return (
        f"The row order follows {f.columns[0]} (strength {_value(f):.2f}, 1 for a file sorted by "
        "it).",
        "A change along the rows is then the sort, not time: a split by row order puts the "
        "classes on different sides.",
    )


def _outcome_profile(f: Finding) -> tuple[str, str]:
    shares = f.statistics.get("shares")
    copies = ""
    if f.counts.get("n_copy_groups"):
        copies = (
            f" Of {count(f.counts['n_copy_groups'])} groups of rows equal on every other column, "
            f"{count(f.counts.get('n_copy_groups_apart'))} hold more than one value of it; "
            f"{count(f.counts.get('n_copies_with_outcome'))} rows repeat an earlier one on every "
            "column, the outcome included."
        )
    if shares:
        parts = ", ".join(f"{k} {share(v)}" for k, v in shares.items())
        return (
            f"{f.columns[0]} on {count(f.counts.get('n_filled'))} rows: {parts}.{copies}",
            "The share of each class sets what a model must beat: always answering the largest "
            "class is already right that often.",
        )
    q = f.statistics.get("quantiles_0_25_50_75_100") or [None] * 5
    n = f.counts.get("n_doubtful")
    doubtful = f" {count(n)} values may be no real value of it: negative, or a code." if n else ""
    return (
        f"{f.columns[0]} runs from {q[0]} to {q[4]}, half of its rows between {q[1]} "
        f"and {q[3]}.{doubtful}{copies}",
        "Its spread is the yardstick of any error a model makes on it.",
    )


def _outcome_association(f: Finding) -> tuple[str, str]:
    column, outcome = f.columns
    return (
        f"{column} is related to {outcome} beyond what chance gives the best of all columns "
        f"({p_text(f.statistics.get('p_value'))}, noise bar {f.statistics.get('noise_bar'):.2g}).",
        "It was found by looking: a hypothesis to test on the rows kept aside, not a result.",
    )


def _noise_reference(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"{count(c.get('n_above_noise'))} of {count(c.get('n_tested'))} columns beat the noise "
        "bar of the outcome.",
        "The bar is what the best of all columns reaches when the outcome is shuffled: a column "
        "under it is no lead.",
    )


def _time_gaps(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"{f.columns[0]} misses {count(c.get('n_missing_times'))} times of its own step in "
        f"{count(c.get('n_gaps'))} gaps, and {count(c.get('n_off_step'))} of its steps fall off "
        f"that step, over {count(c.get('n_times'))} distinct times.",
        "A method that reads the rows as evenly spaced counts a gap as no time at all; whether "
        "nothing was observed then or nothing was meant to be is for the source to say.",
    )


def _unit_time_duplicate(f: Finding) -> tuple[str, str]:
    return (
        f"{count(f.counts.get('n_rows_repeating'))} rows share their unit and their time "
        f"({names(f.columns)}) with another row.",
        "A unit observed twice at one time is a copy, a correction or two records; the analysis "
        "counts it twice unless someone says which.",
    )


def _unit_time_unordered(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"In {count(c.get('n_units_unordered'))} of {count(c.get('n_units'))} units the rows go "
        "back in time along the file.",
        "A step that reads a unit's rows in file order (a lag, a change since last time) is then "
        "wrong: sort by the time within each unit first.",
    )


def _attrition(f: Finding) -> tuple[str, str]:
    c = f.counts
    after = ", ".join(
        f"{count(n)} after {t}" for t, n in (f.statistics.get("left_after") or {}).items()
    )
    return (
        f"{count(c.get('n_units_left'))} of {count(c.get('n_units'))} units are last seen before "
        f"the last time: {after}.",
        "Units that leave are seldom like those that stay: an estimate over the later times "
        "describes the stayers unless the leaving is accounted for.",
    )


def _unit_attribute_varies(f: Finding) -> tuple[str, str]:
    c = f.counts
    unit = ", ".join(f.columns[1:])
    return (
        f"{f.columns[0]} is constant within {share(f.statistics.get('constant_share'))} of the "
        f"units of {unit}, but varies within {count(c.get('n_units_varying'))} of them.",
        "An attribute of the unit that changes inside it is an error of entry or a real change; "
        "a model of the unit's level reads only one value.",
    )


def _invalid_weights(f: Finding) -> tuple[str, str]:
    c = f.counts
    return (
        f"{count(c.get('n_invalid'))} of {count(c.get('n_rows'))} rows of {f.columns[0]} cannot "
        f"weigh a row: {count(c.get('n_zero'))} zero, {count(c.get('n_negative'))} negative, "
        f"{count(c.get('n_empty'))} empty.",
        "A weight of zero or below drops or reverses a row in every weighted estimate; whether "
        "the row is out of scope or the weight is wrong is for the survey's documents to say.",
    )


def _clear(f: Finding) -> tuple[str, str]:
    return (
        f"The check {f.check} read {names(f.columns) or 'the table'} and found nothing.",
        "A check that ran and found nothing is evidence too: no finding never reads as no look.",
    )


def _skipped(f: Finding) -> tuple[str, str]:
    reason = f.statistics.get("reason", "no reason given")
    return (
        f"The check {f.check} did not judge {names(f.columns) or 'the table'}: {reason}.",
        "What was not checked is a limit of what the data card can say.",
    )


SENTENCES: dict[str, Sentence] = {
    "missing_word": _missing_word,
    "end_code": _end_code,
    "zero_at_end": _zero_at_end,
    "zero_inflation": _zero_inflation,
    "floor_ceiling": _floor_ceiling,
    "rounding": _rounding,
    "rare_event": _rare_event,
    "sparse_levels": _sparse_levels,
    "mixed_types": _mixed_types,
    "ambiguous_dates": _ambiguous_dates,
    "grouped_numbers": _grouped_numbers,
    "drift": _drift,
    "linear_combination": _linear_combination,
    "cluster_icc": _cluster_icc,
    "co_missing": _co_missing,
    "little_mcar": _little_mcar,
    "extreme_values": _extreme_values,
    "change_point": _change_point,
    "multivariate_outlier": _multivariate_outlier,
    "structured_text_candidate": _structured_text,
    "cross_rule": _cross_rule,
    "key_candidate": _key_candidate,
    "unit_candidate": _unit_candidate,
    "repeated_configuration": _repeated_configuration,
    "exact_duplicates": _exact_duplicates,
    "scale_spread": _scale_spread,
    "label_variant": _label_variant,
    "unit_scale": _unit_scale,
    "sorted_by_outcome": _sorted_by_outcome,
    "outcome_profile": _outcome_profile,
    "outcome_association": _outcome_association,
    "noise_reference": _noise_reference,
    "time_gaps": _time_gaps,
    "unit_time_duplicate": _unit_time_duplicate,
    "unit_time_unordered": _unit_time_unordered,
    "attrition": _attrition,
    "unit_attribute_varies": _unit_attribute_varies,
    "invalid_weights": _invalid_weights,
    "clear": _clear,
    "skipped": _skipped,
}


def _numbers(f: Finding) -> str:
    shown = {**f.counts, **{k: v for k, v in f.statistics.items() if k != "levels"}}
    return ", ".join(f"{k} {v}" for k, v in shown.items())


def finding_detail(f: Finding) -> str:
    params = ", ".join(f"{k} {v}" for k, v in f.params.items())
    parts = [
        f"check {f.check} version {f.check_version}",
        f"read {rows_read(f.part)}",
        f"finding {f.id}",
    ]
    if params:
        parts.append(f"parameters: {params}")
    if f.seed is not None:
        parts.append(f"seed {f.seed}")
    numbers = _numbers(f)
    if numbers:
        parts.append(f"numbers: {numbers}")
    return "; ".join(parts) + "."


def finding(f: Finding) -> Explanation:
    """The three levels of one finding. A kind with no template of its own is told by its check
    and its numbers, and so is a finding of the agent: it may take a kind of the library, but
    its numbers are its own, not the ones the template reads."""
    make = None if f.source == "agent" else SENTENCES.get(f.kind)
    if make is None:
        see = f"The check {f.check} found {f.kind.replace('_', ' ')} in {names(f.columns)}."
        why = "What it means for the question is for someone to judge from the numbers below."
    else:
        see, why = make(f)
    return Explanation(see, why, finding_detail(f))


def levels(f: Finding, sources: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
    """The three levels as the interface reads them: one sentence, one paragraph, and the
    technical account with its sources (the check first, then the ``sources`` given: the quoted
    documents of the columns)."""
    told = finding(f)
    check = {"check": f.check, "version": f.check_version, "finding": f.id}
    return {
        "short": told.see,
        "paragraph": f"{told.see} {told.why}",
        "technical": {"text": told.detail, "sources": [check, *sources]},
    }


#: The ways a finding of each kind can be read. None of them is chosen by code: the finding stays
#: ``unknown`` until a document or a person says which holds. A kind that is a measure only, or a
#: check that found nothing or did not run, has no reading to choose.
READINGS: dict[str, tuple[str, ...]] = {
    "missing_word": ("The word means the value is missing.", "The word is a real answer."),
    "end_code": ("The value is a code (not asked, not known, never).", "It is a real measure."),
    "zero_at_end": ("The 0 is a real zero.", "The 0 stands for a value not taken."),
    "zero_inflation": ("The zeros are a real group of rows.", "The zeros stand for no value."),
    "floor_ceiling": ("Many rows really sit at that end.", "The scale cuts off what lies beyond."),
    "rounding": ("People rounded the value.", "The measure only comes in steps of five."),
    "rare_event": ("The event is rare in the population.", "The rows were selected that way."),
    "sparse_levels": ("The answers are rare but real.", "Some are other spellings of one answer."),
    "label_variant": ("The spellings are one answer.", "They are different answers."),
    "unit_scale": ("Those rows are in another unit.", "They are real values that far away."),
    "ambiguous_dates": ("The day comes first.", "The month comes first."),
    "grouped_numbers": ("The cells are amounts.", "The cells are codes."),
    "mixed_types": ("The words are codes for a missing value.", "The column holds two measures."),
    "drift": (
        "What was measured or who answered changed over the collection.",
        "The file is sorted by something.",
    ),
    "linear_combination": ("One column is computed from the others.", "They measure one thing."),
    "cluster_icc": ("The rows of a group are not independent.", "The group stands for a measure."),
    "co_missing": ("One block of the form was skipped.", "One source did not supply these rows."),
    "little_mcar": (
        "Which cells are empty depends on other columns.",
        "It depends on the missing value itself or on something not in the file.",
    ),
    "extreme_values": ("The far values are errors of entry.", "They are real, rare cases."),
    "cross_rule": ("The rows that break the rule are errors.", "They are rows of another kind."),
    "key_candidate": ("The column identifies the row.", "It is a measure that never repeats."),
    "unit_candidate": ("The column names a unit measured again.", "It is a category."),
    "repeated_configuration": (
        "One unit is measured several times.",
        "Different units agree on every other column.",
    ),
    "exact_duplicates": ("The rows are copies of one case.", "They are two cases that agree."),
    "sorted_by_outcome": ("The file was sorted by the outcome.", "The outcome changed over time."),
    "time_gaps": ("Nothing was observed at those times.", "Nothing was meant to be (the design)."),
    "unit_time_duplicate": ("The rows are copies or corrections.", "They are two real records."),
    "attrition": ("The units dropped out.", "Their part of the study ended by design."),
    "unit_attribute_varies": (
        "Some units hold an error of entry.",
        "The attribute really changed.",
    ),
    "invalid_weights": ("The weights are wrong.", "The rows are out of scope on purpose."),
    "outcome_association": (
        "The column carries information known before the outcome.",
        "It is recorded after, or because of, the outcome.",
        "It is chance among many columns looked at.",
    ),
}


def readings(f: Finding) -> list[str] | None:
    found = READINGS.get(f.kind)
    return None if found is None else list(found)
