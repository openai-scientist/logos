"""What the researcher is told without asking, worked out by code: how their file was read, the few
questions only they can answer, a first picture of what they compare, and a change to their data in
the words of a question. Nothing here stops the work."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from logos_data.harmonise import numbers_of
from logos_data.kinds import among
from logos_data.objects import Finding, Look
from logos_data.reads import UNSEALED, date_orders_of, lineage
from logos_dataset.cleaning import Cleaning
from logos_dataset.context import CONTRACT, context_of
from logos_dataset.dictionary import meanings
from logos_dataset.explain import amount as number
from logos_dataset.runs import add_run
from logos_dataset.seal import SealGate, orders, unsure_dates
from logos_dataset.steps import STEP_WORDS

#: the names of one kind written into a sentence; the rest are counted
NAMED = 8
#: the most groups a first picture compares
GROUPS = 6
#: a whole number with no more different values than this may be a code
FEW = 8
FIRST_LOOK = "logos_dataset.first_look"
#: a text cell that is an amount with its sign (``€ 26.04``, ``12%``)
_AMOUNT = r"^\s*(?:[$€£¥₫]\s*-?\d[\d.,\s]*|-?\d[\d.,\s]*[$€£¥₫%])\s*$"

#: a cell that is a date and nothing else, but for an hour
_DATED = r"\d{1,4}([-/.])\d{1,2}\1\d{1,4}(?:[ T].*)?"


def _names(columns: Sequence[str]) -> str:
    more = len(columns) - NAMED
    return ", ".join(columns[:NAMED]) + (f" and {more} more" if more > 0 else "")


def _says(text: str, source: str = "read from your file") -> dict[str, str]:
    return {"says": text, "source": source, "ref": ""}


def _findings(cleaning: Cleaning, kind: str) -> list[Finding]:
    return [f for f in cleaning.findings() if f.kind == kind and f.source != "rejected"]


# ---- how the file was read ----------------------------------------------------------------------


def _emptied(cleaning: Cleaning) -> tuple[list[str], list[str]]:
    """The cells left empty since they are no number, by column with the texts enough rows hold,
    and the texts among them that say a value is only beyond a limit."""
    cells = cleaning.version.reader_options.get("unreadable_by_column") or {}
    said, beyond = [], []
    for column, lost in cells.items():
        texts = lost.get("texts", {}) if isinstance(lost, Mapping) else {}
        n = lost["cells"] if isinstance(lost, Mapping) else lost
        if column in cleaning.protected:
            texts = {}
        named = [f'{k} saying "{t}"' for t, k in texts.items()]
        rest = f", {', '.join(named)}" if named else ""
        if list(texts.values()) == [n]:
            rest = f' saying "{next(iter(texts))}"'
        said.append(f"{column} ({n:,} {'cell' if n == 1 else 'cells'}{rest})")
        beyond += [f'"{t}" in {column}' for t in texts if t[:1] in "<>≤≥"]
    return said, beyond


def _several_ways(cells: pd.Series, day_first: bool | None) -> list[str]:
    """Two dates of a column of text whose dates are written in several ways, one of each way;
    none when one way reads it, or when it is not a column of dates."""
    if unsure_dates(cells, day_first) is None or orders(cells, day_first):
        return []
    text = cells.astype(str).str.strip()
    dated = text[text.str.fullmatch(_DATED)]
    if len(dated) <= 0.9 * len(text):  # a note that holds a date is no date
        return []
    ways = dated.groupby(dated.str.replace(r"\d+", "9", regex=True)).agg(["size", "first"])
    return list(ways.sort_values("size", ascending=False)["first"].head(2))


def how_read(cleaning: Cleaning, name: str, details: Mapping[str, Any]) -> dict[str, Any]:
    """The card right after the upload: the size of the table, how each column was read, what was
    left empty, and only where two readings fit, the question. ``details``: what the Intake
    recorded of its reading."""
    frame, said = cleaning.frame, date_orders_of(cleaning.record, cleaning.version.id)
    grouped = {f.columns[0]: f.statistics["decimal_marks"]
               for f in _findings(cleaning, "grouped_numbers")}  # fmt: skip
    commas = list(details.get("decimal_comma_columns") or [])
    kinds: dict[str, list[str]] = {}
    first: dict[str, list[str]] = {}
    unsure = []
    mixed: list[str] = []
    partly: list[str] = []
    points = False
    for column in map(str, frame.columns):
        cells = frame[column].dropna()
        if pd.api.types.is_bool_dtype(cells):
            kind = "Yes or no"
        elif pd.api.types.is_datetime64_any_dtype(cells):
            kind = "Dates"
        elif pd.api.types.is_numeric_dtype(cells):
            whole = bool((cells % 1 == 0).all())
            few = whole and column not in cleaning.protected and cells.nunique() <= FEW
            kind = "Whole numbers with few values, perhaps codes" if few else "Numbers"
            points |= not whole and column not in commas
        elif column in grouped or cells.astype(str).str.match(_AMOUNT).mean() > 0.5:
            kind = "Numbers still written as text"
        elif ways := _several_ways(cells, said.get(column)):
            kind = "Dates"
            mixed.append(f"{column} ({' and '.join(ways)})")
        elif found := orders(cells, said.get(column)):
            kind = "Dates"
            if len(found) > 1:
                unsure.append(date_question(cleaning, column)["question"])
            elif found[0].startswith(("%d", "%m")):
                first.setdefault("day" if found[0][1] == "d" else "month", []).append(column)
        else:
            kind = "Words or codes, kept as written"
            if 0 < (numbers := int(numbers_of(cells).notna().sum())) < len(cells):
                partly.append(f"{column} ({numbers:,} of its {len(cells):,} filled cells)")
        kinds.setdefault(kind, []).append(column)
    lines = [f"{kind}: {_names(columns)}." for kind, columns in kinds.items()]
    if others := [s for s in details.get("sheets") or [] if s != details["sheet"]]:
        lines.insert(
            0, f"This is the sheet {details['sheet']}. The file also holds: {', '.join(others)}."
        )
    if partly:
        lines.append(
            f"Kept as words, though some cells are numbers: {_names(partly)}. Nothing in them was "
            "emptied: whether they become numbers, and what the words mean, is decided with you."
        )
    if mixed:
        lines.append(
            f"Dates written in more than one way: {'; '.join(mixed)}. They need writing one way "
            "before their order or the time between them can be used."
        )
    lines += [f"In {_names(cs)}, the {which} comes first." for which, cs in first.items()]
    if commas:
        lines.append(f"In {_names(commas)}, the comma is the decimal mark (6,2 is 6.2).")
    for column, marks in grouped.items():
        # one reading fits the column, or the rest of the file shows its decimal mark
        mark = marks[0] if len(marks) == 1 else "," if commas and not points else "."
        if len(marks) > 1 and commas and points or len(marks) > 1 and not (commas or points):
            unsure.append(
                f"I read 1,234 in {column} as one thousand two hundred and thirty-four, because "
                "every comma has exactly three figures after it. Is that right?"
            )
            continue
        other = "comma" if mark == "." else "point"
        lines.append(f"In {column}, the {other} marks the thousands.")
    lost, beyond = _emptied(cleaning)
    if lost:
        lines.append(f"Left empty, as they are no number: {'; '.join(lost)}.")
    if beyond:
        lines.append(
            f"{_names(beyond)} is a value beyond a limit, not a missing one: the cells are empty "
            "for now, and what they said is kept."
        )
    rows, columns = frame.shape
    return {
        "headline": f"I read {name}: {rows:,} rows and {columns:,} columns.",
        "evidence": [_says(line) for line in lines],
        "picture": None,
        "unsure": " ".join(unsure),
        "undo": "Your file is unchanged. If a column was read wrong, tell me which.",
    }


# ---- the questions only the researcher can answer -----------------------------------------------


def _day_first(cleaning: Cleaning, column: str) -> tuple[bool, str]:
    """How the dates of ``column`` are best read while nobody says it, and why."""
    said = date_orders_of(cleaning.record, cleaning.version.id)
    others: dict[str, str] = {}
    for name in map(str, cleaning.frame.columns):
        found = [] if name == column else orders(cleaning.frame[name].dropna(), said.get(name))
        if len(found) == 1 and found[0].startswith(("%d", "%m")):
            others.setdefault(found[0][1], name)
    if len(others) == 1:
        (first, name), = others.items()
        return first == "d", f"the dates of {name}, in the same file, only read that way"
    return True, "most of the world writes the day first, and nothing in the file says otherwise"


def date_question(cleaning: Cleaning, column: str) -> dict[str, Any]:
    day, why = _day_first(cleaning, column)
    return {
        "column": column,
        "question": f"I read 03/04/2024 in {column} as {'3 April' if day else '4 March'}, "
        f"because {why}. Is that right?",
        "record": "data_describe_columns with its day_first",
    }


def _coded(cleaning: Cleaning) -> tuple[str, str] | None:
    """The two levels of a coded outcome (0 and 1, N and Y), the lower first; None when it has
    other levels or they are words. Read from the profile of the open rows, never the table."""
    found = [f for f in _findings(cleaning, "outcome_profile") if f.columns == [cleaning.outcome]]
    levels = [str(x) for x in (found[-1].counts.get("levels") or {})] if found else []
    if len(levels) != 2 or not all(re.fullmatch(r"-?\d+(\.0)?|[A-Za-z]", x) for x in levels):
        return None
    low, high = sorted(levels, key=lambda x: (float(x) if x[-1].isdigit() else 0, x))
    return low, high


def event_question(cleaning: Cleaning) -> dict[str, Any] | None:
    """What a coded outcome counts, as it is best read, until its event is declared."""
    levels = _coded(cleaning) if cleaning.outcome else None
    if levels is None or cleaning.positive() is not None:
        return None
    column = str(cleaning.outcome)
    low, high = levels
    said = next((m.meaning for m in meanings(cleaning) if m.column == column), "")
    why = f"the file marks it {low} or {high}, and {high} is the usual mark for yes"
    if said:
        why = f'it is described as "{said if len(said) <= 80 else said[:79] + "…"}", and {why}'
    return {
        "column": column,
        "question": f"I take {high} in {column} to mean it happened and {low} that it did not, "
        f"because {why}. Is that right?",
        "record": "data_declare_outcome with the level as positive",
    }


def _ranges(cleaning: Cleaning) -> list[Finding]:
    """Every range the outcome was said to keep to."""
    return [
        f for f in cleaning.findings()
        if f.check == "agent:valid_range" and f.columns == [cleaning.outcome]
    ]  # fmt: skip


def outcome_bounds(cleaning: Cleaning) -> Finding | None:
    """What the outcome was last said to be able to be, checked against its rows: a range someone
    said is not replaced by one the assistant reasoned out, nor by an older one classified since."""
    said = _ranges(cleaning)
    every = list(cleaning.record.items(Finding))
    first = {f.id: i for i, f in reversed(list(enumerate(every)))}
    return max(
        said,
        key=lambda f: (
            f.statistics["range_source"]["kind"] not in ("reasoning", CONTRACT),
            f.statistics["range_source"]["kind"] != CONTRACT,  # what they answered goes before it
            min(first[i] for i in {f.id, *lineage(f, every)} & first.keys()),
        ),
        default=None,
    )


def range_question(cleaning: Cleaning) -> dict[str, Any] | None:
    """What a numeric outcome can be, asked with its ends on the open rows, until a range of it is
    recorded after asking: the limits of the data contract settle neither what is real nor that the
    unit is one. The file cannot tell a price of 0 from a price nobody knew, nor pounds from
    kilograms (a factor of 2.2 leaves a weight among the others), and they can."""
    found = [f for f in _findings(cleaning, "outcome_profile") if f.columns == [cleaning.outcome]]
    ends = found[-1].statistics if found else {}
    said = [f for f in _ranges(cleaning) if f.statistics["range_source"]["kind"] != CONTRACT]
    if not ends.get("lowest") or said:
        return None
    (low, rows_low), (high, rows_high) = ends["lowest"][0], ends["highest"][0]
    _, q1, _, q3, _ = ends["quantiles_0_25_50_75_100"]
    n = found[-1].counts["n_filled"]
    # one amount written again and again among amounts that hardly repeat; the ends are asked anyway
    (pile, held), *others = ends.get("commonest") or [(low, 0)]
    next_most = others[0][1] if others else held
    odd = pile not in (low, high) and held >= cleaning.p.min_cell * next_most
    piled = (
        f" Also, {number(pile)} stands in {held:,} rows, while no other value stands in more than "
        f"{next_most:,}: is it a real amount each time, or was it written where the amount was "
        "not known?"
    )
    return {
        "column": str(cleaning.outcome),
        "question": f"The lowest {cleaning.outcome} in the file is {number(low)} ({rows_low:,} of "
        f"{n:,} rows) and the highest {number(high)} ({rows_high:,}), while half of the rows lie "
        f"between {number(q1)} and {number(q3)}. Can the lowest and the highest be real, and "
        f"between what values would you expect it?{piled if odd else ''} Was it measured and "
        "typed in one and the same unit in every row? \"I do not know\" is an answer too.",
        "record": "data_look_at_outcome with range, both bounds in one call; where they do not "
        "know, the file's own ends as the bounds and that nobody knows as the reason; a value they "
        "say was written for an unknown amount: data_propose that it is missing; one named here "
        "that they cannot say is real: in doubted of the same call, which keeps it and has the "
        "result given without it as well; rows they say are in another unit: as the Skill "
        "dataset-context says",
    }


def questions(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The readings that change the result and that nobody has settled, each put as a question."""
    said = date_orders_of(cleaning.record, cleaning.version.id)
    dates = [
        date_question(cleaning, f.columns[0])
        for f in _findings(cleaning, "ambiguous_dates")
        if len(f.statistics.get("formats") or []) > 1 and f.columns[0] not in said
    ]
    of_outcome = (event_question(cleaning), range_question(cleaning)) if cleaning.outcome else ()
    return [*dates, *(q for q in of_outcome if q)]


def in_words(question: Mapping[str, Any]) -> str:
    """The reading as work for the assistant: checked in the sources, put to the researcher,
    recorded either way."""
    return (
        f"Settle how {question['column']} is read. A source or the researcher's words that say it "
        "settle it; else ask them in these words (ask_researcher, fact), corrected by what you "
        f'know: "{question["question"]}" Record it with {question["record"]}, citing who said it, '
        "or as assumed while nobody did"
    )


# ---- the first picture --------------------------------------------------------------------------


def _groups(values: pd.Series, least: int) -> pd.Series:
    """Each row's group: a level of the column, or for many numbers a quarter of its range."""
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > GROUPS:
        cut = pd.qcut(values.astype("Float64").astype(float), 4, duplicates="drop")
        return cut.map(lambda x: f"{x.left:.4g} to {x.right:.4g}").astype("string")
    text = values.astype("string").str.strip()
    # spellings apart only in capitals are one group, under the one most rows hold
    folded = text.str.casefold()
    text = folded.map(text.groupby(folded).agg(lambda x: x.value_counts().index[0]))
    counts = text.value_counts()
    return text.where(text.isin(counts[counts >= least].index[:GROUPS]))


def _one_spelling(values: pd.Series) -> list[str]:
    """What the card says when ``_groups`` put spellings together."""
    text = values.dropna().astype("string").str.strip()
    if text.str.casefold().nunique() == text.nunique():
        return []
    return [f"In {values.name}, spellings apart only in capitals are counted as one group."]


def _picture(title: str, unit: str, items: list[tuple[str, float]]) -> dict[str, Any]:
    return {"form": "bars", "title": title, "source": "", "unit": unit, "mark": None,
            "mark_label": "",
            "items": [{"label": k, "value": v, "low": None, "high": None, "stands_out": False}
                      for k, v in items]}  # fmt: skip


def table_read(cleaning: Cleaning) -> str:
    """Which version of the data a figure of now reads, as the researcher knows it."""
    steps = cleaning.recipe()
    if not steps:
        return "your file as uploaded, before any change"
    kinds = dict.fromkeys(STEP_WORDS.get(s["kind"], s["kind"]) for s in steps)
    changes = "1 approved change" if len(steps) == 1 else f"{len(steps)} approved changes"
    return f"your table after {changes} ({', '.join(kinds)})"


def _kept(cleaning: Cleaning, card: dict[str, Any], reads: bool) -> dict[str, Any]:
    """The card with its numbers on a run of the record: a person sees no number nobody counted."""
    drawn = {i["label"]: i["value"] for i in card["picture"]["items"]}
    run = add_run(
        cleaning.record, command=card["picture"]["title"], image=FIRST_LOOK, status="ok",
        version_id=cleaning.version.id, reads_outcome=reads,
        output={"table": table_read(cleaning), "groups": drawn},
    )  # fmt: skip
    card["picture"] |= {"source": run.id, "reads": table_read(cleaning)}
    return card


def groups_card(cleaning: Cleaning, column: str) -> dict[str, Any] | None:
    """What will be compared, before the outcome is read: the rows of each group."""
    counts = _groups(cleaning.frame[column], cleaning.p.min_cell).value_counts()
    if len(counts) < 2:
        return None
    n = len(cleaning.frame)
    left = n - int(counts.sum())
    says = [f"Counted in all {n:,} rows of {table_read(cleaning)}."]
    says += _one_spelling(cleaning.frame[column])
    if left:
        says.append(f"{left:,} rows are empty or in smaller groups.")
    says.append(f"No {cleaning.outcome} is compared yet: the data are repaired first, blind.")
    return _kept(cleaning, {
        "headline": f"First, what you compare: the rows by {column}.",
        "evidence": [_says(x, "counted in the table") for x in says],
        "picture": _picture(f"Rows by {column}", "rows",
                            [(str(k), int(v)) for k, v in counts.items()]),
        "unsure": "", "undo": "",
    }, False)  # fmt: skip


def comparison_state(cleaning: Cleaning, column: str) -> str:
    """What the comparison rests on: a change of it makes the picture out of date."""
    seal = cleaning.seal
    steps = [s["step"] for s in cleaning.recipe()]
    return "|".join(map(str, (cleaning.version.id, seal and seal.id, cleaning.outcome, column,
                              cleaning.positive(), *steps)))  # fmt: skip


def comparison_card(cleaning: Cleaning, column: str, again: bool = False) -> dict[str, Any] | None:
    """The first picture of the outcome over the groups, on the open rows of the table as it is
    now. ``again``: one was shown before the table changed."""
    outcome = str(cleaning.outcome)
    whole = cleaning.exploration(cleaning.tier2(cleaning.head()))
    if column not in whole.columns or outcome not in whole.columns:
        return None
    event = cleaning.positive()
    numeric = pd.api.types.is_numeric_dtype(whole[outcome]) and event is None
    if not numeric and event is None or numeric and _coded(cleaning):
        return None  # a rate of an event nobody named
    gate = SealGate(cleaning.frame, cleaning.seal, cleaning.record, allow_unsealed=True)
    rows = gate.exploration("first_look", [outcome, column])
    table = whole.loc[whole.index.isin(rows.index), [outcome, column]].dropna()
    groups = _groups(table[column], cleaning.p.min_cell)
    if numeric:
        by = table[outcome].astype(float).groupby(groups)
        found, what = by.median(), f"middle {outcome}"
        if found.nunique() < 2:
            found, what = by.mean(), f"average {outcome}"
        shown = {str(k): float(f"{v:.6g}") for k, v in found.items()}
        unit = next((m.unit for m in meanings(cleaning) if m.column == outcome and m.unit), "")
        said = {k: f"{v:,.6g}" for k, v in shown.items()}
    else:
        same = table[outcome].astype("string").str.removesuffix(".0") == str(event)
        shown = {str(k): round(100 * v, 1) for k, v in same.groupby(groups).mean().items()}
        what, unit = f"share with {outcome} {event}", "%"
        said = {k: f"{v:g}%" for k, v in shown.items()}
    if len(shown) < 2:
        return None
    high, low = max(shown, key=shown.get), min(shown, key=shown.get)  # type: ignore[arg-type]
    start = "Read again, as the table changed" if again else "First look"
    says = [
        f"Read from {table_read(cleaning)}.",
        f"{len(rows):,} of {len(cleaning.frame):,} rows are open; the others stay unread for one "
        "final check."
        if len(rows) < len(cleaning.frame)
        else f"All {len(rows):,} rows are open.",
    ]
    says += _one_spelling(table[column])
    if again:
        says.append("Figures shown before this change no longer hold.")
    return _kept(cleaning, {
        "headline": f"{start}, not a fair comparison yet: the {what} is {said[high]} for {column} "
        f"{high} and {said[low]} for {low}.",
        "evidence": [_says(x, "counted in the table") for x in says],
        "picture": _picture(f"{what[0].upper()}{what[1:]} by {column}", unit or "",
                            list(shown.items())),
        "unsure": f"The groups may differ in more than {column}. The study compares like with "
        "like next.",
        "undo": "",
    }, True)  # fmt: skip


def first_picture(
    cleaning: Cleaning, shown: Mapping[str, Any] | None, opened: bool
) -> dict[str, Any] | None:
    """The next picture due, with its ``key`` and ``column``: the groups, which read no outcome,
    then the outcome over them once its rows are sealed or were read with no seal. A look at the
    outcome before the repairs are chosen would mark each repair as chosen after it, and could
    sway the person who approves them, so the comparison waits until they are (``opened``).
    The column is the one the agent recorded that the question compares (``DataContext``): with
    none, nothing is drawn. ``shown``: the last picture given."""
    if cleaning.outcome is None:
        return None
    context = context_of(cleaning.record)
    column = shown["column"] if shown else context.compares if context else ""
    if column not in cleaning.frame.columns or column in cleaning.protected:
        return None
    before = str(shown["key"]) if shown else ""
    follows = before.startswith("comparison:")
    readable = cleaning.seal is not None or any(
        x.seal == UNSEALED
        for x in cleaning.record.items(Look)  # type: ignore[attr-defined]
    )
    if readable and (opened or follows) and all(s.state != "proposed" for s in cleaning.steps()):
        key = f"comparison:{comparison_state(cleaning, column)}"
        if key != before and (card := comparison_card(cleaning, column, follows)):
            return {**card, "key": key, "column": column}
    if not shown and (card := groups_card(cleaning, column)):
        return {**card, "key": f"groups:{column}", "column": column}
    return None


# ---- a change to the data, as a question --------------------------------------------------------

#: what the owner can know of values a factor apart
_FACTORS = {100: "typed in cents, or without the decimal point",
            1000: "typed in a unit a thousand times smaller (grams for kilograms)",
            10: "typed with the decimal point one place off",
            2.2046: "written in pounds, not kilograms",
            2.54: "written in centimetres, not inches"}  # fmt: skip


def step_question(
    step: Mapping[str, Any],
    rows: int,
    dropped: int = 0,
    least: int = 5,
    dates: Mapping[str, Mapping[str, int]] | None = None,
) -> str | None:
    """What only the owner of the data can say of a change, in their words; None when the change
    asks them for no fact. ``dates``: what a step that reads dates made of each column
    (``steps.dates_read``)."""
    n = f"{max(rows, dropped):,}" if max(rows, dropped) >= least else "A few"
    column = ", ".join(step.get("columns") or [])
    params, kind = step.get("params") or {}, step.get("kind")
    if kind == "convert_units" and (factor := float(params.get("factor") or 0)) > 0:
        times, way = (1 / factor, "high") if factor < 1 else (factor, "low")
        near = next((w for k, w in _FACTORS.items() if abs(times / k - 1) < 0.01), None)
        why = near if near and way == "high" else "written in another unit"
        return f"{n} values of {column} look {times:,.4g} times too {way}. Were they {why}?"
    if kind == "to_missing":
        ends = [f"{k} {params[k]:g}" for k in ("below", "above")
                if isinstance(params.get(k), int | float)]  # fmt: skip
        if values := params.get("values"):
            shown, more = [str(v) for v in values[:4]], len(values) - 4
            shown += [f"one of {more} other values"] if more > 0 else []
            shown += [f"a number {end}" for end in ends]
            stand = "Do these stand" if len(shown) > 1 else "Does it stand"
            return (
                f"{n} rows of {column} hold {' or '.join(shown)}{among(params.get('where'))}. "
                f"{stand} for no answer, not a real value?"
            )
        if ends:
            return (
                f"{n} values of {column} are {' or '.join(ends)}{among(params.get('where'))}. "
                "Can a real one be that, or are they mistakes?"
            )
    if kind == "map_values":
        pairs = list((params.get("mapping") or {}).items())[:3]
        return f"In {column}, do {', '.join(f'{a} and {b}' for a, b in pairs)} mean the same?"
    if dates:
        said = []
        for name, seen in dates.items():
            first, last, lost = (seen[k] for k in ("first_year", "last_year", "times_lost"))
            years = f"from {first} to {last}" if first != last else f"all in {last}"
            said.append(f"The dates of {name} are read as {years}")
            if lost:
                times = f"{lost:,}" if lost >= least else "a few"
                said[-1] += f", and {times} of them lose their time of day"
        return f"{'. '.join(said)}. Is that right?"
    if kind == "drop_duplicates":
        return f"{n} rows repeat another row. Was the same case entered twice?"
    if dropped:
        return f"{n} rows would be left out of the study. Is it right to go on without them?"
    return None
