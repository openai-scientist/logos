"""What the researcher is told without asking, worked out by code: how their file was read, the few
questions only they can answer, a first picture of what they compare, and a change to their data in
the words of a question. Nothing here stops the work."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from logos_data.objects import DocumentExtract, Finding, Limitation, Look
from logos_data.reads import UNSEALED, date_orders_of
from logos_dataset.cleaning import Cleaning
from logos_dataset.dictionary import (
    Document,
    add_document,
    meanings,
    propose_meaning,
)
from logos_dataset.runs import add_run
from logos_dataset.seal import SealGate, orders, unsure_dates
from logos_dataset.steps import STEP_WORDS

#: the names of one kind written into a sentence; the rest are counted
NAMED = 8
#: the most groups a first picture compares
GROUPS = 6
#: a whole number with no more different values than this may be a code
FEW = 8
#: The limitation of an outcome whose event nobody could confirm.
EVENT_UNSURE = "event_not_confirmed"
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
                unsure.append(date_question(column)["question"])
            elif found[0].startswith(("%d", "%m")):
                first.setdefault("day" if found[0][1] == "d" else "month", []).append(column)
        else:
            kind = "Words or codes, kept as written"
        kinds.setdefault(kind, []).append(column)
    lines = [f"{kind}: {_names(columns)}." for kind, columns in kinds.items()]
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
                f"In {column}, is 1,234 one thousand two hundred and thirty-four, or a little "
                "over one?"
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


def date_question(column: str) -> dict[str, Any]:
    def option(label: str, first: str, form: str, recommended: bool) -> dict[str, Any]:
        return {"label": label, "recommended": recommended,
                "consequence": f"Every date of {column} is read with the {first} first.",
                "meaning": f"date written {form}"}  # fmt: skip

    return {
        "column": column,
        "question": f"In {column}, is 03/04/2024 the 3rd of April or the 4th of March?",
        "options": [option("3 April", "day", "dd/mm/yyyy", True),
                    option("4 March", "month", "mm/dd/yyyy", False)],
    }  # fmt: skip


def _coded(cleaning: Cleaning) -> tuple[str, str] | None:
    """The two levels of a coded outcome (0 and 1, N and Y), the lower first; None when it has
    other levels or they are words. Read from the profile of the open rows, never the table."""
    found = [f for f in _findings(cleaning, "outcome_profile") if f.columns == [cleaning.outcome]]
    levels = [str(x) for x in (found[-1].counts.get("levels") or {})] if found else []
    if len(levels) != 2 or not all(re.fullmatch(r"-?\d+(\.0)?|[A-Za-z]", x) for x in levels):
        return None
    low, high = sorted(levels, key=lambda x: (float(x) if x[-1].isdigit() else 0, x))
    return low, high


def _event_told(cleaning: Cleaning, levels: Sequence[str]) -> bool:
    """Whether the name of the outcome, or a source that speaks of it, says what a level stands
    for."""
    column = str(cleaning.outcome)
    if re.match(r"(is|has|had|was|did)_", column, re.I):
        return True
    record = cleaning.record
    if any(x.kind == EVENT_UNSURE for x in record.items(Limitation)):  # type: ignore[attr-defined]
        return True  # asked, and the researcher does not know
    if any(x.kind == "code" and column in x.columns for x in record.items(DocumentExtract)):  # type: ignore[attr-defined]
        return True
    texts = [f"{m.meaning}\n{m.quote or ''}" for m in meanings(cleaning)
             if m.column == column and (m.sourced or m.confirmed_by)]  # fmt: skip
    named = re.compile(rf"(?<!\w){re.escape(column)}(?!\w)", re.I)
    for doc in record.items(Document):
        lines = doc.text.splitlines()  # type: ignore[attr-defined]
        texts += ["\n".join(lines[i : i + 3]) for i, x in enumerate(lines) if named.search(x)]
    for level in levels:
        one = rf"(?<![\w.]){re.escape(level.removesuffix('.0'))}(?:\.0)?"
        says = rf"{one}\s*(?:=|:|means|stands for|if|when|for)\s*['\"(]?[A-Za-z]"
        after = rf"[A-Za-z]['\")]?\s*(?:=|:|\(|coded(?: as)?)\s*{one}(?![\w.])"
        if any(re.search(f"{says}|{after}", t, re.I) for t in texts):
            return True
    return False


def event_question(cleaning: Cleaning) -> dict[str, Any] | None:
    """What a coded outcome counts, asked once and early, when no source or name says it."""
    levels = _coded(cleaning) if cleaning.outcome else None
    if levels is None or _event_told(cleaning, levels):
        return None
    column = str(cleaning.outcome)
    low, high = levels
    said = next((m.meaning for m in meanings(cleaning) if m.column == column), "")
    about = f' ("{said if len(said) <= 80 else said[:79] + "…"}")' if said else ""
    return {
        "column": column,
        "question": f"In {column}{about}, does {high} mean yes, it happened?",
        "options": [
            {"label": f"Yes, {high} means it happened", "recommended": True, "positive": high,
             "consequence": f"Every rate counts the rows with {high}.",
             "meaning": f"{high} = it happened, {low} = it did not"},
            {"label": f"No, {low} means it happened", "recommended": False, "positive": low,
             "consequence": f"Every rate counts the rows with {low}.",
             "meaning": f"{low} = it happened, {high} = it did not"},
            {"label": "Not sure", "recommended": False, "positive": high,
             "consequence": f"I take {high} as the event and the report says nobody confirmed it."},
        ],
    }  # fmt: skip


def questions(cleaning: Cleaning) -> list[dict[str, Any]]:
    """The questions about the data that change the result and that no source settles."""
    said = date_orders_of(cleaning.record, cleaning.version.id)
    dates = [
        date_question(f.columns[0])
        for f in _findings(cleaning, "ambiguous_dates")
        if len(f.statistics.get("formats") or []) > 1 and f.columns[0] not in said
    ]
    event = event_question(cleaning)
    return [*dates, *([event] if event else [])]


def in_words(question: Mapping[str, Any]) -> str:
    """The question as the assistant is to put it: its answer is then recorded by code."""
    options = "; ".join(
        f'"{o["label"]}"{" (recommended)" if o["recommended"] else ""}: {o["consequence"]}'
        for o in question["options"]
    )
    return (
        f"ask the researcher now, kind fact, in exactly these words, so that the answer is "
        f'recorded for you: "{question["question"]}" Options: {options}'
    )


def settle(cleaning: Cleaning, question: str, answer: str, by: str) -> str | None:
    """Records the researcher's answer to one of ``questions``: the meaning of the column, quoting
    them, and the event it counts. What was recorded, or None for another question."""
    found = next((q for q in questions(cleaning) if q["question"] == question), None)
    taken = next((o for o in found["options"] if o["label"] == answer), None) if found else None
    if found is None or taken is None:
        return None
    column = found["column"]
    if "meaning" in taken:
        old = next((m for m in meanings(cleaning) if m.column == column), None)
        doc = add_document(
            cleaning.record, f"researcher answer on {column}",
            f"{question}\n{answer}\n{taken['meaning']}", "researcher",
        )  # fmt: skip
        propose_meaning(
            cleaning, column=column, by=by, document_sha256=doc.sha256, quote=answer,
            meaning="; ".join([*([old.meaning] if old else []), taken["meaning"]]),
            role=old.role if old else "outcome" if column == cleaning.outcome else "time",
            unit=old.unit if old else None,
        )  # fmt: skip
    else:
        cleaning.add_limitation(
            EVENT_UNSURE,
            f"the researcher could not say what {column} counts: {taken['positive']} is taken as "
            "the event",
            [column],
        )
    if "positive" in taken:
        cleaning.declare_positive(taken["positive"])
    return taken.get("meaning") or "noted as not confirmed"


# ---- the first picture --------------------------------------------------------------------------


def main_column(cleaning: Cleaning, said: str) -> str | None:
    """The column the researcher's own words name beside the outcome: the one written as a column
    (``page_media``, "the column media"), else the only one named. None when several could be
    meant: nothing is guessed."""
    names = [c for c in map(str, cleaning.frame.columns) if c not in cleaning.protected]
    named = [c for c in names if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", said, re.I)]
    written = [
        c for c in named
        if re.search(r"[_\d]", c)
        or re.search(rf"\bcolumn\s+['\"`(]?{re.escape(c)}(?!\w)|[`\"']{re.escape(c)}[`\"']",
                     said, re.I)
    ]  # fmt: skip
    found = written or named
    return found[0] if len(found) == 1 else None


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
    cleaning: Cleaning, said: str, shown: Mapping[str, Any] | None, opened: bool
) -> dict[str, Any] | None:
    """The next picture due, with its ``key`` and ``column``: the groups, which read no outcome,
    then the outcome over them once its rows are sealed or were read with no seal. A look at the
    outcome before the repairs are chosen would mark each repair as chosen after it, and could
    sway the person who approves them, so the comparison waits until they are (``opened``).
    ``shown``: the last picture given."""
    if cleaning.outcome is None:
        return None
    column = shown["column"] if shown else main_column(cleaning, said)
    if column is None or column not in cleaning.frame.columns:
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
    step: Mapping[str, Any], rows: int, dropped: int = 0, least: int = 5
) -> str | None:
    """What only the owner of the data can say of a change, in their words; None when the change
    asks them for no fact."""
    n = f"{max(rows, dropped):,}" if max(rows, dropped) >= least else "A few"
    column = ", ".join(step.get("columns") or [])
    params, kind = step.get("params") or {}, step.get("kind")
    if kind == "convert_units" and (factor := float(params.get("factor") or 0)) > 0:
        times, way = (1 / factor, "high") if factor < 1 else (factor, "low")
        near = next((w for k, w in _FACTORS.items() if abs(times / k - 1) < 0.01), None)
        why = near if near and way == "high" else "written in another unit"
        return f"{n} values of {column} look {times:,.4g} times too {way}. Were they {why}?"
    if kind == "to_missing":
        if values := params.get("values"):
            held = " or ".join(str(v) for v in values[:4])
            stand = "Do these stand" if len(values) > 1 else "Does it stand"
            return f"{n} rows of {column} hold {held}. {stand} for no answer, not a real value?"
        ends = [f"{word} {params[k]:g}" for k, word in (("below", "below"), ("above", "above"))
                if isinstance(params.get(k), int | float)]  # fmt: skip
        if ends:
            return (
                f"{n} values of {column} are {' or '.join(ends)}. Can a real one be that, or "
                "are they mistakes?"
            )
    if kind == "drop_duplicates":
        return f"{n} rows repeat another row. Was the same case entered twice?"
    return None
