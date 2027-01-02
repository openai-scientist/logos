"""The work of the current phase, worked out by code so the agent reasons instead of searching.

Each phase of the method has concrete work the record already knows: the columns with no meaning
yet, the findings no one classified (each with what it may mean and the Skill that says how to
decide), the findings classified as errors that no step answers, the steps waiting for the
researcher, the methods of exploration the columns allow. ``worklist`` reads them from the record
and the Working Revision's steps and gives them back as items: what, on which columns or objects,
and the tool that does it. It writes nothing; what each item means, and whether to do it, stays the
agent's to reason and the researcher's to decide.

Only names, ids and counts appear: an item never quotes a value of a row. Of the outcome one number
is read before the seal, its spread over every row with no group told apart (``spread_of``): how
many rows a difference needs, and nothing of any difference."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from logos_data.cells import ids, main_unit, unit_codes
from logos_data.harmonise import numbers_of
from logos_data.kinds import NOT_PROBLEMS, by_attention
from logos_data.objects import Document, DocumentExtract, Finding, Pattern, Run, Verification
from logos_data.reads import current, lineage
from logos_dataset import handoff, told
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.decisions import class_profile, decisions, same_code, still_present
from logos_dataset.dictionary import meanings, roles_of
from logos_dataset.explain import finding as told_by
from logos_dataset.explain import names
from logos_dataset.explore import LIBRARY_IMAGES
from logos_dataset.findings import CODE_KINDS, READINGS
from logos_dataset.profile import READ_AS, along_the_file
from logos_dataset.suite import number_outcome


def _item(text: str, tool: str | None = None, **refs: Any) -> dict[str, Any]:
    return {"text": text, "tool": tool, **{k: v for k, v in refs.items() if v}}


def _problems(cleaning: Cleaning) -> list[Any]:
    return [
        f
        for f in cleaning.findings()
        if f.kind not in NOT_PROBLEMS and not f.reads_outcome and f.source != "rejected"
    ]


def spread_of(cleaning: Cleaning) -> float | None:
    """The standard deviation of a numeric outcome over every row, no group told apart. The outer
    fortieth at each end is read as the value it begins at, so a code such as 999 on a few rows does
    not make it, while a long tail or many zeros still count. None where cells are no numbers as
    they stand ("1,250"): those left would be another selection of rows."""
    if cleaning.outcome is None or not number_outcome(cells := cleaning.frame[cleaning.outcome]):
        return None
    numbers = pd.to_numeric(cells, errors="coerce").astype(float)
    if numbers.notna().sum() < 0.95 * cells.notna().sum():
        return None
    spread = float(numbers.clip(*numbers.quantile([0.025, 0.975])).std())
    return spread if np.isfinite(spread) and spread > 0 else None


def reach(units: int, spread: float = 1.0) -> str:
    """The difference each share of ``units`` kept aside finds four times in five (a 95% range that
    leaves out no difference), for an outcome of this ``spread``; with none given, in spreads."""

    def half(n: int, first: float) -> float:
        wide = sum(stats.t.ppf([0.975, 0.8], max(n - 2, 1)))
        return float(wide / np.sqrt(n * first * (1 - first)) * spread)

    return "; ".join(
        f"{share:.0%} ({n}): {half(n, 0.5):.2g}, or {half(n, 0.1):.2g} when one group holds a tenth"
        for share in (0.2, 0.3, 0.4, 0.5)
        if (n := round(share * units)) >= 10
    )


def _intake(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if cleaning.seal is not None:
        return []
    found = cleaning.findings()
    units = sorted({c for f in found if f.kind in ("unit_candidate", "key_candidate")
                    for c in f.columns[:1]})  # fmt: skip
    roles = roles_of(cleaning.record, cleaning.version.id)
    times = sorted(c for c, role in roles.items() if role == "time")
    declared = sorted(c for c, role in roles.items() if role == "unit")
    how = f"by_group on {', '.join(declared)}" if declared else "random"
    if units and not declared:
        how += (
            ", or by_group once the column that names the unit of each row is declared, if one "
            f"does ({names(units)} may)"
        )
    if times:
        how += ", or by_time when the question predicts the future"
    asks = [q for q in told.questions(cleaning) if q["column"] != cleaning.outcome]
    if asks:
        how += (
            f"; the dates of {', '.join(q['column'] for q in asks)} can be read day or month "
            "first, so settle that before a seal by time"
        )
    numbers = [
        str(c)
        for c in cleaning.frame.select_dtypes("number").columns
        if c not in cleaning.protected and roles.get(str(c)) not in READ_AS
    ]
    if moved := along_the_file(cleaning.frame, numbers, cleaning.p):
        how += f"; {moved}"
    count, of = len(cleaning.frame), "rows"
    if declared:  # of units that cross, the fewest: the ranges are read over those
        codes = unit_codes(ids(cleaning.frame, declared), declared)
        count, of = len(np.unique(codes[main_unit(codes)])), "units"
    how += (
        ". When the question compares, first settle the smallest difference that would change "
        "what the researcher does (data_settle_context), then weigh the share to keep"
    )
    spread = spread_of(cleaning)
    if table := reach(count, spread or 1.0):
        within = reach(len(cleaning.frame), spread or 1.0) if of == "units" else ""
        how += (
            ": the check finds a difference this large four times in five, "
            + (f"in the units of {cleaning.outcome}" if spread else "in spreads of the outcome")
            + f", by the {of} kept: {table}"
            + (f"; by the rows, when each unit is found in both groups: {within}" if within else "")
            + ". Rows that follow each other in time count for fewer. When the question compares "
            "two groups, keep half: no model has to learn on the open rows, and a true difference "
            "is confirmed more often there than on a smaller part; still, one that all "
            "the rows would find four times in five, half finds one time in two. When models are "
            "compared, which learn on the open rows, keep the smallest share that "
            "finds that difference or a finer one. When none does, keep none: a part too small to "
            "answer checks nothing and costs the answer its rows, so all of them answer, and the "
            "report says that no other rows confirmed it"
        )
    else:
        how += f": {count} {of} are too few to confirm much on a part of them, so keep none"
    return [
        *(_item(told.in_words(q), "ask_researcher", columns=[q["column"]]) for q in asks),
        _item(
            f"Decide the seal of the {len(cleaning.frame)} rows before any look at the outcome: "
            f"{how}. Where nothing is to be decided by a comparison, none too; averages asked for "
            "in order to choose are a comparison. Give as the reason what the rows show",
            "data_seal",
            columns=units + times,
        ),
    ]


def _worded(cleaning: Cleaning) -> dict[str, int]:
    """The columns, but the outcome, with words few enough to be read one by one: the levels of a
    category, or the words among numbers; with how many values the column holds."""
    out = {}
    for c in cleaning.frame.columns:
        cells = cleaning.frame[c]
        if c in cleaning.protected or not (
            isinstance(cells.dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(cells)
            or cells.dtype == object
        ):
            continue
        values = pd.Series(cells.dropna().astype("string").str.strip().unique(), dtype="string")
        words = values[numbers_of(values).isna()]
        if 0 < len(words) <= cleaning.p.max_levels:
            out[str(c)] = len(values)
    return out


def unread(cleaning: Cleaning) -> dict[str, int]:
    """The columns whose words nobody has read yet, with how many values each holds."""
    known = {m.column: m for m in meanings(cleaning)}
    return {c: n for c, n in _worded(cleaning).items()
            if c not in known or not known[c].levels_read}  # fmt: skip


def values_to_read(cleaning: Cleaning) -> dict[str, dict[str, int]]:
    """The values of each column nobody has read yet, the rarest first (a missing word or a slip
    is rare), with their rows: those of at least ``min_cell`` rows."""
    out = {}
    for c in unread(cleaning):
        held = cleaning.frame[c].dropna().astype("string").value_counts(ascending=True)
        out[c] = {str(v): int(n) for v, n in held[held >= cleaning.p.min_cell].items()}
    return {c: held for c, held in out.items() if held}


def _to_read(cleaning: Cleaning) -> list[dict[str, Any]]:
    if not (left := unread(cleaning)):
        return []
    most = max(left.values())
    return [
        _item(
            f"The values of {len(left)} columns are not read: against what each column "
            "measures, name in codes every value that stands for a missing one, in any "
            "language, and every one that is another spelling of another; an empty list says "
            "that all are answers"
            # the card shows the commonest unless asked for more, and a slip is rare
            + (f" (data_columns with levels {most} shows them)" if most > 20 else ""),
            "data_describe_columns",
            columns=list(left),
        )
    ]


def _understand(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = [
        _item(told.in_words(q), "ask_researcher", columns=[q["column"]])
        for q in told.questions(cleaning)
    ]
    known = {m.column: m for m in meanings(cleaning)}
    unsourced = sorted(m.column for m in meanings(cleaning) if not m.sourced)
    columns = [str(c) for c in cleaning.frame.columns]
    blank = [c for c in columns if c not in known]
    docs = list(cleaning.record.items(Document))
    if blank:
        how = "from the documents" if docs else "from what the table shows"
        items.append(
            _item(
                f"{len(blank)} columns have no meaning yet: write them {how}, in one call with "
                "their units, roles, codes and when each is known",
                "data_describe_columns",
                columns=blank,
            )  # fmt: skip
        )
    items += _to_read(cleaning)
    if unsourced:
        items.append(
            _item(
                f"{len(unsourced)} meanings quote no source: those that carry the result are "
                "worth a look in the documents",
                "data_describe_columns",
                columns=unsourced,
            )  # fmt: skip
        )
    if not docs:
        items.append(_item("No source document: ask once whether one exists", "ask_researcher"))
    if not cleaning.declared():
        items.append(
            _item(
                "The aim is not settled: take it from the researcher's words and the documents, "
                "or ask what only they know (Skill choosing-a-research-target)",
                "ask_researcher",
            )
        )
    said = [d for d in decisions(cleaning) if d["key"] == "timing" and d["state"] == "open"]
    if said:
        items.append(
            _item(
                f"{len(said)} columns a document times have no answer yet: settle each from its "
                "quote",
                "data_describe_columns",
                columns=[c for d in said for c in d["columns"]],
            )  # fmt: skip
        )
    open_q = [q for q in handoff.timing_questions(cleaning) if q.get("answer") is None]
    named = [q["column"] for q in open_q if q.get("column")]
    if open_q:
        items.append(
            _item(
                f"{len(open_q)} columns with no answer on when they are known; the strongest "
                "first, from the documents",
                "data_describe_columns",
                columns=named,
            )  # fmt: skip
        )
    return items


def _survey(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    card = cleaning.coverage(keep=False)
    gaps = [e for e in card.entries if e["state"] == "unchecked"]
    if not gaps:
        return []
    names = [CATALOGUE[e["kind"]][0] for e in gaps if e["kind"] in CATALOGUE]
    return [
        _item(
            f"{len(gaps)} kinds of error no check covered: {', '.join(names)}. Check those that "
            "matter to the question with your own code, or carry them as limitations",
            "data_add_findings",
        )
    ]


def _diagnose(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # the likely errors first
    open_ = sorted(
        (f for f in _problems(cleaning) if f.status == "unknown" and not f.reason), key=by_attention
    )
    items = []
    if cleaning.outcome and (q := told.range_question(cleaning)):
        items.append(_item(told.in_words(q), "ask_researcher", columns=[q["column"]]))
    # a phase left early leaves its values unread, and no check knows a word of the language
    items += [*_to_read(cleaning), *_of_the_outcome(cleaning, steps)]
    if not open_:
        return items
    items += [
        _item(
            f"{len(open_)} findings unclassified: say of each what it is, with its evidence, one "
            "answer for all the columns it fits"
        )
    ]
    for kind, some in _by_kind(open_).items():
        readings, skill = READINGS.get(kind, ((), None))
        text = f"{kind} on {_on(some)}: {' | '.join(readings) if readings else 'read the evidence'}"
        if kind == "exact_duplicates":
            text += _copies_on_the_outcome(cleaning)
        if skill:
            text += f" (Skill {skill})"
        items.append(_item(text, "data_classify_findings", findings=[f.id for f in some]))
    return items


def _copies_on_the_outcome(cleaning: Cleaning) -> str:
    """What the outcome says of the copies, which their own check does not read: counted once the
    rows are sealed, in a finding of the outcome."""
    read = [f.counts for f in cleaning.findings() if f.kind == "outcome_profile"]
    if not read or not (counts := read[-1]).get("n_copy_groups"):
        return ""
    return (
        f". Read with the outcome, {counts['n_copy_groups_apart']} of the "
        f"{counts['n_copy_groups']} groups of copies hold more than one value of it, and "
        f"{counts['n_copies_with_outcome']} rows repeat an earlier one on every column. Where one "
        "row is one case, such rows are copies; ask who made the file where nothing says so"
    )


def _by_kind(findings: list[Any]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for f in findings:
        out.setdefault(f.kind, []).append(f)
    return out


def _on(findings: list[Any]) -> str:
    """The columns of findings of one kind, or how many findings touch the whole table."""
    if len(findings) == 1:
        return told._names(findings[0].columns) or "the table"
    return told._names(list(dict.fromkeys(c for f in findings for c in f.columns[:1]))) or "rows"


def outcome_findings(cleaning: Cleaning) -> list[Any]:
    """What the checks, or the last range given, found wrong in the outcome's own values and no
    one took for real or decided to keep: nothing of how it relates to another column
    (``open_findings`` holds that back)."""
    every, kept = list(cleaning.record.items(Finding)), cleaning.kept()
    bounds = told.outcome_bounds(cleaning)
    return [
        f
        for f in handoff.open_findings(cleaning)
        if f.kind not in (*NOT_PROBLEMS, *handoff.BEHIND_THE_GATE)
        and (f.source == "library" or f == bounds)
        and f.status in ("unknown", "error")
        and f.columns == [cleaning.outcome]
        # nobody can say: it stays, and the result is given without it as well (``choices_of``)
        and not (f.kind in CODE_KINDS and f.status == "unknown" and f.reason)
        and not lineage(f, every) & kept
    ]


def _found(f: Finding) -> str:
    y, low, high = f.columns[0], f.statistics.get("low"), f.statistics.get("high")
    if low is None and high is None:
        return f"The checks found {f.kind} on the outcome {y}: read what they measured"
    bounds = (("below", low), ("above", high))
    ends = [f"{word} {told.number(v)}" for word, v in bounds if v is not None]
    return (
        f"{f.counts['n_outside']:,} of {f.counts['n_rows']:,} rows of the outcome {y} are "
        f"{' or '.join(ends)}, past what it was said to be: look at them, for a value past what is "
        "usual may be real"
    )


def _of_the_outcome(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Told until a step names the finding: another step on the same column does not answer it."""
    named = {f for s in steps if s.get("state") != "rejected" for f in s.get("findings", [])}
    every = list(cleaning.record.items(Finding))
    return [
        _item(
            f"{_found(f)}, and settle it before any average: where it favours a reading, propose "
            "the change that reading asks for, also when they could not confirm it: its card is "
            "where they decide. Where they refuse, or say the values are real, classify it kept or "
            "signal, citing their answer",
            "data_look_at_outcome with range, data_propose, data_classify_findings",
            findings=[f.id],
        )
        for f in outcome_findings(cleaning)
        if not lineage(f, every) & named
    ]


def outcome_range(cleaning: Cleaning) -> dict[str, Any] | None:
    """The ends and the middle half of a numeric outcome on the exploration rows, and how many
    rows hold each of its lowest, highest and commonest values: what tells an impossible value or a
    code, and nothing of how the outcome relates to a column."""
    for f in cleaning.findings():
        ends = f.statistics.get("quantiles_0_25_50_75_100")
        if f.kind == "outcome_profile" and ends:
            return {"column": f.columns[0]} | {
                name: ends[i] for i, name in enumerate(("min", "q1", "median", "q3", "max"))
            } | {k: f.statistics[k] for k in ("lowest", "highest", "commonest")
                 if k in f.statistics} | {
                "measured": {g.id: told_by(g).see for g in outcome_findings(cleaning)}}
    return None


def _untreated(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the outcome holds that nobody settled, and the findings judged errors that no step
    answers: none names it, or the clean table still holds it after the approved ones. Told from
    the treatment to the handoff."""
    present = still_present(cleaning)
    answered = {
        f
        for s in steps
        if s.get("state") != "rejected"
        for f in s.get("findings", [])
        if s.get("state") != "approved" or f not in present
    }
    answered |= cleaning.kept()
    errors = [
        f
        for f in _problems(cleaning)
        if f.status == "error"
        and f.id not in answered
        and same_code(f, _problems(cleaning)) is None  # told with its code
    ]
    said = _documented_codes(cleaning)
    return _of_the_outcome(cleaning, steps) + [
        _item(
            f"error {kind} on {_on(some)} has no step that takes it away (Skill cleaning-decisions)"
            + "".join(dict.fromkeys(said.get(c, "") for f in some for c in f.columns[:1])),
            "data_findings with these ids (each option measured), data_propose",
            findings=[f.id for f in some],
        )
        for kind, some in _by_kind(errors).items()
    ]


def _treat(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = _untreated(cleaning, steps)
    for s in (s for s in steps if s.get("state") == "proposed"):
        items.append(
            _item(
                f"step {s.get('kind')} on {', '.join(s.get('columns', [])[:4])} waits for the "
                "researcher",
                "data_decide",
                step=s.get("id"),
            )  # fmt: skip
        )
    return items


def _documented_codes(cleaning: Cleaning) -> dict[str, str]:
    """What the documents say the codes of a column mean, as a pointer to the extract: the quote
    itself is the document's, read with its tool."""
    said: dict[str, str] = {}
    for x in cleaning.record.items(DocumentExtract):
        if x.kind == "code":  # type: ignore[attr-defined]
            for c in x.columns:  # type: ignore[attr-defined]
                said[c] = f" (a document explains this code: {x.id})"
    return said


def _explore(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = cleaning.frame.drop(columns=cleaning.protected)
    numeric = [str(c) for c in table.columns if _measured(table[c])]
    levels = [
        str(c)
        for c in table.columns
        if str(c) not in numeric and 2 <= table[c].nunique() <= cleaning.p.max_levels
    ]
    items = []
    if not any(s.get("state") == "proposed" for s in steps) and cleaning.head().id not in {
        v.clean_version for v in cleaning.record.items(Verification)
    }:
        items.append(
            _item(
                "Verify the table as it is",
                "data_verify",
            )
        )
    recorded = current(list(cleaning.record.items(Pattern)))
    if cleaning.outcome is not None and cleaning.seal is not None:
        if not handoff.outcome_open(cleaning):
            items.append(
                _item(
                    "Open the chart of the outcome",
                    "data_look_at_outcome",
                )  # fmt: skip
            )
        items.append(
            _item(
                "Screen for rows where the outcome differs: where the study starts, not what it "
                "finds",
                "data_look_at_outcome",
                columns=levels + numeric,
            )  # fmt: skip
        )
        # what carries the outcome together is seen once a pattern rests on the agent's own code,
        # on the cleaned rows where a step made some: a first look at the raw ones came before
        cleaned = any(s.get("state") == "approved" for s in steps)
        own = {
            r.id
            for r in cleaning.record.items(Run)
            if r.image not in LIBRARY_IMAGES
            and (not cleaned or "clean_exploration.csv" in r.tables)
        }  # fmt: skip
        if not any(p.reads_outcome and p.run in own for p in recorded):
            items.append(
                _item(
                    "See what carries the outcome together, with your own code on the cleaned "
                    "exploration rows, and in the same script look in the other directions this "
                    "table could surprise you in (Skill exploring-and-mining). The differences "
                    "worth testing come from this, not from the first group of the screen",
                    "data_load_outcome, exec_command",
                )  # fmt: skip
            )
        open_ = [p for p in recorded if p.reads_outcome and p.challenge_run is None]
        if open_ or not any(p.reads_outcome for p in recorded):
            items.append(
                _item(
                    "Take the difference that matters most for the research question and try to "
                    "break it with your own code on the cleaned exploration rows (Skill "
                    "exploring-and-mining), until you can say what is left of it",
                    "data_load_outcome, exec_command",
                )  # fmt: skip
            )
    if any(d["key"] == "class_metric" and d["state"] == "open" for d in decisions(cleaning)):
        items.append(
            _item(
                f"The outcome is a class ({_rarest(cleaning)}): settle the metric and the baseline "
                "that fit its shares (a share of right answers alone flatters a rare class)",
                "data_settle_context",
            )  # fmt: skip
        )
    methods = [
        *(["components (do the measured columns move together), clusters (are there kinds of rows)"]
          if len(numeric) >= 3 else []),
        *(["rules (which levels go together)"] if len(levels) >= 2 else []),
    ]  # fmt: skip
    if methods:
        asked = "" if cleaning.outcome is None else "Only where the research question asks it: "
        items.append(
            _item(
                f"{asked}the structure of the features themselves, by the method that answers the "
                f"question: {'; '.join(methods)}",
                "data_mine",
                columns=numeric + levels,
            )  # fmt: skip
        )
    items.append(
        _item(
            f"{len(recorded)} patterns recorded: write each that holds as an open question with "
            "its run, and each about the outcome with how you tried to break it; one that fell, "
            "or a method that found nothing, is a result too",
            "data_pattern",
        )  # fmt: skip
    )
    return items


def _rarest(cleaning: Cleaning) -> str:
    """How rare the rarest class is, never which one, nor a share of fewer rows than may show."""
    profile = class_profile(cleaning)
    if profile is None:
        return "no share measured"
    shares = profile.statistics["shares"]
    rows = profile.counts.get("n_filled") or 0
    least = min(shares.values())
    said = (
        f"{least:.1%} of {rows} rows"
        if least * rows >= cleaning.p.min_cell
        else f"fewer than {cleaning.p.min_cell} of {rows} rows"
    )
    return f"{len(shares)} classes, the rarest {said}"


def _measured(cells: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(cells)
        and not pd.api.types.is_bool_dtype(cells)
        and (cells.nunique() > 2)
    )


def _handoff(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    open_q = [q for q in handoff.timing_questions(cleaning) if q.get("answer") is None]
    items = _untreated(cleaning, steps)
    if open_q:
        items.append(
            _item(
                f"{len(open_q)} timing questions open: each becomes a limitation of the "
                "columns it names",
                "data_describe_columns",
            )  # fmt: skip
        )
    return items


PHASE_WORK = {
    "intake": _intake,
    "understand": _understand,
    "survey": _survey,
    "diagnose": _diagnose,
    "treat": _treat,
    "explore": _explore,
    "handoff": _handoff,
}


def worklist(cleaning: Cleaning, phase: str, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The work left in ``phase``, as items (``text``, ``tool`` and the columns, finding or step
    they name); empty when the record shows none or the phase has no list."""
    work = PHASE_WORK.get(phase)
    return [] if work is None else work(cleaning, steps)
