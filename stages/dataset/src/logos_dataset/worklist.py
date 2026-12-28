"""The work of the current phase, worked out by code so the agent reasons instead of searching.

Each phase of the method has concrete work the record already knows: the columns with no meaning
yet, the findings no one classified (each with what it may mean and the Skill that says how to
decide), the findings classified as errors that no step answers, the steps waiting for the
researcher, the methods of exploration the columns allow. ``worklist`` reads them from the record
and the Working Revision's steps and gives them back as items: what, on which columns or objects,
and the tool that does it. It reads no outcome and writes nothing; what each item means, and
whether to do it, stays the agent's to reason and the researcher's to decide.

Only names, ids and counts appear: an item never quotes a value of a row."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from logos_data.kinds import NOT_PROBLEMS, by_attention
from logos_data.reads import current
from logos_dataset import handoff, told
from logos_dataset.cleaning import Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.decisions import class_profile, decisions, drifting, same_code, waiting
from logos_dataset.dictionary import meanings, roles_of
from logos_dataset.explore import LIBRARY_IMAGES
from logos_dataset.findings import CODE_KINDS, READINGS

#: the most items of one kind written into the instructions; the rest are counted
SHOWN = 12


def _item(text: str, tool: str | None = None, **refs: Any) -> dict[str, Any]:
    return {"text": text, "tool": tool, **{k: v for k, v in refs.items() if v}}


def _capped(items: list[dict[str, Any]], what: str) -> list[dict[str, Any]]:
    if len(items) <= SHOWN:
        return items
    return [*items[:SHOWN], _item(f"and {len(items) - SHOWN} more {what}")]


def _problems(cleaning: Cleaning) -> list[Any]:
    return [
        f
        for f in cleaning.findings()
        if f.kind not in NOT_PROBLEMS and not f.reads_outcome and f.source != "rejected"
    ]


def _intake(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if cleaning.seal is not None:
        return []
    found = cleaning.findings()
    units = sorted({c for f in found if f.kind in ("unit_candidate", "key_candidate")
                    for c in f.columns[:1]})  # fmt: skip
    roles = roles_of(cleaning.record, cleaning.version.id)
    times = sorted(c for c, role in roles.items() if role == "time")
    how = "by_group on a unit column" if units else "random"
    if times:
        how += ", or by_time when the question predicts the future"
    drift = drifting(cleaning)
    if drift:
        # measured, not read: whether it is time is for the sources to say
        how = (
            f"{len(drift)} columns change along the file, so its rows may follow time: read the "
            f"documents for the order, then tail_by_order or by_time; {how} only with why"
        )
    asks = [q for q in told.questions(cleaning) if q["column"] != cleaning.outcome]
    if asks:
        how += (
            f"; the dates of {', '.join(q['column'] for q in asks)} can be read day or month "
            "first, so settle that before a seal by time: write it in the column's meaning "
            "(data_propose_meaning, 'dd/mm/yyyy') when a document says it, else ask"
        )
    return [
        *(_item(told.in_words(q), "ask_researcher", columns=[q["column"]]) for q in asks),
        _item(
            f"Decide the seal before any look at the outcome: {how}; or no seal by choice when "
            "the aim is to describe (the claim then stays exploratory)",
            "data_seal",
            columns=units + times + [c for c in drift[:SHOWN] if c not in times],
        ),
    ]


def _understand(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = [
        _item(told.in_words(q), "ask_researcher", columns=[q["column"]])
        for q in told.questions(cleaning)
    ]
    known = {m.column for m in meanings(cleaning)}
    unsourced = sorted(m.column for m in meanings(cleaning) if not m.sourced)
    columns = [str(c) for c in cleaning.frame.columns]
    blank = [c for c in columns if c not in known]
    docs = list(cleaning.record.items(_document_type()))
    if blank:
        how = "from the documents in one call" if docs else "and ask what the documents leave open"
        items.append(
            _item(
                f"{len(blank)} columns have no meaning yet: propose them {how}",
                "data_propose_meaning",
                columns=blank[:SHOWN],
            )  # fmt: skip
        )
    if unsourced:
        items.append(
            _item(
                f"{len(unsourced)} meanings quote no document",
                "data_extract_from_document",
                columns=unsourced[:SHOWN],
            )  # fmt: skip
        )
    if not docs:
        items.append(_item("No source document: ask once whether one exists", "ask_researcher"))
    if not cleaning.declared():
        items.append(
            _item(
                "The aim is not settled: ask with options (the documents' target if any, the "
                "columns the researcher's words point to, 'no outcome yet, explore'); never "
                "choose by which column relates most (Skill choosing-a-research-target)",
                "ask_researcher",
            )
        )
    said = [d for d in decisions(cleaning) if d["key"] == "timing" and d["state"] == "open"]
    if said:
        items.append(
            _item(
                f"{len(said)} columns a document times have no answer yet: settle each from its "
                "quote",
                "data_settle_timing",
                columns=[c for d in said for c in d["columns"]][:SHOWN],
            )  # fmt: skip
        )
    open_q = [q for q in handoff.timing_questions(cleaning) if q.get("answer") is None]
    named = [q["column"] for q in open_q if q.get("column")]
    if open_q:
        items.append(
            _item(
                f"{len(open_q)} columns with no answer on when they are known; the strongest "
                "first, from the documents",
                "data_settle_timing",
                columns=named[:SHOWN],
            )  # fmt: skip
        )
    return items


def _document_type():
    from logos_data.objects import Document

    return Document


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
            "data_coverage",
        )
    ]


def _diagnose(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # the likely errors first: the list shown is capped
    open_ = sorted((f for f in _problems(cleaning) if f.status == "unknown"), key=by_attention)
    items = []
    for f in open_:
        readings, skill = READINGS.get(f.kind, ((), None))
        means = " | ".join(readings) if readings else "read the evidence"
        text = f"{f.kind} on {', '.join(f.columns[:4]) or 'the table'}: {means}"
        if skill:
            text += f" (Skill {skill})"
        items.append(_item(text, "data_classify_finding", finding=f.id))
    counts = Counter(f.kind for f in open_)
    head = []
    tally = ", ".join(f"{k} {n}" for k, n in counts.most_common())
    if open_:
        head.append(
            _item(
                f"{len(open_)} findings unclassified ({tally}): "
                "classify each as error, signal or unknown with its evidence; reject a false alarm "
                "with a computed reason",
            )
        )
    return head + _outcome_range(cleaning, steps) + _capped(items, "findings")


def outcome_range(cleaning: Cleaning) -> dict[str, Any] | None:
    """The smallest and largest value of a numeric outcome on the exploration rows and how many of
    its values are doubtful: what tells an impossible value, and nothing of how the outcome
    relates to a column."""
    for f in cleaning.findings():
        ends = f.statistics.get("quantiles_0_25_50_75_100")
        if f.kind == "outcome_profile" and ends:
            return {"column": f.columns[0], "min": ends[0], "max": ends[-1],
                    "n_doubtful": f.counts.get("n_doubtful", 0)}  # fmt: skip
    return None


#: How many times the middle value the largest one may be before the two are compared.
FAR = 50


def _far(cleaning: Cleaning) -> list[dict[str, Any]]:
    """A largest value of the outcome far from its middle: a live study with 2% of its prices in
    cents called them a long tail, and every average was wrong."""
    ends = next((q for f in cleaning.findings() if f.kind == "outcome_profile"
                 and (q := f.statistics.get("quantiles_0_25_50_75_100"))), None)  # fmt: skip
    if not ends or ends[2] <= 0 or ends[-1] < FAR * ends[2]:
        return []
    column = next(f.columns[0] for f in cleaning.findings() if f.kind == "outcome_profile")
    return [
        _item(
            f"The largest {column} is {ends[-1] / ends[2]:.0f} times the middle one: a long tail, "
            "or some values typed in another unit (cents for dollars, grams for kilograms)? "
            "Compare each value with rows like it: fit its logarithm on the columns that explain "
            "it, over the usual rows, never on the column the study compares, and count how many "
            "times its fit each value is. A heap near 10, 100 or 1000 with nothing between it and "
            "1 is another unit, whatever range the documents give: propose convert_units on "
            f"{column} alone, the run that measured it as evidence, with the `above` that parts "
            "the heap from the rest with the fewest values on the wrong side: a few are a "
            "limitation, not a reason to leave the heap. The researcher approves it and cannot "
            "check it: tell them what you measured (how many, how clean the gap) and recommend "
            "what it shows. A spread that thins out from 1 is a tail: keep it",
            "exec_command, data_search_document, data_propose_step",
            columns=[column],
        )
    ]


def _outcome_range(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What may be wrong with the outcome's own values, until a step takes it away: told from the
    diagnosis to the handoff, since a live study read it once, moved on and published the values."""
    found = outcome_range(cleaning)
    if not found:
        return []
    mine = [s for s in steps if found["column"] in s.get("columns", [])]
    made = {s.get("kind") for s in mine if s.get("state") != "rejected"}
    far = [] if "convert_units" in made else _far(cleaning)
    if not found["n_doubtful"] or made & {"to_missing", "map_values"}:
        return far
    return far + [
        _item(
            f"The outcome {found['column']} runs from {found['min']:g} to {found['max']:g} and "
            f"{found['n_doubtful']} of its values may be no real value (negative, or a code): "
            "compare with what the documents say it can be, ask the researcher only when they do "
            "not say, then propose to_missing on it alone (the researcher approves it): an "
            "average that counts them is wrong",
            "data_search_document, data_propose_step",
            columns=[found["column"]],
        )
    ]


def _untreated(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What still sits wrong among the values with no step and no reason to keep it: the errors,
    the codes and the repeated rows. Told from the treatment to the handoff: past the treatment, a
    column holding the word NaN went on to the published version with nothing said."""
    answered = {f for s in steps if s.get("state") != "rejected" for f in s.get("findings", [])}
    proposed = {f for s in steps if s.get("state") == "proposed" for f in s.get("findings", [])}
    # a code or repeated rows no step takes away and no one keeps, a step that names them included
    waits = [d for d in waiting(cleaning) if d["state"] == "open"]
    left = {i for d in waits for i in d["findings"]} - proposed
    errors = [
        f
        for f in _problems(cleaning)
        if f.status == "error"
        and (f.id not in answered or f.id in left)
        and same_code(f, _problems(cleaning)) is None  # told with its code
    ]
    items = [
        _item(
            f"error {f.kind} on {', '.join(f.columns[:4])} has no step that takes it away: weigh "
            "the options side by side and propose the one the evidence settles; ask the researcher "
            "only where it settles none (Skill cleaning-decisions)",
            "data_treatment_options (every finding of this list in one call), data_propose_step",
            finding=f.id,
        )
        for f in errors
    ]
    items = _outcome_range(cleaning, steps) + _capped(items, "errors")
    # a code kept as real information still sits among the values: read as a number, 999 days
    # since a contact is wrong whether or not 999 is an error of the data
    left -= {f.id for f in errors}
    coded = [f for f in _problems(cleaning) if f.id in left and f.kind in CODE_KINDS]
    repeats = [f for f in _problems(cleaning) if f.id in left and f.kind not in CODE_KINDS]
    said = _documented_codes(cleaning)
    items += _capped(
        [
            _item(
                f"{f.kind} on {', '.join(f.columns[:1])} ({f.status}) stays among the values: an "
                "analysis reads it as one. Weigh re-encoding it (its flag keeps the meaning; the "
                "reason of to_missing must be what the source says the code means) against keeping "
                f"it, with the reason{said.get(f.columns[0], '')}",
                "data_treatment_options (with the others in one call), then data_propose_step or "
                "data_keep_as_is",
                finding=f.id,
            )
            for f in coded
        ],
        "codes",
    )
    items += [
        _item(
            f"{f.counts.get('n_duplicates', 0)} rows repeat another row: drop them, or keep them "
            "with why (two cases may be alike when no column names the case)",
            "data_propose_step or data_keep_as_is",
            finding=f.id,
        )
        for f in repeats
    ]
    return items


def _treat(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unknown = [f for f in _problems(cleaning) if f.status == "unknown"]
    items = _untreated(cleaning, steps)
    for s in (s for s in steps if s.get("state") == "proposed"):
        items.append(
            _item(
                f"step {s.get('kind')} on {', '.join(s.get('columns', [])[:4])} waits for the "
                "researcher",
                "data_approve_step",
                step=s.get("id"),
            )  # fmt: skip
        )
    if unknown:
        items.append(
            _item(
                f"{len(unknown)} findings stay unknown: keep them, and let the multiverse show "
                "whether a reasonable treatment moves the main numbers",
                "data_multiverse",
            )  # fmt: skip
        )
    return items


def _documented_codes(cleaning: Cleaning) -> dict[str, str]:
    """What the documents say the codes of a column mean, as a pointer to the extract: the quote
    itself is the document's, read with its tool."""
    from logos_data.objects import DocumentExtract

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
    recorded = current(list(cleaning.record.items(_pattern_type())))
    if cleaning.outcome is not None and cleaning.seal is not None:
        if not handoff.outcome_open(cleaning):
            items.append(
                _item(
                    "Open the chart of the outcome, with what the researcher already said they "
                    "expect, or none: do not ask for a prediction",
                    "data_outcome_chart",
                )  # fmt: skip
            )
        items.append(
            _item(
                "Screen for rows where the outcome differs: where the study starts, not what it "
                "finds",
                "data_mine_subgroups",
                columns=(levels + numeric)[:SHOWN],
            )  # fmt: skip
        )
        # what carries the outcome together is seen once a pattern rests on the agent's own code,
        # on the cleaned rows where a step made some: a first look at the raw ones came before
        cleaned = any(s.get("state") == "approved" for s in steps)
        own = {
            r.id
            for r in cleaning.record.items(_run_type())
            if r.image not in LIBRARY_IMAGES
            and (not cleaned or "clean_exploration" in r.command)
        }  # fmt: skip
        if not any(p.reads_outcome and p.run in own for p in recorded):
            items.append(
                _item(
                    "See what carries the outcome together, with your own code on the cleaned "
                    "exploration rows: every column known at the time of the question in one "
                    "model, scored out of fold against the baseline, and what each adds given "
                    "the others; look at the shape of the strongest and whether two act "
                    "together. In the same script look in the other directions this table "
                    "could surprise you in (between groups, along the order or the time, kinds "
                    "of rows, what the odd values go with), one line each with its size. "
                    "Record what it shows as a pattern on those columns, then test "
                    "the differences that matter: they come from this, not from the first "
                    "group of the screen",
                    "data_load_outcome, exec_command",
                )  # fmt: skip
            )
        open_ = [p for p in recorded if p.reads_outcome and p.challenge_run is None]
        if open_ or not any(p.reads_outcome for p in recorded):
            items.append(
                _item(
                    "Take the difference that matters most for the research question and try to "
                    "break it with your own code on the cleaned exploration rows: name the other "
                    "explanation that fits this data best (another column, the order of the rows, "
                    "the cut, a few rows), test it, and follow what comes out until you can say "
                    "what is left of the difference",
                    "data_load_outcome, exec_command",
                )  # fmt: skip
            )
    if any(d["key"] == "class_metric" and d["state"] == "open" for d in decisions(cleaning)):
        items.append(
            _item(
                f"The outcome is a class ({_rarest(cleaning)}): settle the metric and the baseline "
                "that fit its shares (a share of right answers alone flatters a rare class)",
                "data_settle_metric",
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
                columns=(numeric + levels)[:SHOWN],
            )  # fmt: skip
        )
    items.append(
        _item(
            f"{len(recorded)} patterns recorded: write each that holds as an open question with "
            "its run, and each about the outcome with how you tried to break it; one that fell, "
            "or a method that found nothing, is a result too",
            "data_add_pattern",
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


def _pattern_type():
    from logos_data.objects import Pattern

    return Pattern


def _run_type():
    from logos_data.objects import Run

    return Run


def _handoff(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    open_q = [q for q in handoff.timing_questions(cleaning) if q.get("answer") is None]
    items = _untreated(cleaning, steps)
    if open_q:
        items.append(
            _item(
                f"{len(open_q)} timing questions open: each becomes a limitation of the "
                "columns it names",
                "data_settle_timing",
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


def text(items: list[dict[str, Any]]) -> str:
    """The items as lines for the agent's instructions."""
    lines = []
    for item in items:
        line = f"- {item['text']}"
        named = item.get("columns")
        if named:
            line += f" [{', '.join(named)}]"
        for key in ("finding", "step"):
            if item.get(key):
                line += f" ({key} {item[key]})"
        if item.get("tool"):
            line += f" -> {item['tool']}"
        lines.append(line)
    return "\n".join(lines)
