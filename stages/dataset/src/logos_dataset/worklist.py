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

from logos_dataset import handoff
from logos_dataset.cleaning import KEPT_AS_IS, Cleaning
from logos_dataset.coverage import CATALOGUE
from logos_dataset.dictionary import meanings, roles_of
from logos_dataset.findings import CODE_KINDS, READINGS

#: the most items of one kind written into the instructions; the rest are counted
SHOWN = 12
#: findings that are no problem to classify: a skip, a clear check, a reference table
NOT_PROBLEMS = ("clear", "skipped", "leakage_reference", "noise_reference", "outcome_profile")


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
        if f.kind not in NOT_PROBLEMS and not f.reads_outcome and f.status != "rejected"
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
    return [
        _item(
            f"Decide the seal before any look at the outcome: {how}; or no seal by choice when "
            "the aim is to describe (the claim then stays exploratory)",
            "data_seal",
            columns=units + times,
        )
    ]


def _understand(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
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
    open_ = [f for f in _problems(cleaning) if f.status == "unknown"]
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
    return head + _capped(items, "findings")


def _treat(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    answered = {f for s in steps if s.get("state") != "rejected" for f in s.get("findings", [])}
    kept = {c for x in cleaning.limitations() if x.kind == KEPT_AS_IS for c in x.columns}
    errors = [f for f in _problems(cleaning) if f.status == "error" and f.id not in answered]
    pending = [s for s in steps if s.get("state") == "proposed"]
    unknown = [f for f in _problems(cleaning) if f.status == "unknown"]
    items = [
        _item(
            f"error {f.kind} on {', '.join(f.columns[:4])} has no step: weigh the options side "
            "by side, ask the researcher, then propose the chosen one (Skill cleaning-decisions)",
            "data_treatment_options (every finding of this list in one call), ask_researcher, "
            "data_propose_step",
            finding=f.id,
        )
        for f in errors
    ]
    items = _capped(items, "errors")
    # a code kept as real information still sits among the values: read as a number, 999 days
    # since a contact is wrong whether or not 999 is an error of the data
    coded = [
        f
        for f in _problems(cleaning)
        if f.kind in CODE_KINDS
        and f.status in ("signal", "unknown")
        and f.id not in answered
        and not set(f.columns[:1]) & kept
    ]
    items += _capped(
        [
            _item(
                f"{f.kind} on {', '.join(f.columns[:1])} ({f.status}) stays among the values: an "
                "analysis reads it as one. Weigh re-encoding it (its flag keeps the meaning) "
                "against keeping it, with the reason",
                "data_treatment_options (with the others in one call), then data_propose_step or "
                "data_keep_as_is",
                finding=f.id,
            )
            for f in coded
        ],
        "codes",
    )
    for s in pending:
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


def _explore(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = cleaning.frame.drop(columns=cleaning.protected)
    numeric = [str(c) for c in table.columns if _measured(table[c])]
    levels = [
        str(c)
        for c in table.columns
        if str(c) not in numeric and 2 <= table[c].nunique() <= cleaning.p.max_levels
    ]
    items = []
    if len(numeric) >= 3:
        items.append(
            _item(
                "Shared dimensions of the measured columns (parallel analysis), then whether "
                "the rows form groups beyond one cloud",
                "data_mine components, clusters",
                columns=numeric[:SHOWN],
            )  # fmt: skip
        )
    if len(levels) >= 2:
        items.append(
            _item(
                "Rules between levels of the categorical columns, corrected over all tested",
                "data_mine rules",
                columns=levels[:SHOWN],
            )  # fmt: skip
        )
    if cleaning.outcome is not None:
        if cleaning.seal is not None and not handoff.outcome_open(cleaning):
            items.append(
                _item(
                    "Ask what the researcher expects of the outcome, then open its chart",
                    "ask_researcher, data_outcome_chart",
                )  # fmt: skip
            )
        if cleaning.seal is not None:
            items.append(
                _item(
                    "Groups of rows where the outcome differs (a hypothesis each)",
                    "data_mine_subgroups",
                    columns=(levels + numeric)[:SHOWN],
                )  # fmt: skip
            )
    patterns = sum(1 for _ in cleaning.record.items(_pattern_type()))
    items.append(
        _item(
            f"{patterns} patterns recorded: write each that holds as an open question with its "
            "run; a method that found nothing is a result too",
            "data_add_pattern",
        )  # fmt: skip
    )
    return items


def _measured(cells: pd.Series) -> bool:
    return (
        pd.api.types.is_numeric_dtype(cells)
        and not pd.api.types.is_bool_dtype(cells)
        and (cells.nunique() > 2)
    )


def _pattern_type():
    from logos_data.objects import Pattern

    return Pattern


def _handoff(cleaning: Cleaning, steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    open_q = [q for q in handoff.timing_questions(cleaning) if q.get("answer") is None]
    items = []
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
