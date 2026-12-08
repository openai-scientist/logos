"""The sections of the data card a researcher reads and pastes into a paper: the verdict, what each
pair of variables can carry, the rows from the file to the parts, the cleaning, the limits, the
source and how to cite it. Everything is built from the card and the snapshot, so a number here is
the number of the files, and the words are plain: no name the code uses for itself."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract.artifacts import DataCard
from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_contract.handoff_dataset import PairDimension, PairFitness
from logos_contract.words import AXIS_LABELS, PLAIN_WORDS, VERDICT_WORDS
from logos_tables.quality import names_small

CEILING_WORDS = {
    "descriptive": "describe what the data shows; no association can be claimed",
    "association": "report an association; no cause can be claimed",
    "causal": "a causal claim is open, if the design supports it",
}
#: The strongest claim first.
_CEILING_ORDER = ("causal", "association", "descriptive")
STATUS_WORDS = {"ok": "ok", "limited": "limited", "unknown": "not known"}
PART_WORDS = {
    "exploration": "exploration part",
    "confirmation": "confirmation part",
    "reserve": "reserve part",
}
#: How many open items the page lists before it says how many more the data card file holds.
_OPEN_ITEMS_SHOWN = 8
#: The end of the card gap of a column whose time of recording is not known.
UNPLACED = (
    "when it was recorded is not known, so whether it comes before or after another column is not "
    "known either"
)
#: The same gap as the cards of earlier runs word it.
_UNPLACED_BEFORE = "no place on the timeline"
_CODE_ATTRIBUTES = {
    "self_report": "self-reported answers",
    "instrument": "an instrument or test",
    "administrative": "records kept for another purpose",
    "cross_section": "one point in time",
    "panel": "the same units followed over time",
    "repeated_cross_section": "different units at several points in time",
    "probability": "a random draw from the larger group",
    "self_selected": "people chose to take part",
    "convenience": "the people who were within reach",
    "census": "every unit of the group",
    "unknown": "not known",
}


def plain(text: str) -> str:
    """``text`` with the code's names for a state in plain words."""
    for name, words in PLAIN_WORDS.items():
        text = re.sub(rf"(?<![\w]){name}(?![\w])", words, text)
    return text


@dataclass(frozen=True)
class FlowStep:
    name: str
    label: str
    rows: int | None  # None: withheld because it is a small count
    planned: int | None = None  # the rows the plan gave this part, when the draw gave another count


def strongest_ceiling(pairs: Sequence[PairFitness]) -> str | None:
    """The claim the weakest pair allows: a claim about the question holds for every pair."""
    if not pairs:
        return None
    weakest = max((p.claim_ceiling for p in pairs), key=_CEILING_ORDER.index)
    return weakest


def verdict_lines(
    fitness: tuple[Fitness, list[str], list[str]] | None,
    accepted_by: str | None,
    pairs: Sequence[PairFitness],
) -> list[str]:
    if fitness is None:
        return ["- Verdict: not computed yet; the question map, split or source attributes wait"]
    accepted = f"accepted by the {accepted_by}" if accepted_by else "not accepted"
    lines = [f"- Verdict: {VERDICT_WORDS[fitness[0]]} ({accepted})"]
    ceiling = strongest_ceiling(pairs)
    if ceiling is not None:
        lines.append(f"- Strongest claim the data can carry: {CEILING_WORDS[ceiling]}")
    return lines


def _cell(dimension: PairDimension) -> str:
    return STATUS_WORDS[dimension.status]


def pair_table(pairs: Sequence[PairFitness]) -> list[str]:
    """One row per exposure and outcome pair, one column per axis, then a note for each axis that
    is not ok. A note shared by every pair is written once."""
    if not pairs:
        return []
    axes = list(AXIS_LABELS)
    head = ["Pair", "Claim at most", *(AXIS_LABELS[a] for a in axes)]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for p in pairs:
        row = [
            f"{p.exposure} → {p.outcome}",
            p.claim_ceiling,
            *(_cell(getattr(p, a)) for a in axes),
        ]
        lines.append("| " + " | ".join(row) + " |")
    notes = []
    for axis in axes:
        reasons: dict[str, list[str]] = {}
        for p in pairs:
            dimension = getattr(p, axis)
            if dimension.status != "ok" and dimension.reason:
                reasons.setdefault(dimension.reason, []).append(f"{p.exposure} → {p.outcome}")
        for reason, named in reasons.items():
            who = "all pairs" if len(named) == len(pairs) else ", ".join(named)
            notes.append(f"- {AXIS_LABELS[axis]} ({who}): {plain(reason)}")
    return [*lines, "", *notes] if notes else lines


def computed_lines(snapshot: DatasetSnapshot) -> list[str]:
    """What the stage computed that the stages after it and the report read: the smallest effect
    the confirmation rows detect for each pair, whether the leakage check found a column that
    gives the outcome away, and how unevenly each lead is spread across the
    exposure and how it relates to both ends. Each line states what the snapshot holds."""
    lines = [
        f"- Smallest effect the confirmation rows detect, {p.exposure} → {p.outcome}: "
        f"{p.mde:.3g} ({plain(p.mde_unit or 'unit not stated')})"
        for p in snapshot.pair_fitness
        if p.mde is not None
    ]
    leakage = next(
        (
            c
            for c in (snapshot.ida_summary or {}).get("checks", [])
            if c.get("check_id") == "leakage"
        ),
        None,
    )
    if leakage is not None:
        found = leakage.get("n_findings")
        lines.append(
            "- Leakage check: "
            + (
                f"{found} columns flagged as giving the outcome away"
                if leakage["result"] == "found"
                else "no column found that gives the outcome away"
                if leakage["result"] == "none_found"
                else f"not applicable ({plain(str(leakage.get('reason', '')))})"
            )
        )
    for lead in snapshot.leads:
        both = []
        if lead.exposure_smd is not None:
            both.append(f"standardised difference across the exposure {lead.exposure_smd:.2g}")
        both.append(f"p={lead.p_value:.2g} with {lead.target}")
        if lead.other_end and lead.other_p_value is not None:
            both.append(f"p={lead.other_p_value:.2g} with {lead.other_end}")
        if lead.given and lead.given_p_value is not None:
            both.append(f"p={lead.given_p_value:.2g} given {', '.join(lead.given)}")
        if lead.uncertainty:
            both.append(f"left open by the agent: {lead.uncertainty}")
        lines.append(f"- Lead {lead.column}: " + "; ".join(both))
    return lines


def row_flow(card: DataCard, snapshot: DatasetSnapshot) -> list[FlowStep]:
    """The rows from the file to the parts the analysis uses. The counts are those the snapshot
    publishes: a count between 1 and ``min_cell - 1`` is withheld."""
    split = snapshot.split or {}
    steps = [FlowStep("read", "Rows in the file", card.n_rows)]
    cleaned = snapshot.cleaning_recipe.get("rows")
    if cleaned is not None:
        steps.append(FlowStep("cleaned", "Rows after cleaning", cleaned))
    population = next((r for r in snapshot.question_map if "n_population" in r), None)
    if population is not None:
        steps.append(
            FlowStep(
                "population",
                "Rows of the population the question is about",
                population["n_population"],
            )
        )
        steps.append(
            FlowStep(
                "population_complete",
                "Rows of that population with an answer on every column of the question",
                population["n_population_complete"],
            )
        )
    if split:
        complete = split.get("n_complete")
        if complete is not None and names_small(complete, card.n_rows, card.min_cell):
            complete = None  # the rows left out are few, and the card would name them
        if (answered := _answered_outcome(snapshot)) is not None:
            steps.append(FlowStep("completers", "Rows that answered the outcome", answered[0]))
        steps.append(
            FlowStep("complete", "Rows with an answer on every column of the question", complete)
        )
        # the split divides every row of the file, so a part can hold more rows than the step above
        planned = split.get("sizes") or {}
        comparable = split.get("n_rows") == split.get("n_complete")
        for name, rows in (split.get("parts") or {}).items():
            if name in PART_WORDS and rows != 0:
                differs = comparable and rows is not None and planned.get(name) not in (None, rows)
                steps.append(
                    FlowStep(
                        name,
                        f"{PART_WORDS[name].capitalize()}, of all rows",
                        rows,
                        planned[name] if differs else None,
                    )
                )
    return steps


def _answered_outcome(snapshot: DatasetSnapshot) -> tuple[int | None] | None:
    """The rows that hold a value of the first outcome that the ``completers`` check compared
    (None inside the tuple: withheld), or None when no outcome was compared: the people who remain
    when the outcome is the answer."""
    outcomes = {r.get("column") for r in snapshot.question_map if r.get("kind") == "outcome"}
    for f in snapshot.findings:
        if f.check_id == "completers" and f.columns[:1] and f.columns[0] in outcomes:
            return (f.counts.get("n_filled"),)
    return None


def question_columns(snapshot: DatasetSnapshot) -> list[str]:
    """The columns the question map names, in order of first mention."""
    return list(dict.fromkeys(r["column"] for r in snapshot.question_map if r.get("column")))


def missing_by_question(card: DataCard, snapshot: DatasetSnapshot) -> list[tuple[str, int | None]]:
    """The empty cells of each column of the question, as the card counts them (None: withheld)."""
    held = {v.name: v.summary.n_missing for v in card.variables}
    return [(c, held[c]) for c in question_columns(snapshot) if c in held]


def missing_lines(missing: Sequence[tuple[str, int | None]]) -> list[str]:
    return [f"- {name}: {'withheld' if n is None else n} empty cells" for name, n in missing]


def flow_lines(steps: Sequence[FlowStep]) -> list[str]:
    return [
        f"- {s.label}: {'withheld' if s.rows is None else s.rows}"
        + (
            ""
            if s.planned is None
            else f" (the plan gave {s.planned}: each row is drawn on its own, so a part holds "
            "about its share, not exactly)"
        )
        for s in steps
    ]


_STEP_WORDS = {
    "set_invalid_missing": "values that break a rule you confirmed were set to missing",
    "set_missing_codes": "the codes {codes} were read as missing",
    "normalise_text": "spelling and spacing were tidied",
    "cast": "the type was changed to {type}",
    "keep_word_as_level": "the word {codes} was kept as an answer",
    "drop_duplicate_rows": "rows equal in every column were dropped",
}


def recipe_lines(recipe: Mapping[str, Any]) -> list[str]:
    steps = recipe.get("steps") or []
    if not steps:
        return ["- No value of the file was changed."]
    lines = []
    for step in steps:
        text = _STEP_WORDS.get(step["kind"], "the column was changed").format(
            codes=", ".join(map(str, step.get("codes") or [])), type=step.get("type")
        )
        where = "" if step["kind"] == "drop_duplicate_rows" else f"{step['column']}: "
        lines.append(f"- {where}{text}")
    return lines


def open_items(card: DataCard) -> list[str]:
    """What the run could not settle. The columns whose time of recording is not known are one
    sentence: which of two comes first stays a limit until the researcher confirms it."""
    ends = (UNPLACED, _UNPLACED_BEFORE)
    unplaced = [g for g in card.gaps if g.endswith(ends)]
    others = [g for g in card.gaps if not g.endswith(ends)]
    lines = []
    if unplaced:
        lines.append(
            f"- {len(unplaced)} columns have no known time of recording yet; which of two columns "
            "comes first stays a limit until you confirm it"
        )
    lines += [f"- {plain(gap)}" for gap in others[:_OPEN_ITEMS_SHOWN]]
    if len(others) > _OPEN_ITEMS_SHOWN:
        lines.append(f"- {len(others) - _OPEN_ITEMS_SHOWN} more are in the data card file")
    return lines


def source_lines(card: DataCard) -> list[str]:
    source = card.source
    lines = [
        f"- File: {source.filename} ({source.format}, {source.size_bytes or 0} bytes)",
        f"- SHA-256: {source.sha256}",
        *([f"- Member: {source.member}"] if source.member else []),
        *([f"- Sheet: {source.sheet}"] if source.sheet else []),
        f"- Codebook: {source.codebook or 'none'}",
        f"- Licence: {source.license or 'not recorded'}",
    ]
    if source.connection_kind:
        when = f" on {source.fetched_at}" if source.fetched_at else ""
        lines.append(f"- Read through a {source.connection_kind} connection{when}")
    cite = source.citation or (
        "no citation is recorded; take it from the publisher of the file, and give the SHA-256 "
        "above so a reader can check the file"
    )
    return [*lines, f"- How to cite: {cite}"]


#: What the researcher says of where the data came from, in the order the card prints it.
_ORIGIN_LABELS = {
    "created_by": "Created by",
    "collected_when": "When it was collected",
    "collected_where": "Where it was collected",
    "collected_how": "How the rows were collected",
    "sampling": "How the people were sampled",
    "unit": "What one row is",
    "consent": "Consent of the people",
    "licence": "Licence",
    "citation": "How to cite it",
    "source_url": "Where it can be found",
    "doi": "Persistent identifier (DOI)",
    "release": "Release of the data that was used",
    "data_kind": "Kind of data",
    "availability": "Where the data can be obtained",
    "ethics": "Ethics approval or consent basis",
    "measured_how": "How each group of columns was measured",
    "measured_period": "Over what period they were measured",
}
FIELDS = tuple(_ORIGIN_LABELS)
NOT_STATED = "not stated by the researcher"
#: The kinds of data the researcher names; ``unknown`` when they cannot say.
DATA_KINDS = ("published", "own_unpublished", "third_party_unpublished", "unknown")
#: The key that holds who stands behind a part: ``state:<part>`` in the stored answer.
STATE_PREFIX = "state:"
#: A part with no value of its own for this kind of data says so in these words, in this state.
NONE_BY_NATURE = {
    "own_unpublished": "none: own unpublished data",
    "third_party_unpublished": "none: unpublished data held by a third party",
}
#: Parts that cannot exist for unpublished data; ``licence`` and ``release`` only for the
#: researcher's own data, which has no licence or release of anyone else's.
NO_VALUE_UNPUBLISHED = ("citation", "doi", "source_url")
NO_VALUE_OWN = ("licence", "release")
#: Parts only published data has; the documentation stating one proposes the data as published.
PUBLISHED_PARTS = ("doi", "citation", "licence", "source_url")
#: Text that says nothing was said, typed as if it were an answer.
_PLACEHOLDER = re.compile(
    r"^\W*(not\s+(stated|specified|provided|given|available|known|mentioned|applicable)\b"
    r"|unknown\b|unspecified\b|n/?a\b|no\s+(information|answer|data)\b|tbd\b)",
    re.IGNORECASE,
)


def label(part: str) -> str:
    return _ORIGIN_LABELS[part]


def is_placeholder(text: str) -> bool:
    """True for text such as "Not stated in the supplied response": it is no answer."""
    return bool(_PLACEHOLDER.match(text.strip())) and text.strip() != NOT_STATED


def _stated(provenance: Mapping[str, Any] | None) -> dict[str, str]:
    said = provenance or {}
    return {k: str(said.get(k) or NOT_STATED) for k in FIELDS}


def states_of(provenance: Mapping[str, Any] | None) -> dict[str, str]:
    """Who stands behind each part: its stored state, else ``confirmed`` for a part the researcher
    said and ``unknown`` for one nobody said. An absence is never confirmed."""
    said = provenance or {}
    return {
        k: str(said.get(STATE_PREFIX + k) or ("unknown" if text == NOT_STATED else "confirmed"))
        for k, text in _stated(provenance).items()
    }


def provenance_lines(
    provenance: Mapping[str, Any] | None, origin: Mapping[str, Any] | None = None
) -> list[str]:
    """Where the data came from: the researcher's words, or "not stated by the researcher" for
    what they did not say. With the ``origin`` of the snapshot a part nobody confirmed names who
    says it and the passage it rests on, so a licence or a kind of data is never read as the
    researcher's word."""
    states = (origin or {}).get("states") or {}
    quotes = (origin or {}).get("quotes") or {}
    lines = []
    for k, text in _stated(provenance).items():
        note = ""
        if states.get(k) == "proposed":
            quote = " ".join(str(quotes.get(k) or "").split())
            if not quote:
                source = "from the record of the source"
            elif k == "citation":  # the quote is the citation itself
                source = "the documentation states it"
            else:
                source = f"the documentation says: “{quote[:160]}”"
            note = f" (a proposal, not confirmed by you; {source})"
        lines.append(f"- {_ORIGIN_LABELS[k]}: {text}{note}")
    return lines


def origin_of(provenance: Mapping[str, Any] | None) -> dict[str, Any]:
    """The origin of the data as the snapshot states it: each part the researcher said or "not
    stated by the researcher", and one limit for the parts they left out. The limit is a statement
    of what a methods section cannot report; it blocks nothing."""
    parts = _stated(provenance)
    states = states_of(provenance)
    # a part that fits one kind of data only is a gap for that kind: the availability and the
    # ethics basis of unpublished data; the DOI and the release are never one
    skipped = {"doi", "release", "data_kind"}
    if parts["data_kind"] not in NONE_BY_NATURE:
        skipped |= {"availability", "ethics"}
    left = [
        _ORIGIN_LABELS[k].lower()
        for k, text in parts.items()
        if text == NOT_STATED and k not in skipped
    ]
    limits = []
    if left:
        limits.append(
            "origin of the data: the researcher did not state " + "; ".join(left) + ", so a report "
            "cannot say them"
        )
    if parts["data_kind"] == "unknown":
        limits.append("origin of the data: the researcher could not say where it came from")
    return {"answered": bool(provenance), "parts": parts, "states": states, "limits": limits}


def attribute_words(value: str | None) -> str:
    return _CODE_ATTRIBUTES.get(value or "", value or "not known")
