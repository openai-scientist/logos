"""The dataset inputs of a run: the data card, and the brief when the dataset stage wrote one.

Both are inputs of the engine, never required: a run without them is the literature-only flow.
With a card, every hypothesis names variables of the card. The brief is optional: it adds the
chosen question, whose variables then focus the block and the literature screen. The topic is
always the problem of the research case.

The dataset stage may also suggest public datasets outside the run (an optional third input). They
reach the prompt of the final set only, as directions for a later run.

A run may also carry what exploration found (``patterns.json`` of the ``explore`` step) and, after
a send-back, the evidence records of earlier rounds. Both reach the generation prompts as tables
that code renders.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DATASET_DATA_SUGGESTIONS,
    EVIDENCE_RECORDS,
    Candidate,
    DataCard,
    DatasetBrief,
    DataSuggestions,
    EvidenceRecord,
    EvidenceRecords,
    ValueLabel,
)
from logos_contract.case import ResearchCase
from logos_contract.jobs import Pattern
from logos_engine import RunContext, StepError

from logos_hypothesis.steps import EXPLORE

INVALID_PARAMS = "INVALID_PARAMS"
PATTERNS_FILE = "patterns.json"
MAX_LEVELS = 8
MAX_LABEL = 400
#: Kinds of variable a hypothesis never analyses.
UNUSABLE_KINDS = ("identifier", "free_text")


@dataclass(frozen=True)
class DatasetContext:
    card: DataCard
    #: None when the dataset stage wrote no brief (the case problem alone sets the aim).
    brief: DatasetBrief | None
    #: Names of the variables a hypothesis may use.
    allowed: frozenset[str]
    #: The text shown to the model.
    block: str
    #: Public datasets outside this run, by candidate id; empty when the dataset stage found none.
    suggestions: Mapping[str, Candidate] = field(default_factory=dict)
    #: The text of the suggestions shown to the model; empty without suggestions.
    suggestions_block: str = ""
    #: The pairs the exploration screen found, by pattern id; empty when it found none.
    patterns: Mapping[str, Pattern] = field(default_factory=dict)
    #: The evidence records of earlier rounds (a send-back); empty in a first round.
    records: tuple[EvidenceRecord, ...] = ()
    #: The patterns and the earlier verdicts as tables for the generation prompts.
    exploration_block: str = ""


def _usable(card: DataCard) -> list[str]:
    return [
        v.name
        for v in card.variables
        if v.kind not in UNUSABLE_KINDS and "possible_pii" not in v.flags
    ]


def _levels(values: list[ValueLabel]) -> str:
    shown = [v.label or v.value for v in values if not v.missing]
    if not shown:
        return ""
    more = "…" if len(shown) > MAX_LEVELS else ""
    return f"; levels: {', '.join(shown[:MAX_LEVELS])}{more}"


def _variable_line(card: DataCard, name: str) -> str:
    v = card.variable(name)
    assert v is not None
    label = f" — {v.label}" if v.label else ""
    blank = f"; blank = {v.blank_means}" if v.blank_means else ""
    missing = f"; missing codes: {', '.join(v.missing_values)}" if v.missing_values else ""
    return (
        f"{v.name}{label} [{v.measure}; {v.kind}; {v.summary.n_valid} valid"
        f"{_levels(v.values)}{missing}{blank}]"
    )


def _head(
    card: DataCard, brief: DatasetBrief | None, case: ResearchCase | None = None
) -> list[str]:
    unit = f"; unit of observation: {card.unit_of_observation}" if card.unit_of_observation else ""
    lines = [f"Dataset: {card.title} ({card.n_rows} rows{unit})"]
    if case is not None and case.problem is not None:
        lines.append(f"Objective: {case.problem.text.strip()}")
    if (s := card.split) is not None:
        lines.append(
            f"Split ({s.method}, seed {s.seed}): {s.n_exploration} exploration rows (fraction "
            f"{s.exploration_fraction}) and {s.n_confirmation} confirmation rows; exploration "
            "rows only before the plan is locked"
        )
    q = brief.question if brief is not None else None
    if q is not None:
        lines.append(f"Chosen question {q.id}: {q.text}")
        lines.append(f"  variables: {', '.join(q.variables)}")
        if q.n_complete is not None:
            lines.append(f"  rows complete on all of them: {q.n_complete}")
    if card.decisions:  # what the researcher (or, in auto mode, the agent) settled about the data
        lines.append("Decisions:")
        lines.extend(f"  {d.question} -> {d.label} ({d.by})" for d in card.decisions)
    lines.append("Variables (name — label [measure; kind; valid rows; levels]):")
    return lines


def _short(text: str) -> str:
    """At most ``MAX_LABEL`` characters, cut at a word. A real run showed a cut at 160
    characters dropped "If your answer is '0', please leave blank", which gives
    WorkExp's missing values their meaning."""
    text = " ".join(text.split())
    if len(text) <= MAX_LABEL:
        return text
    return text[:MAX_LABEL].rsplit(" ", 1)[0] + " …"


def _question_variables(card: DataCard, brief: DatasetBrief | None) -> list[Any]:
    """The chosen question's variables: card entries, or the bare name when the card has none."""
    q = brief.question if brief is not None else None
    return [card.variable(n) or n for n in q.variables] if q is not None else []


def scope_terms(card: DataCard, brief: DatasetBrief | None) -> str:
    """The survey's title and the question's concepts: the words a paper on topic shares."""
    words = [card.title]
    words.extend(
        v if isinstance(v, str) else (v.concept or v.label or v.name)
        for v in _question_variables(card, brief)
    )
    return " ".join(words)


def _construct(v) -> str:
    """The concept, with the survey's own wording: live, the concept "total time spent coding"
    stood for "how many years have you been coding in total" and drew papers on coding hours."""
    label = _short(v.label or "")
    if v.concept and label:
        return f"{v.concept} (asked as: {label})"
    return v.concept or label or v.name


def screen_scope(card: DataCard, brief: DatasetBrief | None) -> str:
    """What the literature screen judges a dataset run against: the survey, its unit and the
    constructs of the chosen question, in words (concepts, not column names)."""
    unit = f"; unit of observation: {card.unit_of_observation}" if card.unit_of_observation else ""
    lines = [f"Dataset: {card.title}{unit}"]
    variables = _question_variables(card, brief)
    if variables:
        words = [v if isinstance(v, str) else _construct(v) for v in variables]
        lines.append(f"  variables: {'; '.join(words)}")
    return "\n".join(lines)


def build_block(
    card: DataCard,
    brief: DatasetBrief | None,
    allowed: list[str],
    max_chars: int,
    case: ResearchCase | None = None,
) -> str:
    """The head, then one line per allowed variable. Over ``max_chars``, variables outside the
    chosen question go first, the last one first, and a final line counts them."""
    head = _head(card, brief, case)
    q = brief.question if brief is not None else None
    keep = set(q.variables) if q is not None else set()
    shown = list(allowed)

    def render() -> str:
        lines = [*head, *(_variable_line(card, n) for n in shown)]
        if len(shown) < len(allowed):
            lines.append(f"… {len(allowed) - len(shown)} more variables not shown")
        return "\n".join(lines)

    text = render()
    while len(text) > max_chars:
        drop = next((n for n in reversed(shown) if n not in keep), None)
        if drop is None:
            break
        shown.remove(drop)
        text = render()
    return text


def _first_sentence(text: str) -> str:
    return re.split(r"(?<=[.!?])\s", " ".join(text.split()), maxsplit=1)[0]


def suggestions_block(candidates: Mapping[str, Candidate]) -> str:
    """One entry per suggested dataset: id, title, repository, the first sentence of why and the
    column that measures each concept. Metadata only; no value."""
    lines = []
    for cid, c in candidates.items():
        pairs = "; ".join(f"{k} -> {v}" for k, v in c.concept_columns.items() if v)
        lines.append(
            f"{cid}: {c.title} ({c.repository}). {_first_sentence(c.why)}"
            + (f" Columns: {pairs}." if pairs else "")
        )
    return "\n".join(lines)


def read_suggestions(ctx: RunContext) -> dict[str, Candidate]:
    """The datasets the dataset stage suggested for a new direction, by candidate id; empty when
    the run has no such input."""
    file = ctx.input(DATASET_DATA_SUGGESTIONS)
    if file is None:
        return {}
    try:
        document = DataSuggestions.model_validate(json.loads(file.path.read_bytes()))
    except ValueError as exc:
        raise StepError(INVALID_PARAMS, f"the data suggestions are not valid: {exc}") from exc
    return {
        c.candidate_id: c
        for view in document.suggestions
        if view.purpose == "new_direction"
        for c in view.candidates
    }


def _number(value: float) -> str:
    return f"{value:.3g}"


def exploration_block(
    card: DataCard, patterns: list[Pattern], records: tuple[EvidenceRecord, ...], shown: int
) -> str:
    """The top ``shown`` patterns by adjusted p and the verdicts of earlier rounds, as text.

    The numbers are the runner's and the Platform's, rendered here; a model never writes one.
    A card with no split has no exploration rows, so it gets no patterns section."""
    sections: list[str] = []
    if card.split is not None and not patterns:
        sections.append(
            "No pattern from the exploration rows is available in this run: give every "
            'hypothesis origin "literature".'
        )
    elif patterns:
        top = sorted(patterns, key=lambda p: p.p_adjusted)[:shown]
        lines = [
            "PATTERNS FROM THE EXPLORATION ROWS (computed by code on the exploration rows only; "
            "they are leads to test, not evidence; the confirmation rows are untouched). A "
            'hypothesis built on one has origin "data" and lists its id in "pattern_ids":',
            "id | exposure | outcome | family | estimate [CI] | adjusted p",
        ]
        lines.extend(
            f"{p.pattern_id} | {p.exposure} | {p.outcome} | {p.family} | "
            f"{_number(p.estimate.value)} [{_number(p.estimate.ci_low)}, "
            f"{_number(p.estimate.ci_high)}] | {_number(p.p_adjusted)}"
            for p in top
        )
        sections.append("\n".join(lines))
    if records:
        lines = [
            "TRIED BEFORE (evidence records of earlier rounds; code set the verdicts and grades):",
            "claim (exposure|outcome|direction) | verdict | grade | estimate [CI]",
        ]
        for r in records:
            estimate = (
                f"{_number(r.estimate)} [{_number(r.ci_low)}, {_number(r.ci_high)}]"
                if r.estimate is not None and r.ci_low is not None and r.ci_high is not None
                else "none"
            )
            claim = r.claim_key or f"hypotheses {', '.join(r.hypothesis_ids)}"
            lines.append(f"{claim} | {r.verdict} | {r.grade} | {estimate}")
        sections.append("\n".join(lines))
    return "".join(f"{section}\n\n" for section in sections)


def read_patterns(ctx: RunContext) -> dict[str, Pattern]:
    """The patterns the ``explore`` step stored, by pattern id; empty when it stored none."""
    if not ctx.exists(EXPLORE, PATTERNS_FILE):
        return {}
    try:
        rows = ctx.read_json(EXPLORE, PATTERNS_FILE)["patterns"]
        found = [Pattern.model_validate(r) for r in rows]
    except (ValueError, KeyError, TypeError) as exc:
        raise StepError(INVALID_PARAMS, f"the stored patterns are not valid: {exc}") from exc
    return {p.pattern_id: p for p in found}


def read_records(ctx: RunContext) -> tuple[EvidenceRecord, ...]:
    """The evidence records of earlier rounds, when the run is a send-back that carries them."""
    file = ctx.input(EVIDENCE_RECORDS)
    if file is None:
        return ()
    try:
        return tuple(EvidenceRecords.model_validate(json.loads(file.path.read_bytes())).records)
    except ValueError as exc:
        raise StepError(INVALID_PARAMS, f"the evidence records are not valid: {exc}") from exc


def read_dataset(ctx: RunContext, case: ResearchCase | None = None) -> DatasetContext | None:
    """The card of this run, and its brief when there is one, checked; ``None`` when the run has
    neither. A brief without a card is refused."""
    brief_file, card_file = ctx.input(DATASET_BRIEF), ctx.input(DATASET_DATA_CARD)
    if brief_file is None and card_file is None:
        return None
    if card_file is None:
        raise StepError(INVALID_PARAMS, "a dataset run needs the data card as an input")
    card_bytes = card_file.path.read_bytes()
    try:
        brief = (
            DatasetBrief.model_validate(json.loads(brief_file.path.read_bytes()))
            if brief_file is not None
            else None
        )
        card = DataCard.model_validate(json.loads(card_bytes))
    except ValueError as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"the dataset inputs are not valid: {exc}") from exc
    if (
        brief is not None
        and brief.data_card_sha256.lower() != hashlib.sha256(card_bytes).hexdigest()
    ):
        raise StepError(
            INVALID_PARAMS, "the brief was written for another data card (checksums differ)"
        )
    allowed = _usable(card)
    block = build_block(card, brief, allowed, ctx.settings.dataset_block_chars, case)
    suggestions = read_suggestions(ctx)
    patterns, records = read_patterns(ctx), read_records(ctx)
    return DatasetContext(
        card,
        brief,
        frozenset(allowed),
        block,
        suggestions,
        suggestions_block(suggestions),
        patterns,
        records,
        exploration_block(card, list(patterns.values()), records, ctx.settings.explore_shown),
    )
