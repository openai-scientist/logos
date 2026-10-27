"""The dataset inputs of a run: the brief and the data card of pipeline ``dataset_first``.

Both are inputs of the engine, never required: a run without them is the literature-only flow.
With them, the topic comes from the brief and every hypothesis names variables of the card.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_CARD,
    DataCard,
    DatasetBrief,
    ValueLabel,
)
from logos_contract.case import ResearchCase
from logos_engine import RunContext, StepError

INVALID_PARAMS = "INVALID_PARAMS"
MAX_LEVELS = 8
MAX_LABEL = 400
#: Kinds of variable a hypothesis never analyses.
UNUSABLE_KINDS = ("identifier", "free_text")


@dataclass(frozen=True)
class DatasetContext:
    card: DataCard
    brief: DatasetBrief
    #: Names of the variables a hypothesis may use.
    allowed: frozenset[str]
    #: The text shown to the model.
    block: str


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


def _objective_line(brief: DatasetBrief, case: ResearchCase | None) -> str:
    """The brief's objective; labelled when the case problem says something else (an amended or
    refined case), so the prompt never shows two aims as equals."""
    text = brief.objective.text
    if case is None or case.problem is None or case.problem.text.strip() == text.strip():
        return f"Objective: {text}"
    return f"Objective at the dataset stage (superseded by research case v{case.version}): {text}"


def _head(card: DataCard, brief: DatasetBrief, case: ResearchCase | None = None) -> list[str]:
    unit = f"; unit of observation: {card.unit_of_observation}" if card.unit_of_observation else ""
    lines = [
        f"Dataset: {card.title} ({card.n_rows} rows{unit})",
        _objective_line(brief, case),
    ]
    if (s := card.split) is not None:
        lines.append(
            f"Split ({s.method}, seed {s.seed}): {s.n_exploration} exploration rows (fraction "
            f"{s.exploration_fraction}) and {s.n_confirmation} confirmation rows; exploration "
            "rows only before the plan is locked"
        )
    q = brief.question
    if q is not None:
        lines.append(f"Chosen question {q.id}: {q.text}")
        lines.append(f"  outcome: {', '.join(q.outcome)}")
        lines.append(f"  predictors: {', '.join(q.predictors)}")
        if q.covariates:
            lines.append(f"  covariates: {', '.join(q.covariates)}")
        if q.n_complete is not None:
            lines.append(f"  rows complete on all of them: {q.n_complete}")
    if brief.objective.unmeasured:
        lines.append(f"Not measured in the dataset: {'; '.join(brief.objective.unmeasured)}")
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


def _question_variables(card: DataCard, brief: DatasetBrief) -> list[tuple[str, list[Any]]]:
    q = brief.question
    if q is None:
        return []
    roles = (("outcome", q.outcome), ("predictors", q.predictors), ("covariates", q.covariates))
    return [(role, [card.variable(n) or n for n in names]) for role, names in roles if names]


def scope_terms(card: DataCard, brief: DatasetBrief) -> str:
    """The survey's title and the question's concepts: the words a paper on topic shares."""
    words = [card.title]
    for _, variables in _question_variables(card, brief):
        words.extend(
            v if isinstance(v, str) else (v.concept or v.label or v.name) for v in variables
        )
    return " ".join(words)


def _construct(v) -> str:
    """The concept, with the survey's own wording: live, the concept "total time spent coding"
    stood for "how many years have you been coding in total" and drew papers on coding hours."""
    label = _short(v.label or "")
    if v.concept and label:
        return f"{v.concept} (asked as: {label})"
    return v.concept or label or v.name


def screen_scope(card: DataCard, brief: DatasetBrief) -> str:
    """What the literature screen judges a dataset run against: the survey, its unit and the
    constructs of the chosen question, in words (concepts, not column names)."""
    unit = f"; unit of observation: {card.unit_of_observation}" if card.unit_of_observation else ""
    lines = [f"Dataset: {card.title}{unit}"]
    for role, variables in _question_variables(card, brief):
        words = [v if isinstance(v, str) else _construct(v) for v in variables]
        lines.append(f"  {role}: {'; '.join(words)}")
    return "\n".join(lines)


def build_block(
    card: DataCard,
    brief: DatasetBrief,
    allowed: list[str],
    max_chars: int,
    case: ResearchCase | None = None,
) -> str:
    """The head, then one line per allowed variable. Over ``max_chars``, variables outside the
    chosen question go first, the last one first, and a final line counts them."""
    head = _head(card, brief, case)
    q = brief.question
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


def read_dataset(ctx: RunContext, case: ResearchCase | None = None) -> DatasetContext | None:
    """The brief and the card of this run, checked; ``None`` when the run has neither."""
    brief_file, card_file = ctx.input(DATASET_BRIEF), ctx.input(DATASET_DATA_CARD)
    if brief_file is None and card_file is None:
        return None
    if brief_file is None or card_file is None:
        raise StepError(
            INVALID_PARAMS, "a dataset run needs both the brief and the data card as inputs"
        )
    card_bytes = card_file.path.read_bytes()
    try:
        brief = DatasetBrief.model_validate(json.loads(brief_file.path.read_bytes()))
        card = DataCard.model_validate(json.loads(card_bytes))
    except ValueError as exc:  # JSON errors and pydantic's ValidationError
        raise StepError(INVALID_PARAMS, f"the dataset inputs are not valid: {exc}") from exc
    if brief.data_card_sha256.lower() != hashlib.sha256(card_bytes).hexdigest():
        raise StepError(
            INVALID_PARAMS, "the brief was written for another data card (checksums differ)"
        )
    allowed = _usable(card)
    block = build_block(card, brief, allowed, ctx.settings.dataset_block_chars, case)
    return DatasetContext(card, brief, frozenset(allowed), block)
