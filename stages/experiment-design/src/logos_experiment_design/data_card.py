"""The dataset inputs of a run: the data card that makes the data role ``analysis``, and the brief.

A data card input turns the plan into a statistical analysis plan for the uploaded dataset. Code
renders the card to the Markdown source ``data_card.md``, so the numbers a plan takes from the
card are sourced numbers for the plan rules.
"""

import logging
from pathlib import Path

from logos_contract.artifacts import DATASET_BRIEF, DATASET_DATA_CARD, DataCard, DatasetBrief
from logos_contract.case import ResearchCase
from logos_engine import RunContext, StepError
from pydantic import ValidationError

_LOGGER = logging.getLogger(__name__)
CARD_FILE = "data_card.json"  # the validated card, in the root of the run workspace
DATA_CARD_SOURCE = "sources/001-data_card.md"  # where the store files the second source


def _input(ctx: RunContext, schema_id: str):
    return next((i for i in ctx.inputs if i.ref.schema_id == schema_id), None)


def is_analysis(ctx: RunContext) -> bool:
    return _input(ctx, DATASET_DATA_CARD) is not None


def read_card(ctx: RunContext) -> DataCard | None:
    """The validated data card input; None when the run has none. A malformed card fails."""
    item = _input(ctx, DATASET_DATA_CARD)
    if item is None:
        return None
    try:
        return DataCard.model_validate_json(item.path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise StepError("VALIDATION_ERROR", f"malformed {DATASET_DATA_CARD} input") from exc


def read_brief(ctx: RunContext) -> DatasetBrief | None:
    """Optional input: an invalid document is logged and skipped, it never fails the run."""
    item = _input(ctx, DATASET_BRIEF)
    if item is None:
        return None
    try:
        return DatasetBrief.model_validate_json(item.path.read_bytes())
    except (OSError, ValidationError) as exc:
        _LOGGER.warning("Skipping optional %s input: %s", DATASET_BRIEF, type(exc).__name__)
        return None


def _objective_label(ctx: RunContext, brief: DatasetBrief) -> str:
    """``Objective``, or a superseded label when the case problem says something else (an amended
    or refined case), so the plan never reads two aims as equals. A case that does not parse is
    reported by the case section, not here."""
    try:
        case = ResearchCase.from_params(ctx.params)
    except ValueError:
        return "Objective"
    if case.problem is None or case.problem.text.strip() == brief.objective.text.strip():
        return "Objective"
    return f"Objective at the dataset stage (superseded by research case v{case.version})"


def brief_text(ctx: RunContext) -> str:
    """The objective and the chosen question of the dataset brief, for the research brief."""
    brief = read_brief(ctx)
    if brief is None:
        return ""
    label = _objective_label(ctx, brief)
    lines = ["", "## Dataset brief", "", f"- **{label}:** {brief.objective.text}"]
    if brief.objective.unmeasured:
        lines.append(
            "- **Concepts no variable measures:** " + ", ".join(brief.objective.unmeasured)
        )
    if (question := brief.question) is not None:
        lines += [
            f"- **Chosen question {question.id}:** {question.text}",
            f"  - Family: {question.family}",
            f"  - Outcome: {', '.join(question.outcome)}",
            f"  - Predictors: {', '.join(question.predictors)}",
        ]
        if question.covariates:
            lines.append(f"  - Covariates: {', '.join(question.covariates)}")
        if question.rationale:
            lines.append(f"  - Rationale: {question.rationale}")
    return "\n".join(lines) + "\n"


def focus_names(hypotheses: list[dict], brief: DatasetBrief | None) -> set[str]:
    """The variables the chosen hypotheses and the brief's question name."""
    names: set[str] = set()
    for h in hypotheses:
        variables = h.get("variables")
        if isinstance(variables, dict):
            for role in ("outcome", "exposure", "covariates"):
                names.update(x for x in variables.get(role) or [] if isinstance(x, str))
    if brief is not None and (question := brief.question) is not None:
        names.update([*question.outcome, *question.predictors, *question.covariates])
    return names


def _short(text: str | None, limit: int = 100) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def render_card(card: DataCard, focus: set[str] | None = None) -> str:
    """The data card as Markdown: facts, split, access records and the variables.

    With ``focus``, only those variables show their levels; every other one is a single line, so
    a card of hundreds of columns fits a specialist's token ceiling. Validators read the full card.
    """
    source = card.source
    lines = [
        f"# Data card: {card.title} ({card.dataset_id})",
        "",
        *([card.description, ""] if card.description else []),
        f"- Unit of observation: {card.unit_of_observation or 'not stated'}",
        f"- Rows: {card.n_rows}; columns: {card.n_columns}",
        f"- Minimum cell: {card.min_cell} (a category with fewer rows shows no count: <min_cell)",
        f"- File: {source.filename} ({source.format}), sha256 {source.sha256}"
        + (f", {source.size_bytes} bytes" if source.size_bytes is not None else ""),
        f"- License: {source.license or 'not stated'}",
    ]
    if source.citation:
        lines.append(f"- Citation: {source.citation}")
    lines += ["", "## Split"]
    if card.split is None:
        lines.append("No split was recorded.")
    else:
        s = card.split
        lines.append(
            f"- Method {s.method}, seed {s.seed}: {s.n_exploration} exploration rows "
            f"(fraction {s.exploration_fraction}) and {s.n_confirmation} confirmation rows."
        )
    lines += ["", "## Access records"]
    if not card.access:
        lines.append("None recorded.")
    for record in card.access:
        detail = f": {record.detail}" if record.detail else ""
        lines.append(f"- {record.actor} saw rows {record.rows}: {record.what}{detail}")
    if card.caveats:
        lines += ["", "## Caveats", *(f"- {c}" for c in card.caveats)]
    if card.gaps:
        lines += ["", "## Gaps", *(f"- {g}" for g in card.gaps)]
    if card.decisions:
        lines += ["", "## Decisions (settled before analysis; follow them)"]
        for d in card.decisions:
            note = f" Note: {d.note}" if d.note else ""
            where = ", ".join(d.variables)
            lines.append(f"- {d.question} → {d.label} (by {d.by}; variables: {where}).{note}")
    lines += ["", "## Variables"]
    for v in [v for v in card.variables if not focus or v.name in focus]:
        lines += [
            "",
            f"### {v.name}",
            f"- Label: {v.label or 'none'}",
            f"- Measure: {v.measure}; kind: {v.kind}",
            f"- n_valid: {v.summary.n_valid}; n_missing: {v.summary.n_missing}",
            "- Missing codes: " + (", ".join(v.missing_values) if v.missing_values else "none"),
        ]
        if v.blank_means is not None:
            lines.append(f"- A blank answer means {v.blank_means} (not missing)")
        if v.values:
            lines.append("- Levels:")
            for level in v.values:
                name = level.value + (f" ({level.label})" if level.label else "")
                count = "<min_cell" if level.count is None else str(level.count)
                lines.append(f"  - {name}: {count}" + (" [missing]" if level.missing else ""))
    if others := [v for v in card.variables if focus and v.name not in focus]:
        lines += ["", "## Other variables (no hypothesis names them; levels not shown)", ""]
        lines += [
            f"- {v.name}: {v.measure}, {v.kind}; n_valid {v.summary.n_valid}; "
            + (_short(v.label) or "no label")
            for v in others
        ]
    return "\n".join(lines) + "\n"


def stored_card(run_path: Path) -> DataCard:
    """The data card of a run, as the workspace kept it."""
    return DataCard.model_validate_json((run_path / CARD_FILE).read_text(encoding="utf-8"))


def write_card(card: DataCard, workdir: Path, focus: set[str] | None = None) -> Path:
    """The rendered data card, named so the store files it as ``sources/001-data_card.md``."""
    workdir.mkdir(parents=True, exist_ok=True)
    path = workdir / "data_card.md"
    path.write_text(render_card(card, focus), encoding="utf-8")
    return path
