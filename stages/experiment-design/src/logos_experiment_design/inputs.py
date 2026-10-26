"""Turn the typed hypothesis inputs of a run into the Markdown file the workflow reads."""

import json
import logging
import re
from pathlib import Path

from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    HYPOTHESIS_HYPOTHESES,
    REVIEW_FINDINGS,
    SELECTION_HYPOTHESIS_IDS,
)
from logos_contract.artifacts import (
    HYPOTHESIS_EVIDENCE,
    EvidenceArtifact,
    HypothesesArtifact,
    Hypothesis,
)
from logos_contract.case import IntentKind, ResearchCase
from logos_contract.review import ReviewFindings
from logos_engine import RunContext, StepError
from pydantic import ValidationError

from logos_experiment_design.data_card import brief_text

VALIDATION_ERROR = "VALIDATION_ERROR"
NO_HYPOTHESIS = "NO_HYPOTHESIS"
_SKIPPED_FIELDS = {"id", "statement", "quantities"}
_LOGGER = logging.getLogger(__name__)
_TRIM = 300
_HYPOTHESIS_ANCHOR = re.compile(r"item:([A-Za-z0-9_.-]+)")


def _value(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return "".join(f"\n  - {item}" for item in value)
    return json.dumps(value, ensure_ascii=False)


def _trim(value: object) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= _TRIM else text[: _TRIM - 1].rstrip() + "…"


def _evidence_lines(card: dict) -> list[str]:
    year = f" ({_trim(card['year'])})" if card.get("year") else ""
    link = _trim(card.get("doi") or card.get("url") or "")
    lines = [f"- {_trim(card['title'])}{year}" + (f" — {link}" if link else "")]
    for field in ("data", "metrics", "findings"):
        if card.get(field):
            lines.append(f"  - {field.capitalize()}: {_trim(card[field])}")
    return lines


def _cell(value: object) -> str:
    return _trim(value).replace("|", r"\|")


def _quantity_lines(quantities: list[dict]) -> list[str]:
    lines = ["", "### Quantities", "", "| Name | Value | Unit | Provenance | Source or reason |"]
    lines.append("| --- | --- | --- | --- | --- |")
    for q in quantities:
        origin = q.get("ref") if q["provenance"] != "chosen" else q.get("why")
        row = (q["name"], q["value"], q.get("unit", ""), q["provenance"], origin or "")
        lines.append("| " + " | ".join(_cell(x) for x in row) + " |")
    return lines


def _render(hypotheses: list[dict], cards: dict[str, dict], issues: list[str]) -> str:
    blocks = ["# Hypotheses"]
    for hypothesis in hypotheses:
        lines = [f"## {hypothesis['id']}: {hypothesis['statement']}", ""]
        lines += [
            f"- **{name}:** {_value(value)}"
            for name, value in hypothesis.items()
            if name not in _SKIPPED_FIELDS
        ]
        if hypothesis.get("quantities"):
            lines += _quantity_lines(hypothesis["quantities"])
        refs = hypothesis.get("evidence_refs")
        cited = (
            [cards[ref] for ref in refs if isinstance(ref, str) and ref in cards]
            if isinstance(refs, list)
            else []
        )
        if cited:
            lines += ["", "### Evidence", ""]
            for card in cited:
                lines += _evidence_lines(card)
        blocks.append("\n".join(lines).rstrip())
    if issues:
        blocks.append("\n".join(["## Known issues from hypothesis review", "", *issues]))
    return "\n\n".join(blocks) + "\n"


def _evidence_cards(ctx: RunContext) -> dict[str, dict]:
    """Optional input: an invalid document is logged and skipped, it never fails the run."""
    cards: dict[str, dict] = {}
    for item in (i for i in ctx.inputs if i.ref.schema_id == HYPOTHESIS_EVIDENCE):
        try:
            document = EvidenceArtifact.model_validate_json(item.path.read_bytes())
        except (OSError, ValidationError) as exc:
            _LOGGER.warning(
                "Skipping optional %s input: %s", HYPOTHESIS_EVIDENCE, type(exc).__name__
            )
            continue
        cards.update({c.card_id: c.model_dump(exclude_none=True) for c in document.cards})
    return cards


def _known_issues(ctx: RunContext, ids: set[str], artifact_id: str) -> list[str]:
    found = [i for i in ctx.inputs if i.ref.schema_id == REVIEW_FINDINGS]
    if not found:
        return []
    try:
        report = ReviewFindings.model_validate_json(found[-1].path.read_bytes())
    except (OSError, ValidationError) as exc:
        _LOGGER.warning("Skipping optional %s input: %s", REVIEW_FINDINGS, type(exc).__name__)
        return []
    issues = []
    for finding in report.findings:
        if finding.severity.value not in ("blocking", "major"):
            continue
        anchored = finding.anchor.artifact_id
        if isinstance(anchored, str) and anchored != artifact_id:
            continue
        match = _HYPOTHESIS_ANCHOR.match(finding.anchor.locator)
        if match is None or any(match[1] == i or match[1].startswith(i + ".") for i in ids):
            issues.append(
                f"- [{_trim(finding.finding_id)}] ({finding.severity.value}) "
                f"{_trim(finding.anchor.locator)}: {_trim(finding.issue)}"
            )
    return issues


def _brief(ctx: RunContext) -> str:
    guidance = ctx.params.get("guidance", [])
    if not isinstance(guidance, list) or not all(isinstance(item, str) for item in guidance):
        raise StepError(VALIDATION_ERROR, "params.guidance must be a list of strings")
    decisions = ctx.request.inputs.decisions
    lines = ([decisions.note] if decisions and decisions.note else []) + guidance
    if not lines:
        return ""
    return "\n## Research lead brief\n\n" + "".join(f"- {line}\n" for line in lines)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _bullets(label: str, items: list[str]) -> list[str]:
    return [f"- **{label}:**", *(f"  - {_flat(item)}" for item in items)] if items else []


def _posture_line(case: ResearchCase) -> str:
    """The design posture: the PI charter's when there is one, else from the intent."""
    if case.charter is not None:
        posture, origin = case.charter.risk_posture, "PI charter"
    else:
        confirmatory = case.intent.kind in (IntentKind.test, IntentKind.compare)
        posture, origin = "confirmatory" if confirmatory else "exploratory", "intent"
    return f"- **Design posture ({origin}):** {posture}"


def _case_section(ctx: RunContext) -> str:
    """The researcher's case and the PI's charter, so the plan answers the aim and its limits.

    Free text is flattened or demoted so it cannot add a heading the steps would read as a
    hypothesis or section."""
    try:
        case = ResearchCase.from_params(ctx.params)
    except ValueError as exc:
        raise StepError(VALIDATION_ERROR, str(exc)) from None
    lines: list[str] = []
    if case.problem is not None:
        lines.append(f"- **Problem:** {_flat(case.problem.text)}")
    lines.append(f"- **Intent ({case.intent.kind.value}):** {_flat(case.intent.text)}")
    if case.context.strip():
        context = _demote(case.context.strip()).splitlines()
        lines += ["- **Context:**", *(f"  {line}".rstrip() for line in context)]
    lines += _bullets("Constraints", case.constraints)
    lines += _bullets(
        "References the researcher named",
        [f"{r.citation} ({r.note})" if r.note else r.citation for r in case.references],
    )
    lines += _bullets(
        "Clarifications (researcher's answers)",
        [f"Q: {item.question} A: {item.answer}" for item in case.clarifications],
    )
    lines += _bullets(
        "Amendments (changes after the case settled)",
        [f"v{a.version}, {', '.join(a.fields)}: {a.reason}" for a in case.amendments],
    )
    lines.append(_posture_line(case))
    if charter := case.charter:
        lines += _bullets("Objectives (PI charter)", charter.objectives)
        lines += _bullets("Success criteria (PI charter)", charter.success_criteria)
        lines += _bullets("Kill criteria (PI charter)", charter.kill_criteria)
        lines += _bullets("Out of scope (PI charter)", charter.scope_out)
        lines += _bullets("Assumptions (PI charter)", charter.assumptions)
    return "\n## Research case\n\n" + "\n".join(lines) + "\n"


def _send_back_note(ctx: RunContext) -> str:
    notes = [f.note.strip() for f in ctx.request.inputs.feedback if f.note and f.note.strip()]
    if not notes:
        return ""
    return "\n## Research lead send-back\n\n" + "".join(f"- {note}\n" for note in notes)


def _demote(text: str) -> str:
    """Push every heading two levels down, outside code fences."""
    lines, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        lines.append("##" + line if not fenced and line.startswith("#") else line)
    return "\n".join(lines)


def _previous_plan(ctx: RunContext) -> str:
    """Optional input: the last sent-back plan. An unreadable file is logged and skipped."""
    plans = [i for i in ctx.history if i.ref.schema_id == EXPERIMENT_DESIGN_EXP_PLAN]
    if not plans:
        return ""
    try:
        text = plans[-1].path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        _LOGGER.warning(
            "Skipping optional %s history: %s", EXPERIMENT_DESIGN_EXP_PLAN, type(exc).__name__
        )
        return ""
    return "\n## Previous plan (sent back)\n\n" + _demote(text).strip() + "\n"


def _selected(ctx: RunContext) -> tuple[list[Hypothesis], str]:
    """The chosen hypotheses (typed) and the artifact id of the document they came from.

    The runner already downloaded the inputs and checked their hashes. The hypotheses document
    must validate as ``HypothesesArtifact``.
    """
    refs = [i for i in ctx.inputs if i.ref.schema_id == HYPOTHESIS_HYPOTHESES]
    if len(refs) != 1:
        raise StepError(VALIDATION_ERROR, f"expected one {HYPOTHESIS_HYPOTHESES} input")
    item = refs[0]
    try:
        document = HypothesesArtifact.model_validate_json(item.path.read_bytes())
    except (OSError, ValidationError) as exc:
        raise StepError(VALIDATION_ERROR, f"malformed {HYPOTHESIS_HYPOTHESES} input") from exc
    if not document.hypotheses:
        raise StepError(
            NO_HYPOTHESIS,
            "the hypothesis stage published no hypothesis; read its gaps, then run it again "
            "with a wider question or search",
        )
    ids = [h.id for h in document.hypotheses]
    decisions = ctx.request.inputs.decisions
    chosen = (decisions.selection.get(SELECTION_HYPOTHESIS_IDS) if decisions else None) or ids
    if not set(chosen) <= set(ids):
        raise StepError(VALIDATION_ERROR, "unknown hypothesis id")
    return [h for h in document.hypotheses if h.id in set(chosen)], item.ref.artifact_id


def selected_hypotheses(ctx: RunContext) -> list[dict]:
    """The chosen hypotheses as plain dicts, extra fields such as ``variables`` included."""
    return [h.model_dump() for h in _selected(ctx)[0]]


def selected_ids(ctx: RunContext) -> list[str]:
    """The ids of the chosen hypotheses."""
    return [h.id for h in _selected(ctx)[0]]


def quantity_values(ctx: RunContext) -> list[str]:
    """Values of the chosen hypotheses' typed quantities, every provenance."""
    return [q.value for h in _selected(ctx)[0] for q in h.quantities]


def write_hypotheses(ctx: RunContext, workdir: Path) -> Path:
    """Render the chosen hypotheses, their evidence and known review issues to Markdown."""
    hypotheses, artifact_id = _selected(ctx)
    kept = [h.model_dump(exclude_unset=True) for h in hypotheses]
    workdir.mkdir(parents=True, exist_ok=True)
    cards = _evidence_cards(ctx)
    issues = _known_issues(ctx, {h["id"] for h in kept}, artifact_id)
    path = workdir / "hypotheses.md"
    path.write_text(
        _render(kept, cards, issues)
        + brief_text(ctx)
        + _case_section(ctx)
        + _brief(ctx)
        + _send_back_note(ctx)
        + _previous_plan(ctx),
        encoding="utf-8",
    )
    return path
