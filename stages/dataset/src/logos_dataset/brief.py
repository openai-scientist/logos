"""``brief``: render the research brief as Markdown."""

from __future__ import annotations

from logos_contract.artifacts import DataCard, DatasetBrief, Question


def _concerns(question: Question) -> list[str]:
    return list((question.model_extra or {}).get("concerns", []))


def render_brief(brief: DatasetBrief, card: DataCard) -> str:
    lines = ["# Research brief", ""]
    if brief.domains:
        lines += [f"Domains: {', '.join(brief.domains)}", ""]
    question = brief.question
    if brief.chosen and question:
        lines += [f"## Chosen question {question.id}", "", brief.chosen.text, ""]
        lines += [f"Source: {brief.chosen.source}"]
        for name in question.variables:
            v = card.variable(name)
            label = f" - {v.label}" if v and v.label else ""
            measure = f" ({v.measure})" if v else ""
            lines.append(f"- {name}{label}{measure}")
        shown = "too few to show" if question.n_complete is None else question.n_complete
        lines += ["", f"Complete rows: {shown}"]
    lines += ["", "## Other questions", ""]
    lines += [
        f"- {q.id}: {q.text} ({', '.join(q.variables)})"
        for q in brief.questions
        if brief.chosen is None or q.id != brief.chosen.question_id
    ] or ["- none"]
    lines += ["", "## Concerns", ""]
    found = [f"- {q.id}: {c}" for q in brief.questions for c in _concerns(q)]
    lines += found or ["- none"]
    lines += ["", "## Access before the plan", ""]
    lines += [
        f"- {a.actor} saw {'no' if a.rows == 'none' else a.rows} rows: {a.what}"
        for a in card.access
    ] or ["- none"]
    return "\n".join(lines) + "\n"
