"""candidates.md: the full preview of the candidates, rendered by code."""

from logos_contract.artifacts.discovery import Candidate, Candidates

__all__ = ["MAX_COLUMNS_SHOWN", "render", "render_candidates"]

MAX_COLUMNS_SHOWN = 30
_UNKNOWN_LICENSE = "license unknown: check before you publish"


def render_candidates(candidates: Candidates) -> list[str]:
    """The lines of the candidates alone: one ``##`` section each, or a line that none was found."""
    if not candidates.candidates:
        return ["No candidate was found.", ""]
    lines: list[str] = []
    for candidate in candidates.candidates:
        lines += _section(candidate, len(candidates.brief.concepts))
    return lines


def render(candidates: Candidates) -> str:
    lines = ["# Dataset candidates", "", *render_candidates(candidates)]
    if candidates.gaps:
        lines += ["## Gaps", ""]
        lines += [f"- {gap}" for gap in candidates.gaps]
        lines.append("")
    return "\n".join(lines)


def _cell(value: object) -> str:
    return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")


def _size(size: int | None) -> str:
    if size is None:
        return "size unknown"
    if size < 1024:
        return f"{size} bytes"
    value = float(size)
    for unit in ("KB", "MB", "GB"):
        value /= 1024
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
    raise AssertionError("unreachable")


def _section(candidate: Candidate, concepts: int) -> list[str]:
    lines = [f"## {candidate.candidate_id}. {candidate.title}", ""]
    lines.append(f"- Repository: {candidate.repository}")
    lines.append(f"- DOI: {candidate.doi or 'none'}")
    lines.append(f"- Source: {candidate.source_url}")
    lines.append(f"- Access: {candidate.access}")
    if candidate.access != "open" and candidate.access_note:
        lines.append(f"- Access note: {candidate.access_note}")
    lines.append(f"- License: {candidate.license or _UNKNOWN_LICENSE}")
    if candidate.file is not None:
        file = candidate.file
        lines.append(f"- File: {file.filename} ({file.format}, {_size(file.size_bytes)})")
        if file.member is not None:
            lines.append(
                f"- Data file in the zip: {file.member} ({_size(file.member_size_bytes)} unpacked)"
            )
        lines.append(f"- File URL: {file.url}")
    if candidate.n_rows is not None:
        lines.append(f"- Rows: {candidate.n_rows}")
    if candidate.n_columns is not None:
        lines.append(f"- Columns: {candidate.n_columns}")
    lines.append(f"- Fit: {candidate.fit}")
    if candidate.coverage is not None:
        found = sum(column is not None for column in candidate.concept_columns.values())
        lines.append(f"- Coverage: {found} of {concepts} concepts")
    else:
        lines.append("- Coverage: unknown (the source lists no columns)")
    lines.append("")
    if candidate.concept_columns:
        lines += ["| Concept | Column |", "| --- | --- |"]
        for concept, column in candidate.concept_columns.items():
            lines.append(f"| {_cell(concept)} | {_cell(column) or 'not found'} |")
        lines.append("")
    if candidate.columns:
        shown = candidate.columns[:MAX_COLUMNS_SHOWN]
        lines += ["| Column | Type | Missing | Distinct |", "| --- | --- | --- | --- |"]
        for column in shown:
            lines.append(
                f"| {_cell(column.name)} | {_cell(column.type)} | {_cell(column.n_missing)} "
                f"| {_cell(column.n_distinct)} |"
            )
        if len(candidate.columns) > len(shown):
            lines.append("")
            lines.append(f"The first {len(shown)} of {len(candidate.columns)} columns.")
        lines.append("")
    lines.append(f"Why: {candidate.why}")
    if candidate.limits:
        lines.append("")
        lines.append(f"Limits: {candidate.limits}")
    lines.append("")
    return lines
