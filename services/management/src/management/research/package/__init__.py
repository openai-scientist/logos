"""The research package of a run: one manifest, one report in two forms and the figures, built
from the objects the stages of the run published.

Every function is pure: plain dicts in, a dict or a string out. They read no database, call no
model and compute no result. Every number the report prints or draws is read from an object; a
section whose facts no object holds says so in one line or is left out. The package holds
computed results and words, never a row of a source table and never a value of a row.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts import SettledPremise

from management.research.package.common import (
    BUNDLE,
    EXPLORATORY_LABEL,
    HYPOTHESES,
    LITERATURE,
    LOCK,
    OBJECT_ROLES,
    PACKAGE_SCHEMA,
    PLAN,
    RECORDS,
    RESULT,
    SNAPSHOT,
    STORY,
    canonical,
    sha256_of,
)
from management.research.package.manifest import manifest
from management.research.package.references import references_bib
from management.research.package.render import to_html, to_markdown
from management.research.package.report import build
from management.research.package.tables import package_readme, table_files

__all__ = [
    "BUNDLE",
    "HYPOTHESES",
    "LITERATURE",
    "LOCK",
    "OBJECT_ROLES",
    "PACKAGE_SCHEMA",
    "PLAN",
    "RECORDS",
    "RESULT",
    "SNAPSHOT",
    "STORY",
    "canonical",
    "exploratory_label_missing",
    "figure_files",
    "manifest",
    "package_readme",
    "references_bib",
    "report_html",
    "report_md",
    "sha256_of",
    "table_files",
]

TITLE = "Research report"
Answers = Sequence[Mapping[str, Any]]
#: The premises the researcher settled on the run's file, from any run of theirs.
Premises = Sequence[SettledPremise]


def report_md(
    objects: Mapping[str, Any],
    pkg: Mapping[str, Any],
    answers: Answers = (),
    premises: Premises = (),
    case: Mapping[str, Any] | None = None,
) -> str:
    """The report in Markdown, top to bottom, with no model call. Text a model wrote is marked
    ``Model-written:``; the figures are referenced as the files ``figure_files`` returns. ``case``
    is the run's question as the researcher set it: its words, bounds and references."""
    return to_markdown(build(objects, pkg, answers, premises, case), TITLE)


def report_html(
    objects: Mapping[str, Any],
    pkg: Mapping[str, Any],
    answers: Answers = (),
    premises: Premises = (),
    case: Mapping[str, Any] | None = None,
) -> str:
    """The same report as one page with its figures inline: no script, no external request."""
    return to_html(build(objects, pkg, answers, premises, case), TITLE)


def figure_files(
    objects: Mapping[str, Any],
    pkg: Mapping[str, Any],
    answers: Answers = (),
    premises: Premises = (),
) -> dict[str, str]:
    """The figures of the report as SVG text, by the path the Markdown report references."""
    return {p.path: p.draft.svg for p in build(objects, pkg, answers, premises).figures}


def exploratory_label_missing(
    objects: Mapping[str, Any],
    pkg: Mapping[str, Any],
    answers: Answers = (),
    premises: Premises = (),
) -> bool:
    """True when a package of an exploratory run lacks its label on itself, a claim of its
    summary, the report, a figure or a table."""
    if pkg.get("run_mode") != "exploratory":
        return False
    if pkg.get("label") != EXPLORATORY_LABEL:
        return True
    if any(row.get("label") != EXPLORATORY_LABEL for row in pkg.get("summary") or []):
        return True
    report = build(objects, pkg, answers, premises)
    said = any(b[0] == "p" and EXPLORATORY_LABEL in str(b[1]) for b in report.blocks)
    tables = all(EXPLORATORY_LABEL in str(b[3] or "") for b in report.blocks if b[0] == "table")
    drawn = all(EXPLORATORY_LABEL in placed.draft.svg for placed in report.figures)
    return not (said and tables and drawn)
