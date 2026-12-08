"""The files of the package a reader takes away and uses outside it, each read from an object of
the run: the estimate of every specification and every check as CSV, the record of the
exploration as Markdown, the reporting checklist the result package states, and the second
computation as source a reader runs on their own copy of the data. A file whose object is absent
is left out; nothing is computed and no number is typed."""

from __future__ import annotations

import csv
import importlib.metadata
import importlib.util
import io
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from management.research.package.common import (
    BUNDLE,
    LOCK,
    PLAN,
    RESULT,
    SNAPSHOT,
    as_dict,
    as_list,
    get,
    plan_hypotheses,
)
from management.research.package.specs import specifications

SPECIFICATIONS = "results/specifications.csv"
CHECKS = "results/checks.csv"
EXPLORATION = "exploration/history.md"
CHECKLIST = "report/reporting_checklist.md"
RECOMPUTE = "code/recompute.py"
REQUIREMENTS = "code/requirements.txt"
CODE_README = "code/README.md"
README = "README.md"
#: The libraries the second computation imports, by the name the result package records them.
_LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels")

_SPEC_COLUMNS = (
    "hypothesis_id",
    "experiment_id",
    "specification",
    "adjusted_for",
    "metric",
    "estimate",
    "ci_low",
    "ci_high",
    "p",
    "rows",
    "verdict",
    "not_computed",
)
_CHECK_COLUMNS = ("analysis_id", "check_id", "assumption", "status", "evidence")
_NODE_COLUMNS = ("node", "hypothesis", "stage", "kind", "status", "from", "what was tried", "error")


def _csv(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(["" if v is None else v for v in row] for row in rows)
    return out.getvalue()


def _cell(value: Any) -> str:
    return "" if value is None else str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return lines


def _specifications(objects: Mapping[str, Any]) -> str | None:
    rows = [
        (
            h.get("id"),
            s.get("experiment_id"),
            s.get("label"),
            "; ".join(s.get("covariates") or []),
            s.get("metric"),
            s.get("value"),
            s.get("low"),
            s.get("high"),
            s.get("p"),
            s.get("n"),
            s.get("verdict"),
            s.get("not_computed"),
        )
        for h in plan_hypotheses(objects)
        for s in specifications(objects, h)
    ]
    return _csv(_SPEC_COLUMNS, rows) if rows else None


def _checks(objects: Mapping[str, Any]) -> str | None:
    checks = [
        c
        for c in as_list(as_dict(get(objects, RESULT).get("results")).get("checks"))
        if isinstance(c, dict)
    ]
    if not checks:
        return None
    return _csv(_CHECK_COLUMNS, [tuple(c.get(k) for k in _CHECK_COLUMNS) for c in checks])


def _exploration(objects: Mapping[str, Any]) -> str | None:
    tree = as_dict(get(objects, BUNDLE).get("research_tree"))
    nodes = [n for n in as_list(tree.get("nodes")) if isinstance(n, dict)]
    if not nodes:
        return None
    counts = as_dict(tree.get("counts"))
    lines = [
        "# The exploration, node by node",
        "",
        "Every direction the exploration tried on the exploration rows, the ones that failed "
        "included, as the result package records them. None of them is a confirmed result.",
        "",
    ]
    if counts:
        lines += [", ".join(f"{k}: {v}" for k, v in counts.items()), ""]
    lines += _md_table(
        _NODE_COLUMNS,
        [
            (
                n.get("node_id"),
                n.get("hypothesis_id"),
                n.get("stage"),
                n.get("kind"),
                n.get("status"),
                n.get("parent_id"),
                n.get("line"),
                n.get("error"),
            )
            for n in nodes
        ],
    )
    return "\n".join(lines) + "\n"


def _checklist(objects: Mapping[str, Any]) -> str | None:
    # every checklist the result package states, each as covered and missing items
    quality = as_dict(get(objects, RESULT).get("quality"))
    found = {
        name: held
        for name, held in quality.items()
        if isinstance(held, dict) and ("covered" in held or "missing" in held)
    }
    rows = [
        (
            item.get("checklist"),
            item.get("item"),
            item.get("label"),
            "held" if state == "covered" else "not held",
            item.get("record") if state == "covered" else item.get("reason"),
        )
        for held in found.values()
        for state in ("covered", "missing")
        for item in as_list(held.get(state))
        if isinstance(item, dict)
    ]
    if not rows:
        return None
    lines = [
        "# Reporting checklist",
        "",
        "Each item of the reporting checklist, with the record of the package that holds it or "
        "why none does, as the result package states it.",
        "",
        *_md_table(
            ["Checklist", "Item", "What it asks", "In the package", "Where, or why not"], rows
        ),
    ]
    return "\n".join(lines) + "\n"


def object_path(schema: str) -> str:
    """Where the package holds the object of ``schema``."""
    return f"objects/{schema.replace('/', '.')}.json"


def _pins(objects: Mapping[str, Any]) -> list[str]:
    """One requirement line per library the second computation imports: the version the run
    recorded, else the one the recompute package itself requires, else the name alone."""
    recorded = as_dict(
        as_dict(get(objects, BUNDLE).get("replication_package")).get("library_versions")
    )
    required = {
        re.split(r"[<>=!~ ;]", r, maxsplit=1)[0].lower(): r.split(";")[0].strip()
        for r in importlib.metadata.requires("logos-recompute") or []
    }
    return [
        f"{name}=={recorded[name]}" if recorded.get(name) else required.get(name, name)
        for name in _LIBRARIES
    ]


def _reproduction(objects: Mapping[str, Any]) -> dict[str, str]:
    """The second computation as source, its requirements and how to run it, when the package
    holds every object it reads."""
    needed = (SNAPSHOT, PLAN, LOCK, BUNDLE)
    if not all(get(objects, schema) for schema in needed):
        return {}
    spec = importlib.util.find_spec("logos_recompute.core")
    if spec is None or spec.origin is None:
        return {}
    replication = as_dict(get(objects, BUNDLE).get("replication_package"))
    digest = as_dict(replication.get("file_sha256")).get("primary")
    snapshot, plan, lock, bundle = (object_path(s) for s in needed)
    readme = [
        "# Run the second computation yourself",
        "",
        "`recompute.py` rebuilds the analysed rows from the raw file and the locked plan, fits "
        "each confirmatory model on its own (pandas, statsmodels, scipy; no code of the "
        "pipeline), and compares every estimate with the evidence bundle of this package.",
        "",
        "The data file is not in the package. Use your own copy of the file the run read"
        + (f"; its sha256 must be `{digest}`." if digest else "."),
        "",
        "```",
        "python -m venv .venv && . .venv/bin/activate",
        "pip install -r code/requirements.txt",
        "python code/recompute.py --csv <your copy of the data file> \\",
        f"    --snapshot {snapshot} --plan {plan} \\",
        f"    --lock {lock} --bundle {bundle} --out recompute_report.json",
        "```",
        "",
        "It prints one line per program and `OK` only when every estimate and every input check "
        "matches; a program it cannot reproduce is `unproven`, never a match.",
    ]
    return {
        RECOMPUTE: Path(spec.origin).read_text(encoding="utf-8"),
        REQUIREMENTS: "\n".join(_pins(objects)) + "\n",
        CODE_README: "\n".join(readme) + "\n",
    }


#: What each kind of file of the package is for, by the start of its path.
_WHAT = (
    (
        "research_report.md",
        "the report: the answer and its state, what was done, the results, "
        "what they mean, what was known before, the data and who decided what",
    ),
    ("report.html", "the same report as one page with its figures"),
    ("report/", "the reporting checklist: each item, where the package holds it or why not"),
    ("results/", "the estimates of every specification and every check, as CSV"),
    ("figures/", "the figures of the report, as SVG"),
    ("exploration/", "every direction the exploration tried, the failed ones included"),
    ("code/", "the second computation as source, to run on your own copy of the data"),
    ("references.bib", "the references of the literature review, as BibTeX"),
    ("files/", "the documents of the stages: the plan as written, the data card, the results"),
    ("objects/", "the records of the run as JSON, which every file above is read from"),
    ("research_package.json", "the manifest: the members, their hashes and the open questions"),
)


def package_readme(paths: Sequence[str]) -> str:
    """What the package holds, folder by folder, for the paths it holds; and that it holds no
    data file."""
    lines = [
        "# Research package",
        "",
        "Every number in these files is read from a record of the run; none is typed. The data "
        "file the run read is not here: a reader uses their own copy (see `code/README.md`).",
        "",
    ]
    for start, what in _WHAT:
        if any(p == start or p.startswith(start) for p in paths):
            lines.append(f"- `{start}`: {what}")
    return "\n".join(lines) + "\n"


def table_files(objects: Mapping[str, Any]) -> dict[str, str]:
    """The take-away files of the package by path; a file whose object is absent is left out."""
    built = {
        SPECIFICATIONS: _specifications(objects),
        CHECKS: _checks(objects),
        EXPLORATION: _exploration(objects),
        CHECKLIST: _checklist(objects),
    }
    found = {path: text for path, text in built.items() if text is not None}
    return found | _reproduction(objects)
