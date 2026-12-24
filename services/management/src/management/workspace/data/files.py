"""What a person takes away from a data Workspace as files, all made from the same results.

``LIST`` names each file and what it is for. ``rows``: the file holds rows of the data, so only
someone who may read the project's raw data gets it. The rows kept aside for confirmation are
marked in it (``kept_aside``): whoever means to confirm something on them must leave them out."""

from __future__ import annotations

import io
import json
from typing import Any

import pandas as pd
from logos_data.kinds import words

from management.workspace import result_files

#: name -> (media type, what it is, whether it holds rows of the data)
LIST: dict[str, tuple[str, str, bool]] = {
    "report.md": ("text/markdown", "the report to read or print, with every takeaway", False),
    "overview.md": (
        "text/markdown",
        "the whole overview to print: the first screen, every takeaway with its numbers and "
        "every analysis as a full table",
        False,
    ),
    "analyses.xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "every analysis, one sheet each, ready to draw",
        False,
    ),
    "dictionary.csv": ("text/csv", "every column: meaning, unit, role, what was done", False),
    "recipe.json": ("application/json", "the cleaning steps in order, each with why", False),
    "timeline.csv": ("text/csv", "what happened in each phase, and who did it", False),
    "results.json": ("application/json", "everything above, for a program to read", False),
    "datasheet.md": (
        "text/markdown", "what the data are, who made them, for what, and what is not known",
        False,
    ),
    "CITATION.cff": ("text/plain", "how to cite the data and this cleaned version", False),
    "notebook.ipynb": (
        "application/x-ipynb+json", "a notebook that rebuilds the table from the raw file", False
    ),
    "methods.md": ("text/markdown", "the Methods paragraph, each sentence with its source", False),
    "clean.csv": ("text/csv", "the cleaned table; rows kept aside are marked", True),
    "clean.parquet": (
        "application/vnd.apache.parquet", "the cleaned table with its types", True
    ),
    "package.zip": ("application/zip", "all the files that hold no row, with their hashes", False),
}  # fmt: skip


#: made by the dossier of the recipe, not from the results
WRITTEN = ("notebook.ipynb", "methods.md")


def listed() -> list[dict[str, Any]]:
    return [{"name": n, "media_type": m, "what": w, "holds_rows": r}
            for n, (m, w, r) in LIST.items()]  # fmt: skip


def file(
    name: str, results: dict[str, Any], cleaned: pd.DataFrame, read: Any, written: dict[str, bytes]
) -> bytes | None:
    """``results``: the Workspace's results. ``cleaned``: its table; ``read``: the rows not kept
    aside. ``written``: the files made from the recipe itself (``WRITTEN``), when they can be."""
    if name in WRITTEN:
        return written.get(name)
    if name.startswith("clean."):
        table = cleaned.copy()
        if not read.all():
            table["kept_aside"] = ~read
        if name == "clean.csv":
            return table.to_csv(index=False).encode("utf-8-sig")
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False)
        return buffer.getvalue()
    if name == "package.zip":
        return result_files.package(results, _MAKERS, written)
    return _MAKERS[name](results)


def _dictionary(results: dict[str, Any]) -> bytes:
    rows = []
    for c in results["overview"]["columns"]:
        now = c.get("now") or {}
        rows.append(
            {
                **{k: c.get(k) for k in ("name", "meaning", "unit", "role", "meaning_source",
                                         "known_before_outcome")},
                "outcome": bool(c.get("outcome")),
                **{k: now.get(k) for k in ("type", "filled_share", "distinct", "mean", "median",
                                           "sd", "min", "max")},
                "done": "; ".join(d["name"] for d in c.get("done") or []),
                "findings": "; ".join(
                    f"{words(f['kind'])} ({f['status']})" for f in c.get("found") or []
                ),
            }
        )  # fmt: skip
    return result_files.table(rows)


def _part(results: dict[str, Any], phase: str, key: str) -> Any:
    parts = next((p["parts"] for p in results["phases"] if p["key"] == phase), [])
    return next((x["data"] for x in parts if x["key"] == key), None)


def _recipe(results: dict[str, Any]) -> bytes:
    made = {"version": _part(results, "choose", "version"),
            "steps": _part(results, "treat", "recipe") or []}  # fmt: skip
    return result_files.json_bytes(made)


def _report(results: dict[str, Any]) -> bytes:
    use = (results["overview"] or {}).get("use") or {}
    levels = [f"Level reached: {use.get('level')}", ""]
    for x in use.get("levels") or []:
        levels.append(f"- {x['level']}: {'reached' if x['reached'] else 'not reached'}")
        levels += [f"  - missing: {m}" for m in x["missing"]]
    asked = [f"- {q['text']}" for q in ((results["overview"] or {}).get("next") or {}).get(
        "questions", [])]  # fmt: skip
    return result_files.report_md(
        results, ("How far the data can be used", levels), ("What to ask next", asked)
    )


def _md_cell(value: Any) -> str:
    """A value as one cell of a Markdown table: a list or a mapping as compact JSON."""
    if value is None:
        return ""
    if isinstance(value, list | dict):
        value = json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)
    return " ".join(str(value).replace("\\", "\\\\").replace("|", "\\|").split())


def _md_table(rows: list[dict[str, Any]]) -> list[str]:
    """Every row and every field: nothing is cut."""
    fields = list(dict.fromkeys(k for r in rows for k in r))
    if not fields:
        return []
    return [
        "| " + " | ".join(_md_cell(f) for f in fields) + " |",
        "|" + "---|" * len(fields),
        *("| " + " | ".join(_md_cell(r.get(f)) for f in fields) + " |" for r in rows),
    ]


def _md_value(name: str, value: Any) -> list[str]:
    if isinstance(value, list):
        return [f"**{name}**", "", *([f"- {_md_line(v)}" for v in value] or ["- none"]), ""]
    if isinstance(value, dict):
        return [f"**{name}**", "", *(f"- {k}: {_md_line(v)}" for k, v in value.items()), ""]
    return [f"**{name}**: {_md_line(value)}", ""]


def _md_line(value: Any) -> str:
    if isinstance(value, dict) and "text" in value:
        more = [f"{k}: {_md_line(v)}" for k, v in value.items() if k != "text" and v]
        return str(value["text"]) + (f" ({'; '.join(more)})" if more else "")
    if isinstance(value, list | dict):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value).replace("\n", " ")


def _overview_md(results: dict[str, Any]) -> bytes:
    """One Markdown document to print: the first screen, every takeaway with its numbers and
    where they are read, and every analysis as a whole table. Made from the results as they are
    given, so it holds no more than they do."""
    o = results.get("overview") or {}
    first = results.get("first_screen") or o.get("first_screen") or {}
    out = [f"# {results['workspace']['name']}: overview", "", "## First screen", ""]
    for key, value in first.items():
        if value not in (None, [], {}, ""):
            out += _md_value(key.replace("_", " ").capitalize(), value)
    out += ["## Takeaways", ""]
    for i, t in enumerate(o.get("takeaways") or [], 1):
        out += [f"### {i}. {t['text']}", ""]
        out += [f"- {k.replace('_', ' ')}: {_md_line(t[k])}"
                for k in ("why", "because", "kind", "section", "phase", "challenge", "stands",
                          "claim", "decided", "rows_read", "columns", "details", "figure")
                if t.get(k) not in (None, [], {}, "")]  # fmt: skip
        if t.get("importance") is not None:
            out.append(f"- importance: {t['importance']} of 5")
        out += [f"- numbers read in: {_md_line(b)}" for b in t.get("basis") or []]
        out.append("")
    out += ["## Analyses", ""]
    for a in o.get("analyses") or []:
        title = a["key"] + (f" ({a['outcome']})" if a.get("outcome") else "")
        out += [f"### {title}", "", str(a.get("question") or ""), ""]
        out += [f"- {k.replace('_', ' ')}: {_md_line(a[k])}"
                for k in ("n", "part", "table", "hidden", "skipped", "empty", "failed", "adjusted",
                          "comparisons", "notes", "result")
                if a.get(k) not in (None, [], {}, "")]  # fmt: skip
        rows = a.get("rows") or []
        out += ["", f"{len(rows):,} rows.", "", *_md_table(rows), ""]
    return ("\n".join(map(str, out)) + "\n").encode()


def _said(value: Any) -> Any:
    return "not stated in the record" if value in (None, "", [], {}) else value


def _datasheet(results: dict[str, Any]) -> bytes:
    """The questions of a datasheet (Gebru et al. 2021): those the record answers, and the rest."""
    head = (results.get("overview") or {}).get("headline") or {}
    source = head.get("source") or {}
    lines = [
        f"# Datasheet: {results['workspace']['name']}", "",
        f"- What the data are about: {_said(head.get('domain'))}",
        f"- What one row is: {_said(head.get('row_is'))}",
        f"- When and where: {_said(head.get('time_and_place'))}",
        f"- Who collected them: {_said(head.get('collected_by'))}",
        f"- What for: {_said(head.get('made_for'))}",
        f"- Source: {_said(source.get('name') or source if isinstance(source, dict) else source)}",
        f"- Licence: {_said((source or {}).get('licence') if isinstance(source, dict) else None)}",
        f"- Rows and columns as they came: {head.get('rows', 0):,} and {head.get('columns', 0)}",
        f"- Rows and columns now: {head.get('rows_now', 0):,} and {head.get('columns_now', 0)}",
        f"- Rows kept sealed to confirm: {head.get('rows_kept_aside', 0):,}", "",
        "## Not known", "", *[f"- {x}" for x in head.get("not_known") or ["nothing listed"]],
    ]  # fmt: skip
    return "\n".join(map(str, lines)).encode()


def _citation(results: dict[str, Any]) -> bytes:
    head = (results.get("overview") or {}).get("headline") or {}
    source = head.get("source") if isinstance(head.get("source"), dict) else {}
    title = results["workspace"]["name"].replace('"', "'")
    lines = [
        "cff-version: 1.2.0",
        'message: "Cite the original data first; this names the cleaned version made from it."',
        f'title: "{title}"',
        "type: dataset",
        f'authors:\n  - name: "{str(head.get("collected_by") or "not stated in the record")}"',
        f'license: "{source.get("licence") or "not stated in the record"}"',
        f'abstract: "{str(head.get("domain") or "")[:300]}"',
    ]
    return ("\n".join(lines) + "\n").encode()


_MAKERS = {
    "datasheet.md": _datasheet,
    "CITATION.cff": _citation,
    "report.md": _report,
    "overview.md": _overview_md,
    "analyses.xlsx": result_files.analyses_xlsx,
    "dictionary.csv": _dictionary,
    "recipe.json": _recipe,
    "timeline.csv": result_files.timeline_csv,
    "results.json": result_files.json_bytes,
}
