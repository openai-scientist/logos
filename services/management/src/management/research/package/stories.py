"""The story of a stage as a reader gets it: its steps in order, each with its figures, tables,
code, limits and decisions; the figure and table files; one report page. Every function is pure
and reads only the story object a stage published. No number is computed here."""

from __future__ import annotations

import base64
import csv
import io
import re
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from logos_contract.artifacts import StageStory, fill_story_marks

from management.research.package.vega import FORMATS, NotDrawn, render, said, spec

STAGE_TITLES = {
    "dataset": "Dataset",
    "hypothesis": "Hypothesis",
    "experiment_design": "Experiment design",
    "execution": "Execution",
}
CHOSEN_NOTE = "The assistant chose which figures carry each step; those stand first."
NOT_CHOSEN_NOTE = "No choice of figures was made; they stand in the order the code computed them."
_ROWS = {"exploration": "Exploration rows", "confirmation": "Confirmation rows", "": ""}
_BY = {"agent": "The assistant", "user": "The researcher", "code": "Code"}
_OTHER = ("other", "Other")
_ITEMS = ("figures", "tables", "code", "limitations", "decisions", "evidence")


def words(value: Any) -> str:
    """A code word as a reader reads it."""
    return str(value or "").rsplit(".", 1)[-1].replace("_", " ")


def file_stem(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip(".-") or "item"


def _figure(figure: Any, shown: str, number: int, stage: str, label: str | None) -> dict[str, Any]:
    key = figure.id or f"{figure.kind}.{number}"
    found = {
        "number": number,
        "id": key,
        "chart": figure.chart,
        "caption": figure.shown or shown,
        "shows": figure.shows,
        "matters": figure.matters,
        "rows_label": _ROWS[figure.rows_label],
        "unit": figure.unit,
        "source_ids": list(figure.source_ids),
        "item_id": f"{stage}/{key}",
        "rows": figure.rows,
        "references": figure.references,
        "spec": None,
        "files": {},
        "not_drawn": None,
    }
    title = f"Figure {number}. {found['caption']}" + (f" ({label})" if label else "")
    try:
        found["spec"] = spec(
            figure.chart,
            figure.rows,
            figure.unit,
            title,
            item=found["item_id"],
            rows_label=figure.rows_label,
            references=figure.references,
        )
    except NotDrawn as why:
        found["not_drawn"] = str(why)
    else:
        found["files"] = {fmt: f"{file_stem(key)}.{fmt}" for fmt in FORMATS}
    if figure.rows:
        found["files"]["csv"] = f"{file_stem(key)}.csv"
    return found


def present(stage: str, raw: Mapping[str, Any], label: str | None = None) -> dict[str, Any]:
    """The story as steps a page can lay out as they are. ``label`` marks a run whose results are
    exploratory."""
    story = StageStory.model_validate(raw)
    facts = {f.key: f for f in story.facts}

    def filled(text: str) -> str:
        return fill_story_marks(text, facts)

    steps = {s.key: {"key": s.key, "title": s.title} for s in story.steps}
    held: dict[str, dict[str, list[Any]]] = {}

    def place(step: str) -> dict[str, list[Any]]:
        key = step if step in steps else _OTHER[0]
        return held.setdefault(key, {name: [] for name in _ITEMS})

    for figure in story.figures:
        place(figure.step)["figures"].append(figure)
    for table in story.tables:
        place(table.step)["tables"].append(
            {
                "id": table.id,
                "caption": table.shown or filled(table.caption),
                "columns": table.columns,
                "rows": table.rows,
                "rows_label": _ROWS[table.rows_label],
                "source_ids": table.source_ids,
                "csv": f"{file_stem(table.id)}.csv",
            }
        )
    for code in story.code:
        place(code.step)["code"].append(
            {
                "id": code.id,
                "caption": code.shown or filled(code.caption),
                "filename": f"{file_stem(code.id)}-{file_stem(code.filename)}",
                "language": code.language,
                "code": code.code,
                "reproduces": code.reproduces,
            }
        )
    for limit in story.limitations:
        place(limit.step)["limitations"].append(
            {"kind": words(limit.kind.value), "text": limit.shown or filled(limit.text)}
        )
    for line in story.decisions:
        place(line.step)["decisions"].append(
            {
                "what": words(line.action),
                "by": _BY.get(line.actor, words(line.actor)),
                "outcome": words(line.outcome),
                "proposal": line.proposal,
                "chosen": words(line.chosen),
                "typed": line.typed,
                "reason": line.reason,
                "confirmed": line.confirmed,
            }
        )
    for link in story.evidence:
        place(link.step)["evidence"].append({"item": link.item, "record_ids": link.record_ids})
    if _OTHER[0] in held:
        steps[_OTHER[0]] = {"key": _OTHER[0], "title": _OTHER[1]}

    number, not_drawn, out = 0, [], []
    for key, step in steps.items():
        found = held.get(key) or {name: [] for name in _ITEMS}
        figures = []
        # the figures the assistant chose stand first; the others keep the order of the code
        for figure in sorted(found["figures"], key=lambda f: not f.shows):
            number += 1
            figures.append(_figure(figure, filled(figure.caption), number, stage, label))
            if why := figures[-1]["not_drawn"]:
                not_drawn.append(
                    {"number": number, "caption": figures[-1]["caption"], "reason": why}
                )
        out.append({**step, **found, "figures": figures})
    chosen = any(f.shows for f in story.figures)
    return {
        "stage": stage,
        "title": STAGE_TITLES.get(stage, words(stage).capitalize()),
        "label": label,
        "choice": "assistant" if chosen else "none",
        "choice_note": CHOSEN_NOTE if chosen else NOT_CHOSEN_NOTE,
        "steps": out,
        "not_drawn": not_drawn,
    }


def _cell(value: Any) -> Any:
    """A CSV cell that a spreadsheet reads as text, never as a formula."""
    if value is None:
        return ""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return value
    text = said(value)
    return f"'{text}" if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def csv_text(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([_cell(c) for c in columns])
    writer.writerows([_cell(v) for v in row] for row in rows)
    return out.getvalue()


def _rows_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    columns = list(dict.fromkeys(k for r in rows for k in r))
    return csv_text(columns, [[r.get(c) for c in columns] for r in rows])


def figure_file(view: Mapping[str, Any], filename: str) -> bytes | None:
    """The figure file of ``filename`` (SVG, PNG or CSV of its rows), or None when the story
    holds no such file."""
    stem, _, fmt = filename.rpartition(".")
    for step in view["steps"]:
        for figure in step["figures"]:
            if figure["files"].get(fmt) != f"{stem}.{fmt}":
                continue
            if fmt == "csv":
                return _rows_csv(figure["rows"]).encode("utf-8")
            return render(figure["spec"], fmt)
    return None


def table_file(view: Mapping[str, Any], filename: str) -> bytes | None:
    for step in view["steps"]:
        for table in step["tables"]:
            if table["csv"] == filename:
                return csv_text(table["columns"], table["rows"]).encode("utf-8")
    return None


_PAGE = (
    "body{font:15px/1.5 system-ui,Segoe UI,sans-serif;color:#1b1f24;background:#fff;"
    "max-width:52rem;margin:2rem auto;padding:0 1rem}img{max-width:100%}"
    "table{border-collapse:collapse;font-size:13px;margin:.5rem 0}"
    "th,td{border:1px solid #d7dce2;padding:.25rem .5rem;text-align:left;vertical-align:top}"
    "th{background:#e8f1fb}.wide{overflow-x:auto}figure{margin:1.2rem 0}"
    "figcaption,caption{text-align:left;font-weight:600;padding:.3rem 0}"
    ".note{color:#505a66;font-size:13px}pre{background:#f1f4f8;padding:.75rem;overflow-x:auto}"
)


def _table_html(caption: str, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{escape(str(c))}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape('' if v is None else said(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="wide"><table><caption>{escape(caption)}</caption>'
        f"<tr>{head}</tr>{body}</table></div>"
    )


def _note(text: str) -> str:
    return f'<p class="note">{escape(text)}</p>' if text else ""


def _figure_html(view: Mapping[str, Any], figure: Mapping[str, Any]) -> str:
    title = f"Figure {figure['number']}. {figure['caption']}"
    if drawn := figure["files"].get("svg"):
        data = base64.b64encode(figure_file(view, drawn) or b"").decode("ascii")
        picture = f'<img alt="{escape(title)}" src="data:image/svg+xml;base64,{data}">'
    else:
        picture = _note(f"Not drawn: {figure['not_drawn']}.")
        if figure["rows"]:
            columns = list(dict.fromkeys(k for r in figure["rows"] for k in r))
            rows = [[r.get(c) for c in columns] for r in figure["rows"]]
            picture += _table_html("Its rows", columns, rows)
    about = " ".join(x for x in (figure["shows"], figure["matters"]) if x)
    return (
        f"<figure><figcaption>{escape(title)}</figcaption>{picture}"
        f"{_note(figure['rows_label'])}{_note(about)}</figure>"
    )


def report_html(view: Mapping[str, Any]) -> str:
    """The stage's report as one self-contained page."""
    parts = [f"<h1>{escape(view['title'])}</h1>"]
    if view["label"]:
        parts.append(f"<p><strong>{escape(view['label'])}</strong></p>")
    parts.append(_note(view["choice_note"]))
    for step in view["steps"]:
        parts.append(f"<h2>{escape(step['title'])}</h2>")
        if not any(step[name] for name in _ITEMS):
            parts.append(_note("This step recorded nothing in this run."))
        parts += [_figure_html(view, f) for f in step["figures"]]
        for table in step["tables"]:
            parts.append(_table_html(table["caption"], table["columns"], table["rows"]))
            parts.append(_note(table["rows_label"]))
        for code in step["code"]:
            parts.append(f"<h3>{escape(code['caption'])}</h3>")
            parts.append(_note(f"Reproduces {code['reproduces']}."))
            parts.append(f"<pre><code>{escape(code['code'])}</code></pre>")
        if step["limitations"]:
            items = "".join(
                f'<li>{escape(x["text"])} <span class="note">({escape(x["kind"])} validity)'
                "</span></li>"
                for x in step["limitations"]
            )
            parts.append(f"<h3>Limits</h3><ul>{items}</ul>")
        if step["decisions"]:
            parts.append(
                _table_html(
                    "Decisions",
                    ["who", "what", "outcome", "proposal", "choice", "reason", "researcher"],
                    [
                        [
                            d["by"],
                            d["what"],
                            d["outcome"],
                            d["proposal"],
                            d["typed"] or d["chosen"],
                            d["reason"],
                            "confirmed" if d["confirmed"] else "not confirmed",
                        ]
                        for d in step["decisions"]
                    ],
                )
            )
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{escape(view['title'])}</title><style>{_PAGE}</style></head>"
        f"<body>{''.join(parts)}</body></html>"
    )


def export_files(view: Mapping[str, Any]) -> dict[str, bytes]:
    """Every file of the stage's report: the page, the figures with their rows, the tables and
    the code."""
    files = {"report.html": report_html(view).encode("utf-8")}
    for step in view["steps"]:
        for figure in step["figures"]:
            for name in figure["files"].values():
                files[f"figures/{name}"] = figure_file(view, name) or b""
        for table in step["tables"]:
            files[f"tables/{table['csv']}"] = table_file(view, table["csv"]) or b""
        for code in step["code"]:
            files[f"code/{code['filename']}"] = code["code"].encode("utf-8")
    return files
