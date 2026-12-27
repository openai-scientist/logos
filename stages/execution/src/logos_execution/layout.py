"""The research package laid out for a reader, by the standards a reviewer already knows.

The package's machine files (``contents.json``, ``results/``, ``protocols/``, ``code/``, the
RO-Crate) stay where ``rerun.py`` and ``verify.py`` read them. This module adds the files a person
opens first, each built from those records and nothing else:

- ``README.md``: the template of the Social Science Data Editors (overview, data availability,
  computational requirements, instructions, the list of tables and figures with the file behind
  each), so the package can be checked without the platform (Sandve et al. 2013, rule 1 and 10);
- ``report/reporting_checklist.md``: each item of the reporting guideline the question's kind
  asks for (STROBE, TRIPOD+AI, REFORMS), where the package holds it, or why not;
- ``data/``: a datasheet (Gebru et al. 2021), the data dictionary and the preparation log;
- ``literature/``: the evidence table, the search (PRISMA 2020 counts) and ``references.bib``;
- ``methods/``: each locked analysis plan as text, the decisions with who made them and why, and
  the amendments after the lock;
- ``results/``: every estimate as one CSV and the conclusions;
- ``figures/``: each delivered figure as a PNG beside the CSV of its rows.

A section the records do not hold is written as missing with the reason the records give; no
file states what the platform did not record. Hypotheses are named by their labels (H1, H2), never
by a platform id. Pure but for drawing the figures (matplotlib, imported when drawing)."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from logos_design.export import document

DELIVERED = "delivered"
#: the packages the platform's harness and scorer import, as the requirements of a re-run
HARNESS_PACKAGES = ("numpy", "pandas", "pyarrow", "scikit-learn", "scipy", "statsmodels")
#: the guideline a kind of question is reported against, as ``contents.GUIDELINES`` names it
GUIDE_TITLES = {
    "STROBE": "STROBE (von Elm et al. 2007), for an observational study",
    "TRIPOD+AI": "TRIPOD+AI (Collins et al. 2024), for a prediction model",
    "REFORMS": "REFORMS (Kapoor et al. 2024), for machine-learning-based science",
}
_DASH = "—"
#: where a limitation came from, said before it when its text does not say so itself
SOURCES = {
    "request": "Asked of an earlier Workspace and not part of this result: ",
    "review": "An independent reviewer noted: ",
}
#: where a reader finds each part of ``contents.json`` in the package's files
WHERE = {
    "designs": "methods/H*-analysis-plan.md",
    "results": "results/estimates.csv, report.md §3",
    "data": "data/datasheet.md",
    "question": "literature/review.md",
    "literature": "literature/evidence_table.csv",
    "limitations": "results/conclusions.md, report.md §5",
    "promises": "promises.csv, report.md §3",
    "explorations": "analyses/, report.md §3",
    "deviations": "methods/amendments.md",
}


# ---- small writers -----------------------------------------------------------------------------


def _csv(rows: Iterable[Mapping[str, Any]], columns: list[str] | None = None) -> bytes:
    rows = list(rows)
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r))
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: _cell(r.get(k)) for k in columns})
    return out.getvalue().encode("utf-8")


def _cell(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _md_cell(value: Any) -> str:
    text = _DASH if value in (None, "") else str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _table(head: list[str], rows: Iterable[Iterable[Any]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(_md_cell(c) for c in r) + " |" for r in rows]
    return out


def _words(key: Any) -> str:
    """A key of a closed list as words: ``missing_handling_alternatives``, ``rival:1``."""
    return str(key).replace("_", " ").replace(":", " ")


def _num(value: Any, digits: int = 4) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _DASH if value is None else str(value)
    return f"{value:.{digits}g}"


def _missing(section: Mapping[str, Any], what: str) -> list[str]:
    why = section.get("why") or "not recorded"
    return [f"_{what} is not in this package: {str(why).replace('_', ' ')}._", ""]


def _text(lines: list[str]) -> bytes:
    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


# ---- data/ -------------------------------------------------------------------------------------


def _datasheet(data: Mapping[str, Any]) -> list[str]:
    """A datasheet in the order of Gebru et al. (2021), with what the records hold."""
    out = ["# Datasheet", ""]
    dataset = data.get("dataset") or {}
    name = dataset.get("name") if isinstance(dataset, dict) else dataset
    out += ["## Motivation and composition", ""]
    out += _table(
        ["Item", "Value"],
        [
            ["Dataset", name or _DASH],
            ["Version", data.get("version")],
            ["Rows in the version the plans read", data.get("rows")],
            ["Outcome", data.get("outcome")],
            ["Kind of outcome", data.get("outcome_kind")],
            ["Positive class", data.get("positive_class")],
            ["Context", data.get("context")],
        ],
    )
    out.append("")
    if data.get("state") != DELIVERED:
        out += _missing(data, "The data Workspace's hand-off (source, collection, cleaning)")
    quality = data.get("quality") or {}
    if quality.get("text"):
        out += ["## Quality", "", str(quality["text"]), ""]
    readiness = data.get("readiness")
    if isinstance(readiness, dict) and readiness.get("levels"):
        out += ["## Readiness for research", ""]
        rows = [
            [lv.get("level"), "yes" if lv.get("reached") else "no",
             "; ".join(f"{c.get('name')}: {'holds' if c.get('holds') else 'does not hold'}"
                       for c in lv.get("conditions") or [])]
            for lv in readiness["levels"]
        ]  # fmt: skip
        out += _table(["Level", "Reached", "Conditions"], rows) + [""]
    sealed = data.get("sealed") or {}
    if sealed:
        out += [
            "## Rows kept aside for confirmation",
            "",
            f"{sealed.get('rows', _DASH)} rows were sealed before any result "
            f"({str(sealed.get('method') or 'method not recorded').replace('_', ' ')}); "
            f"opened: {'yes' if sealed.get('spent') else 'no'}.",
            "",
        ]
    if data.get("constraints"):
        out += ["## Constraints on use", ""]
        out += _table(
            ["Kind", "Columns", "Rule", "Confirmed by a person"],
            [[c.get("kind"), ", ".join(c.get("columns") or []), c.get("rule"),
              "yes" if c.get("confirmed_by_a_person") else "no"]
             for c in data["constraints"]],
        ) + [""]  # fmt: skip
    limits = data.get("limitations") or []
    out += ["## Known limitations", ""]
    out += [f"- {x.get('text')}" for x in limits if x.get("text")] or ["- None recorded."]
    out.append("")
    if data.get("open_questions"):
        out += ["## Open questions about the data", ""]
        out += [f"- {q.get('column')}: {q.get('question')}" for q in data["open_questions"]]
        out.append("")
    out += [
        "## Distribution",
        "",
        "The package holds no row of data. `rerun.py` needs the clean data version the plans were "
        "locked on; its hash is in `splits.json`.",
    ]
    return out


def _dictionary(data: Mapping[str, Any]) -> bytes:
    rows = data.get("dictionary") or []
    if rows:
        return _csv(rows)
    return _csv(data.get("columns") or [])


def _preparation(data: Mapping[str, Any]) -> list[str]:
    out = ["# Preparation log", ""]
    if data.get("state") != DELIVERED:
        return out + _missing(data, "The cleaning steps")
    steps = data.get("cleaning") or []
    out += ["Each step the data Workspace applied to reach the clean version, with its reason.", ""]
    out += _table(
        ["Step", "Kind", "Columns", "Reason", "Reviewed by a person"],
        [[s.get("step"), s.get("kind"), ", ".join(s.get("columns") or []), s.get("reason"),
          "yes" if s.get("reviewed") else "no"] for s in steps],
    ) if steps else ["No cleaning step was recorded."]  # fmt: skip
    decisions = data.get("decisions") or []
    if decisions:
        out += ["", "## Decisions on the data", ""]
        out += _table(
            ["Decision", "State", "Columns", "How", "Why"],
            [[d.get("key"), d.get("state"), ", ".join(d.get("columns") or []), d.get("how"),
              d.get("reason")] for d in decisions],
        )  # fmt: skip
    return out


# ---- literature/ -------------------------------------------------------------------------------


def _bib_key(paper: Mapping[str, Any], n: int) -> str:
    return f"paper{n}"


def _references(papers: list[Mapping[str, Any]]) -> list[str]:
    out = []
    for n, p in enumerate(papers, start=1):
        if not p.get("kept"):
            continue
        fields = [f"  title = {{{p.get('title') or 'Untitled'}}}"]
        if p.get("doi"):
            fields.append(f"  doi = {{{p['doi']}}}")
        out += [f"@misc{{{_bib_key(p, n)},", ",\n".join(fields), "}", ""]
    return out


def _review(question: Mapping[str, Any]) -> list[str]:
    out = ["# The question and its literature", ""]
    if question.get("state") != DELIVERED:
        return out + _missing(question, "The question Workspace's hand-off (literature, gaps)")
    q = question.get("question") or {}
    out += ["## The question", "", str(q.get("text") or _DASH), ""]
    if q.get("why_it_matters"):
        out += [f"Why it matters: {q['why_it_matters']}", ""]
    out += ["## Hypotheses", ""]
    for i, h in enumerate(question.get("hypotheses") or [], start=1):
        out += [f"### H{i}. {h.get('statement') or _DASH}", ""]
        if h.get("reasoning"):
            out += [f"- Reasoning: {' '.join(h['reasoning'])}"]
        if h.get("mechanism"):
            out += [f"- Mechanism: {h['mechanism']}"]
        if h.get("grounds"):
            out += [f"- Grounds: {', '.join(h['grounds'])}"]
        if h.get("refuted_if"):
            out += [f"- Refuted if: {h['refuted_if']}"]
        out.append("")
    gaps = question.get("gaps") or []
    if gaps:
        out += ["## Gaps", ""]
        for g in gaps:
            out += [f"- {g.get('text')}"]
            for k, label in (("known", "Known"), ("open_problem", "Open"),
                             ("contribution", "This study adds")):  # fmt: skip
                if g.get(k):
                    out += [f"  - {label}: {g[k]}"]
        out.append("")
    review = question.get("review") or {}
    if review.get("objections"):
        out += ["## Objections raised in review", ""]
        out += [f"- {o.get('text')}" + (f" Answer: {o['answer']}" if o.get("answer") else "")
                for o in review["objections"]]  # fmt: skip
        out.append("")
    return out


def _search(question: Mapping[str, Any]) -> list[str]:
    out = ["# The search", ""]
    if question.get("state") != DELIVERED:
        return out + _missing(question, "The literature search")
    search = question.get("search") or {}
    counts = search.get("counts") or {}
    out += ["Counts of the flow (PRISMA 2020):", ""]
    out += _table(["Stage", "Records"], [[k.replace("_", " "), v] for k, v in counts.items()])
    out += ["", f"Sources searched: {', '.join(search.get('sources') or []) or _DASH}"]
    if search.get("sources_failed"):
        out.append(f"Sources that failed: {search['sources_failed']}")
    if search.get("queries"):
        out += ["", "Queries:", ""] + [f"- `{q}`" for q in search["queries"]]
    for k, label in (("include", "Included when"), ("exclude", "Excluded when")):
        if search.get(k):
            out += ["", f"{label}:", ""] + [f"- {x}" for x in search[k]]
    return out


# ---- methods/ ----------------------------------------------------------------------------------


def _blocks_md(blocks: list[Mapping[str, Any]]) -> list[str]:
    out: list[str] = []
    for b in blocks:
        kind = b.get("type")
        if kind == "pairs":
            out += _table(["Item", "Value"], b.get("rows") or [])
        elif kind == "table":
            out += _table(list(b.get("head") or []), b.get("rows") or [])
        elif kind == "list":
            out += [f"- {x}" for x in b.get("items") or []]
        elif kind == "quote":
            out += [f"> {b.get('text')}"]
        elif kind == "subhead":
            out += [f"**{b.get('text')}**"]
        else:
            out += [str(b.get("text") or "")]
        out.append("")
    return out


def _approver(member: Mapping[str, Any]) -> str:
    """Who approved the lock, as the hand-on records it: a Project Manager, on a date."""
    when = str(member.get("locked_at") or "")[:16].replace("T", " ")
    who = "a Project Manager"
    return f"{who}, {when} UTC" if when else f"{who} (the date is in products.json)"


def _plan(member: Mapping[str, Any]) -> list[str]:
    from logos_design.model import Protocol

    protocol = Protocol.model_validate(member["protocol"])
    admin = {
        "title": member.get("title") or member.get("member"),
        "version": member.get("version", 1),
        "status": "locked",
        "lock_hash": member.get("lock_hash"),
        "approver": _approver(member),
        "self_approved": bool(member.get("self_approved")),
    }
    doc = document(protocol, admin)
    label = member.get("member") or "H"
    out = [f"# {label}: the analysis plan, as locked", ""]
    if member.get("lock_hash"):
        out += [f"Locked with hash `{str(member['lock_hash'])[:16]}…` before any result.", ""]
    for section in doc.get("sections") or []:
        out += [f"## {section.get('title')}", ""] + _blocks_md(section.get("blocks") or [])
    return out


def _decisions(members: list[Mapping[str, Any]]) -> bytes:
    rows = []
    for m in members:
        for c in (m.get("protocol") or {}).get("choices") or []:
            rows.append({
                "hypothesis": m.get("member"),
                "field": c.get("field"),
                "value": c.get("value"),
                "set_by": c.get("set_by"),
                "why": c.get("why"),
            })  # fmt: skip
    return _csv(rows, ["hypothesis", "field", "value", "set_by", "why"])


def _amendments(found: Mapping[str, Any]) -> list[str]:
    out = ["# Amendments after the lock", ""]
    rows = found.get("deviations") or []
    if not rows:
        return out + ["None: every analysis ran as locked."]
    return out + _table(
        ["Hypothesis", "What changed", "Why", "After a result", "Changes a test", "When"],
        [[d.get("member") or d.get("design"), d.get("what"), d.get("why"),
          "yes" if d.get("after_results") else "no", "yes" if d.get("changes_test") else "no",
          str(d.get("at") or "")[:16].replace("T", " ")] for d in rows],
    )  # fmt: skip


# ---- results/ ----------------------------------------------------------------------------------


_ESTIMATE_COLUMNS = [
    "hypothesis", "part", "result", "metric", "method", "estimate", "low", "high", "conclusion",
    "rule_says", "level",
]  # fmt: skip


def _estimates(found: Mapping[str, Any]) -> bytes:
    rows = [
        {**r, "hypothesis": r.get("member"), "level": r.get("level")}
        for r in found.get("results") or []
    ]
    return _csv(rows, _ESTIMATE_COLUMNS)


def _conclusions(found: Mapping[str, Any]) -> list[str]:
    out = ["# Conclusions", ""]
    results = [r for r in found.get("results") or [] if r.get("part") == "sealed"] or list(
        found.get("results") or []
    )
    out += _table(
        ["Hypothesis", "Rows", "Estimate", "95% interval", "The locked rule says"],
        [
            [
                r.get("member"),
                r.get("part"),
                _num(r.get("estimate")),
                f"[{_num(r.get('low'))}, {_num(r.get('high'))}]",
                r.get("rule_says") or r.get("conclusion"),
            ]
            for r in results
        ],
    )
    words = found.get("conclusions") or {}
    if words:
        out += ["", "## In the researcher's words", ""]
        out += [f"**{k}.** {v}" for k, v in words.items()]
    limits = found.get("limitations") or []
    if limits:
        out += ["", "## Limitations", ""]
        seen: set[str] = set()
        for x in limits:
            text = str(x.get("text") or "")
            if text and text not in seen:
                seen.add(text)
                who = x.get("member")
                source = SOURCES.get(str(x.get("source") or ""), "")
                if x.get("source") == "request" and x.get("to"):
                    source = f"Asked of the {x['to']} Workspace and not part of this result: "
                why = f" ({x['why']})" if x.get("why") else ""
                out.append(f"- {who + ': ' if who else ''}{source}{text}{why}")
    return out


# ---- figures/ ----------------------------------------------------------------------------------


def _named(label: Any) -> str:
    """A result's label as a reader reads it: "random_forest with model:random_forest minus
    logistic_regression ... in roc_auc, over 5 origins" -> "random forest − logistic regression"."""
    text = str(label or "").split(" in ", 1)[0]
    text = re.sub(r" with [a-z_]+:[a-z_]+", "", text)
    return text.replace(" minus ", " − ").replace("_", " ")


def _draw(
    figure: Mapping[str, Any],
    sesoi: float | None,
    interval: str = "95% interval",
    models: Mapping[str, str] | None = None,
) -> bytes | None:
    """The figure as a PNG, for the kinds whose rows say how to draw them; None for the others,
    whose rows stay a CSV. ``interval`` names what the bars are (a 95% interval, or the spread
    over the origins, which is no interval); ``models`` names each configuration."""
    rows = figure.get("rows") or []
    key = figure.get("key")
    models = models or {}
    if not rows or key not in ("effect", "robustness", "flow", "groups", "configs"):
        return None
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 0.9 + 0.45 * max(len(rows), 2)), dpi=150)
    try:
        if key in ("effect", "robustness"):
            rows = [r for r in rows if r.get("estimate") is not None]
            if not rows:
                return None
            labels = [
                f"{_words(r.get('analysis', 'main'))} · {r.get('part')}"
                if key == "robustness"
                else (_named(r.get("label")) or str(r.get("part")))
                for r in rows
            ]
            ys = list(range(len(rows)))[::-1]
            for y, r in zip(ys, rows, strict=True):
                est, low, high = r.get("estimate"), r.get("low"), r.get("high")
                if low is not None and high is not None:
                    ax.plot([low, high], [y, y], color="#33415c", linewidth=1.6)
                ax.plot([est], [y], "o", color="#33415c", markersize=5)
            ax.axvline(0, color="#888888", linewidth=0.8)
            if sesoi:
                for x in (-sesoi, sesoi):
                    ax.axvline(x, color="#c26a1b", linewidth=0.8, linestyle="--")
            ax.set_yticks(ys, labels)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.set_xlabel(f"Difference, {interval} (dashed: ± the smallest that matters)")
        elif key == "configs":
            ys = list(range(len(rows)))[::-1]
            for y, r in zip(ys, rows, strict=True):
                low, high, mean = r.get("lowest_fold"), r.get("highest_fold"), r.get("mean")
                if low is not None and high is not None:
                    ax.plot([low, high], [y, y], color="#33415c", linewidth=1.6)
                if mean is not None:
                    ax.plot([mean], [y], "o", color="#33415c", markersize=5)
            ax.set_yticks(ys, [
                f"{r.get('config')} {_words(models.get(str(r.get('config')), ''))}"
                + (" (baseline)" if r.get("role") == "baseline" else "")
                for r in rows
            ])  # fmt: skip
            metric = _words(rows[0].get("metric") or "score")
            ax.set_xlabel(f"{metric}: mean and lowest to highest over the folds or origins")
        elif key == "flow":
            parts = list(dict.fromkeys(r.get("part") for r in rows))
            for i, part in enumerate(parts):
                mine = sorted((r for r in rows if r.get("part") == part), key=lambda r: r["order"])
                ax.barh(
                    [f"{part}: {_words(r.get('step'))}" for r in mine],
                    [r.get("rows") or 0 for r in mine],
                    color=["#33415c", "#6b7fa3"][i % 2],
                )
            ax.invert_yaxis()
            ax.set_xlabel("Rows left after each step")
        else:  # groups
            labels = [f"{r.get('group')} · {r.get('part')}" for r in rows]
            values = [r.get("share", r.get("mean")) or 0 for r in rows]
            ax.barh(labels, values, color="#33415c")
            ax.invert_yaxis()
            ax.set_xlabel("Share with the outcome" if "share" in rows[0] else "Mean of the outcome")
        ax.set_title(str(figure.get("title") or ""), fontsize=10, loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        out = io.BytesIO()
        fig.savefig(out, format="png")
        return out.getvalue()
    finally:
        plt.close(fig)


# ---- README.md and the reporting checklist -----------------------------------------------------


def _where(paths: Any) -> str:
    """``designs[].question, results[]`` as the files a reader opens."""
    if not paths:
        return _DASH
    found = []
    for path in str(paths).split(","):
        head = path.strip().split("[", 1)[0].split(".", 1)[0]
        place = WHERE.get(head, f"contents.json ({path.strip()})")
        if place not in found:
            found.append(place)
    return "; ".join(found)


def _checklist(found: Mapping[str, Any]) -> list[str]:
    out = ["# Reporting checklist", ""]
    guides = found.get("guidelines") or []
    out += ["Checked against: " + "; ".join(GUIDE_TITLES.get(g, g) for g in guides), ""]
    out += [
        "Read by code: whether the package holds what each item asks, and where. Whether it is "
        "well said is for a reader to judge.",
        "",
    ]
    out += _table(
        ["Topic", "Item", "State", "Where, or why it is missing"],
        [
            [
                r.get("topic"),
                "; ".join(f"{k} {v}" for k, v in (r.get("asked_by") or {}).items()),
                str(r.get("state") or "").replace("_", " "),
                _where(r.get("where")) if r.get("where") else r.get("why"),
            ]
            for r in found.get("reporting") or []
        ],
    )
    return out


def _readme(
    found: Mapping[str, Any],
    members: list[Mapping[str, Any]],
    figures: list[tuple[str, str, bool]],
    tables: list[tuple[str, str]],
    versions: Mapping[str, str],
) -> list[str]:
    title = found.get("title") or "Research package"
    out = [f"# {title}", "", "## Overview", ""]
    out += [
        "This package holds one study as the platform ran it: the question and its literature, "
        "the data it read, the analysis plans locked before any result, every result read by its "
        "plan's rule, and the code that computed them. Start with `report.md`.",
        "",
    ]
    out += _table(
        ["Hypothesis", "Plan", "Protocol file", "Run function"],
        [[m.get("member"), m.get("title"), f"protocols/{m.get('design_id')}.json",
          f"code/{m.get('design_id')}.py"] for m in members],
    )  # fmt: skip
    data = found.get("data") or {}
    out += ["", "## Data availability and provenance", ""]
    out += [
        f"The study read one clean data version of {data.get('rows', _DASH)} rows. The package "
        "holds no row of it: a replicator needs that version, checked against the sha256 in "
        "`splits.json`. What is known of its source, collection and cleaning is in "
        "`data/datasheet.md`, `data/data_dictionary.csv` and `data/preparation_log.md`.",
        "",
    ]
    out += ["## Computational requirements", ""]
    out += [
        f"Python {versions.get('python', '3.12')} and the packages in `code/requirements.txt`: "
        "the versions every run recorded in its sandbox. Another version may change a digit; "
        "`rerun.py` prints both values when it does.",
        "",
    ]
    out += ["## Instructions to replicators", ""]
    out += [
        "1. `pip install -r code/requirements.txt`",
        "2. `python verify.py` checks that every file matches `SHA256SUMS` and the RO-Crate, "
        "and reads every conclusion again from the frozen results.",
        "3. `python rerun.py <clean table>` runs each analysis again from the data and compares "
        "every number with `results/`. It exits 0 only when every number agrees.",
        "",
    ]
    out += ["## Tables and figures", ""]
    rows = [[f, "figure", "yes" if png else "data only", src] for f, src, png in figures]
    rows += [[t, "table", "—", src] for t, src in tables]
    out += _table(["File", "Kind", "Drawn", "Made from"], rows)
    out += ["", "## Layout", ""]
    out += _table(
        ["Folder or file", "Holds"],
        [
            ["report.md", "the report: plans, results read by their rules, limitations"],
            ["report/reporting_checklist.md", "each reporting item and where it is"],
            ["data/", "datasheet, data dictionary, preparation log"],
            ["literature/", "the question, hypotheses, gaps, evidence table, search, references"],
            ["methods/", "each locked plan as text, the decisions, the amendments"],
            ["results/", "every estimate as CSV, the conclusions; one JSON per run"],
            ["figures/, tables/", "each figure and table, its rows as CSV"],
            ["analyses/", "analyses run beside the plan (leads), with their code"],
            ["code/", "the run functions and the platform's harness and scorer"],
            ["contents.json", "everything above as data, for a program such as Writing"],
            ["ro-crate-metadata.json, SHA256SUMS", "provenance and integrity (RO-Crate 1.1)"],
        ],
    )
    if versions:
        out += ["", "Package versions: " + ", ".join(f"{k} {v}" for k, v in versions.items())]
    return out


# ---- labels a reader reads ---------------------------------------------------------------------


def labels(members: list[Mapping[str, Any]]) -> dict[str, str]:
    """Each member's label for a reader: its own when it is short (H1), else H1, H2… in the
    family's order (a question Workspace names its hypotheses by long ids)."""
    out: dict[str, str] = {}
    for i, m in enumerate(members, start=1):
        member = str(m.get("member") or "")
        if member and member not in out:
            out[member] = member if re.fullmatch(r"[A-Z]\d{1,2}", member) else f"H{i}"
    return out


def relabel(files: dict[str, bytes], names: Mapping[str, str]) -> dict[str, bytes]:
    """The reader's files with each long member id replaced by its label, in paths and text."""
    long = {k: v for k, v in names.items() if k != v}
    if not long:
        return files
    out: dict[str, bytes] = {}
    for path, body in files.items():
        for k, v in long.items():
            path = path.replace(k, v)
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            out[path] = body
            continue
        for k, v in long.items():
            text = text.replace(k, v)
        out[path] = text.encode("utf-8")
    return out


# ---- the whole layout --------------------------------------------------------------------------


def layout(
    found: Mapping[str, Any],
    members: list[Mapping[str, Any]],
    *,
    versions: Mapping[str, str] | None = None,
) -> dict[str, bytes]:
    """The reader's files of a package: ``found`` is ``contents.build``'s output; ``members``
    each locked design (``design_id``, ``member``, ``title``, ``version``, ``lock_hash``,
    ``protocol``); ``versions`` the installed version of each package the harness imports."""
    versions = dict(versions or {})
    files: dict[str, bytes] = {}
    data = found.get("data") or {}
    question = found.get("question") or {}
    files["data/datasheet.md"] = _text(_datasheet(data))
    files["data/data_dictionary.csv"] = _dictionary(data)
    files["data/preparation_log.md"] = _text(_preparation(data))
    files["literature/review.md"] = _text(_review(question))
    files["literature/search.md"] = _text(_search(question))
    papers = question.get("papers") or []
    files["literature/evidence_table.csv"] = _csv(
        papers,
        ["label", "title", "doi", "kind", "kept", "why", "stance", "quote", "quote_checked",
         "risk_of_bias", "applies"],
    )  # fmt: skip
    if any(p.get("kept") for p in papers):
        files["literature/references.bib"] = _text(_references(papers))
    by_design = {m.get("design_id"): m.get("member") for m in members}
    for m in members:
        files[f"methods/{m.get('member')}-analysis-plan.md"] = _text(_plan(m))
    files["methods/decisions.csv"] = _decisions(members)
    deviations = [
        {**d, "member": by_design.get(d.get("design"), d.get("design"))}
        for d in found.get("deviations") or []
    ]
    files["methods/amendments.md"] = _text(_amendments({**found, "deviations": deviations}))
    files["results/estimates.csv"] = _estimates(found)
    files["results/conclusions.md"] = _text(_conclusions(found))
    sesoi_of = {
        m.get("member"): ((m.get("protocol") or {}).get("decisions") or {}).get("sesoi")
        for m in members
    }
    interval_of = {
        m.get("member"): "spread over the origins (no interval)"
        if str(((m.get("protocol") or {}).get("validation") or {}).get("scheme", "")).startswith(
            "rolling"
        )
        and (m.get("protocol") or {}).get("level") == "exploration"
        else "95% interval"
        for m in members
    }
    models_of = {
        m.get("member"): {
            str(c.get("id")): str(c.get("model"))
            for c in (m.get("protocol") or {}).get("matrix") or []
        }
        for m in members
    }
    figures: list[tuple[str, str, bool]] = []
    for f in found.get("figures") or []:
        if f.get("state") != DELIVERED or not f.get("rows"):
            continue
        stem = f"figures/{f.get('member')}-{f.get('id')}-{f.get('key')}"
        files[f"{stem}.csv"] = _csv(f["rows"])
        member = f.get("member")
        png = _draw(f, sesoi_of.get(member), interval_of.get(member, "95% interval"),
                    models_of.get(member))  # fmt: skip
        if png is not None:
            files[f"{stem}.png"] = png
        figures.append((f"{stem}.png" if png else f"{stem}.csv", f"{stem}.csv", png is not None))
    tables: list[tuple[str, str]] = []
    for t in found.get("tables") or []:
        if t.get("state") != DELIVERED or not t.get("rows"):
            continue
        name = f"tables/{t.get('member')}-{t.get('id')}-{t.get('key')}.csv"
        files[name] = _csv(t["rows"])
        tables.append((name, "results/ and the clean data version"))
    files["report/reporting_checklist.md"] = _text(_checklist(found))
    pinned = [f"{k}=={v}" for k, v in sorted(versions.items()) if k != "python"]
    if pinned:  # a package the harness imports that the sandbox did not record stays unpinned
        pinned += [
            f"{k}  # imported by the harness; its version was not recorded"
            for k in HARNESS_PACKAGES
            if k not in versions
        ]
    files["code/requirements.txt"] = _text(
        pinned
        or ["# the runs recorded no library versions: these are the packages the harness imports",
            *HARNESS_PACKAGES]
    )  # fmt: skip
    files["README.md"] = _text(_readme(found, members, figures, tables, versions))
    return relabel(files, labels(members))
