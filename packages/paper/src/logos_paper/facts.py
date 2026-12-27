"""The research package as a fact sheet: what a paper may say, each item with an id.

The sheet is built by code from ``contents.json`` (``logos.research-package.contents/1``), the
data the four earlier Workspaces froze. Ids are short and stable inside one paper: ``H1`` a
hypothesis, ``S3`` a paper kept by the literature review, ``R2`` a result, ``L4`` a limitation,
``Figure 1`` and ``Table 1`` the exhibits. Every number a model may write is a value of this sheet
(``numbers``): code checks the draft against it, so no number comes from the model."""

from __future__ import annotations

import json
import math
import re
from typing import Any

Json = dict[str, Any]
DELIVERED = "delivered"
#: a number as prose writes it: -0.06, 91%, 1,600
NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*%?")


def _short(text: Any, limit: int = 600) -> str | None:
    if text is None:
        return None
    text = str(text).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _final(results: list[Json]) -> dict[str, Json]:
    """Each hypothesis's result the claim rests on: the sealed part when it ran, else the
    development part (a lead)."""
    found: dict[str, Json] = {}
    for r in results:
        member = r.get("hypothesis")
        if member is None:
            continue
        if member not in found or r.get("rows") == "sealed":
            found[member] = r
    return found


def _short_labels(contents: Json) -> dict[str, str]:
    """Each hypothesis a design tests, as H1, H2… in the order of the designs, unless its id is
    already short: a reader never meets a platform id."""
    out: dict[str, str] = {}
    for d in contents.get("designs") or []:
        member = str(d.get("member") or "")
        if member and member not in out:
            out[member] = member if re.fullmatch(r"[A-Z]\d{1,2}", member) else f"H{len(out) + 1}"
    return out


def _relabelled(contents: Json) -> Json:
    names = {k: v for k, v in _short_labels(contents).items() if k != v}
    if not names:
        return contents
    text = json.dumps(contents, ensure_ascii=False)
    for k, v in names.items():
        text = text.replace(k, v)
    return json.loads(text)


def sheet(contents: Json) -> Json:
    """The fact sheet of one research package."""
    contents = _relabelled(contents)
    question = contents.get("question") or {}
    data = contents.get("data") or {}
    q_ok = question.get("state") == DELIVERED
    papers = [p for p in question.get("papers") or [] if p.get("kept")] if q_ok else []
    paper_id = {p.get("label"): f"S{i}" for i, p in enumerate(papers, start=1)}
    hypotheses = []
    for i, h in enumerate(question.get("hypotheses") or [] if q_ok else [], start=1):
        hypotheses.append({
            "id": f"H{i}",
            "statement": _short(h.get("statement")),
            "reasoning": [_short(x, 300) for x in h.get("reasoning") or []][:3],
            "mechanism": _short(h.get("mechanism")),
            "grounds": [paper_id[g] for g in h.get("grounds") or [] if g in paper_id],
            "refuted_if": _short(h.get("refuted_if")),
        })  # fmt: skip
    designs = []
    for d in contents.get("designs") or []:
        est = d.get("estimand") or {}
        estimator = d.get("estimator") or {}
        rule = d.get("rule") or {}
        val = d.get("validation") or {}
        diag = d.get("diagnosis") or {}
        designs.append({
            "hypothesis": d.get("member"),
            "question": _short(d.get("question")),
            "question_type": d.get("question_type"),
            "level": d.get("level"),
            "claim": est.get("claim"),
            "population": est.get("population"),
            "compared": est.get("exposure") or est.get("contrast"),
            "summary": est.get("summary"),
            "outcome": d.get("outcome"),
            "metric": d.get("metric"),
            "estimator": {k: estimator.get(k) for k in ("name", "model", "interval", "source")},
            "smallest_difference": rule.get("smallest_difference"),
            "smallest_difference_source": _short(rule.get("smallest_difference_source"), 300),
            "rule": _short(rule.get("text"), 900),
            "validation": {k: val.get(k) for k in ("scheme", "folds", "repeats", "sealed")},
            "configurations": d.get("configs"),
            "features": len(d.get("features") or []),
            "adjusted_for": d.get("adjust_for") or [],
            "power_at_smallest_difference": diag.get("power_at_sesoi"),
            "rivals": [_short(r.get("statement"), 300) for r in d.get("rivals") or []][:4],
            "statement": _short(d.get("statement"), 600),
        })  # fmt: skip
    results = []
    for i, r in enumerate(contents.get("results") or [], start=1):
        results.append({
            "id": f"R{i}",
            "hypothesis": r.get("member"),
            "rows": r.get("part"),
            "compared": r.get("compared"),
            "reference": r.get("reference"),
            "metric": r.get("metric"),
            "method": _short(r.get("method"), 300),
            "estimate": r.get("estimate"),
            "low": r.get("low"),
            "high": r.get("high"),
            "conclusion": r.get("conclusion"),
            "rule_says": r.get("rule_says"),
            "plan_says": r.get("plan_says"),
            "level": r.get("level"),
            "adjusted_by": r.get("adjusted_by"),
        })  # fmt: skip
    final = _final(results)
    limitations = []
    seen: set[str] = set()
    for x in contents.get("limitations") or []:
        text = _short(x.get("text"), 400)
        if not text or text in seen:
            continue
        seen.add(text)
        limitations.append({"id": f"L{len(limitations) + 1}", "hypothesis": x.get("member"),
                            "source": x.get("source"), "text": text})  # fmt: skip
    figures = [
        {"id": f"Figure {i}", "hypothesis": f.get("member"), "title": f.get("title"),
         "shows": f.get("shows"), "key": f.get("key"),
         "file": f"figures/{f.get('member')}-{f.get('id')}-{f.get('key')}.png"}
        for i, f in enumerate(
            [f for f in contents.get("figures") or [] if f.get("state") == DELIVERED], start=1)
    ]  # fmt: skip
    tables = [
        {"id": f"Table {i}", "hypothesis": t.get("member"), "title": t.get("title"),
         "key": t.get("key"), "rows": t.get("rows")[:12]}
        for i, t in enumerate(
            [t for t in contents.get("tables") or []
             if t.get("state") == DELIVERED and t.get("rows")],
            start=1)
    ]  # fmt: skip
    return {
        "title": contents.get("title"),
        "question": {
            "state": question.get("state"),
            "why_missing": question.get("why"),
            "text": _short(((question.get("question") or {}) if q_ok else {}).get("text")),
            "why_it_matters": _short(
                ((question.get("question") or {}) if q_ok else {}).get("why_it_matters")
            ),
        },
        "hypotheses": hypotheses,
        "papers": [
            {
                "id": paper_id[p.get("label")],
                "title": p.get("title"),
                "doi": p.get("doi"),
                "stance": p.get("stance"),
                "quote": _short(p.get("quote"), 400),
                "why_kept": _short(p.get("why"), 300),
            }
            for p in papers
        ],  # fmt: skip
        "gaps": [
            {
                "text": _short(g.get("text")),
                "known": _short(g.get("known"), 300),
                "contribution": _short(g.get("contribution"), 300),
            }
            for g in (question.get("gaps") or [] if q_ok else [])
        ],  # fmt: skip
        "data": {
            "state": data.get("state"),
            "dataset": (data.get("dataset") or {}).get("name")
            if isinstance(data.get("dataset"), dict)
            else data.get("dataset"),
            "rows": data.get("rows"),
            "outcome": data.get("outcome"),
            "positive_class": data.get("positive_class"),
            "sealed_rows": (data.get("sealed") or {}).get("rows"),
            "cleaning_steps": len(data.get("cleaning") or []),
        },
        "designs": designs,
        "results": results,
        "claims": {
            h: {
                "result": r["id"],
                "rows": r["rows"],
                "conclusion": r["conclusion"],
                "rule_says": r["rule_says"],
                "level": r["level"],
            }
            for h, r in final.items()
        },  # fmt: skip
        "limitations": limitations,
        "deviations": [
            {
                "what": _short(d.get("what"), 300),
                "why": _short(d.get("why"), 300),
                "after_results": d.get("after_results"),
            }
            for d in contents.get("deviations") or []
        ],  # fmt: skip
        "researcher_conclusions": contents.get("conclusions") or {},
        "figures": figures,
        "tables": tables,
        "guidelines": contents.get("guidelines") or [],
    }


def numbers(found: Json) -> list[float]:
    """Every number the sheet holds, so a draft's numbers can be checked against them."""
    out: list[float] = []

    def walk(x: Any) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            if math.isfinite(x):
                out.append(float(x))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            for token in NUMBER.findall(x):
                value = _value(token)
                if value is not None:
                    out.append(value)

    walk(found)
    return out


def text(found: Json) -> str:
    """The sheet as the model reads it."""
    return json.dumps(found, ensure_ascii=False, indent=1)


def _value(token: str) -> float | None:
    raw = token.replace("−", "-").rstrip("%")
    if raw.count(",") and "." not in raw:
        raw = raw.replace(",", "")
    raw = raw.replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return None
