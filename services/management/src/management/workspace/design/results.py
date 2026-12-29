"""What a design Workspace settled, and what it adds up to: the results a person keeps of it.

The same shape as every Workspace's results (``workspace.results``): each phase with what it ran
and the parts it gathered, and an overview led by its takeaways, with every analysis as rows ready
to draw. Read from each design as the platform shows it (the locked Protocol when there is one),
from the Study Record, from what the question handed on (``asked``) and from what Execution measured
(``measured``); nothing here is written.

Code computes every number. A takeaway names the analysis that shows it (``figure``), the cells
its numbers come from (``basis``: ``{analysis, where, field}``, each found by
``report._looked_up``; a count a takeaway states is a row of the ``counts`` analysis) and its
``importance``, from 5 (it would break a conclusion) to 1 (a note). A Workspace may hold several
designs: every row names its design, and every design has its takeaways. A part that cannot be
made says why (``guard``) and the rest is made; a failure that could hide a point of importance 5
is told at importance 5."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

from management.workspace import guard, report, timeline

IMPORTANCE = {
    5: "would break a conclusion if missed",
    4: "answers what the study set out to settle",
    3: "changed the study, or is still open",
    2: "good to know before using the design",
    1: "a note",
}
#: the sections of the design Workspace's report, in reading order
SECTIONS = {
    "summary": "the whole in a few sentences, for someone who reads nothing else",
    "estimand": "what is estimated, on whom, and the strongest claim the design allows",
    "method": "which rows, which models, how they are compared and why each choice was made",
    "decision": "the rule that turns the result into a conclusion, and each reading of it",
    "power": "what the design can detect, and how far that estimate can be trusted",
    "robustness": "the other analyses, the rival explanations, what could go wrong and the plan",
    "review": "what the independent review raised and how each point was answered",
    "limits": "what this design cannot claim",
    "next": "what Execution runs, and what it must report",
}
PHASES = ("estimand", "analysis", "decision", "robustness", "dry_run", "lock")
FILES: dict[str, tuple[str, str]] = {
    "report.md": ("text/markdown", "the report to read or print, with every takeaway"),
    "analyses.xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "every analysis, one sheet each, ready to draw",
    ),
    "plan.pdf": ("application/pdf", "the analysis plan of the main design, to print or register"),
    "plan.tex": ("application/x-tex", "the same plan as LaTeX source"),
    "plan.json": ("application/json", "the plan for a program to read, with its lock hash"),
    "plan.ipynb": ("application/x-ipynb+json", "a notebook that runs the plan"),
    "manifest.json": ("application/json", "every run Execution makes: configuration, fold, seed"),
    "preregistration.md": ("text/markdown", "the plan as a preregistration, to file as it is"),
    "methods.md": ("text/markdown", "a Methods paragraph for a paper, from the locked plan"),
    "readings.csv": ("text/csv", "if the result is this, the conclusion is that"),
    "choices.csv": ("text/csv", "each choice, its value, who set it and why"),
    "critique.csv": ("text/csv", "each point of the review and how it was answered"),
    "handoff.json": ("application/json", "what Execution receives"),
    "timeline.csv": ("text/csv", "what happened in each phase, and who did it"),
    "results.json": ("application/json", "everything above, for a program to read"),
    "package.zip": ("application/zip", "all the files but the PDF, with their hashes"),
}
#: the words two stages use for one level of claim or one kind of claim
WORDS = {
    "exploratory": "exploration",
    "confirmatory": "confirmation",
    "predict": "predictive",
    "forecast": "predictive",
    "describe": "descriptive",
}
#: what the question may say of the rows its answer is read on, when they are rows nobody saw
UNSEEN = ("unseen", "sealed", "held out", "held-out", "later block", "test block")
#: what the design's agent is told in place of what Execution measured
WITHHELD = (
    "What Execution measured is withheld from the design's agent: a design is written before any "
    "result is seen (no peeking), so the agent never reads a result of the study it designs. "
    "People read it in the Workspace's results."
)


def listed() -> list[dict[str, Any]]:
    return [{"name": n, "media_type": m, "what": w, "holds_rows": False}
            for n, (m, w) in FILES.items()]  # fmt: skip


def _dict(x: Any) -> dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _dicts(x: Any) -> list[dict[str, Any]]:
    return [i for i in x if isinstance(i, dict)] if isinstance(x, list) else []


def _analysis(key: str, question: str, rows: list[dict[str, Any]], draw: dict[str, Any],
              empty: str, *, table: str = "protocol", part: str | None = None,
              basis: list[str] | None = None, **more: Any) -> dict[str, Any]:  # fmt: skip
    """``table``: where the rows are read (the plan, its dry run, the record); ``basis``: the
    fields they come from; ``hidden``: a design shows no row of the data, so nothing is hidden
    for a small group."""
    return {"key": key, "question": question, "rows": rows, "draw": draw, "n": len(rows),
            "part": part, "table": table, "hidden": 0, "skipped": [], "notes": [],
            "basis": basis or [table], "empty": None if rows else empty, **more}  # fmt: skip


def _takeaway(importance: int, kind: str, section: str, phase: str, text: str,
              **more: Any) -> dict[str, Any]:  # fmt: skip
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    return {"importance": importance, "because": IMPORTANCE[importance], "kind": kind,
            "section": section, "phase": phase, "text": text, **kept}  # fmt: skip


def _shown(key: str, **where: Any) -> dict[str, Any]:
    return {"analysis": key, **({"where": where} if where else {})}


def _basis(key: str, read: str | None = None, /, **where: Any) -> dict[str, Any]:
    """The cells a number comes from: the rows of analysis ``key`` that match ``where``, and the
    field ``read`` of them."""
    return {"analysis": key, **({"where": where} if where else {}),
            **({"field": read} if read else {})}  # fmt: skip


def _count(n: Any, name: str, names: str | None = None) -> str:
    if n is None:
        return f"an unknown number of {names or name + 's'}"
    return f"{n:,} {name if n == 1 else names or name + 's'}"


def _num(x: Any, digits: int = 4) -> str:
    if x is None:
        return "unknown"
    return f"{x:.{digits}g}" if isinstance(x, float) else str(x)


def _pct(x: Any) -> str:
    return f"{x:.0%}" if isinstance(x, int | float) and not isinstance(x, bool) else "unknown"


#: the cells of the "and N more" counts a takeaway being written states: its basis names them
_MORE: ContextVar[list[dict[str, Any]] | None] = ContextVar("more", default=None)


#: what the question can leave open, in words
_INPUTS = {
    "hypotheses": "the hypothesis",
    "hypotheses.outcome": "the outcome",
    "hypotheses.outcome.horizon": "when the outcome is measured",
    "hypotheses.contrast": "what is compared",
    "hypotheses.contrast.groups": "the groups compared",
    "hypotheses.confounders": "what else could explain the result",
    "hypotheses.diagram": "the sketch of causes",
    "hypotheses.prior_evidence": "what earlier studies found",
    "hypotheses.sesoi_suggestion": "the smallest difference that matters",
    "hypotheses.rivals": "other explanations",
    "hypotheses.rivals.check": "how to test the other explanations",
    "hypotheses.origin.looks": "what was already seen in the data",
    "data.unit_keys": "what one row stands for",
    "data.dictionary.measured": "when each column was measured",
    "data.time_zero": "when a unit enters the study",
    "data.sealed": "the rows kept aside",
    "researcher.intended_use": "what the answer is for",
}


def _list(items: list[Any], n: int = 3, sep: str = "; ") -> str:
    """Every item when they are few, else the first ``n`` and how many more: never cut. The count
    of those not listed is a cell of the takeaway's basis."""
    kept = [str(x) for x in items if x not in (None, "")]
    if len(kept) <= n + 1:
        return sep.join(kept)
    held = _MORE.get()
    if held is not None:
        held.append({"what": f"not listed:{len(held)}:{kept[n][:40]}", "count": len(kept) - n})
    return sep.join(kept[:n]) + f" and {len(kept) - n} more"


def _core(row: dict[str, Any]) -> dict[str, Any]:
    """The object a ``design.*`` record holds in its ``core``, else {}."""
    core = (row.get("payload") or {}).get("core")
    if not core:
        return {}
    try:
        return _dict((json.loads(core) if isinstance(core, str) else core).get("object"))
    except (ValueError, AttributeError):
        return {}


#: records the timeline reads as entries of their own, by the name the design gives them
SHOWN = {
    "rule.withheld": "withheld",
    "nudge.fast_approval": "fast_approval",
    "input.pinned": "pinned",
    "plan.updated": "plan",
    "link.noted": "link",
    "request.sent": "request_sent",
    "run.finished": "run_finished",
}


def _shown_text(kind: str, p: dict[str, Any]) -> str | None:
    text = p.get("summary")
    if kind == "run.finished":
        data = _dict(p.get("data"))
        if data.get("reason"):
            text = f"{text} Refused or stopped: {data['reason']}"
    if kind == "nudge.fast_approval" and p.get("elapsed_ms") is not None:
        text = f"{text} ({p['elapsed_ms']} ms, under {p.get('threshold_ms')} ms)"
    return text


def readable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The design's records in the words the shared timeline reads: its phase moves as phase
    moves, its code as runs of code, its looks as looks, and each event of a design as a thing
    the design made. Nothing is dropped; what the timeline does not show it counts."""
    out = []
    for row in rows:
        kind, p = row["kind"], _dict(row.get("payload"))
        if kind == "design.phase":
            core = _core(row)
            if "from_phase" in core:
                p = {"plan": "design", "phase": core.get("phase"), "reason": core.get("reason")}
                kind = "phase.entered"
            else:
                p = {"plan": "design", "phase": core.get("phase"), "text": core.get("text"),
                     "open": core.get("open") or []}  # fmt: skip
                kind = "phase.summary"
            out.append({**row, "kind": kind, "payload": p})
        elif kind == "design.compute":
            out.append({**row, "kind": "object.committed", "object_kind": "data.run",
                        "payload": {"summary": p.get("summary") or "Code ran on the data.",
                                    "data": _core(row)}})  # fmt: skip
        elif kind == "design.look":
            out.append(
                {
                    **row,
                    "kind": "object.committed",
                    "object_kind": "data.look",
                    "payload": {"summary": p.get("summary"), "data": _core(row)},
                }
            )
        elif kind.startswith("design."):
            out.append({**row, "kind": "object.committed", "object_kind": kind,
                        "payload": {"summary": p.get("summary"), "data": p}})  # fmt: skip
        elif kind in SHOWN:
            out.append(
                {
                    **row,
                    "kind": "object.committed",
                    "object_kind": f"design.{SHOWN[kind]}",
                    "payload": {
                        "summary": _shown_text(kind, p),
                        "data": {"by": p.get("role") or p.get("model")},
                    },
                }
            )
        elif kind.startswith("object.") and row.get("object_kind") == "design.protocol":
            out.append({**row, "kind": "object.committed",
                        "object_kind": f"design.{kind.split('.', 1)[1]}",
                        "payload": {"summary": p.get("summary"), "data": {}}})  # fmt: skip
        else:
            out.append(row)
    return out


class One:
    """One design, read once: the view the platform shows of it, its record, what the question
    handed on for it and what Execution measured of it."""

    def __init__(self, view: dict[str, Any], rows: list[dict[str, Any]],
                 asked: dict[str, Any], measured: list[dict[str, Any]] | None) -> None:  # fmt: skip
        self.view = view
        self.id = str(view.get("id") or view.get("title") or "design")
        self.title = str(view.get("title") or self.id)
        self.status = view.get("status")
        self.p: dict[str, Any] = _dict(view.get("protocol"))
        self.q: dict[str, Any] = _dict(self.p.get("question") or view.get("question"))
        self.hyp: dict[str, Any] = _dict(self.q.get("hypothesis"))
        self.asked: dict[str, Any] = _dict(asked.get(self.id))
        self.data: dict[str, Any] = _dict(view.get("data"))
        self.dry: dict[str, Any] = _dict(self.p.get("dry_run"))
        self.diag: dict[str, Any] = _dict(self.p.get("diagnosis"))
        self.critique: dict[str, Any] = _dict(self.p.get("critique"))
        self.est: dict[str, Any] = _dict(self.p.get("estimand"))
        self.decisions: dict[str, Any] = _dict(self.p.get("decisions") or view.get("decisions"))
        self.items = _dicts(self.critique.get("items"))
        self.own = [r for r in rows if r.get("object_id") == self.id]
        self.measured = None if measured is None else sorted(
            [m for m in measured if m.get("design") == self.id
             or str(m.get("result") or "").startswith(f"{self.id}/")],
            key=lambda m: str(m.get("result")))  # fmt: skip
        self.failed_targets = [] if measured is None else [m for m in measured if m.get("failed")]
        self.locked = self.status == "committed" or any(
            _dict(v).get("status") == "committed" for v in view.get("versions") or []
        )
        self.target = _target(self.p)

    @property
    def sesoi(self) -> Any:
        return self.decisions.get("sesoi")


def _target(p: dict[str, Any]) -> float:
    """The power the plan's standard asks for."""
    try:
        from logos_design.standard import load

        return float(load(p.get("standard") or "ed-1.2").data["diagnosis"]["power_target"])
    except Exception:  # noqa: BLE001 - an unknown standard reads the usual 80%
        return 0.8


class Tally:
    """The counts and the words the takeaways write, each kept as a row of the ``counts``
    analysis, so every number of a takeaway names a cell that holds it."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}

    def __call__(self, what: str, value: Any, about: str = "") -> dict[str, Any]:
        self.rows[what] = {"what": what, "count": value, "about": about or what}
        return _basis("counts", "count", what=what)

    def analysis(self) -> dict[str, Any]:
        return _analysis(
            "counts", "Every count and quoted text a takeaway states, by what it counts",
            list(self.rows.values()), {"kind": "table"}, "no takeaway states a count",
            table="takeaways", basis=["the analyses and the plan each count is read from"],
        )  # fmt: skip


class Held:
    """The Workspace read once: nothing below reads it again."""

    def __init__(self, views: list[dict[str, Any]], rows: list[dict[str, Any]],
                 handed: list[dict[str, Any]], asked: dict[str, Any] | None = None,
                 measured: list[dict[str, Any]] | None = None,
                 withheld: bool = False,
                 unread: list[dict[str, Any]] | None = None) -> None:  # fmt: skip
        self.failed: list[dict[str, Any]] = []
        self.failed += [{"may_warn": True, **f} for f in unread or []]
        self.failed += [{"what": f"what Execution {m.get('target')} measured",
                         "error": str(m["failed"]), "may_warn": True}
                        for m in measured or [] if m.get("failed")]  # fmt: skip
        whole = [r for r in rows if isinstance(r, dict) and r.get("kind") and "seq" in r]
        if len(whole) < len(rows):
            self.failed.append({"what": "the record", "may_warn": False,
                                "error": f"{len(rows) - len(whole)} records without a kind or "
                                "a place were left out"})  # fmt: skip
        self.rows, self.handed, self.withheld = whole, handed, withheld
        self.designs = [One(_dict(v), whole, asked or {}, measured) for v in views]
        locked = [d for d in self.designs if d.locked]
        self.main = (locked or self.designs or [None])[-1]
        self.visits, not_listed = timeline.visits(readable(whole), "design", PHASES[0])
        self.effort = timeline.effort(readable(whole), not_listed)
        reports = [r["payload"].get("data") for r in whole
                   if r.get("object_kind") == report.kind_of("design")]  # fmt: skip
        self.report = reports[-1] if reports else None
        self.n = Tally()

    def each(self, read: Callable[[One], list[dict[str, Any]]]) -> list[dict[str, Any]]:
        """``read(design)`` for every design, each row naming its design."""
        return [{"design": d.title, **r} for d in self.designs for r in read(d)]

    def named(self, d: One, text: str) -> str:
        return f"{d.title}: {text}" if len(self.designs) > 1 else text

    def only(self) -> str | None:
        """The design a record of the Workspace belongs to when the record does not say."""
        return self.designs[0].title if len(self.designs) == 1 else None

    def per(self, read: Callable[[One], Any]) -> dict[str, Any]:
        """A design-level extra, for every design."""
        return {d.title: read(d) for d in self.designs}


NO_PLAN = "no design has a plan yet"


# ---- the analyses ------------------------------------------------------------------------------


def _method_note(d: One) -> str:
    m, note = d.diag.get("method"), d.diag.get("note") or ""
    if m == "twin_folds":
        if d.diag.get("se") is None:
            return f"Power is not estimated for this design. {note}".strip()
        return ("Power is not estimated for this design: the curve was read from a rehearsal "
                "with the outcome shuffled, whose folds differ far less than real ones (3 to 30 "
                "times on the studies measured). Read it as no estimate at all.")  # fmt: skip
    if m == "analytic":
        return f"Computed from the planned rows and the expected spread of the measure. {note}"
    if m == "simulated":
        return f"Simulated from the planned rows and the outcome's own shape. {note}"
    if m == "sealed_rehearsal":
        return ("Read on a rehearsal of the sealed scoring on development rows, with the outcome "
                "shuffled; power_if_noisier assumes the sealed rows spread "
                f"{_num(d.diag.get('inflation'))} times more. The design is adequate only when "
                f"the lower edge reaches {_pct(d.target)}. {note}")  # fmt: skip
    if m == "pending":
        return f"Not diagnosed yet. {note}".strip()
    if m == "not_applicable":
        return note or "No difference is tested, so there is no power to check."
    return "The design has not been diagnosed."


def _power_curve(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        low = {b.get("margin"): b for b in _dicts(d.diag.get("band"))}
        return [{"method": d.diag.get("method"), "margin": c.get("margin"),
                 "power": c.get("power"),
                 "power_if_noisier": _dict(low.get(c.get("margin"))).get("power"),
                 "meaningful": c.get("meaningful"), "equivalent": c.get("equivalent"),
                 "estimated": d.diag.get("method") != "twin_folds"}
                for c in _dicts(d.diag.get("curve")) if c.get("margin") is not None]  # fmt: skip

    notes = [f"{d.title}: {_method_note(d)}" if len(h.designs) > 1 else _method_note(d)
             for d in h.designs]  # fmt: skip
    return _analysis(
        "power_curve", "How likely is the design to find an effect of each size?", h.each(read),
        {"kind": "line", "x": "margin", "y": ["power", "power_if_noisier"], "color": "design",
         "rules": [{"design": d.title, "x": d.sesoi, "label": "smallest difference that matters"}
                   for d in h.designs],
         "y_rules": [{"design": d.title, "y": d.target, "label": "target power"}
                     for d in h.designs]},
        "; ".join(notes) or NO_PLAN, notes=notes, basis=["protocol.diagnosis.curve", "band"],
    )  # fmt: skip


def _detectable(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        out = [{"what": m.get("kind"), "value": m.get("value"), "source": m.get("source")}
               for m in _dicts(d.p.get("margins"))]  # fmt: skip
        if d.diag.get("detectable_high") is not None:
            out.append({"what": "detectable_if_noisier", "value": d.diag["detectable_high"],
                        "source": "the detectable effect if the folds spread "
                        f"{_num(d.diag.get('inflation'))} times more"})  # fmt: skip
        out.append({"what": "target_power", "value": d.target, "source": "the plan's standard"})
        out.append(
            {
                "what": "power_at_sesoi",
                "value": d.diag.get("power_at_sesoi"),
                "source": d.diag.get("method"),
            }
        )
        return out

    return _analysis(
        "detectable_effect", "Is the smallest effect the design can find below the one that "
        "matters?", h.each(read), {"kind": "dot", "x": "value", "y": "what", "color": "design"},
        "no smallest difference that matters is set, and no diagnosis made",
        notes=[f"{d.title}: {_method_note(d)}" for d in h.designs],
        basis=["protocol.margins", "protocol.diagnosis", "the standard's power target"],
    )  # fmt: skip


def _baseline(d: One) -> str | None:
    return next((c.get("id") for c in _dicts(d.p.get("matrix")) if c.get("role") == "baseline"),
                None)  # fmt: skip


def _rehearsal(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        scores: dict[tuple, float] = {}
        out = []
        for config, folds in _dict(d.dry.get("twin_folds")).items():
            for f in _dicts(folds):
                for metric, value in f.items():
                    if metric in ("repeat", "fold"):
                        continue
                    scores[(config, f.get("repeat"), f.get("fold"), metric)] = value
                    out.append({"kind": "score", "config": config, "repeat": f.get("repeat"),
                                "fold": f.get("fold"), "metric": metric, "value": value,
                                "outcome_shuffled": True})  # fmt: skip
        base = _baseline(d)
        for (config, rep, fold, metric), value in list(scores.items()):
            other = scores.get((base, rep, fold, metric))
            if config != base and isinstance(other, int | float) and isinstance(value, int | float):
                out.append({"kind": "difference", "config": f"{config} - {base}", "repeat": rep,
                            "fold": fold, "metric": metric, "value": value - other,
                            "outcome_shuffled": True})  # fmt: skip
        return out

    return _analysis(
        "rehearsal", "How did each model score in each fold of the rehearsal, with the outcome "
        "shuffled, and how far apart were they?", h.each(read),
        {"kind": "dot", "x": "fold", "y": "value", "color": "config", "facet": ["metric", "kind"]},
        "no dry run ran on this plan", table="dry run", part="development rows",
        basis=["protocol.dry_run.twin_folds"],
        configs=h.per(lambda d: _dicts(d.dry.get("configs"))),
        status=h.per(lambda d: d.dry.get("status")), note=h.per(lambda d: d.dry.get("note")),
        notes=["The outcome was shuffled: these scores are no result, only a check that every "
               "model runs and how the folds spread without a signal."],
    )  # fmt: skip


def _folds(n: Any, v: dict[str, Any]) -> list[dict[str, Any]]:
    """Learning and scoring rows of each fold, as the scheme splits ``n`` rows."""
    if not isinstance(n, int) or n <= 0:
        return []
    scheme = v.get("scheme")
    if scheme == "rolling_origin" and v.get("origins"):
        k = int(v["origins"])
        edges = [int(i * n / (k + 1)) for i in range(k + 2)]
        return [{"fold": i, "learn": edges[i + 1] - edges[0], "score": edges[i + 2] - edges[i + 1]}
                for i in range(k)]  # fmt: skip
    k = v.get("folds")
    if k:
        k = int(k)
        return [{"fold": i, "learn": n - (n // k + (i < n % k)), "score": n // k + (i < n % k)}
                for i in range(k)]  # fmt: skip
    return []


def _sealed(d: One) -> tuple[bool, Any]:
    """Whether the sealed count is known, and the count (None: the data hold no sealed part)."""
    given = _dict(_dict(d.dry.get("provenance")).get("data"))
    if "sealed_rows_untouched" in given:
        return True, given["sealed_rows_untouched"]
    if "sealed_rows" in d.data:
        return True, d.data["sealed_rows"]
    return False, None


def _used(d: One) -> Any:
    given = _dict(_dict(d.dry.get("provenance")).get("data"))
    return given.get("rows", _dict(d.p.get("strategy")).get("rows_used"))


def _split_map(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        given = _dict(_dict(d.dry.get("provenance")).get("data"))
        total = given.get("rows_in_version") or d.data.get("rows")
        known, sealed = _sealed(d)
        used = _used(d)
        v = _dict(d.p.get("validation"))
        out = [{"order": 0, "part": "all rows of the data version", "rows": total},
               {"order": 1, "part": "development rows: learned and scored in folds", "rows": used,
                "scheme": v.get("scheme"),
                "folds": v.get("folds") or v.get("origins") or v.get("resamples"),
                "repeats": v.get("repeats")}]  # fmt: skip
        if not known:
            out.append(
                {
                    "order": 2,
                    "part": "sealed rows",
                    "rows": None,
                    "note": "unknown: the plan and the data facts do not say",
                }
            )
        elif sealed:
            out.append({"order": 2, "part": "sealed rows", "rows": sealed,
                        "used_by_this_design": bool(v.get("sealed"))})  # fmt: skip
        if known and isinstance(total, int) and isinstance(used, int):
            rest = total - used - (sealed or 0)
            if rest:
                out.append({"order": 3, "part": "left out by the plan's filters", "rows": rest})
        for f in _folds(used, v):
            out.append({"order": 4, "part": f"fold {f['fold']}", "learn": f["learn"],
                        "score": f["score"]})  # fmt: skip
        return out

    return _analysis(
        "split_map", "Which rows are learned on, which are scored, which stay sealed, fold by "
        "fold?", h.each(read), {"kind": "bar", "x": "part", "y": ["rows", "learn", "score"],
                                "color": "design"}, NO_PLAN,
        basis=["protocol.dry_run.provenance", "protocol.validation", "data facts"],
        validation=h.per(lambda d: d.p.get("validation")),
        strategy=h.per(lambda d: {k: v for k, v in _dict(d.p.get("strategy")).items()
                                  if k != "looks"}),
        notes=["Fold sizes follow from the scheme and the development rows; the dry run reads "
               "the same split."],
    )  # fmt: skip


def _choices(h: Held) -> dict[str, Any]:
    return _analysis(
        "choices", "What was chosen, by whom, why, and against what?",
        h.each(lambda d: [{**c, "alternatives": c.get("alternatives") or []}
                          for c in _dicts(d.p.get("choices"))]),
        {"kind": "table", "group": "set_by"}, NO_PLAN, basis=["protocol.choices"],
    )  # fmt: skip


def _ruled_out(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        v = _dict(d.p.get("validation"))
        out = [{"what": x.get("value"), "kind": "validation", "why_not": x.get("why_not")}
               for x in _dicts(v.get("locked_out"))]  # fmt: skip
        out += [{"what": f.get("name"), "kind": "other analysis", "why_not": f.get("reason_off")}
                for f in _dicts(d.p.get("forks")) if not f.get("kept")]  # fmt: skip
        return out

    return _analysis(
        "ruled_out", "What was ruled out, and why?", h.each(read), {"kind": "table"},
        "nothing was ruled out", basis=["protocol.validation.locked_out", "protocol.forks"],
    )  # fmt: skip


def _simple(key: str, question: str, field: str, empty: str, draw: dict | None = None):
    def make(h: Held) -> dict[str, Any]:
        return _analysis(
            key,
            question,
            h.each(lambda d: _dicts(d.p.get(field))),
            draw or {"kind": "table"},
            empty,
            basis=[f"protocol.{field}"],
        )

    return make


def _matrix(h: Held) -> dict[str, Any]:
    return _analysis(
        "matrix", "Which configurations are compared, with which steps?",
        h.each(lambda d: [{**c, "steps": " > ".join(map(str, c.get("steps") or [])) or None}
                          for c in _dicts(d.p.get("matrix"))]),
        {"kind": "table"}, NO_PLAN, basis=["protocol.matrix"],
    )  # fmt: skip


def _readings(h: Held) -> dict[str, Any]:
    return _analysis(
        "readings", "If the result is this, what is the conclusion?",
        h.each(lambda d: _dicts(d.p.get("readings"))),
        {"kind": "table", "order": "as listed: the first that holds is the conclusion"},
        "no rule is written yet", basis=["protocol.readings", "protocol.analysis.rule"],
        rules=h.per(lambda d: _dict(_dict(d.p.get("analysis")).get("rule")).get("text")),
    )  # fmt: skip


def _sentences(text: Any, word: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+", str(text or "")) if word in s.lower()]


def _rival_rows(d: One) -> list[dict[str, Any]]:
    out = []
    for where, given in (("question", d.q.get("rivals")), ("hypothesis", d.hyp.get("rivals"))):
        for r in given or []:
            text = r if isinstance(r, str) else _dict(r).get("text") or _dict(r).get("statement")
            test = None if isinstance(r, str) else _dict(r).get("test") or _dict(r).get("how")
            out.append({"rival": text or str(r), "named_in": where, "how_told_apart": test,
                        "tested": test is not None})  # fmt: skip
    for role in ("confounders", "mediators", "colliders"):
        out += [{"rival": f"{role[:-1]}: {c}", "named_in": "hypothesis",
                 "tested": c in (d.p.get("adjust_for") or [])}
                for c in d.hyp.get(role) or []]  # fmt: skip
    out += [{"rival": f.get("name"), "named_in": "plan (other analysis)",
             "how_told_apart": f.get("change"), "tested": bool(f.get("kept"))}
            for f in _dicts(d.p.get("forks")) if f.get("source") == "rival"]  # fmt: skip
    out += [
        {"rival": s, "named_in": "estimand", "tested": False}
        for field in ("population", "contrast")
        for s in _sentences(d.est.get(field), "rival")
    ]
    out += [{"rival": i.get("text"), "named_in": f"review ({i.get('id')})", "tested": False,
             "answer": i.get("resolution")}
            for i in d.items if "rival" in str(i.get("text") or "").lower()]  # fmt: skip
    return out


def _rivals(h: Held) -> dict[str, Any]:
    return _analysis(
        "rivals", "Which other explanations could give the same result, and how is each told "
        "apart?", h.each(_rival_rows), {"kind": "table", "group": "tested"},
        "no rival explanation was named by the question, the plan or the review",
        basis=["question rivals", "hypothesis roles", "protocol.forks", "estimand", "critique"],
        diagram=h.per(lambda d: d.hyp.get("diagram")),
        adjust_for=h.per(lambda d: d.p.get("adjust_for") or []),
    )  # fmt: skip


def _leakage(h: Held) -> dict[str, Any]:
    return _analysis(
        "leakage", "Could the result leak from the scored rows into training? Each check.",
        h.each(lambda d: _dicts(d.dry.get("leakage"))),
        {"kind": "table", "group": "status"}, "no dry run checked the plan for leakage",
        table="dry run", basis=["protocol.dry_run.leakage"],
    )  # fmt: skip


def _counted_missing(h: Held) -> tuple[list[dict[str, Any]], int | None]:
    """The latest count of missing values the design's own code made, if any: on the rows that
    code read (the development rows of the pinned data), never the sealed ones."""
    for r in reversed(h.rows):
        if r["kind"] != "design.compute":
            continue
        core = _core(r)
        out = core.get("output")
        if isinstance(out, dict) and isinstance(out.get("missing"), dict) and out.get("rows"):
            n = out["rows"]
            scope = f"the {n:,} rows the design's code read (run {core.get('id')})"
            return [{"column": c, "missing": k, "share": k / n, "rows": n, "scope": scope,
                     "source": "design code"}
                    for c, k in sorted(out["missing"].items(), key=lambda x: -x[1])
                    if isinstance(k, int | float)], n  # fmt: skip
    return [], None


def _missing(h: Held) -> dict[str, Any]:
    planned = h.each(
        lambda d: [{**r, "source": "plan"} for r in _dicts(_dict(d.p.get("missing")).get("rows"))]
    )
    counted, n = _counted_missing(h)
    rows = planned or [{"design": h.only(), **r} for r in counted]
    return _analysis(
        "missing", "How much is missing, why, and what is done about it?", rows,
        {"kind": "bar", "x": "column", "y": "share"},
        "not counted: the plan holds no count of missing values, and the design's code counted "
        "none", table="plan" if planned else "design code", part="development rows",
        basis=["protocol.missing" if planned else "design.compute output"], rows_counted=n,
        primary=h.per(lambda d: _dict(d.p.get("missing")).get("primary")),
        primary_text=h.per(lambda d: _dict(d.p.get("missing")).get("primary_text")),
        sensitivity=h.per(lambda d: _dict(d.p.get("missing")).get("sensitivity")),
        mechanism=h.per(lambda d: _dict(d.p.get("missing")).get("mechanism")),
        notes=[] if planned or not counted else [
            f"The plan holds no count: these are the counts on {counted[0]['scope']}."],
    )  # fmt: skip


def _critique(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        drafts = _dict(d.view.get("drafts"))
        return [{**i, "standard": str(i.get("ref") or "").split(" ")[0] or None,
                 "draft_answer": _dict(drafts.get(i.get("id"))).get("text"),
                 "fixed": i.get("verdict") == "fix" and i.get("resolution") == "fixed"}
                for i in d.items]  # fmt: skip

    return _analysis(
        "critique", "What did the review raise, and how was each point answered?", h.each(read),
        {"kind": "table", "group": "verdict"}, "the plan was not reviewed",
        basis=["protocol.critique.items", "the drafted answers"],
        reviewer=h.per(lambda d: d.critique.get("model")),
        independent=h.per(lambda d: d.critique.get("independent")),
    )  # fmt: skip


def _step_reviews(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        out = []
        for step, r in _dict(d.view.get("reviews")).items():
            out += [{"step": step, "kind": "proposal", "field": x.get("field"),
                     "value": x.get("value"), "text": x.get("why")}
                    for x in _dicts(_dict(r).get("proposals"))]  # fmt: skip
            out += [
                {"step": step, "kind": "objection", "text": n} for n in _dict(r).get("notes") or []
            ]
        return out

    return _analysis(
        "step_reviews", "What did the reviewing agents say at each step?", h.each(read),
        {"kind": "table", "group": "step"}, "no agent reviewed a step", table="study record",
    )  # fmt: skip


def _planned_outputs(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        return [*({"kind": "figure", **f} for f in _dicts(d.p.get("figures"))),
                *({"kind": "table", **t, "rows": ", ".join(map(str, t.get("rows") or []))}
                  for t in _dicts(d.p.get("tables")))]  # fmt: skip

    return _analysis(
        "planned_outputs", "Which figures and tables does the plan promise?", h.each(read),
        {"kind": "table", "group": "kind"}, NO_PLAN,
        basis=["protocol.figures", "protocol.tables"],
    )  # fmt: skip


def _state_of(item: dict[str, Any]) -> str:
    verdict, resolution = item.get("verdict"), item.get("resolution")
    if verdict == "pass":
        return "met"
    if resolution == "fixed":
        return "met after a fix"
    if resolution == "answered":
        return "answered with evidence the reviewer accepted"
    if resolution == "limit" or verdict == "limit":
        return "not met: kept as a limit"
    if verdict == "not_applicable":
        return "not applicable"
    return "not met"


def _compliance(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        return [{"standard": str(i.get("ref") or "other").split(" ")[0], "item": i.get("ref"),
                 "text": i.get("text"), "verdict": i.get("verdict"), "state": _state_of(i)}
                for i in d.items]  # fmt: skip

    rows = h.each(read)
    named = " ".join(r["standard"] for r in rows)
    return _analysis(
        "compliance", "Which items of each reporting standard does the plan meet, and which "
        "not?", rows, {"kind": "bar", "x": "standard", "count": "state", "color": "state"},
        "the plan was not checked against a standard", basis=["protocol.critique.items"],
        notes=[f"{s} is not among the standards the review checked: none of its items is "
               "known to be met." for s in ("TRIPOD+AI",) if s.split("+")[0] not in named],
    )  # fmt: skip


def _looks(h: Held) -> dict[str, Any]:
    rows = []
    for r in h.rows:
        if r["kind"] == "design.look":
            core = _core(r)
            rows.append({"design": _dict(r.get("payload")).get("design_id") or h.only(),
                         "source": "record", "at": r.get("created_at"),
                         "columns": ", ".join(map(str, core.get("columns") or [])),
                         "rows_read": core.get("rows_read"), "comparisons": core.get("comparisons"),
                         "seal": core.get("seal")})  # fmt: skip
    for d in h.designs:
        for text in _dict(d.p.get("strategy")).get("looks") or []:
            rows.append({"design": d.title, "source": "plan", "text": text})
    return _analysis(
        "looks", "When did the design read the data, which columns, on how many rows; and which "
        "looks does the plan account for?", rows,
        {"kind": "timeline", "x": "at", "y": "rows_read"}, "the design read no rows itself",
        table="study record", basis=["design.look records", "protocol.strategy.looks"],
    )  # fmt: skip


def _requests(h: Held) -> dict[str, Any]:
    by: dict[str, dict[str, Any]] = {}
    for r in h.rows:
        p = _dict(r.get("payload"))
        key = p.get("request_id")
        if r["kind"] == "design.request" and key:
            by[key] = {"design": p.get("design_id") or h.only(), "id": key, "to": p.get("to"),
                       "what": p.get("what"), "asked_at": r.get("created_at"), "state": "open",
                       "answer": None}  # fmt: skip
        elif r["kind"] == "design.request_limited" and key:
            row = by.setdefault(key, {"design": h.only(), "id": key})
            row.update(
                state="kept as a limit", answer=p.get("summary"), answered_at=r.get("created_at")
            )
    return _analysis(
        "requests", "What did the design ask of the data or question stages, and what came of "
        "it?", list(by.values()), {"kind": "table", "group": "state"},
        "the design asked nothing upstream", table="study record",
    )  # fmt: skip


def _decision_history(h: Held) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for d in h.designs:
        before: dict[str, Any] = {}
        for r in d.own:
            if r["kind"] != "design.decided":
                continue
            now = _dict(_dict(r.get("payload")).get("decisions"))
            actor = _dict(r.get("actor"))
            for k in sorted(set(now) | set(before)):
                if now.get(k) != before.get(k):
                    rows.append({"design": d.title, "seq": r["seq"], "at": r.get("created_at"),
                                 "by": actor.get("label") or actor.get("kind"), "field": k,
                                 "was": before.get(k), "now": now.get(k)})  # fmt: skip
            before = now
    return _analysis(
        "decision_history", "How did each decision change, when and by whom?", rows,
        {"kind": "timeline", "x": "seq", "y": "field"}, "no decision was recorded",
        table="study record",
    )  # fmt: skip


def _input_gaps(h: Held) -> dict[str, Any]:
    return _analysis(
        "input_gaps", "What did the question leave open for the design?",
        h.each(lambda d: _dicts(d.q.get("input_gaps"))),
        {"kind": "table", "group": "level"}, "the question left nothing open",
        basis=["question.input_gaps"],
    )  # fmt: skip


def _versions(h: Held) -> dict[str, Any]:
    return _analysis(
        "versions", "Each version of the plan: draft, submitted, locked, with its hash.",
        h.each(lambda d: _dicts(d.view.get("versions"))),
        {"kind": "timeline", "x": "created_at", "y": "status"}, "no version was made",
        table="study record",
    )  # fmt: skip


def differences(a: Any, b: Any, path: str = "") -> list[dict[str, Any]]:
    """Every field two plans differ in, at any depth, over the whole Protocol: a dict field by
    field, a list item by item."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [
            x
            for k in sorted(set(a) | set(b), key=str)
            for x in differences(a.get(k), b.get(k), f"{path}.{k}" if path else str(k))
        ]
    if isinstance(a, list) and isinstance(b, list):
        return [
            x
            for i in range(max(len(a), len(b)))
            for x in differences(
                a[i] if i < len(a) else None, b[i] if i < len(b) else None, f"{path}[{i}]"
            )
        ]
    return [] if a == b else [{"field": path, "a": a, "b": b}]


def _plans_of(d: One) -> list[tuple[Any, str, dict[str, Any] | None]]:
    """Each version of the design with the plan it holds, or None."""
    out = []
    for r in d.own:
        if r["kind"] in ("object.draft", "object.proposed", "object.committed"):
            plan = _dict(_dict(r.get("payload")).get("data")).get("protocol")
            out.append((r.get("version"), r["kind"].split(".", 1)[1], plan if plan else None))
    return out


def _versions_compared(h: Held) -> dict[str, Any]:
    rows, said = [], []
    for d in h.designs:
        plans = _plans_of(d)
        held = [x for x in plans if x[2]]
        empty = [f"v{v}" for v, _, p in plans if not p]
        now = None if d.locked else d.p or None
        pairs = list(zip(held, held[1:], strict=False))
        if now is not None and held:
            pairs.append((held[-1], (None, "draft now", now)))
        found = 0
        for (va, ka, pa), (vb, kb, pb) in pairs:
            for x in differences(pa, pb):
                found += 1
                rows.append({"design": d.title, "from": f"v{va} ({ka})",
                             "to": f"v{vb} ({kb})" if vb else kb, **x})  # fmt: skip
        if not found:
            names = " and ".join(f"v{v} ({k})" for v, k, _ in held) or "no version"
            said.append(h.named(d, (f"{names} are identical" if len(held) > 1 else
                                    f"{names} is the only version that holds a plan")
                                + (f"; {', '.join(empty)} hold{'s' if len(empty) == 1 else ''} no"
                                   " protocol" if empty else "")))  # fmt: skip
    return _analysis(
        "versions_compared", "What changed from one version of each plan to the next, field by "
        "field over the whole Protocol?", rows, {"kind": "table", "group": "field"},
        "; ".join(said) or "no version holds a plan", table="study record",
        basis=["object.proposed and object.committed records"], said=said,
    )  # fmt: skip


def _designs_compared(h: Held) -> dict[str, Any]:
    m = h.main
    rows = [{"design_a": m.title, "design_b": d.title, **x}
            for d in h.designs if m is not None and d is not m and d.p and m.p
            for x in differences(m.p, d.p)]  # fmt: skip
    return _analysis(
        "designs_compared", "How do the designs of this Workspace differ, field by field over "
        "the whole Protocol?", rows, {"kind": "table", "group": "field"},
        "one design only" if len(h.designs) < 2 else "the designs hold the same plan",
    )  # fmt: skip


def _plan_state(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        v = d.view
        out = [{"kind": "problem", "code": p.get("code"), "text": p.get("message"),
                "field": p.get("field")} for p in _dicts(v.get("problems"))]  # fmt: skip
        out += [
            {
                "kind": "blocks submission",
                "code": p.get("code"),
                "text": p.get("message"),
                "field": p.get("field"),
            }
            for p in _dicts(v.get("submit_blockers"))
        ]
        out += [{"kind": "step", "code": s.get("step"), "text": s.get("state"),
                 "field": ", ".join(map(str, s.get("held_by") or [])) or None}
                for s in _dicts(v.get("steps"))]  # fmt: skip
        out += [{"kind": "suggestion", "code": s.get("by"), "text": s.get("why"),
                 "field": s.get("field"), "value": s.get("value")}
                for s in _dicts(v.get("suggestions"))]  # fmt: skip
        out += [
            {
                "kind": "fix checked",
                "code": k,
                "text": json.dumps(c, ensure_ascii=False) if not isinstance(c, str) else c,
            }
            for k, c in _dict(v.get("fix_checks")).items()
        ]
        return out

    return _analysis(
        "plan_state", "Where each design stands: its steps, what blocks it, what was suggested "
        "and which fixes the reviewer checked.", h.each(read), {"kind": "table", "group": "kind"},
        "no design has a state to show", table="design",
    )  # fmt: skip


def _flat(prefix: str, value: Any) -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        return [x for k, v in value.items() for x in _flat(f"{prefix}.{k}" if prefix else k, v)]
    if isinstance(value, list) and value and all(isinstance(x, dict) for x in value):
        return [(prefix, json.dumps(value, ensure_ascii=False))]
    return [(prefix, ", ".join(map(str, value)) if isinstance(value, list) else value)]


def _plan_facts(h: Held) -> dict[str, Any]:
    def read(d: One) -> list[dict[str, Any]]:
        p, dry = d.p, d.dry
        parts = {
            "estimand": d.est,
            "estimator": p.get("estimator"),
            "precision": p.get("precision"),
            "analysis": {k: v for k, v in _dict(p.get("analysis")).items() if k != "rule"},
            "execution": p.get("execution"),
            "subgroups": p.get("subgroups"),
            "diagnosis": {k: v for k, v in d.diag.items() if k not in ("curve", "band")},
            "dry_run": {k: dry.get(k) for k in ("status", "rows", "environment", "problems",
                                                "splits_total", "estimate_seconds",
                                                "budget_seconds", "over_budget",
                                                "scorer_verified", "attempt")
                        if k in dry},
            "family": d.view.get("family"),
        }  # fmt: skip
        return [
            {"part": part, "field": f, "value": v}
            for part, value in parts.items()
            if value
            for f, v in _flat("", value)
        ]

    return _analysis(
        "plan_facts", "Everything else the plan fixes: estimand, estimator, precision, tests, "
        "execution, subgroups, the diagnosis's inputs and the dry run's environment and budget.",
        h.each(read), {"kind": "table", "group": "part"}, NO_PLAN,
    )  # fmt: skip


# ---- what the question asked, and what the design holds --------------------------------------


def _plain(x: Any) -> str:
    text = re.sub(r"[\s_]+", " ", str(x)).strip().lower().rstrip(".")
    return WORDS.get(text, text)


def _numbers(text: Any) -> list[float]:
    """The decimal numbers a sentence states, read with a dot or a comma."""
    found = re.findall(r"(?<![\w.,])[-+]?\d+(?:[.,]\d+)?", str(text or ""))
    return [float(x.replace(",", ".")) for x in found]


def _as_number(x: Any) -> float | None:
    if isinstance(x, int | float) and not isinstance(x, bool):
        return float(x)
    found = _numbers(x)
    return found[0] if len(found) == 1 else None


def _hypothesis_asked(d: One) -> dict[str, Any]:
    return _dict(d.asked.get("hypothesis"))


def _sesoi_asked(d: One) -> tuple[Any, str | None]:
    given = _dict(_hypothesis_asked(d).get("sesoi"))
    if given.get("value") is not None:
        return given["value"], "the question's handoff"
    s = d.hyp.get("sesoi_suggestion")
    if isinstance(s, dict) and s.get("value") is not None:
        return s["value"], "the question's suggestion"
    if isinstance(s, int | float):
        return s, "the question's suggestion"
    for field in ("prediction", "falsification", "statement"):
        found = [x for x in _numbers(d.hyp.get(field)) if 0 < abs(x) < 1]
        if len(set(found)) == 1:
            return found[0], f"the number the question's {field} states"
    return None, None


def _rows_asked(d: One) -> str | None:
    return _hypothesis_asked(d).get("confirm_on") or d.hyp.get("confirm_on")


def _asks_unseen(d: One) -> bool:
    rows = str(_rows_asked(d) or "").lower()
    return any(w in rows for w in UNSEEN)


def question_and_design(d: One) -> list[dict[str, Any]]:
    """What the question asked and what the design holds, line by line. Code judges what it can
    (a column, a number, a level, the rows); two texts that differ are ``unclear``, both quoted,
    for a person to read: a paraphrase in another language is no change of meaning."""
    est, dec, v = d.est, d.decisions, _dict(d.p.get("validation"))
    outcome = _dict(d.hyp.get("outcome"))
    asked = _hypothesis_asked(d)
    purpose = _dict(d.asked.get("purpose"))
    sesoi, sesoi_from = _sesoi_asked(d)
    rivals = [*(d.q.get("rivals") or []), *(d.hyp.get("rivals") or [])]
    known, sealed = _sealed(d)
    rows_held = ("sealed rows" if v.get("sealed") else "development rows") + (
        f" ({sealed:,} sealed rows untouched)" if known and sealed and not v.get("sealed")
        else "")  # fmt: skip
    lines: list[tuple[str, Any, Any, str]] = [
        ("claim kind", d.hyp.get("question_type") or d.q.get("question_type"), est.get("claim"),
         "code"),
        ("level", d.q.get("max_claim") or d.hyp.get("claim"), d.p.get("level"), "code"),
        ("outcome", outcome.get("column"), dec.get("outcome"), "code"),
        ("metric", _dict(asked.get("sesoi")).get("metric") or d.hyp.get("summary_measure"),
         dec.get("primary_metric"), "text"),
        ("smallest difference that matters", sesoi, dec.get("sesoi"), "number"),
        ("direction", d.hyp.get("direction"), est.get("direction"), "code"),
        ("rows the answer is read on", _rows_asked(d), rows_held, "rows"),
        ("population", _dict(d.hyp.get("population")).get("text"), est.get("population"), "text"),
        ("contrast", _dict(d.hyp.get("contrast")).get("text"), est.get("contrast"), "text"),
        ("prediction", d.hyp.get("prediction"), est.get("prediction"), "text"),
        ("falsification", d.hyp.get("falsification") or asked.get("refuted_if"),
         est.get("falsification"), "text"),
        ("answered when", d.hyp.get("answered_when"),
         _dict(_dict(d.p.get("analysis")).get("rule")).get("text"), "text"),
        ("action if the answer is A", purpose.get("if_a"), None, "carried"),
        ("action if the answer is B", purpose.get("if_b"), None, "carried"),
        ("rivals", len(rivals) or None,
         len([f for f in _dicts(d.p.get("forks")) if f.get("source") == "rival"]) or None,
         "number"),
        ("confounders", ", ".join(map(str, d.hyp.get("confounders") or [])) or None,
         ", ".join(map(str, d.p.get("adjust_for") or [])) or None, "text"),
    ]  # fmt: skip
    out = []
    for field, question, held, how in lines:
        empty_q, empty_d = question in (None, "", []), held in (None, "", [])
        if empty_q and empty_d:
            state = "not given"
        elif how == "carried" and not empty_q:
            state = "not carried"
        elif empty_q:
            state = "added"
        elif empty_d:
            state = "dropped"
        elif how == "number":
            a, b = _as_number(question), _as_number(held)
            state = ("unclear" if a is None or b is None
                     else "kept" if math.isclose(a, b) else "changed")  # fmt: skip
        elif how == "rows":
            state = "kept" if _asks_unseen(d) == bool(v.get("sealed")) else "changed"
        elif _plain(question) == _plain(held):
            state = "kept"
        elif how == "code":
            state = "changed"
        else:
            state = "unclear"
        out.append({"design": d.title, "hypothesis": d.hyp.get("id"), "field": field,
                    "question": question,
                    "design_holds": held, "state": state,
                    "how_judged": "a person reads both" if how == "text" and state == "unclear"
                    else "by code",
                    "source": sesoi_from if field.startswith("smallest") else None})  # fmt: skip
    return out


def _question_and_design(h: Held) -> dict[str, Any]:
    return _analysis(
        "question_and_design", "What the question asked and what the design holds, line by "
        "line: kept, changed, dropped, added, or unclear (for a person to read).",
        [r for d in h.designs for r in question_and_design(d)],
        {"kind": "table", "group": "state"}, "no design was made from a question",
        table="question handoff and plan",
    )  # fmt: skip


def _expected_rows(h: Held) -> list[dict[str, Any]]:
    """One row per result Execution measured of each design (each comparison, fork and part),
    ordered; a design nothing measured has one row that says why."""
    out = []
    for d in h.designs:
        expected = {"design": d.title, "method": d.diag.get("method"),
                    "expected_se": d.diag.get("se"),
                    "expected_power": d.diag.get("power_at_sesoi"),
                    "expected_detectable": d.diag.get("detectable")}  # fmt: skip
        if h.withheld:
            out.append({**expected, "result": None, "state": f"withheld: {WITHHELD}"})
            continue
        measured = [m for m in d.measured or [] if not m.get("failed")]
        for m in measured:
            se = m.get("measured_se", m.get("se"))
            ratio = None if not expected["expected_se"] or not isinstance(se, int | float) \
                else se / expected["expected_se"]  # fmt: skip
            out.append({**expected, "result": m.get("result"), "measured_se": se,
                        "se_ratio": ratio,
                        # the power under the test used; the normal one only when it is unknown
                        "measured_power": next(
                            (m[k] for k in ("measured_power_t", "measured_power", "power")
                             if m.get(k) is not None), None),
                        "read_from": m.get("read_from"),
                        "measured_estimate": m.get("measured_estimate", m.get("estimate")),
                        "state": "measured"})  # fmt: skip
        for f in d.failed_targets:
            out.append(
                {
                    **expected,
                    "result": f.get("target"),
                    "state": f"could not be read: {f.get('failed')}",
                }
            )
        if not measured and not d.failed_targets:
            out.append(
                {**expected, "result": None, "state": "not measured yet; Execution measures it"}
            )
    return sorted(out, key=lambda r: (r["design"], str(r.get("result") or "")))


def _expected_and_measured(h: Held) -> dict[str, Any]:
    return _analysis(
        "expected_and_measured", "Was the study as sensitive as the plan expected? One row per "
        "result Execution measured.", _expected_rows(h),
        {"kind": "compare", "pairs": [["expected_se", "measured_se"],
                                      ["expected_power", "measured_power"]]},
        NO_PLAN, table="plan and Execution",
        basis=["protocol.diagnosis", "Execution's sensitivity analysis"],
    )  # fmt: skip


ANALYSES: dict[str, Callable[[Held], dict[str, Any]]] = {
    "power_curve": _power_curve, "detectable_effect": _detectable,
    "expected_and_measured": _expected_and_measured, "rehearsal": _rehearsal,
    "split_map": _split_map,
    "choices": _choices, "ruled_out": _ruled_out,
    "variables": _simple("variables", "Which columns go in, in what role, measured when, and "
                         "on whose word?", "variables", NO_PLAN, {"kind": "table", "group": "use"}),
    "matrix": _matrix, "readings": _readings,
    "if_then": _simple("if_then", "What could go wrong in the run, and what is done then?",
                       "if_then", NO_PLAN),
    "forks": _simple("forks", "Which other reasonable analyses run beside the main one, and what "
                     "does each rule out?", "forks", "no other analysis is planned",
                     {"kind": "table", "group": "kept"}),
    "rivals": _rivals, "leakage": _leakage, "missing": _missing,
    "critique": _critique, "step_reviews": _step_reviews, "planned_outputs": _planned_outputs,
    "compliance": _compliance, "looks": _looks, "requests": _requests,
    "decision_history": _decision_history, "input_gaps": _input_gaps, "versions": _versions,
    "versions_compared": _versions_compared, "designs_compared": _designs_compared,
    "question_and_design": _question_and_design, "plan_state": _plan_state,
    "plan_facts": _plan_facts,
}  # fmt: skip
#: the analyses whose failure could hide a point of importance 5
ANALYSES_MAY_WARN = {"expected_and_measured", "question_and_design", "split_map", "leakage",
                     "missing", "critique", "power_curve"}  # fmt: skip


def _made(h: Held) -> list[dict[str, Any]]:
    """Every analysis; one that cannot be made stands empty, with why, and is named in
    ``failed``."""
    out = []
    for key, make in ANALYSES.items():
        before = len(h.failed)
        made = guard.call(f"the analysis {key}", lambda make=make: make(h), None, h.failed)
        if made is None:
            h.failed[before]["may_warn"] = key in ANALYSES_MAY_WARN
        out.append(made if made is not None else guard.analysis(
            key, "This analysis could not be made.", h.failed[before]["error"]))  # fmt: skip
    return out


# ---- the takeaways -----------------------------------------------------------------------------


def _who_set(d: One, field: str) -> str | None:
    found = next((c for c in _dicts(d.p.get("choices")) if c.get("field") == field), None)
    return None if found is None else f"set by {found.get('set_by')}: {found.get('why')}"


def _t_plan(h: Held, d: One, say, n) -> None:
    if not d.p:
        held = [str(x) for x in d.view.get("limits") or []]
        text = "The design has no plan yet: nothing can run." + (
            f" {_list(held, 5, ' ')}" if held else ""
        )
        say(5, "warning", "summary", "estimand", text, basis=[n("plan", text, "the plan")])


def _t_estimand(h: Held, d: One, say, n) -> None:
    p, est = d.p, d.est
    if est:
        text = (f"What the design estimates: {est.get('summary') or est.get('measure')}. "
                f"Contrast: {est.get('contrast')}. On: {est.get('population')}")  # fmt: skip
        say(4, "finding", "estimand", "estimand", text,
            why=f"Unit: {est.get('unit')}; outcome: {est.get('outcome')}; claim: "
            f"{est.get('claim')}.",
            basis=[_basis("plan_facts", "value", design=d.title, part="estimand", field=f)
                   for f in ("summary", "measure", "contrast", "population") if est.get(f)],
            columns=[est.get("outcome")] if est.get("outcome") else None,
            decided=_who_set(d, "population"), figure=_shown("split_map"))  # fmt: skip
    ceiling = _dict(p.get("ceiling"))
    if ceiling:
        why = _list(ceiling.get("reasons") or [], 5) or None
        say(4, "finding", "estimand", "estimand",
            f"The strongest claim this design allows is {ceiling.get('level')}.", why=why,
            decided=_who_set(d, "level"),
            basis=[_basis("question_and_design", "design_holds", design=d.title, field="level")],
            figure=_shown("question_and_design", field="level"))  # fmt: skip
    v = _dict(p.get("validation"))
    if d.q.get("looked") == "after" or _hypothesis_asked(d).get("look") == "after":
        say(
            4,
            "warning",
            "estimand",
            "estimand",
            "The hypothesis was stated after looking at the exploration rows: only the rows kept "
            "aside, which nobody had read, can confirm it."
            if v.get("sealed")
            else "The hypothesis was stated after looking at the data: this plan can explore it, "
            "not confirm it on the same rows.",
            figure=_shown("question_and_design"),
        )
    known, sealed = _sealed(d)
    used = _used(d)
    if _asks_unseen(d) and not v.get("sealed"):
        text = (f"The question asked for its answer on rows nobody has seen ('{_rows_asked(d)}'), "
                f"but this design scores only {_count(used, 'development row')}"
                + (f" and leaves the {_count(sealed, 'sealed row')} untouched" if sealed else "")
                + ": its answer is not the answer to the question as asked.")  # fmt: skip
        say(5, "warning", "estimand", "estimand", text,
            why="Either a second, confirmatory plan opens the sealed rows once, or the question "
            "is restated for the development rows; the person who asked decides.",
            basis=[_basis("question_and_design", design=d.title,
                          field="rows the answer is read on"),
                   n(f"{d.id}:development rows", used, "development rows the plan scores"),
                   n(f"{d.id}:sealed rows", sealed, "sealed rows of the data")],
            figure=_shown("split_map"))  # fmt: skip
    elif known and sealed and not v.get("sealed"):
        say(
            4,
            "finding",
            "method",
            "analysis",
            f"{_count(sealed, 'sealed row')} stay untouched: this design scores only the "
            "development rows, so its claim stays at exploration.",
            why="A confirmation needs a second plan that opens the sealed rows once.",
            basis=[_basis("split_map", "rows", design=d.title, part="sealed rows")],
            figure=_shown("split_map"),
        )
    gaps = _dicts(d.q.get("input_gaps"))
    if gaps:
        say(
            3,
            "open",
            "estimand",
            "estimand",
            f"The question left {_count(len(gaps), 'input')} for the design to settle: "
            + _list([_INPUTS.get(str(g.get("field")), g.get("field")) for g in gaps], 10)
            + ".",
            basis=[
                n(f"{d.id}:input gaps", len(gaps), "inputs the question left open"),
                _basis("input_gaps", "field", design=d.title),
            ],
            figure=_shown("input_gaps"),
        )
    lines = question_and_design(d)
    for state, imp in (("changed", 3), ("dropped", 3), ("not carried", 3), ("unclear", 2)):
        found = [r for r in lines if r["state"] == state]
        if found:
            say(imp, "finding" if state != "unclear" else "noted", "estimand", "estimand",
                f"{_count(len(found), 'thing')} the question asked "
                f"{'is' if len(found) == 1 else 'are'} {state} in the design: "
                + _list([r["field"] for r in found], 10) + ".",
                why=None if state != "unclear" else
                "Code cannot judge two texts: both are quoted for a person to read.",
                basis=[n(f"{d.id}:question lines {state}", len(found),
                         f"lines of the question {state} in the design")],
                figure=_shown("question_and_design", state=state))  # fmt: skip


def _cells_of_power(d: One, n) -> list[dict[str, Any]]:
    diag = d.diag
    return [
        n(f"{d.id}:{k}", diag.get(k), k)
        for k in ("power_at_sesoi", "power_at_sesoi_low", "se", "detectable", "inflation")
        if diag.get(k) is not None
    ] + [
        n(f"{d.id}:sesoi", d.sesoi, "smallest difference"),
        n(f"{d.id}:target power", d.target, "target power"),
    ]


def _measured_clause(h: Held, d: One, n) -> tuple[str, list[dict[str, Any]], float | None]:
    rows = [r for r in _expected_rows(h) if r["design"] == d.title and r["state"] == "measured"]
    if not rows:
        return "", [], None
    parts, cells, worst = [], [], None
    for i, r in enumerate(rows):
        ratio = r["se_ratio"]
        worst = ratio if worst is None or (ratio or 0) > worst else worst
        name = str(r["result"]).removeprefix(f"{d.id}/")
        cells.append(n(f"{d.id}:measured:{i}:result", name, "the result measured"))
        parts.append(
            f"{name}: standard error {_num(r['measured_se'])}"
            + (f" ({ratio:.0f} times the plan's)" if ratio else "")
            + f", power {_pct(r['measured_power'])}"
        )
        cells += [
            n(f"{d.id}:measured:{i}:{k}", r[k], k)
            for k in ("measured_se", "se_ratio", "measured_power")
            if r[k] is not None
        ]
    return " Execution measured " + "; ".join(parts) + ".", cells, worst


def _t_power(h: Held, d: One, say, n) -> None:
    diag, sesoi, method = d.diag, d.sesoi, d.diag.get("method")
    if not diag:
        return
    cells = _cells_of_power(d, n)
    measured, measured_cells, worst = _measured_clause(h, d, n)
    if method == "twin_folds":
        if diag.get("se") is None:
            text = ("The power of this design is not estimated: it reads its result on the "
                    "development rows, whose noise is not known before that result. An "
                    "inconclusive result means 'not detected with these data', never 'no "
                    "difference'.")  # fmt: skip
        else:
            text = (
                f"The plan states power {_pct(diag.get('power_at_sesoi'))} to find "
                f"{_num(sesoi)}, but that number was read from a rehearsal with the outcome "
                f"shuffled (standard error {_num(diag.get('se'))}): such folds differ far "
                "less than real ones, so the design's power is in fact not estimated."
            )
        say(5, "warning", "power", "decision", text + measured,
            why="Read an inconclusive result as 'not detected with these data', never as 'no "
            "difference'.", basis=cells + measured_cells,
            figure=_shown("expected_and_measured" if measured else "power_curve"))  # fmt: skip
        return
    if method in ("analytic", "simulated", "sealed_rehearsal"):
        power, adequate = diag.get("power_at_sesoi"), diag.get("adequate")
        low = diag.get("power_at_sesoi_low")
        if sesoi is None or adequate is None or not isinstance(power, int | float):
            finds = diag.get("detectable")
            known = (
                ""
                if finds is None
                else (
                    f" The smallest effect it finds {_pct(d.target)} of the time is {_num(finds)}."
                )
            )
            say(
                4,
                "open",
                "power",
                "decision",
                (
                    "Power not assessed: no smallest difference that matters is set, so nothing "
                    "says what the design must be able to find."
                    if sesoi is None
                    else "Power not assessed: the diagnosis does not say whether the design "
                    "reaches its target."
                )
                + known
                + measured,
                basis=cells + measured_cells,
                figure=_shown("power_curve"),
            )
            return
        band = f" ({_pct(low)} if the sealed rows are noisier)" if low is not None else ""
        say(4 if adequate else 5, "finding" if adequate else "warning", "power", "decision",
            f"Power to find {_num(sesoi)}: {_pct(power)}{band}, against a target of "
            f"{_pct(d.target)}: the design is {'adequate' if adequate else 'not adequate'}; "
            f"the smallest effect it finds {_pct(d.target)} of the time is "
            f"{_num(diag.get('detectable'))}." + measured,
            why=None if adequate else "A null result would say little: the study may miss an "
            "effect that matters.", basis=cells + measured_cells,
            figure=_shown("power_curve"))  # fmt: skip
        if worst is not None and worst > 2:
            say(
                5,
                "warning",
                "power",
                "decision",
                "The real spread was far larger than the plan expected: the power above held "
                "only on paper." + measured,
                basis=cells + measured_cells,
                figure=_shown("expected_and_measured"),
            )
        return
    if method == "pending":
        text = "The power step has not run: " + (diag.get("note") or "run the dry run.")
        say(
            5,
            "warning",
            "power",
            "decision",
            text,
            basis=[n(f"{d.id}:power note", text)],
            figure=_shown("power_curve"),
        )
        return
    text = diag.get("note") or "No power to check."
    say(2, "noted", "power", "decision", text, basis=[n(f"{d.id}:power note", text)])


def _t_rule(h: Held, d: One, say, n) -> None:
    rule = _dict(_dict(d.p.get("analysis")).get("rule"))
    if rule.get("text"):
        say(
            4,
            "finding",
            "decision",
            "decision",
            "The rule, written before any result: " + rule["text"],
            decided=_who_set(d, "sesoi"),
            basis=[n(f"{d.id}:rule", rule["text"], "the rule")],
            figure=_shown("readings"),
        )


def _t_lock(h: Held, d: One, say, n) -> None:
    if not d.locked:
        held = [b.get("message") for b in _dicts(d.view.get("submit_blockers"))]
        text = f"The design is {d.status}, not locked: Execution runs only a locked plan." + (
            f" Still open: {_list(held, 3)}." if held else ""
        )
        say(
            5,
            "warning",
            "next",
            "lock",
            text,
            basis=[n(f"{d.id}:not locked", text, "what keeps it unlocked")],
            figure=_shown("versions"),
        )
    stale = _dict(d.view.get("stale"))
    for what in ("question", "data"):
        if stale.get(what):
            say(
                5,
                "warning",
                "limits",
                "lock",
                f"The {what} the design was made on has changed since: the plan may not fit it.",
            )
    if d.p.get("deviations"):
        k = len(d.p["deviations"])
        say(
            3,
            "open",
            "limits",
            "lock",
            f"{_count(k, 'deviation')} from the plan after it was locked.",
            basis=[n(f"{d.id}:deviations", k, "deviations")],
            figure=_shown("plan_facts"),
        )


def _t_missing(h: Held, d: One, say, n) -> None:
    missing = _dict(d.p.get("missing"))
    if missing.get("primary") != "pending":
        return
    counted, rows = _counted_missing(h)
    worst = [r for r in counted if r["share"] > 0]
    text = ("How missing values are handled is still pending"
            + (" in the locked plan" if d.locked else "") + ": "
            + str(missing.get("primary_text") or "")
            + (f" The design's own code counted, on {_count(rows, 'row')}: "
               + _list([f"{r['column']} {r['missing']:,} ({r['share']:.0%})" for r in worst], 5)
               + "." if worst else ""))  # fmt: skip
    say(5 if d.locked else 3, "warning" if d.locked else "open", "robustness", "robustness", text,
        columns=[r["column"] for r in worst],
        basis=[n(f"{d.id}:missing text", missing.get("primary_text"), "the plan's words"),
               *([n("missing rows counted", rows, "rows the design's code read")] if rows else []),
               *(_basis("missing", column=r["column"]) for r in worst)],
        figure=_shown("missing"))  # fmt: skip


def _t_dry(h: Held, d: One, say, n) -> None:
    leakage = _dicts(d.dry.get("leakage"))
    leaks = Counter(str(x.get("status")) for x in leakage)
    for x in leakage:
        if x.get("status") in ("fail", "warn"):
            item = next((i for i in d.items if i.get("ref") == f"Leakage {x.get('code')}"), {})
            text = (f"Leakage check {x.get('code')} ({x['status']}): {x.get('text')} "
                    f"{x.get('detail')}")  # fmt: skip
            say(5 if x["status"] == "fail" else 3, "warning" if x["status"] == "fail" else "open",
                "review", "dry_run", text,
                decided=None if not item.get("resolution") else
                f"answered: {item['resolution']} ({item.get('reason') or ''})".strip(),
                basis=[_basis("leakage", design=d.title, code=x.get("code"))],
                figure=_shown("leakage", code=x.get("code")))  # fmt: skip
    if d.dry:
        failed = [c.get("id") for c in _dicts(d.dry.get("configs")) if not c.get("ok")]
        rows = d.dry.get("rows")
        say(5 if failed or d.dry.get("status") != "passed" else 2,
            "warning" if failed or d.dry.get("status") != "passed" else "noted", "method",
            "dry_run",
            f"The rehearsal {d.dry.get('status')} on {_count(rows, 'row')} with the outcome "
            f"shuffled; {sum(leaks.values())} leakage checks: "
            + ", ".join(f"{k} {s}" for s, k in leaks.most_common()) + "."
            + (f" Failed: {', '.join(map(str, failed))}." if failed else ""),
            basis=[n(f"{d.id}:rehearsal rows", rows, "rows of the rehearsal"),
                   n(f"{d.id}:leakage checks", sum(leaks.values()), "leakage checks"),
                   *(n(f"{d.id}:leakage {s}", k, f"leakage checks {s}") for s, k in leaks.items())],
            figure=_shown("rehearsal"))  # fmt: skip


def _t_critique(h: Held, d: One, say, n) -> None:
    items = d.items
    blocking = [i for i in items if i.get("blocking") and not i.get("resolution")]
    if blocking:
        texts = [str(i.get("text") or i.get("id")) for i in blocking]
        say(5, "warning", "review", "dry_run",
            f"{_count(len(blocking), 'blocking point')} of the review still open: "
            + _list(texts, 3), challenge=texts[0],
            basis=[n(f"{d.id}:blocking", len(blocking), "blocking points open"),
                   *(n(f"{d.id}:blocking:{k}", t) for k, t in enumerate(texts))],
            figure=_shown("critique"))  # fmt: skip
    asked_fix = [i for i in items if i.get("verdict") == "fix"]
    if asked_fix:
        fixed = [i for i in asked_fix if i.get("resolution") == "fixed"]
        limited = [i for i in asked_fix if i.get("resolution") == "limit"]
        answered = [i for i in asked_fix if i.get("resolution") == "answered"]
        rest = len(asked_fix) - len(fixed) - len(limited) - len(answered)
        quoted = [str(i.get("text") or i.get("id")) for i in limited or asked_fix]
        say(4 if not fixed and limited else 3, "warning" if not fixed else "open", "review",
            "dry_run",
            f"The review asked for {_count(len(asked_fix), 'fix', 'fixes')}: "
            + (f"{len(fixed)} fixed, " if fixed else "none was fixed, ")
            + (f"{len(answered)} answered with evidence the reviewer accepted, "
               if answered else "")
            + f"{len(limited)} kept as limits instead"
            + (f", {rest} not answered" if rest else "") + ": " + _list(quoted, 3),
            challenge=quoted[0],
            basis=[n(f"{d.id}:fixes asked", len(asked_fix), "fixes the review asked"),
                   n(f"{d.id}:fixes made", len(fixed), "fixes made"),
                   n(f"{d.id}:fixes answered", len(answered), "fixes answered with evidence"),
                   n(f"{d.id}:fixes kept as limits", len(limited), "fixes kept as limits"),
                   n(f"{d.id}:fixes not answered", rest, "fixes not answered"),
                   *(n(f"{d.id}:fix:{k}", t) for k, t in enumerate(quoted))],
            figure=_shown("critique", verdict="fix"))  # fmt: skip
    if items:
        verdicts = Counter(str(i.get("verdict")) for i in items)
        say(2, "noted", "review", "dry_run",
            f"The review checked {_count(len(items), 'point')}: "
            + ", ".join(f"{k} {v}" for v, k in verdicts.most_common()) + ".",
            why=None if d.critique.get("independent") else "The reviewer was not independent.",
            basis=[n(f"{d.id}:review points", len(items), "review points"),
                   *(n(f"{d.id}:verdict {v}", k, f"points judged {v}")
                     for v, k in verdicts.items())],
            figure=_shown("compliance"))  # fmt: skip


def _t_robust(h: Held, d: One, say, n) -> None:
    rows = _rival_rows(d)
    tested = [r for r in rows if r.get("tested")]
    if d.p and not tested:
        where = sorted({r["named_in"].split(" (")[0] for r in rows})
        text = ("No rival explanation is named: nothing in the plan tells the effect apart from "
                "another cause of the same result." if not rows else
                f"{_count(len(rows), 'rival explanation')} raised (in {', '.join(where)}), none "
                "tested: nothing in the plan tells the effect apart from another cause of the "
                "same result.")  # fmt: skip
        say(
            3,
            "open",
            "robustness",
            "robustness",
            text,
            basis=[n(f"{d.id}:rivals raised", len(rows), "rival explanations raised")],
            figure=_shown("rivals"),
        )
    dropped = [f for f in _dicts(d.p.get("forks")) if not f.get("kept")]
    if dropped:
        quoted = [f"{f.get('name')} ({f.get('reason_off')})" for f in dropped]
        say(3, "did_not_hold", "robustness", "robustness",
            f"{_count(len(dropped), 'other analysis', 'other analyses')} set aside: "
            + _list(quoted, 3) + ".",
            basis=[n(f"{d.id}:forks set aside", len(dropped), "other analyses set aside"),
                   *(n(f"{d.id}:fork:{k}", t) for k, t in enumerate(quoted))],
            figure=_shown("ruled_out"))  # fmt: skip


def _t_choices(h: Held, d: One, say, n) -> None:
    who = Counter(str(c.get("set_by")) for c in _dicts(d.p.get("choices")))
    if who:
        say(2, "noted", "method", "analysis",
            f"Of {_count(sum(who.values()), 'choice')}: "
            + ", ".join(f"{k} set by {s}" for s, k in who.most_common()) + ".",
            basis=[n(f"{d.id}:choices", sum(who.values()), "choices"),
                   *(n(f"{d.id}:choices by {s}", k, f"choices set by {s}")
                     for s, k in who.items())],
            figure=_shown("choices"))  # fmt: skip


#: the groups of takeaways, and whether a failure of one could hide a point of importance 5
GROUPS: tuple[tuple[Callable, bool], ...] = (
    (_t_plan, True), (_t_estimand, True), (_t_power, True), (_t_rule, False), (_t_lock, True),
    (_t_missing, True), (_t_dry, True), (_t_critique, True), (_t_robust, False),
    (_t_choices, False),
)  # fmt: skip


def _takeaways(h: Held) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    n = h.n
    for d in h.designs:

        def say(importance: int, kind: str, section: str, phase: str, text: str, *,
                d: One = d, **more: Any) -> None:  # fmt: skip
            unlisted = [
                n(f"{d.id}:{c['what']}", c["count"], "items not listed") for c in _MORE.get() or []
            ]
            _MORE.set([])
            if unlisted:
                more["basis"] = [*(more.get("basis") or []), *unlisted]
            out.append(_takeaway(importance, kind, section, phase, h.named(d, text), ids=[d.id],
                                 **more))  # fmt: skip

        for group, may_warn in GROUPS:
            if not d.p and group is not _t_plan:
                continue
            _MORE.set([])
            before = len(h.failed)
            guard.call(f"the takeaways on {group.__name__.removeprefix('_t_')} of {d.title}",
                       lambda group=group, say=say, d=d: group(h, d, say, n), None,
                       h.failed)  # fmt: skip
            if len(h.failed) > before:
                h.failed[-1]["may_warn"] = may_warn
    if not h.designs:
        out.append(_takeaway(5, "warning", "summary", "estimand", "No design is made yet."))
    if h.designs and not h.handed:
        out.append(_takeaway(3, "open", "next", "lock", "Nothing is handed off to Execution yet."))
    if h.withheld:
        out.append(
            _takeaway(
                2, "noted", "limits", "lock", WITHHELD, figure=_shown("expected_and_measured")
            )
        )
    if h.designs and h.report is None:
        out.append(
            _takeaway(
                2,
                "open",
                "summary",
                "lock",
                "The assistant has not written the report over these results yet.",
            )
        )
    return out


def _failures(h: Held) -> list[dict[str, Any]]:
    """Each part that failed, as a point: at importance 5 when it could hide one."""
    out = []
    for f in h.failed:
        top = bool(f.get("may_warn"))
        out.append(_takeaway(
            5 if top else 3, "warning" if top else "open", "limits", "lock",
            f"{f['what'][0].upper()}{f['what'][1:]} could not be read: {f['error']}; what it "
            "would have said is unknown.",
            why="It may hide a warning that would break a conclusion: do not rely on the rest "
            "until it reads again." if top else "What rests on it shows empty.",
            basis=[h.n(f"failed:{f['what']}", f["error"], "a part that failed")],
        ))  # fmt: skip
    return out


# ---- the documents a person files --------------------------------------------------------------


def _preregistration(d: One | None) -> str:
    if d is None or not d.p:
        return "# Preregistration\n\nNo plan is made yet.\n"
    p, est, a = d.p, d.est, _dict(d.p.get("analysis"))
    v, miss = _dict(p.get("validation")), _dict(p.get("missing"))
    lock = _lock_hash(d)
    out = [f"# Preregistration: {d.title}", "",
           f"Status: {d.status}" + (f"; lock hash {lock}" if lock else " (not locked)"), "",
           "## Hypothesis", "", str(d.hyp.get("statement") or d.q.get("text") or ""), "",
           f"Prediction: {est.get('prediction') or d.hyp.get('prediction')}",
           f"Falsified if: {est.get('falsification') or d.hyp.get('falsification')}", "",
           "## Estimand", "",
           *(f"- {k}: {est.get(k)}" for k in ("claim", "population", "unit", "exposure",
                                              "contrast", "outcome", "measure", "summary")),
           "", "## Data and sampling", "",
           f"- Rows: {d.data.get('rows')}; sealed rows: {d.data.get('sealed_rows', 'unknown')}; "
           f"used by this plan: {'yes' if v.get('sealed') else 'no'}",
           f"- Split: {_dict(p.get('strategy')).get('split') or v.get('scheme')}",
           f"- Features: {', '.join(map(str, p.get('features') or []))}", "",
           "## Analysis plan", "",
           f"- Primary metric: {a.get('primary_metric')}; secondary: "
           f"{', '.join(map(str, a.get('secondary_metrics') or []))}",
           f"- Test: {a.get('test')}; multiplicity: {a.get('multiplicity')}; comparisons: "
           f"{a.get('comparisons')}",
           f"- Smallest difference that matters: {d.sesoi}",
           f"- Rule: {_dict(a.get('rule')).get('text')}", "",
           "## Inference criteria", "",
           *(f"- {r.get('when')}: {r.get('conclusion')}" for r in _dicts(p.get("readings"))),
           "", "## Power", "", _method_note(d), "",
           "## Missing data", "", f"{miss.get('primary')}: {miss.get('primary_text')}", "",
           "## Other analyses", "",
           *(f"- {f.get('name')}: {f.get('change')}" + ("" if f.get("kept") else
                                                       f" (set aside: {f.get('reason_off')})")
             for f in _dicts(p.get("forks"))),
           "", "## Limits", "", *(f"- {x}" for x in d.view.get("limits") or [])]  # fmt: skip
    return "\n".join(map(str, out)) + "\n"


def _methods(d: One | None) -> str:
    if d is None or not d.p:
        return "No plan is made yet.\n"
    p, est, a = d.p, d.est, _dict(d.p.get("analysis"))
    v, e = _dict(p.get("validation")), _dict(p.get("estimator"))
    models = ", ".join(f"{c.get('model')} ({c.get('role')})" for c in _dicts(p.get("matrix")))
    forks = [str(f.get("name")) for f in _dicts(p.get("forks")) if f.get("kept")]

    def clause(x: Any) -> str:
        text = str(x or "").strip().rstrip(".")
        return text[:1].lower() + text[1:]

    text = (
        f"We estimated {clause(est.get('summary') or est.get('measure'))} ({est.get('claim')} "
        f"claim, {p.get('level')} level) for {clause(est.get('contrast'))}, on "
        f"{clause(est.get('population'))}. "
        f"The models compared were {models}. The data were split by "
        f"{_dict(p.get('strategy')).get('split') or v.get('scheme')}; every step that learns "
        f"from data ({', '.join(map(str, v.get('learned_in_fold') or [])) or 'none'}) was fitted "
        f"on the training part of each fold only. {e.get('interval') or ''} "
        f"({e.get('source') or ''}). The primary metric was {a.get('primary_metric')}, with "
        f"{', '.join(map(str, a.get('secondary_metrics') or [])) or 'no other metric'} as "
        f"secondary metrics. The rule, fixed before any result, read: "
        f"{_dict(a.get('rule')).get('text')} "
        + (f"Sensitivity analyses: {', '.join(forks)}. " if forks else "")
        + f"{_method_note(d)} "
        + ("The plan was locked before any result was read." if d.locked
           else "The plan was not locked when this was written.")
    )  # fmt: skip
    return re.sub(r"\s+", " ", text).strip() + "\n"


def _manifest(d: One | None) -> list[dict[str, Any]] | dict[str, str]:
    if d is None or not d.p:
        return {"not_made": "no plan yet"}
    try:
        from logos_design.export import manifest
        from logos_design.model import Protocol

        return manifest(Protocol.model_validate(d.p))
    except Exception as error:  # noqa: BLE001 - an older plan still has its other files
        return {"not_made": f"{type(error).__name__}: {error}"}


# ---- the whole ----------------------------------------------------------------------------------


def _top(takeaways: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every point of importance 5, then those of 4, to five; never a 5 left out."""
    warnings = [t for t in takeaways if t["importance"] == 5]
    findings = [t for t in takeaways if t["importance"] == 4][: max(0, 5 - len(warnings))]
    chosen = [*warnings, *findings]
    return [*chosen, *(t for t in takeaways if t not in chosen)][: max(5, len(warnings))]


def _lock_hash(d: One | None) -> str | None:
    if d is None:
        return None
    return next((_dict(v).get("hash") for v in reversed(d.view.get("versions") or [])
                 if _dict(v).get("hash")), None)  # fmt: skip


def _what_it_is(d: One | None) -> str:
    if d is None:
        return "No design is made yet"
    if d.est:
        return (f"A plan to estimate "
                f"{d.est.get('measure') or d.decisions.get('primary_metric')}: "
                f"{d.est.get('contrast')}")  # fmt: skip
    return f"A design of: {d.q.get('text')}"


def _headline(d: One) -> dict[str, Any]:
    return {"design_id": d.id, "title": d.title, "status": d.status, "locked": d.locked,
            "question": d.q.get("text"), "estimand": d.est or None,
            "level": d.p.get("level"), "metric": d.decisions.get("primary_metric"),
            "sesoi": d.sesoi, "power_method": d.diag.get("method"),
            "lock_hash": _lock_hash(d), "family": d.view.get("family")}  # fmt: skip


def _journey(h: Held) -> list[dict[str, Any]]:
    """Each stay in a phase, with what the Workspace received there (its pinned inputs) and what
    it passed on (the handoff to Execution)."""
    out = timeline.journey(h.visits)
    for stay, visit in zip(out, h.visits, strict=True):
        stay["received"] = [e.get("text") for e in visit["ran"] if e["kind"] == "pinned"]
        stay["passed_on"] = [e.get("text") for e in visit["ran"] if e["kind"] == "handed"]
    return out


def overview(h: Held) -> dict[str, Any]:
    analyses = _made(h)
    takeaways = _takeaways(h)
    m = h.main

    def safe(what: str, make: Callable[[], Any], fallback: Any) -> Any:
        before = len(h.failed)
        made = guard.call(what, make, fallback, h.failed)
        if len(h.failed) > before:
            h.failed[-1]["may_warn"] = False
        return made

    work = {
        "designs": len(h.designs),
        "locked": sum(d.locked for d in h.designs),
        "decisions": sum(r["kind"] == "design.decided" for r in h.rows),
        "looks": sum(r["kind"] == "design.look" for r in h.rows),
        "runs_of_code": sum(r["kind"] == "design.compute" for r in h.rows),
        "review_points": sum(len(d.items) for d in h.designs),
        "requests": sum(r["kind"] == "design.request" for r in h.rows),
    }
    blockers = [] if m is None else [b.get("message") for b in
                                     _dicts(m.view.get("submit_blockers"))]  # fmt: skip
    made = {
        "headline": {
            **safe("the headline", lambda: {} if m is None else _headline(m), {}),
            "work": work,
            "designs": safe(
                "the headlines of the designs", lambda: [_headline(d) for d in h.designs], []
            ),
        },
        "journey": safe("the journey", lambda: _journey(h), []),
        "analyses": analyses,
        "comparisons": {
            "question_and_design": safe(
                "the comparison of question and design",
                lambda: [r for d in h.designs for r in question_and_design(d)],
                [],
            ),
            "expected_and_measured": safe("expected and measured", lambda: _expected_rows(h), []),
            "designs": safe(
                "the comparison of designs",
                lambda: [
                    {
                        "design": d.title,
                        "status": d.status,
                        "level": d.p.get("level"),
                        "metric": d.decisions.get("primary_metric"),
                        "sesoi": d.sesoi,
                        "power_method": d.diag.get("method"),
                        "power_at_sesoi": d.diag.get("power_at_sesoi"),
                        "detectable": d.diag.get("detectable"),
                    }
                    for d in h.designs
                ],
                [],
            ),
        },  # fmt: skip
        "use": {
            "level": "execution" if h.handed else "locked" if m is not None and m.locked else None,
            "levels": [
                {
                    "level": "locked",
                    "reached": m is not None and m.locked,
                    "missing": []
                    if m is not None and m.locked
                    else [x for x in blockers if x] or ["the design is not locked"],
                },
                {
                    "level": "execution",
                    "reached": bool(h.handed),
                    "missing": [] if h.handed else ["the locked design is not handed off"],
                },
            ],
            "limits": [] if m is None else list(m.view.get("limits") or []),
            "handed": [
                {k: _dict(x).get(k) for k in ("id", "version", "family_key")} for x in h.handed
            ],
        },  # fmt: skip
        "next": safe(
            "what comes next",
            lambda: {
                "for_execution": [
                    {"design": d.title, "figure": f.get("id"), "title": f.get("title")}
                    for d in h.designs
                    for f in _dicts(d.p.get("figures"))
                ],
                "runs": [
                    {"design": d.title, "config": c.get("id")}
                    for d in h.designs
                    for c in _dicts(d.p.get("matrix"))
                ],
                "forks": [
                    {"design": d.title, "fork": f.get("id")}
                    for d in h.designs
                    for f in _dicts(d.p.get("forks"))
                    if f.get("kept")
                ],
            },
            {},
        ),  # fmt: skip
        "documents": {
            "preregistration": safe("the preregistration", lambda: _preregistration(m), None),
            "methods": safe("the Methods paragraph", lambda: _methods(m), None),
            "manifest": safe("the manifest", lambda: _manifest(m), None),
        },
        "report": h.report,
        "take_away": listed(),
        **({"withheld": WITHHELD} if h.withheld else {}),
    }

    def first_screen(top: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "what_it_is": _what_it_is(m),
            "about": None if m is None else m.q.get("text"),
            "what_was_done": f"{_count(work['designs'], 'design')} ({work['locked']} locked); "
            f"{_count(work['decisions'], 'decision')} recorded, "
            f"{_count(work['runs_of_code'], 'run')} of code, {_count(work['looks'], 'look')} at "
            f"the data; {_count(work['review_points'], 'review point')}; "
            f"{_count(work['requests'], 'request')} upstream",
            "most_important": [{k: t.get(k) for k in ("text", "why", "importance", "figure")}
                               for t in top],
            "more_takeaways": len(takeaways) - len(top),
            "usable_for": made["use"]["level"],
            "what_stops_the_next_level": next(
                (x["missing"] for x in made["use"]["levels"] if not x["reached"]), []),
            "what_next": ["Run the locked plan in Execution"] if m is not None and m.locked
            else ["Lock the plan"] if m is not None
            else ["Make a design from the question handed"],
            "designs": [{"design": d.title, "status": d.status, "what_it_is": _what_it_is(d),
                         "usable_for": "locked" if d.locked else None,
                         "most_important": [t["text"] for t in takeaways
                                            if d.id in t.get("ids", [])][:3]}
                        for d in h.designs],
        }  # fmt: skip

    takeaways = sorted(takeaways + _failures(h), key=lambda t: -t["importance"])
    top = _top(takeaways)
    first = safe("the first screen", lambda: first_screen(top), None)
    if first is None:
        # the first screen failed: told as a point of its own, then read again with it
        takeaways = sorted(takeaways + _failures(h)[-1:], key=lambda t: -t["importance"])
        first = {"most_important": [{k: t.get(k) for k in ("text", "importance")}
                                    for t in _top(takeaways)]}  # fmt: skip
    return {
        "first_screen": first,
        **made,
        "takeaways": takeaways,
        "analyses": [*analyses, h.n.analysis()],
        "failed": [
            {"what": f["what"], "error": f["error"], "may_hide_a_warning": bool(f.get("may_warn"))}
            for f in h.failed
        ],
    }


def _each(key: str) -> Callable[[Held], Any]:
    """A part of the plan: the main design's when there is one design, else every design's."""

    def read(h: Held) -> Any:
        if len(h.designs) <= 1:
            return None if h.main is None else _value(h.main, key)
        found = [{"design": d.title, "data": _value(d, key)} for d in h.designs]
        return [x for x in found if x["data"] not in (None, [], {})]

    return read


def _value(d: One, key: str) -> Any:
    if key == "question":
        return d.q
    if key in (
        "reviews",
        "versions",
        "limits",
        "problems",
        "steps",
        "suggestions",
        "fix_checks",
        "family",
    ):
        return d.view.get(key)
    return d.p.get(key)


#: phase -> the parts it gathered; each is ``(key, read)``
PARTS: dict[str, tuple[tuple[str, Any], ...]] = {
    "estimand": tuple((k, _each(k)) for k in ("question", "estimand", "ceiling", "variables")),
    "analysis": tuple((k, _each(k)) for k in ("validation", "strategy", "matrix", "estimator",
                                              "choices")),
    "decision": tuple((k, _each(k)) for k in ("analysis", "readings", "diagnosis", "margins",
                                              "precision")),
    "robustness": tuple((k, _each(k)) for k in ("forks", "if_then", "subgroups", "missing",
                                                "figures", "tables")),
    "dry_run": tuple((k, _each(k)) for k in ("dry_run", "critique", "reviews", "problems",
                                             "steps", "suggestions", "fix_checks")),
    "lock": (
        *((k, _each(k)) for k in ("statement", "versions", "limits", "family", "execution")),
        ("handed", lambda h: h.handed),
        ("effort", lambda h: h.effort),
    ),
}  # fmt: skip


def phases_of(h: Held) -> dict[str, Any]:
    done = timeline.by_phase(h.visits)
    out = {}
    for phase, parts in PARTS.items():
        found = []
        for key, read in parts:
            data = guard.call(f"the part {key} of {phase}", lambda read=read: read(h),
                              {"not_made": "see failed"}, h.failed)  # fmt: skip
            found.append((key, data))
        out[phase] = {
            "ran": done.get(phase, []),
            "parts": [{"key": k, "section": phase, "data": d} for k, d in found
                      if d not in (None, [], {})],
        }  # fmt: skip
    return out


def results(
    views: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    handed: list[dict[str, Any]],
    asked: dict[str, Any] | None = None,
    measured: list[dict[str, Any]] | None = None,
    withheld: bool = False,
    unread: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``{phases, overview}`` of the design Workspace: ``views`` each design as the platform shows
    it, ``rows`` the Study Record in order, ``handed`` what was handed on to Execution, ``asked``
    what the question handed on for each design (``{design_id: {hypothesis, purpose}}``) and
    ``measured`` what Execution measured (its ``sensitivity`` rows; one ``{target, failed}`` for
    each linked Execution that could not be read), None when no Execution is linked.
    ``withheld``: for the design's agent, which never reads a result (no peeking). ``unread``: the
    reads that failed before this, each ``{what, error}``."""
    h = Held(views, rows, handed, asked, None if withheld else measured, withheld, unread)
    phases = phases_of(h)  # first: a part that fails is told among the takeaways
    made = overview(h)
    made["failed"] = [
        {"what": f["what"], "error": f["error"], "may_hide_a_warning": bool(f.get("may_warn"))}
        for f in h.failed
    ]
    return {"phases": phases, "overview": made}
