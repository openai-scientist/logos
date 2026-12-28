"""What an Execution Workspace carried out, and what it adds up to: the results kept of it.

The same shape as every Workspace's results (``workspace.results``): each phase with what it ran
and the parts it gathered, and an overview led by its takeaways, with every analysis as rows ready
to draw. Read from the contents of the research package as they stand (``logos_execution.contents``)
and from the Study Record: every run's frozen result and what its figures are drawn from (``shown``:
the scores of every metric on every fold, the curves, the rows), whether the plan promised a
figure of it or not. Nothing here is written.

Code computes every number. A takeaway names the analysis that shows it (``figure``), the cells
its numbers come from (``basis``: ``{analysis, where, field}``) and its ``importance``, from 5 (it
would break a conclusion) to 1 (a note). An analysis with nothing to show says why: it does not
apply to this kind of study, or it was not computed. An analysis that fails to be made says so in
its notes and a takeaway; it never takes the rest down."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from functools import partial
from typing import Any

from logos_execution.answer import ONE_FOLD, OPPOSITE
from logos_execution.forks import SAME_MODELS
from logos_execution.sensitivity import Sensitivity
from logos_execution.words import Scale, verdict
from scipy import stats

from management.workspace import guard, report, result_files, timeline

IMPORTANCE = {
    5: "would break a conclusion if missed",
    4: "answers what the study set out to settle",
    3: "changed the study, or is still open",
    2: "good to know before using the result",
    1: "a note",
}
#: the sections of the Execution Workspace's report, in reading order
SECTIONS = {
    "summary": "the whole in a few sentences, for someone who reads nothing else",
    "answer": "what the study answers for each hypothesis, and at which level of evidence",
    "results": "each estimate with its interval, against the size that matters, fold by fold",
    "robustness": "what the planned alternatives changed, and what was explored beside the plan",
    "review": "what the independent reviewer found, and what was done about it",
    "limits": "what the result cannot claim: rows not used, power, deviations, what is missing",
    "next": "what would settle what is still open",
}
#: what a spreadsheet or CSV file does to a cell (``result_files.cell``)
CELLS = (
    f"; a text longer than {result_files.LONGEST:,} characters is cut and ends with "
    f'"{result_files.CUT.strip()}"; a text starting with =, +, - or @ starts with \' so that '
    "no spreadsheet runs it as a formula; a list or an object is written as JSON"
)
FILES: dict[str, tuple[str, str]] = {
    "report.md": ("text/markdown", "the report to read or print, with every takeaway and table"),
    "analyses.xlsx": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "every analysis, one sheet each, ready to draw" + CELLS,
    ),
    "contents.json": ("application/json", "the contents of the research package, as data"),
    "results.csv": ("text/csv", "each result with its interval, rule, level and p-values" + CELLS),
    "folds.csv": ("text/csv", "the difference on each test fold, main analysis and forks" + CELLS),
    "scores_by_fold.csv": ("text/csv", "every metric of every model on every fold" + CELLS),
    "reviews.csv": ("text/csv", "each point of the independent review and what took it up" + CELLS),
    "timeline.csv": ("text/csv", "what happened in each phase, and who did it" + CELLS),
    "results.json": ("application/json", "everything above, for a program to read"),
    "research-package.zip": (
        "application/zip",
        "the assembled research package: code, plans, RO-Crate, verify.py, SHA256SUMS",
    ),
    "package.zip": ("application/zip", "all the files above but the research package, hashed"),
}
#: the phases of the Execution Workspace, before any is entered
FIRST = "receive"
#: the levels of evidence, the weakest first
LEVELS = ("not_usable", "exploration", "confirmation")
NO_LEVEL = "level not set"
#: what a fork that cannot be compared with the main analysis is
NOT_TESTABLE = "not testable"
#: a fork whose change gave the very same models: it checks nothing
NO_DIFFERENCE = "not testable: the change made no difference"
#: the analyses not derived from what a run scored: the rows it read, the plan, the work, the
#: review and the assistant's own analyses beside the plan (one that read the runs' predictions
#: was recorded as seeing the results when it ran). Showing them is not seeing a result.
NOT_FROM_RESULTS = frozenset({
    "flow", "characteristics", "describe", "groups", "balance", "sealed", "coverage",
    "promises", "deviations", "not_computed", "reporting", "limitations", "explorations",
    "exploration_results", "exploration_tables", "reviews",
})  # fmt: skip
PLURAL = {"holds": "hold", "does not hold": "do not hold"}
#: the direction of each metric: +1 higher is better, -1 lower is better, or the ideal value
HIGHER = {"average_precision", "roc_auc", "accuracy", "balanced_accuracy", "f1", "r2",
          "precision", "recall", "c_index", "auc"}  # fmt: skip
LOWER = {"brier", "log_loss", "rmse", "mae", "mse", "mape"}
IDEAL = {"calibration_slope": 1.0, "calibration_intercept": 0.0}
#: why rows leave the analysis, by step of the flow
DROPPED = {
    "other_part": "kept aside: the other part of the rows (sealed or development)",
    "outside_groups": "in neither of the groups compared",
    "exposure_missing": "the amount asked about is missing",
    "outcome_missing": "the outcome is missing",
    "group_missing": "the column that names the group is blank",
    "held_equal_missing": "a column held equal is blank",
    "weight_missing": "no weight above zero",
}
#: each curve the sandbox draws, by the analysis key: the field of ``shown.curves`` it reads
CURVES = {"pr_curve": "pr", "roc_curve": "roc", "calibration": "calibration",
          "decision_curve": "thresholds", "residuals": "residuals", "forecast": "origins",
          "clusters": "sizes"}  # fmt: skip


def listed() -> list[dict[str, Any]]:
    return [{"name": n, "media_type": m, "what": w, "holds_rows": False}
            for n, (m, w) in FILES.items()]  # fmt: skip


def _analysis(key: str, question: str, rows: list[dict[str, Any]], draw: dict[str, Any],
              empty: str, **more: Any) -> dict[str, Any]:  # fmt: skip
    made = {"key": key, "question": question, "rows": rows, "draw": draw, "n": len(rows),
            "part": None, "table": None, "hidden": None, "skipped": [], "notes": [],
            "empty": None if rows else empty}  # fmt: skip
    made |= more
    if made["part"] is None:
        parts = sorted({str(r["part"]) for r in rows if r.get("part")})
        made["part"] = ", ".join(parts) or None
    return made


def _takeaway(importance: int, kind: str, phase: str, section: str, text: str,
              **more: Any) -> dict[str, Any]:  # fmt: skip
    kept = {k: v for k, v in more.items() if v not in (None, [], {}, "")}
    return {"importance": importance, "because": IMPORTANCE[importance], "kind": kind,
            "section": section, "phase": phase, "text": text, **kept}  # fmt: skip


def _shown(key: str, **where: Any) -> dict[str, Any]:
    return {"analysis": key, **({"where": where} if where else {})}


def _basis(key: str, field: str | None = None, **where: Any) -> dict[str, Any]:
    return {"analysis": key, "where": where, **({"field": field} if field else {})}


def _count(n: int, name: str, names: str | None = None) -> str:
    return f"{n:,} {name if n == 1 else names or name + 's'}"


def _num(x: Any, digits: int = 4) -> str:
    if x is None:
        return "none"
    try:
        return f"{float(x):.{digits}f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(x)


def _listed(texts: list[str], shown: int = 3, sep: str = "; ") -> str:
    """Some texts in full, and how many more there are."""
    texts = [str(t) for t in texts]
    more = len(texts) - shown
    return sep.join(texts[:shown]) + (f"{sep}and {more} more" if more > 0 else "")


def _level(level: str | None) -> str:
    return NO_LEVEL if level in (None, NO_LEVEL) else f"level: {level}"


def weakest(levels: list[str | None]) -> str:
    """The weakest level of evidence among ``levels``; a result with none sets none."""
    if not levels or any(x is None for x in levels):
        return NO_LEVEL
    return min(levels, key=lambda x: LEVELS.index(x) if x in LEVELS else -1)  # type: ignore[arg-type]


def timeline_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The record as the shared timeline reads it: a phase entered or summed up is written as an
    ``execution.phase`` line of the phase engine, and each ``execution.*`` event is work done."""
    out = []
    for row in rows:
        kind, p = row["kind"], row.get("payload") or {}
        if kind == "execution.phase":
            try:
                entry = json.loads(p.get("core") or "{}").get("object") or {}
            except ValueError:
                entry = {}
            made = str(entry.get("id") or "")
            if made.startswith("phaseentered-"):
                out.append({**row, "kind": "phase.entered", "payload": {
                    "plan": "execution", "phase": entry.get("phase"),
                    "reason": entry.get("reason")}})  # fmt: skip
            elif made.startswith("phasesummary-"):
                out.append({**row, "kind": "phase.summary", "payload": {
                    "plan": "execution", "text": entry.get("text"),
                    "open": entry.get("open") or []}})  # fmt: skip
            continue
        if kind.startswith("execution."):
            out.append({**row, "kind": "object.committed", "object_kind": kind,
                        "payload": {"summary": p.get("summary"), "data": {
                            "id": row.get("object_id") or p.get("job_id") or p.get("member"),
                            "by": p.get("model")}}})  # fmt: skip
            continue
        out.append(row)
    return out


def runs_of(rows: list[dict[str, Any]], family: dict[str, Any] | None) -> dict[tuple, dict]:
    """Every run that froze a result, by (design, part, fork): the last of each, as the record
    holds it, with what its figures are drawn from (``shown``)."""
    out: dict[tuple, dict] = {}
    for row in sorted(rows, key=lambda r: r["seq"]):
        p = row.get("payload") or {}
        if row["kind"] != "execution.run_done" or "result" not in p:
            continue
        if family is not None and (p.get("family") or {}) != family:
            continue
        out[(p.get("design"), p.get("part"), p.get("fork"))] = p
    return out


class Held:
    """The contents and the runs, read once: nothing below reads them again."""

    def __init__(
        self, found: dict[str, Any] | None, rows: list[dict[str, Any]],
        extra: dict[str, Any] | None = None,
    ) -> None:  # fmt: skip
        self.found = found or {}
        self.handed = found is not None
        self.extra = extra or {}
        c = self.found
        self.designs: list[dict[str, Any]] = c.get("designs") or []
        self.results: list[dict[str, Any]] = c.get("results") or []
        self.answers: list[dict[str, Any]] = c.get("answers") or []
        self.figures: list[dict[str, Any]] = c.get("figures") or []
        self.tables: list[dict[str, Any]] = c.get("tables") or []
        self.coverage: list[dict[str, Any]] = (c.get("coverage") or {}).get("runs") or []
        self.reviews: list[dict[str, Any]] = c.get("reviews") or []
        self.explored: dict[str, Any] = c.get("explorations") or {}
        self.deviations: list[dict[str, Any]] = c.get("deviations") or []
        self.promises: list[dict[str, Any]] = c.get("promises") or []
        self.limitations: list[dict[str, Any]] = c.get("limitations") or []
        self.data: dict[str, Any] = c.get("data") or {}
        self.question: dict[str, Any] = c.get("question") or {}
        family = (c.get("trace") or {}).get("family")
        self.runs = runs_of(rows, family) if self.handed else {}
        self.visits, not_listed = timeline.visits(timeline_rows(rows), "execution", FIRST)
        self.effort = timeline.effort(rows, not_listed)
        reports = [r["payload"].get("data") for r in rows
                   if r.get("object_kind") == report.kind_of("execution")]  # fmt: skip
        self.report = reports[-1] if reports else None
        self.by_design = {d.get("design"): d for d in self.designs}
        self.failed: list[dict[str, Any]] = []

    def kind_of_study(self) -> str:
        types = sorted({str(d.get("question_type")) for d in self.designs
                        if d.get("question_type")})  # fmt: skip
        outcome = self.data.get("outcome_kind")
        return f"{'/'.join(types) or 'this'} study" + (f" with a {outcome} outcome"
                                                       if outcome else "")  # fmt: skip

    def name_of(self, member: str | None, design: str | None = None) -> str:
        """A hypothesis by its statement: the question its design locked."""
        d = self.by_design.get(design) if design else None
        d = d or next((x for x in self.designs if x.get("member") == member), None)
        return str((d or {}).get("question") or member or "the hypothesis")

    def rule(self, design: str | None) -> dict[str, Any]:
        return (self.by_design.get(design) or {}).get("rule") or {}

    def said(self, design: str | None, x: float | None) -> str:
        """A number of a design's result in the unit the report gives it."""
        return "none" if x is None else self.scale(design).exact(x)

    def scale(self, design: str | None) -> Scale:
        return Scale(self.by_design.get(design) or {}, self.data)

    def main_runs(self) -> list[tuple[tuple, dict]]:
        return [(k, v) for k, v in self.runs.items() if k[2] is None]

    def roles(self, design: str | None) -> dict[str, str]:
        return {c.get("id"): c.get("role") for c in
                (self.by_design.get(design) or {}).get("configs") or []}  # fmt: skip


# ---- the analyses ------------------------------------------------------------------------------


def _rows_of(h: Held, key: str, kind: str = "figures") -> list[dict[str, Any]]:
    return [{"design": x["design"], "figure" if kind == "figures" else "table": x["id"], **r}
            for x in getattr(h, kind) if x.get("key") == key and x.get("state") == "delivered"
            for r in x.get("rows") or []]  # fmt: skip


def _none_yet(h: Held, absent: str = "its runs keep no such rows") -> str:
    if not h.handed:
        return "no locked design was handed on yet"
    if not h.runs:
        return "no run finished yet"
    return f"not applicable to a {h.kind_of_study()}: {absent}"


def _answers(h: Held) -> dict[str, Any]:
    rows = [{"hypothesis": h.name_of(a.get("member"), a.get("design")), "member": a.get("member"),
             "design": a.get("design"), "answer": a.get("answer"),
             "in_words": verdict(a),
             "level": a.get("level") or NO_LEVEL, "part": a.get("part"),
             "size_that_matters": a.get("size_that_matters"),
             "causes": a.get("causes") or [], "conditions": a.get("conditions") or [],
             "reasons": a.get("reasons") or [], "results": a.get("results") or [],
             "why_no_result": a.get("why_no_result"), "round_two": a.get("round_two"),
             "round_two_approved": a.get("round_two_approved")} for a in h.answers]  # fmt: skip
    return _analysis(
        "answers", "What does the study answer for each hypothesis, at which level?", rows,
        {"kind": "table"}, "no locked design was handed on yet" if not h.handed
        else "the results are not read yet: no answer before the reading",
    )  # fmt: skip


def _margin(h: Held, design: str | None) -> tuple[float | None, int]:
    """The size that matters, and the better side: +1 higher is better, -1 lower is."""
    rule = h.rule(design)
    return rule.get("smallest_difference"), 1 if rule.get("higher_is_better", True) else -1


def _effect(h: Held) -> dict[str, Any]:
    rows = []
    for r in h.results:
        sesoi, side = _margin(h, r.get("design"))
        low, high = r.get("low"), r.get("high")
        both = low is not None and high is not None
        margin = None if sesoi is None else side * sesoi
        rows.append({
            "result": r.get("key"), "hypothesis": h.name_of(r.get("member"), r.get("design")),
            "design": r.get("design"), "part": r.get("part"), "metric": r.get("metric"),
            "compared": r.get("compared"), "reference": r.get("reference"),
            "estimate": r.get("estimate"), "low": low, "high": high,
            "interval_level": 1 - r.get("alpha", 0.05) if both else None,
            "in_words": h.scale(r.get("design")).result(r, sesoi)
            if both and r.get("estimate") is not None else None,
            "size_that_matters": sesoi, "better_side": "higher" if side > 0 else "lower",
            "margin_on_the_better_side": margin,
            "conclusion": r.get("conclusion"), "rule_says": r.get("rule_says"),
            "plan_says": r.get("plan_says"), "level": r.get("level") or NO_LEVEL,
            "level_reasons": r.get("level_reasons") or [],
            "interval_holds_zero": low <= 0 <= high if both else None,
            "interval_holds_the_margin": low <= margin <= high
            if both and margin is not None else None,
            "interval_within_both_margins": -sesoi <= low and high <= sesoi
            if both and sesoi is not None else None,
            "fragile": r.get("fragile") or [], "why_no_conclusion": r.get("why_no_conclusion"),
        })  # fmt: skip
    return _analysis(
        "effect", "How large is each difference, how sure, against the size that matters?", rows,
        {"kind": "interval", "x": "estimate", "low": "low", "high": "high", "y": "result",
         "references": [{"axis": "x", "value": 0, "kind": "zero"},
                        {"axis": "x", "field": "margin_on_the_better_side",
                         "kind": "smallest_difference"}],
         "beside": "folds"},
        "no locked design was handed on yet" if not h.handed else "no result was read yet",
    )  # fmt: skip


def _fold_values(h: Held) -> list[dict[str, Any]]:
    """The difference on each test fold of every result of every run, main and forks, read from
    the frozen result itself: whatever the plan promised to draw."""
    rows = []
    for (design, part, fork), run in h.runs.items():
        for item in (run.get("result") or {}).get("items") or []:
            ev = item.get("evidence") or {}
            values = [v for v in ev.get("values") or [] if v is not None]
            whole = sum(abs(v) for v in values) or None
            est = ev.get("estimate")
            for i, v in enumerate(ev.get("values") or [], start=1):
                rows.append({
                    "design": design, "part": part, "analysis": fork or "main",
                    "result": f"{design}/{part}/{item.get('key')}", "label": item.get("label"),
                    "metric": item.get("metric"), "fold": i, "difference": v,
                    "estimate": est, "other_side": v is not None and est is not None
                    and v * est < 0,
                    "share_of_the_summed_absolute_differences": None if whole is None
                    or v is None else abs(v) / whole,
                })  # fmt: skip
    return _fold_reading(rows)


def _fold_reading(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each fold as the engine reads the folds of its result (``answer.causes``): a change of
    side when the folds on the other side weigh at least a fifth of the summed absolute
    differences over three folds or more, else one fold carrying the result when it holds more
    than three fifths of them over four or more. The derived numbers are cells of each row."""
    by: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault((r["analysis"], r["result"]), []).append(r)
    for found in by.values():
        known = [r for r in found if r["difference"] is not None]
        values = [r["difference"] for r in known]
        whole = sum(abs(v) for v in values)
        est = found[0].get("estimate")
        est = sum(values) / len(values) if est is None and values else est
        against = [r for r in known if est is not None and r["difference"] * est < 0]
        weight = sum(abs(r["difference"]) for r in against)
        top = max(known, key=lambda r: abs(r["difference"]), default=None)
        changes = len(values) >= 3 and whole > 0 and weight >= OPPOSITE * whole
        carries = (not changes and len(values) >= 4 and whole > 0 and top is not None
                   and abs(top["difference"]) / whole > ONE_FOLD)  # fmt: skip
        reading = ("changes_across_folds" if changes else "one_fold_carries_it" if carries
                   else None)  # fmt: skip
        for r in found:
            v = r["difference"]
            r |= {
                "folds": len(values), "folds_on_the_other_side": len(against),
                "summed_absolute_differences": whole if values else None,
                "share_on_the_other_side": weight / whole if whole else None,
                "lowest": min(values, default=None), "highest": max(values, default=None),
                "mean_without_this_fold": None if v is None or len(values) < 2
                else (sum(values) - v) / (len(values) - 1),
                "engine_reading": reading,
                "fold_reading": "no difference" if v is None
                else "other side" if r in against and changes
                else "other side, within noise" if r in against
                else "carries the result" if carries and r is top else "same side",
            }  # fmt: skip
    return rows


def _folds(h: Held) -> dict[str, Any]:
    rows = _fold_values(h)
    if not rows:  # a run kept before the record held its result: the figure, if planned
        rows = [{**r, "analysis": "main"} for r in _rows_of(h, "folds")]
    return _analysis(
        "folds", "Does each test fold point the same way, or does one carry the result?", rows,
        {"kind": "bar", "x": "fold", "y": "difference", "color": "fold_reading", "facet": "result",
         "filter": {"analysis": "main"},
         "references": [{"axis": "y", "value": 0, "kind": "zero"}], "beside": "effect"},
        _none_yet(h, "its results are not read from folds"),
        notes=["The folds of a time-ordered design are in time order: a change of side over the "
               "folds is a change over time.",
               f"fold_reading: 'other side' only when the folds on the other side weigh at least "
               f"{OPPOSITE:.0%} of the summed absolute differences (engine_reading "
               "changes_across_folds); a fold below them is 'other side, within noise'; 'carries "
               f"the result' when one fold holds more than {ONE_FOLD:.0%} of them.",
               "The rows of each fork (analysis other than main) are its own folds."],
    )  # fmt: skip


def _scores_by_fold(h: Held) -> dict[str, Any]:
    rows, hidden = [], 0
    for (design, part, fork), run in h.runs.items():
        roles = h.roles(design)
        folds = (run.get("shown") or {}).get("folds") or {}
        if folds:
            for config, found in folds.items():
                for f in found or []:
                    errors = f.get("errors") or {}
                    for metric, value in f.items():
                        if metric in ("repeat", "fold", "n", "prevalence", "errors"):
                            continue
                        hidden += value is None
                        rows.append({
                            "why_no_score": None if value is not None
                            else f"the fold could not give it ({errors[metric]})"
                            if metric in errors else "the run kept no score for this fold",
                            "design": design, "part": part, "analysis": fork or "main",
                            "config": config, "role": roles.get(config),
                            "repeat": f.get("repeat"), "fold": (f.get("fold") or 0) + 1,
                            "rows": f.get("n"), "prevalence": f.get("prevalence"),
                            "metric": metric, "score": value,
                        })  # fmt: skip
            continue
        for a in (run.get("result") or {}).get("arms") or []:
            for i, v in enumerate(a.get("by_fold") or [], start=1):
                rows.append({"design": design, "part": part, "analysis": fork or "main",
                             "config": a.get("config"), "role": roles.get(a.get("config")),
                             "fold": i, "metric": a.get("metric"), "score": v})  # fmt: skip
    return _analysis(
        "scores_by_fold", "What does every model score on every metric, fold by fold?", rows,
        {"kind": "line", "x": "fold", "y": "score", "color": "config", "facet": "metric",
         "filter": {"analysis": "main"}}, _none_yet(h, "it compares no models"),
        hidden=hidden or None,
        notes=[f"{_count(hidden, 'score')} of a fold could not be given (why_no_score says why, "
               "such as a test fold with one class only): counted in hidden, and left out of "
               "the mean in scores, whose folds says how many folds each mean is over."]
        if hidden else [],
    )  # fmt: skip


def _scores(h: Held) -> dict[str, Any]:
    rows = []
    for (design, part, fork), run in h.runs.items():
        roles = h.roles(design)
        rows += [{"design": design, "part": part, "analysis": fork or "main",
                  "config": a.get("config"), "name": a.get("name"),
                  "role": roles.get(a.get("config")), "metric": a.get("metric"),
                  "score": a.get("value"), "folds": a.get("folds"),
                  "ideal": IDEAL.get(a.get("metric"))}
                 for a in (run.get("result") or {}).get("arms") or []]  # fmt: skip
    if not rows:
        rows = [r for k in ("main_models", "main_groups") for r in _rows_of(h, k, "tables")
                if "score" in r]  # fmt: skip
    return _analysis(
        "scores", "What does every model score on every metric, the secondary ones too?", rows,
        {"kind": "bar", "x": "config", "y": "score", "facet": "metric",
         "filter": {"analysis": "main"}}, _none_yet(h, "it compares no models"),
        notes=["Each score is the mean over the test folds; scores_by_fold holds every fold."],
    )  # fmt: skip


def _configs(h: Held) -> dict[str, Any]:
    rows = []
    for (design, part, fork), run in h.main_runs():
        roles, metric = h.roles(design), (h.by_design.get(design) or {}).get("metric")
        for config, folds in ((run.get("shown") or {}).get("folds") or {}).items():
            got = [f[metric] for f in folds or [] if f.get(metric) is not None]
            if got:
                rows.append({"design": design, "part": part, "config": config,
                             "role": roles.get(config), "metric": metric,
                             "mean": sum(got) / len(got), "lowest_fold": min(got),
                             "highest_fold": max(got), "folds": len(got)})  # fmt: skip
    rows = rows or _rows_of(h, "configs")
    return _analysis(
        "configs", "How does each model score on the primary metric, from its lowest to its "
        "highest fold?", rows,
        {"kind": "range", "x": "config", "y": "mean", "low": "lowest_fold", "high": "highest_fold",
         "color": "role"}, _none_yet(h, "it compares no models"),
    )  # fmt: skip


def _curve(key: str, question: str, draw: dict[str, Any]) -> Callable[[Held], dict[str, Any]]:
    field = CURVES[key]

    def make(h: Held) -> dict[str, Any]:
        rows, refs, why = [], [], set()
        for (design, part, fork), run in h.runs.items():
            curves = (run.get("shown") or {}).get("curves")
            if curves is None:
                why.add("not computed: the runs were made before the curves were kept")
                continue
            if isinstance(curves, str):
                why.add(f"not computed: {curves}")
                continue
            for config, made in (curves.get("configs") or {}).items():
                points = made.get(field)
                if points is None:
                    why.add(f"not applicable to a {h.kind_of_study()}")
                    continue
                rows += [{"design": design, "part": part, "analysis": fork or "main",
                          "config": config, **p} for p in points]  # fmt: skip
                if key == "pr_curve" and made.get("rows"):
                    refs.append({"axis": "y", "value": made["cases"] / made["rows"],
                                 "kind": "share_of_cases", "design": design, "part": part,
                                 "analysis": fork or "main", "config": config})  # fmt: skip
            for config, error in (curves.get("failed") or {}).items():
                why.add(f"not computed for {config}: {error}")
        if not rows and not h.runs:
            rows = _rows_of(h, key)
        empty = "; ".join(sorted(why)) or _none_yet(h)
        if not rows and h.runs and not why:
            empty = f"not applicable to a {h.kind_of_study()}"
        return _analysis(key, question, rows, {**draw, "filter": {"analysis": "main"},
                                               "references": draw.get("references", []) + refs},
                         empty, notes=sorted(why) if rows and why else [])  # fmt: skip

    make.__name__ = f"_{key}"
    return make


_pr = _curve("pr_curve", "How precise is each model at each level of recall?",
             {"kind": "line", "x": "x", "y": "y", "low": "low", "high": "high",
              "color": "config"})  # fmt: skip
_roc = _curve("roc_curve", "How well does each model tell the classes apart at each threshold?",
              {"kind": "line", "x": "x", "y": "y", "low": "low", "high": "high", "color": "config",
               "references": [{"kind": "diagonal"}]})  # fmt: skip
_calibration = _curve("calibration", "Do the predicted chances match what happened?",
                      {"kind": "scatter", "x": "predicted", "y": "observed", "size": "n",
                       "color": "config", "references": [{"kind": "diagonal"}]})  # fmt: skip
_decision = _curve("decision_curve", "At which thresholds is acting on the model worth more "
                   "than acting on everyone or no one?",
                   {"kind": "line", "x": "threshold", "y": "net_benefit", "color": "config",
                    "references": [{"field": "act_on_all", "kind": "act_on_all"},
                                   {"axis": "y", "value": 0, "kind": "act_on_none"}]})  # fmt: skip
_residuals = _curve("residuals", "How far are the predictions from what happened, by tenth?",
                    {"kind": "scatter", "x": "predicted", "y": "observed", "low": "low",
                     "high": "high", "references": [{"kind": "diagonal"}]})  # fmt: skip
_forecast = _curve(
    "forecast",
    "How does each forecast origin do against what happened?",
    {"kind": "line", "x": "origin", "y": "error", "color": "config"},
)
_clusters = _curve(
    "clusters",
    "How many rows does each cluster hold?",
    {"kind": "bar", "x": "cluster", "y": "rows"},
)


def _shown_rows(h: Held) -> list[tuple[str, str, dict]]:
    return [(d, p, (run.get("shown") or {}).get("rows") or {}) for (d, p, _), run in h.main_runs()]


def _tested(run: dict[str, Any]) -> int | None:
    """The rows in a test fold of the first repeat: each scored once."""
    for folds in ((run.get("shown") or {}).get("folds") or {}).values():
        n = [f.get("n") for f in folds or [] if not f.get("repeat")]
        if n and all(isinstance(x, int) for x in n):
            return sum(n)
    return None


def _flow(h: Held) -> dict[str, Any]:
    rows, hidden = [], 0
    for (design, part, _), run in h.main_runs():
        shown = (run.get("shown") or {}).get("rows") or {}
        flow = shown.get("flow") or []
        for i, s in enumerate(flow):
            dropped = s.get("dropped")
            hidden += dropped is None
            rows.append({"design": design, "part": part, "order": i, "step": s.get("step"),
                         "rows": s.get("rows"), "dropped": dropped,
                         "why": DROPPED.get(s.get("step")) if dropped != 0 else None})  # fmt: skip
        tested = _tested(run)
        used = flow[-1].get("rows") if flow else None
        if tested is not None and isinstance(used, int) and tested < used:
            rows.append({"design": design, "part": part, "order": len(flow),
                         "step": "in_a_test_fold", "rows": tested, "dropped": used - tested,
                         "why": "only trained a model, never scored: in time-ordered folds the "
                         "first block trains only; else rows no test fold took"})  # fmt: skip
    rows = rows or _rows_of(h, "flow")
    return _analysis(
        "flow", "How many rows went from the data version to the analysis, and why did the rest "
        "leave?", rows, {"kind": "flow", "x": "step", "y": "rows"},
        "not computed: the runs kept no row counts" if h.runs else _none_yet(h),
        hidden=hidden or None,
        notes=[
            "A step that dropped some rows, but fewer than the smallest count shown, says None "
            "so that so few rows cannot be told apart: counted in hidden.",
        ] * bool(hidden) + [
            "in_a_test_fold: the rows the scores are over; the fold differences and every "
            "score come from them, the rest of the analysis rows only trained the models.",
        ],
    )  # fmt: skip


def _characteristics(h: Held) -> dict[str, Any]:
    rows, hidden = [], 0
    for design, part, shown in _shown_rows(h):
        for c in shown.get("columns") or []:
            for group, g in (c.get("groups") or {"all rows": c}).items():
                base = {
                    "design": design,
                    "part": part,
                    "column": c.get("column"),
                    "group": group,
                    "missing": g.get("missing"),
                    "kind": g.get("kind"),
                }
                if g.get("kind") == "category":
                    levels = g.get("levels") or []
                    total = sum(x.get("share") or 0 for x in levels)
                    # the levels left together too few to show: the shares fall short of one
                    short = 1 - total if levels and total < 1 - 1e-9 else 0.0
                    hidden += short > 0
                    rows += [{**base, "level": x.get("level"), "share": x.get("share"),
                              "shares_shown": total, "share_not_shown": short,
                              "levels": g.get("distinct")}
                             for x in levels]  # fmt: skip
                else:
                    rows.append(
                        {**base, **{k: g.get(k) for k in ("mean", "sd", "median", "q25", "q75")}}
                    )
    rows = rows or [r for k in ("characteristics_all", "characteristics_groups")
                    for r in _rows_of(h, k, "tables")]  # fmt: skip
    return _analysis(
        "characteristics", "What do the rows the analysis used look like?", rows,
        {"kind": "table"},
        "not applicable: the plan names no column to describe the rows by" if h.runs
        else _none_yet(h),
        hidden=hidden or None,
        notes=["missing is the share of all rows without a value; share is the share of the "
               "rows with one, so the shares of a column add up to one.",
               "Level None: the other levels together, those beyond the most frequent or each "
               "with too few rows to show.",
               "share_not_shown: the other levels together had too few rows to show even as "
               "one; a column with some is counted in hidden."],
    )  # fmt: skip


def _outcome_rows(h: Held) -> list[dict[str, Any]]:
    out = []
    for design, part, shown in _shown_rows(h):
        for g in shown.get("outcome") or []:
            if "bins" in g:
                out += [{"design": design, "part": part, "group": g.get("group"),
                         "n": g.get("n"), **b} for b in g["bins"]]  # fmt: skip
            else:
                out.append({"design": design, "part": part, **g})
    return out


def _describe(h: Held) -> dict[str, Any]:
    return _analysis(
        "describe", "How is the outcome spread over the rows the analysis used?",
        _outcome_rows(h), {"kind": "bar", "x": "group", "y": "share"},
        _none_yet(h) if not h.runs else "not computed: the outcome has too few rows to show",
        notes=["A group with fewer rows or cases than the smallest shown is left out."],
    )  # fmt: skip


def _groups(h: Held) -> dict[str, Any]:
    rows = [r for r in _outcome_rows(h) if r.get("group") not in (None, "all")]
    compares = any(d.get("groups") or d.get("exposure") for d in h.designs)
    return _analysis(
        "groups", "How does the outcome differ between the groups compared?", rows,
        {"kind": "bar", "x": "group", "y": "share"},
        f"not applicable to a {h.kind_of_study()}: it compares no groups" if not compares
        else _none_yet(h),
    )  # fmt: skip


def _balance(h: Held) -> dict[str, Any]:
    rows = [{"design": d, "part": p, "column": c.get("column"),
             "standardized_difference": c.get("apart")}
            for d, p, shown in _shown_rows(h) for c in shown.get("columns") or []
            if "apart" in c]  # fmt: skip
    compares = any(d.get("groups") for d in h.designs)
    return _analysis(
        "balance", "How alike are the groups compared, column by column?", rows,
        {"kind": "dot", "x": "standardized_difference", "y": "column",
         "references": [{"axis": "x", "value": 0.1, "kind": "balance_line"},
                        {"axis": "x", "value": -0.1, "kind": "balance_line"}]},
        f"not applicable to a {h.kind_of_study()}: it compares no groups" if not compares
        else _none_yet(h),
    )  # fmt: skip


def _ablation(h: Held) -> dict[str, Any]:
    ablation = any(d.get("question_type") == "ablation" for d in h.designs)
    rows = [r for r in _effect(h)["rows"]] if ablation else []
    return _analysis(
        "ablation", "What does each part removed change?", rows, {"kind": "interval",
                                                                  "x": "estimate"},
        f"not applicable to a {h.kind_of_study()}" if not ablation else _none_yet(h),
    )  # fmt: skip


def _screen(h: Held) -> dict[str, Any]:
    screen = any(d.get("question_type") == "screen" for d in h.designs)
    return _analysis(
        "screen", "Which candidates pass the screen?", [], {"kind": "table"},
        "not computed: the platform does not compute a screen yet" if screen
        else f"not applicable to a {h.kind_of_study()}",
    )  # fmt: skip


def _subgroups(h: Held) -> dict[str, Any]:
    planned = [s for d in h.designs for s in (d.get("subgroups") or {}).get("subgroups") or []]
    return _analysis(
        "subgroups", "Does the result differ in the subgroups the plan named?", [],
        {"kind": "interval"},
        "not computed: the platform does not compute subgroups yet" if planned
        else "not applicable: the plan names no subgroup",
    )  # fmt: skip


def _t_power(true: float, se: float, df: float, alpha: float) -> float | None:
    """The power of the two-sided t test the result was read with (``df`` degrees of freedom)
    when the truth is ``true``."""
    if not se or se <= 0 or not df or df <= 0:
        return None
    crit, nc = stats.t.ppf(1 - alpha / 2, df), abs(true) / se
    return float(stats.nct.sf(crit, df, nc) + stats.nct.cdf(-crit, df, nc))


def _sensitivity(h: Held) -> dict[str, Any]:
    evidence = {f"{d}/{p}/{i.get('key')}": i.get("evidence") or {}
                for (d, p, f), run in h.runs.items() if f is None
                for i in (run.get("result") or {}).get("items") or []}  # fmt: skip
    rows = []
    for r in h.results:
        s = r.get("sensitivity") or {}
        dg = (h.by_design.get(r.get("design")) or {}).get("diagnosis") or {}
        expected, measured = dg.get("se"), s.get("se")
        ev = evidence.get(r.get("key")) or {}
        df = ev.get("df")
        true = s.get("true_difference", _margin(h, r.get("design"))[0])
        rows.append({
            "result": r.get("key"), "hypothesis": h.name_of(r.get("member"), r.get("design")),
            "size_that_matters": true, "planned_by": dg.get("method"),
            "expected_se": expected, "measured_se": measured,
            "se_ratio": None if not expected or measured is None else measured / expected,
            "expected_power": dg.get("power_at_sesoi"),
            "expected_power_low": dg.get("power_at_sesoi_low"),
            "expected_detectable": dg.get("detectable"),
            "measured_estimate": r.get("estimate"),
            "measured_power": s.get("power"), "test": ev.get("method"), "df": df,
            "measured_power_t": None if true is None or measured is None or df is None
            else _t_power(true, measured, df, s.get("alpha") or 0.05),
            "wrong_sign_risk": s.get("type_s"), "exaggeration": s.get("exaggeration"),
            "alpha": s.get("alpha"),
        })  # fmt: skip
    note = Sensitivity.model_fields["note"].default
    return _analysis(
        "sensitivity", "Was the study as sensitive as the plan expected?", rows,
        {"kind": "compare", "pairs": [["expected_se", "measured_se"],
                                      ["expected_power", "measured_power_t"]]},
        "no locked design was handed on yet" if not h.handed else "no result was read yet",
        notes=[note, "measured_power takes the estimate as normal; measured_power_t reads it "
               "under the t test the result used, with its degrees of freedom (df): with few "
               "folds the second is the one to trust."],
    )  # fmt: skip


def _p_values(h: Held) -> dict[str, Any]:
    rows = [{"result": r.get("key"), "hypothesis": h.name_of(r.get("member"), r.get("design")),
             "test": test, "p": p, "p_adjusted": (r.get("p_adjusted") or {}).get(test),
             "adjusted_by": r.get("adjusted_by"), "read_with": len(r.get("read_with") or [])}
            for r in h.results for test, p in (r.get("p") or {}).items()]  # fmt: skip
    return _analysis(
        "p_values", "What are the p-values of each test, before and after adjusting?", rows,
        {"kind": "table"},
        "no locked design was handed on yet" if not h.handed else "no result was read yet",
    )  # fmt: skip


def _status(holds: Any, why: str | None = None) -> str:
    if why == SAME_MODELS:
        return NO_DIFFERENCE
    return {True: "holds", False: "does not hold"}.get(holds, NOT_TESTABLE)


def _forks(h: Held) -> dict[str, Any]:
    rows = [
        {
            **r,
            "status": r.get("status")
            or ("main" if r.get("analysis") == "main" else _status(r.get("holds"), r.get("why"))),
        }
        for r in (_rows_of(h, "robustness") or _rows_of(h, "robustness", "tables"))
    ]
    seen = {(r.get("design"), r.get("analysis")) for r in rows}
    by = {(d.get("design"), f.get("id")): f for d in h.designs for f in d.get("forks") or []}
    if not rows:  # no figure promised: the forks as the runs froze them
        for (design, part, fork), run in h.runs.items():
            if fork is None:
                continue
            for item in (run.get("result") or {}).get("items") or []:
                ev = item.get("evidence") or {}
                rows.append({"design": design, "analysis": fork, "part": part, "kind": "run",
                             "result": item.get("key"), "estimate": ev.get("estimate"),
                             "holds": None, "status": "read with the family"})  # fmt: skip
        seen = {(r.get("design"), r.get("analysis")) for r in rows}
    for (design, fork), f in by.items():
        if (design, fork) not in seen:
            rows.append({"design": design, "analysis": fork, "name": f.get("name"),
                         "kind": "planned", "holds": None,
                         "status": "kept off" if not f.get("kept") else "not carried out",
                         "why": f.get("reason_off")})  # fmt: skip
    rows = [{**r, "change": (by.get((r.get("design"), r.get("analysis"))) or {}).get("change"),
             "why_this_fork": (by.get((r.get("design"), r.get("analysis"))) or {}).get("why"),
             "changed_the_result": None if r.get("kind") != "run"
             else r["status"] != NO_DIFFERENCE}
            for r in rows]  # fmt: skip
    for design in {r.get("design") for r in rows}:
        ran = [r for r in rows if r.get("design") == design and r.get("kind") == "run"]
        changed = [r for r in ran if r["changed_the_result"]]
        counts = {"alternatives_run": len(ran), "changed_the_result_count": len(changed),
                  "made_no_difference": len(ran) - len(changed),
                  **{f"{k.replace(' ', '_')}_count": n
                     for k, n in Counter(r["status"] for r in changed).items()}}  # fmt: skip
        for r in rows:
            if r.get("design") == design and r.get("analysis") == "main":
                r |= counts
    return _analysis(
        "forks", "Does the conclusion hold under each reasonable alternative the plan named?",
        rows, {"kind": "interval", "x": "estimate", "low": "low", "high": "high",
               "y": "analysis", "color": "status"},
        _none_yet(h) if not h.designs else "not applicable: the plan named no alternative",
        notes=[f"'{NOT_TESTABLE}': the alternative gave no conclusion to set beside the main "
               "one; it neither holds nor breaks it; why says why.",
               f"'{NO_DIFFERENCE}': the change gave the same models to the last digit, so the "
               "alternative checks nothing.",
               "The main row counts, per design, the alternatives run and those that changed "
               "the result."],
    )  # fmt: skip


def _explorations(h: Held) -> dict[str, Any]:
    rows = [{k: a.get(k) for k in ("number", "design", "member", "part", "purpose", "planned",
                                   "fork", "after_the_reading", "after_the_review", "failure",
                                   "same_on_a_rerun", "notes", "level", "prelude",
                                   "independent_check")}
             | {"items": len(a.get("items") or []), "tables": len(a.get("tables") or []),
                "locked_model_fitted": a.get("locked_model_fitted") or [],
                "findings": a.get("findings") or []}
            for a in h.explored.get("analyses") or []]  # fmt: skip
    after = sum(1 for r in rows if r["after_the_reading"])
    rows = [{**r, "after_the_reading_count": after} for r in rows]
    return _analysis(
        "explorations", "What was analysed beside the plan, and was it before or after the "
        "results were seen?", rows,
        {"kind": "timeline", "x": "number", "color": "after_the_reading"},
        "nothing was analysed beside the plan", counts=h.explored.get("counts") or {},
        notes=["after_the_reading: after the results were first seen, by the reading or by a "
               "figure, table or estimate shown before it.",
               "locked_model_fitted: the configurations whose locked model the code fitted "
               "itself (runfn.build), marked at run time; prelude: whether the prelude reached "
               "the end of the code with its marks as they were (None: it did not run); "
               "independent_check: the platform's own check, outside the code's process, of "
               "whether the analysis reported the frozen run's numbers (found, not_found, "
               "pending, not_run); findings: what these say, for the person to judge."],
    )  # fmt: skip


def _exploration_results(h: Held) -> dict[str, Any]:
    rows = []
    levels = {r.get("design"): r.get("alpha", 0.05) for r in h.results}
    for a in h.explored.get("analyses") or []:
        alpha = levels.get(a.get("design"), 0.05)
        for item in a.get("items") or []:
            ev = item.get("evidence") or {}
            est, se, df = ev.get("estimate"), ev.get("se"), ev.get("df")
            half = (
                None
                if est is None or not se
                else se
                * float(stats.t.ppf(1 - alpha / 2, df) if df else stats.norm.ppf(1 - alpha / 2))
            )
            rows.append({
                "analysis": a.get("number"), "part": a.get("part"), "fork": a.get("fork"),
                "after_the_reading": a.get("after_the_reading"), "key": item.get("key"),
                "label": item.get("label"), "metric": item.get("metric"), "estimate": est,
                "se": se, "df": df, "low": None if half is None else est - half,
                "high": None if half is None else est + half, "method": ev.get("method"),
            })  # fmt: skip
    return _analysis(
        "exploration_results", "What did each analysis beside the plan estimate?", rows,
        {"kind": "interval", "x": "estimate", "low": "low", "high": "high", "y": "label",
         "color": "after_the_reading"},
        "no analysis beside the plan gave an estimate",
        notes=["Explorations: they may explain a result, they cannot confirm it.",
               "low and high: the interval of the plan's level (95% unless it "
               "set another) from se, under t with df degrees of freedom when "
               "the estimate has them, else normal."],
    )  # fmt: skip


def _exploration_tables(h: Held) -> dict[str, Any]:
    rows, tables = [], []
    for a in h.explored.get("analyses") or []:
        for i, t in enumerate(a.get("tables") or [], start=1):
            name = f"{a.get('number')}-{i}"
            tables.append({"table": name, "title": t.get("title"), "x": t.get("x"),
                           "y": t.get("y"), "rows": len(t.get("rows") or []),
                           "draw": "line" if t.get("x") and t.get("y") else "table"})  # fmt: skip
            rows += [{"table": name, "title": t.get("title"), "analysis": a.get("number"),
                      "part": a.get("part"),
                      "after_the_reading": a.get("after_the_reading"), **r}
                     for r in t.get("rows") or []]  # fmt: skip
    return _analysis(
        "exploration_tables", "What do the tables of the analyses beside the plan hold?", rows,
        {"kind": "table" if all(t["draw"] == "table" for t in tables)
         else "line" if all(t["draw"] == "line" for t in tables) else "by_table",
         "facet": "table", "by_table": tables},
        "no analysis beside the plan kept a table", tables=tables,
    )  # fmt: skip


def _sealed(h: Held) -> dict[str, Any]:
    seal = h.found.get("seal")
    held = h.data.get("sealed") or {}
    rows = []
    for d in h.designs:
        ran = [c for c in h.coverage if c.get("design") == d.get("design")]
        sealed_run = next((c for c in ran if c.get("part") == "sealed"), None)
        rows.append({
            "design": d.get("design"), "hypothesis": h.name_of(d.get("member"), d.get("design")),
            "level": d.get("level") or NO_LEVEL,
            "confirms_on_sealed_rows": sealed_run is not None,
            "sealed_rows": next((c.get("sealed_rows") for c in ran), held.get("rows")),
            "development_rows": next((c.get("development_rows") for c in ran), None),
            "how_sealed": held.get("method"), "opened": seal is not None,
            "opened_at": (seal or {}).get("at"), "why_opened": (seal or {}).get("reason"),
            "opened_before": (seal or {}).get("opened_before"),
            "sealed_run": None if sealed_run is None else sealed_run.get("status"),
            "warnings": [w.get("text") for w in h.extra.get("seal_warnings") or []
                         if w.get("design") == d.get("design")],
        })  # fmt: skip
    return _analysis(
        "sealed", "Were the sealed rows opened, when, by whom and why?", rows, {"kind": "table"},
        "no locked design was handed on yet",
    )  # fmt: skip


def _development_and_sealed(h: Held) -> dict[str, Any]:
    by: dict[tuple, dict[str, Any]] = {}
    for r in h.results:
        key = (r.get("design"), r.get("result"))
        by.setdefault(key, {"design": r.get("design"), "result": r.get("result")})
        part = r.get("part")
        by[key] |= {
            f"{part}_estimate": r.get("estimate"),
            f"{part}_low": r.get("low"),
            f"{part}_high": r.get("high"),
            f"{part}_conclusion": r.get("conclusion"),
        }
    rows = [x for x in by.values() if "sealed_estimate" in x]
    return _analysis(
        "development_and_sealed", "Does the result on the sealed rows match the development "
        "rows?", rows, {"kind": "interval", "pairs": ["development", "sealed"]},
        "not computed: no result was read on the sealed rows" if h.results
        else _none_yet(h),
    )  # fmt: skip


def _coverage(h: Held) -> dict[str, Any]:
    return _analysis(
        "coverage", "Which planned runs ran, on how many rows, and did their code pass its check?",
        list(h.coverage), {"kind": "table"}, "no locked design was handed on yet",
        running=h.extra.get("running") or [], interrupted=h.extra.get("interrupted") or [],
    )  # fmt: skip


def _promises(h: Held) -> dict[str, Any]:
    return _analysis(
        "promises", "What did the plan promise, and was each delivered?", list(h.promises),
        {"kind": "table", "color": "state"}, "no locked design was handed on yet",
    )  # fmt: skip


def _deviations(h: Held) -> dict[str, Any]:
    return _analysis(
        "deviations", "What changed from the locked plan, and was it before or after the results?",
        list(h.deviations), {"kind": "table", "color": "after_results"},
        "nothing changed from the locked plan",
    )  # fmt: skip


def _review_rows(h: Held) -> list[dict[str, Any]]:
    rows = [{"round": i + 1, "seq": x.get("seq"), "state": x.get("state"),
             "stage": x.get("stage"), "model": x.get("model"),
             "covers_current_work": x.get("covers_current_work"),
             "point": p.get("id"), "on": p.get("on"), "text": p.get("text") or "",
             "evidence": p.get("evidence"),
             "taken_up": bool(p.get("taken_up_by")), "taken_up_by": p.get("taken_up_by")}
            for i, x in enumerate(h.reviews) for p in x.get("points") or []]  # fmt: skip
    for r in rows:
        r["open_now"] = sum(1 for x in rows if not x["taken_up"])
    return rows


def _reviews(h: Held) -> dict[str, Any]:
    return _analysis(
        "reviews", "What did the independent reviewer find, and what took each point up?",
        _review_rows(h), {"kind": "table", "color": "taken_up"},
        "no independent review ran yet" if not h.reviews else "the review found nothing",
        rounds=[{k: x.get(k) for k in ("state", "stage", "model", "reason", "seq",
                                       "covers_current_work")} for x in h.reviews],
    )  # fmt: skip


def _not_computed(h: Held) -> dict[str, Any]:
    rows = [{"what": x, "where": "reading", "why": "not computed"}
            for x in h.found.get("not_computed") or []]  # fmt: skip
    rows += [{"what": x, "where": f"{c.get('design')} ({c.get('part')})",
              "why": "not computed by the run"}
             for c in h.coverage for x in c.get("not_computed") or []]  # fmt: skip
    rows += [{"what": f"{x.get('kind')} {x.get('name') or x.get('id')}", "where": x.get("design"),
              "why": x.get("why"), "detail": x.get("detail")}
             for x in h.promises if x.get("state") == "not_delivered"]  # fmt: skip
    return _analysis(
        "not_computed", "What was planned and not computed, and why?", rows, {"kind": "table"},
        "everything planned was computed" if h.handed else "no locked design was handed on yet",
    )  # fmt: skip


def _reporting(h: Held) -> dict[str, Any]:
    return _analysis(
        "reporting", "Which items of the reporting guidelines does the package hold?",
        list(h.found.get("reporting") or []), {"kind": "table", "color": "state"},
        "no locked design was handed on yet", guidelines=h.found.get("guidelines") or [],
    )  # fmt: skip


def _literature(h: Held) -> dict[str, Any]:
    return _analysis(
        "literature", "How does each result sit beside the papers the question read?",
        list(h.found.get("literature") or []), {"kind": "table", "color": "relation"},
        "the assistant set no result beside a paper", papers=len(h.question.get("papers") or []),
    )  # fmt: skip


def _limitations(h: Held) -> dict[str, Any]:
    return _analysis(
        "limitations", "What limits the study, and where does each limit come from?",
        list(h.limitations), {"kind": "table", "group": "source"}, "no limit was recorded",
        by_source=dict(Counter(x.get("source") for x in h.limitations)),
    )  # fmt: skip


ANALYSES: tuple[Callable[[Held], dict[str, Any]], ...] = (
    _answers, _effect, _folds, _sensitivity, _scores, _scores_by_fold, _configs, _flow, _pr, _roc,
    _calibration, _decision, _p_values, _forks, _explorations, _exploration_results,
    _exploration_tables, _sealed,
    _development_and_sealed, _coverage, _characteristics, _describe, _groups, _balance,
    _residuals, _forecast, _clusters, _ablation, _screen, _subgroups, _promises, _deviations,
    _reviews, _not_computed, _reporting, _literature, _limitations,
)  # fmt: skip
#: the analysis each maker gives, to name one that failed
KEYS = {make: make.__name__.lstrip("_") for make in ANALYSES}


def _made(h: Held, make: Callable[[Held], dict[str, Any]]) -> dict[str, Any]:
    """One analysis; one that fails is empty with why, and the rest go on."""
    key = KEYS.get(make, make.__name__.lstrip("_"))

    def made() -> dict[str, Any]:
        found = make(h)
        if found["table"] is None and h.data.get("version") is not None:
            found["table"] = f"the clean data, version {h.data['version']}"
        return found

    before = len(h.failed)
    found = guard.call(f"analysis {key}", made, None, h.failed)
    if found is None:
        h.failed[before]["analysis"] = key
        return guard.analysis(key, f"The analysis {key}", h.failed[before]["error"])
    return found


# ---- the takeaways -----------------------------------------------------------------------------


def _side(low: float | None, high: float | None, sesoi: float | None, side: int,
          say: Callable[[float], str]) -> str:  # fmt: skip
    if low is None or high is None:
        return "has no interval"
    parts = ["holds zero" if low <= 0 <= high else "excludes zero"]
    if sesoi is not None:
        margin = side * sesoi
        if -sesoi <= low and high <= sesoi:
            parts.append(f"lies wholly within ±{say(sesoi)} of zero")
        elif low <= margin <= high:
            parts.append(f"holds {say(margin)}")
        elif (high if side > 0 else -low) < sesoi:
            parts.append(f"stays short of {say(margin)}")
        else:
            parts.append(f"lies wholly beyond {say(margin)}")
    return "the interval " + " and ".join(parts)


def _t_answers(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The answer for each hypothesis, and each estimate against the size that matters. The
    hypothesis and the models compared are named in fields, not in the text: every number in the
    text is a cell its basis names."""
    out = []
    for a in made["answers"]["rows"]:
        lead = a["level"] != "confirmation"
        out.append(_takeaway(
            4, "finding", "read", "answer",
            f"What the results say of the hypothesis: {a['in_words']} ({_level(a['level'])})",
            hypothesis=a["hypothesis"],
            why="A lead only: an exploration says what to test, not what holds."
            if lead else None, level=a["level"], causes=a["causes"],
            conditions=a["conditions"], reasons=a["reasons"], results=a["results"],
            basis=[_basis("answers", "answer", member=a["member"]),
                   _basis("answers", "level", member=a["member"])],
            figure=_shown("answers", member=a["member"]), ids=[a["member"], a["design"]],
        ))  # fmt: skip
    for r in made["effect"]["rows"]:
        sesoi, side = r["size_that_matters"], 1 if r["better_side"] == "higher" else -1
        where = {"result": r["result"]}
        fields = ["in_words", "estimate", "low", "high", "interval_level", "size_that_matters",
                  "margin_on_the_better_side"]  # fmt: skip
        out.append(_takeaway(
            4, "finding", "read", "results",
            f"{r['metric'] or 'The difference'}, the compared model minus the reference: "
            f"{r['in_words'] or 'none'}; "
            f"{_side(r['low'], r['high'], sesoi, side, partial(h.said, r['design']))}. "
            "The rule reads: "
            f"{r['conclusion'] or 'no conclusion'} ({_level(r['level'])}).",
            hypothesis=r["hypothesis"], compared=r["compared"], reference=r["reference"],
            why=" ".join(x for x in (r.get("plan_says") or r.get("rule_says"),
                                     "Read on the development rows only."
                                     if r["part"] == "development" else None) if x),
            level=r["level"], stands="a lead" if r["level"] != "confirmation" else "confirmed",
            basis=[_basis("effect", f, **where) for f in fields],
            figure=_shown("effect", **where), ids=[r["result"], r["design"]],
        ))  # fmt: skip
    return out


def _t_folds(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The folds as the engine reads them (``fold_reading`` of each row): a change of side only
    when the folds on the other side weigh enough; a fold a hair on the other side is noise."""
    out = []
    by: dict[str, list[dict[str, Any]]] = {}
    for r in made["folds"]["rows"]:
        if r.get("analysis") == "main" and r.get("difference") is not None:
            by.setdefault(r["result"], []).append(r)
    for key, found in by.items():
        first = found[0]

        def cell(r: dict[str, Any], *fields: str) -> list[dict[str, Any]]:
            return [_basis("folds", f, result=key, analysis="main", fold=r["fold"])
                    for f in fields]  # fmt: skip

        against = [r for r in found if r["fold_reading"].startswith("other side")]
        named = ", ".join(str(r["fold"]) for r in against)
        noise = (f"{'Folds' if len(against) > 1 else 'Fold'} {named} "
                 f"{'are' if len(against) > 1 else 'is'} on the other side of zero, within noise "
                 f"({first['share_on_the_other_side']:.0%} of the summed absolute differences)."
                 if against else "")  # fmt: skip
        basis = cell(
            first,
            "folds",
            "folds_on_the_other_side",
            "share_on_the_other_side",
            "summed_absolute_differences",
            "lowest",
            "highest",
        )
        basis += [b for r in against for b in cell(r, "fold", "difference")]
        if first["engine_reading"] == "changes_across_folds":
            out.append(_takeaway(
                5, "warning", "read", "results",
                f"Fold by fold the result changes side: {first['folds_on_the_other_side']} of "
                f"{first['folds']} folds (fold {named}) go the other way and hold "
                f"{first['share_on_the_other_side']:.0%} of the summed absolute differences; the "
                f"folds run from {_num(first['lowest'])} to {_num(first['highest'])}.",
                why="The average hides that the result is not the same over the folds: it may "
                "hold only at some times or for some rows.", basis=basis,
                cause="changes_across_folds", ids=[key], figure=_shown("folds", result=key),
            ))  # fmt: skip
        elif first["engine_reading"] == "one_fold_carries_it":
            top = next(r for r in found if r["fold_reading"] == "carries the result")
            out.append(_takeaway(
                5, "warning", "read", "results",
                f"Fold by fold: fold {top['fold']} holds "
                f"{top['share_of_the_summed_absolute_differences']:.0%} of the summed absolute "
                f"differences ({_num(top['difference'])} of "
                f"{_num(top['summed_absolute_differences'])}); without it the mean would be "
                f"{_num(top['mean_without_this_fold'])}." + (f" {noise}" if noise else ""),
                why="One fold carries the result: it may hold only at that time or for those "
                "rows.", cause="one_fold_carries_it", ids=[key],
                basis=basis + cell(top, "fold", "difference",
                                   "share_of_the_summed_absolute_differences",
                                   "summed_absolute_differences", "mean_without_this_fold"),
                figure=_shown("folds", result=key),
            ))  # fmt: skip
        elif against:
            out.append(_takeaway(
                2, "noted", "read", "results", f"Fold by fold: {noise}", basis=basis,
                figure=_shown("folds", result=key),
            ))  # fmt: skip
    return out


def _t_sensitivity(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in made["sensitivity"]["rows"]:
        ratio, t_power = r["se_ratio"], r["measured_power_t"]
        power = t_power if t_power is not None else r["measured_power"]
        if (ratio is None or ratio < 3) and (power is None or power >= 0.8):
            continue
        fields = ["measured_se"]
        if r["expected_se"] is not None:
            fields += ["expected_se", "size_that_matters"]
            expected = ("The plan expected a standard error of "
                        f"{h.said(r['design'], r['expected_se'])}")  # fmt: skip
            if r["expected_power"] is not None:
                fields.append("expected_power")
                expected += f" and power {r['expected_power']:.0%}"
            expected += f" at {h.said(r['design'], r['size_that_matters'])}"
        else:
            expected = "The plan gave no expected standard error"
        if t_power is not None:
            fields += ["measured_power_t", "df"]
            under = (f"power {t_power:.1%} under the {r['test'] or 'test'} with "
                     f"{_num(r['df'])} degrees of freedom")  # fmt: skip
        elif power is not None:
            fields.append("measured_power")
            under = f"power {power:.1%} (normal approximation)"
        else:
            under = "no power"
        if ratio and ratio >= 3:
            fields.append("se_ratio")
        if r.get("exaggeration"):
            fields.append("exaggeration")
            under += (f"; a result that passed would exaggerate the size {r['exaggeration']:.1f} "
                      "times (normal approximation)")  # fmt: skip
        where = {"result": r["result"]}
        out.append(_takeaway(
            5, "warning", "read", "limits",
            f"{expected}; the results measured a standard error of "
            f"{h.said(r['design'], r['measured_se'])}"
            + (f" ({ratio:.0f} times larger)" if ratio and ratio >= 3 else "")
            + f" and {under}.",
            why="The study could not see the size that matters as often as planned: an "
            "inconclusive answer is what it was likely to give.",
            basis=[_basis("sensitivity", f, **where) for f in fields],
            figure=_shown("sensitivity", **where), ids=[r["result"]],
        ))  # fmt: skip
    return out


def _claims_sealed(h: Held, design: str | None) -> bool:
    d = h.by_design.get(design) or {}
    text = " ".join(str(d.get(k) or "") for k in ("question", "statement")).lower()
    return any(w in text for w in ("sealed", "held-out", "held out"))


def _t_sealed(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in made["sealed"]["rows"]:
        if r["opened"] or not r["sealed_rows"]:
            continue
        claims = _claims_sealed(h, r["design"])
        used = r["development_rows"]
        out.append(_takeaway(
            5 if r["level"] == "confirmation" or claims else 4, "warning", "confirm", "limits",
            f"The {r['sealed_rows']:,} sealed rows were never opened: every number here comes from "
            + (f"the {used:,} development rows." if used else "the development rows."),
            why="A result on rows already seen is a lead; only the sealed rows could confirm it."
            + (" The question itself names the sealed rows." if claims else ""),
            basis=[_basis("sealed", f, design=r["design"])
                   for f in ("sealed_rows", "development_rows", "opened")],
            figure=_shown("sealed", design=r["design"]), ids=[r["design"]],
        ))  # fmt: skip
    for r in made["development_and_sealed"]["rows"]:
        out.append(_takeaway(
            4, "finding", "confirm", "results",
            f"On the sealed rows the result is {h.said(r['design'], r.get('sealed_estimate'))} "
            f"({h.said(r['design'], r.get('sealed_low'))} to "
            f"{h.said(r['design'], r.get('sealed_high'))}, "
            f"{r.get('sealed_conclusion')}); on the development rows it was "
            f"{h.said(r['design'], r.get('development_estimate'))} "
            f"({r.get('development_conclusion')}).",
            basis=[_basis("development_and_sealed", f, design=r["design"], result=r["result"])
                   for f in ("sealed_estimate", "sealed_low", "sealed_high",
                             "development_estimate")], ids=[r["result"]],
            figure=_shown("development_and_sealed", result=r["result"]),
        ))  # fmt: skip
    return out


def _better(metric: str, value: float, other: float) -> str | None:
    if metric in IDEAL:
        a, b = abs(value - IDEAL[metric]), abs(other - IDEAL[metric])
        return None if a == b else "closer to its ideal" if a < b else "further from its ideal"
    if metric in HIGHER or metric in LOWER:
        sign = 1 if metric in HIGHER else -1
        return None if value == other else "better" if sign * (value - other) > 0 else "worse"
    return None


def _t_secondary(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Every metric of each compared model and rival against the baseline, the secondary ones
    too: a model better on the primary metric may be worse calibrated."""
    out = []
    rows = [r for r in made["scores"]["rows"] if r.get("analysis") == "main"]
    for design, part in sorted({(r["design"], r["part"]) for r in rows}, key=str):
        mine = [r for r in rows if r["design"] == design and r["part"] == part]
        primary = (h.by_design.get(design) or {}).get("metric")
        base = {r["metric"]: r for r in mine if r.get("role") == "baseline"}
        for role in ("compared", "rival"):
            for config in sorted({r["config"] for r in mine if r.get("role") == role}):
                said, worse, basis = [], [], []
                for r in mine:
                    if r["config"] != config or r["score"] is None:
                        continue
                    b = base.get(r["metric"])
                    at = {"design": design, "part": part, "metric": r["metric"], "analysis": "main"}
                    ideal = f", ideal {_num(r['ideal'])}" if r.get("ideal") is not None else ""
                    basis += [_basis("scores", f, config=config, **at)
                              for f in ("score", "ideal") if f == "score" or ideal]  # fmt: skip
                    if b is None or b["score"] is None:
                        said.append(f"{r['metric']} {_num(r['score'], 3)}{ideal}")
                        continue
                    verdict = _better(r["metric"], r["score"], b["score"])
                    said.append(f"{r['metric']} {_num(r['score'], 3)} against "
                                f"{_num(b['score'], 3)}{ideal}"
                                + (f" ({verdict})" if verdict else ""))  # fmt: skip
                    if verdict in ("worse", "further from its ideal"):
                        worse.append(r["metric"])
                    basis.append(_basis("scores", "score", config=b["config"], **at))
                if not said:
                    continue
                secondary_worse = [m for m in worse if m != primary]
                out.append(_takeaway(
                    4 if secondary_worse else 2, "finding" if secondary_worse else "noted",
                    "read", "results",
                    f"Every metric of the {role} model against the baseline ({part} rows): "
                    + "; ".join(said) + ".", config=config,
                    why=(f"Worse than the baseline on {', '.join(secondary_worse)}: the gain on "
                         f"{primary} does not come with better predictions overall."
                         if secondary_worse else None),
                    basis=basis, figure=_shown("scores", design=design, config=config),
                ))  # fmt: skip
    return out


def _t_review(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    rows = made["reviews"]["rows"]
    open_ = [r for r in rows if not r["taken_up"]]
    if open_:
        out.append(_takeaway(
            5, "warning", "read", "review",
            f"{_count(len(open_), 'point')} of the independent review not taken up; each "
            "stands as a limit of the result until an analysis or a draft takes it up.",
            points=[{"point": r["point"], "on": r["on"], "text": r["text"]} for r in open_],
            basis=[_basis("reviews", "open_now", round=open_[0]["round"],
                          point=open_[0]["point"])]
            + [_basis("reviews", "text", round=r["round"], point=r["point"]) for r in open_],
            ids=[r["point"] for r in open_],
            figure=_shown("reviews"),
        ))  # fmt: skip
    if h.reviews and not h.reviews[-1].get("covers_current_work"):
        out.append(_takeaway(
            3, "open", "read", "review",
            "The work changed after the last independent review: the review does not cover it.",
            basis=[_basis("reviews", "covers_current_work", round=r["round"], point=r["point"])
                   for r in rows if r["round"] == len(h.reviews)][:1],
            figure=_shown("reviews"),
        ))  # fmt: skip
    if not h.reviews and h.results:
        out.append(_takeaway(3, "open", "read", "review",
                             "No independent review read the results yet.",
                             figure=_shown("reviews")))  # fmt: skip
    return out


def _t_forks(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    rows = made["forks"]["rows"]
    for r in rows:
        if r.get("analysis") != "main" and r.get("holds") is False:
            out.append(_takeaway(
                4, "finding", "read", "robustness",
                f"The conclusion does not hold under one alternative: "
                f"{h.said(r.get('design'), r.get('estimate'))} "
                f"({h.said(r.get('design'), r.get('low'))} to "
                f"{h.said(r.get('design'), r.get('high'))}), "
                f"{r.get('conclusion')}.", alternative=r.get("name") or r.get("analysis"),
                why=r.get("change"),
                basis=[_basis("forks", f, design=r.get("design"), analysis=r.get("analysis"),
                              result=r.get("result")) for f in ("estimate", "low", "high")],
                figure=_shown("forks"),
            ))  # fmt: skip
    for main in rows:
        if main.get("analysis") != "main" or not main.get("alternatives_run"):
            continue
        at = {"design": main.get("design"), "analysis": "main", "result": main.get("result")}
        ran = [r for r in rows if r.get("design") == at["design"] and r.get("kind") == "run"]
        changed, same = main["changed_the_result_count"], main["made_no_difference"]
        fields = ["alternatives_run", "changed_the_result_count", "made_no_difference"]
        said = []
        for status in ("holds", "does not hold", NOT_TESTABLE):
            n = main.get(f"{status.replace(' ', '_')}_count")
            if n:
                fields.append(f"{status.replace(' ', '_')}_count")
                said.append(f"{n} {status if n == 1 else PLURAL.get(status, status)}")
        text = (
            f"Of {_count(main['alternatives_run'], 'alternative')} the plan named and the code "
            f"ran, {changed} changed the result" + (f": {', '.join(said)}" if said else "")
        )
        if same:
            text += f"; {same} made no difference, so {'it checks' if same == 1 else 'they check'}"
            text += " nothing"
        untested = [r for r in ran if r["status"] == NOT_TESTABLE]
        out.append(_takeaway(
            3 if main.get("does_not_hold_count") else 2, "noted", "read", "robustness",
            text + ".", basis=[_basis("forks", f, **at) for f in fields],
            no_difference=[r.get("name") or r.get("analysis") for r in ran
                           if r["status"] == NO_DIFFERENCE],
            not_testable=[{"alternative": r.get("name") or r.get("analysis"),
                           "why": r.get("why")} for r in untested],
            figure=_shown("forks"),
        ))  # fmt: skip
        break
    left = [r for r in rows if r.get("status") == "not carried out"]
    if left:
        out.append(_takeaway(
            3, "open", "read", "robustness",
            f"{_count(len(left), 'alternative')} the plan named not carried out.",
            alternatives=[r.get("name") or r.get("analysis") for r in left],
            basis=[_basis("forks", "status", design=r.get("design"), analysis=r.get("analysis"))
                   for r in left],
            figure=_shown("forks"),
        ))  # fmt: skip
    return out


def _t_rest(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """The rest. Text a person or the assistant wrote (a deviation, a purpose, a promise) is
    given in a field beside the takeaway, not in its text."""
    out = []
    for d in h.deviations:
        late = d.get("after_results")
        out.append(_takeaway(
            5 if late and d.get("changes_test") else 3, "warning" if late else "open", "read",
            "limits",
            f"Changed from the locked plan{' after the results were seen' if late else ''}.",
            what=d.get("what"), why=d.get("why"), decided=d.get("by"),
            figure=_shown("deviations"),
        ))  # fmt: skip
    after = [r for r in made["explorations"]["rows"] if r["after_the_reading"]]
    if after:
        out.append(_takeaway(
            3, "open", "read", "robustness",
            f"{_count(len(after), 'analysis', 'analyses')} beside the plan ran after the results "
            "were seen: they may explain the result, they cannot confirm it.",
            purposes=[r["purpose"] for r in after],
            basis=[_basis("explorations", "after_the_reading_count", number=after[0]["number"])]
            + [_basis("explorations", "after_the_reading", number=r["number"]) for r in after],
            figure=_shown("explorations"),
        ))  # fmt: skip
    watched = [r for r in made["explorations"]["rows"] if r["findings"]]
    if watched:
        out.append(_takeaway(
            4, "warning", "read", "robustness",
            f"{_count(len(watched), 'analysis', 'analyses')} beside the plan fitted the locked "
            "model itself, left the prelude's marks incomplete, or reported the runs' numbers "
            "unmarked (the platform's own check): what they read of the results may be more "
            "than the prelude marked as seen.",
            findings=[f for r in watched for f in r["findings"]],
            basis=[_basis("explorations", "findings", number=r["number"]) for r in watched],
            figure=_shown("explorations"),
        ))  # fmt: skip
    missing = [x for x in h.promises if x.get("state") == "not_delivered"]
    if missing:
        out.append(_takeaway(
            3, "open", "package", "limits",
            f"{_count(len(missing), 'promise')} of the plan not delivered.",
            promises=[{"name": x.get("name") or x.get("id"), "why": x.get("why")}
                      for x in missing],
            basis=[_basis("promises", "state", design=x.get("design"), id=x.get("id"))
                   for x in missing],
            figure=_shown("promises"),
        ))  # fmt: skip
    gaps = [x for x in h.found.get("reporting") or [] if x.get("state") != "held"]
    if gaps:
        out.append(_takeaway(
            2, "noted", "package", "limits",
            f"{_count(len(gaps), 'reporting item')} of the reporting guidelines not held.",
            guidelines=h.found.get("guidelines") or [],
            topics=[x.get("topic") for x in gaps], figure=_shown("reporting"),
        ))  # fmt: skip
    if h.results and not h.found.get("literature"):
        out.append(_takeaway(
            2, "noted", "read", "limits",
            "No result was set beside the papers the question read: how it compares with the "
            "literature is not said.", figure=_shown("literature"),
        ))  # fmt: skip
    for a in made["answers"]["rows"]:
        draft = a.get("round_two")
        if draft and not a.get("round_two_approved"):
            changes = ", ".join(draft.get("changes") or []) or "nothing named"
            out.append(_takeaway(
                3, "open", "read", "next",
                f"A second round is drafted for the hypothesis because of "
                f"{draft.get('because')}: it changes {changes} and keeps "
                f"{', '.join(draft.get('keeps') or [])}; rows: {draft.get('rows')}. It runs only "
                "if the researcher approves it.", hypothesis=a["hypothesis"], round_two=draft,
                basis=[_basis("answers", "round_two", member=a["member"])],
                figure=_shown("answers", member=a["member"]), ids=[a["member"], a["design"]],
            ))  # fmt: skip
    return out


TAKEAWAYS = (_t_answers, _t_folds, _t_sensitivity, _t_sealed, _t_secondary, _t_review, _t_forks,
             _t_rest)  # fmt: skip


def _takeaways(h: Held, made: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if not h.handed:
        return [_takeaway(3, "open", "receive", "summary",
                          "No locked design was handed on yet: nothing ran.")]  # fmt: skip
    out = []
    for group in TAKEAWAYS:
        name = group.__name__.removeprefix("_t_")
        out += guard.call(f"takeaways on {name}", lambda g=group: g(h, made), [], h.failed)
    for f in h.failed:  # what failed may have held a warning: never quieter than one
        out.append(_takeaway(
            5, "open", "package", "limits",
            f"The {f['what']} could not be made: what it would have said is unknown, and it may "
            "have been a warning.",
            error=f["error"], figure=_shown(f["analysis"]) if f.get("analysis") else None,
        ))  # fmt: skip
    return sorted(out, key=lambda t: -t["importance"])


# ---- the whole ----------------------------------------------------------------------------------


def _top(takeaways: list[dict[str, Any]]) -> list[dict[str, Any]]:
    answers = [t for t in takeaways if (t.get("figure") or {}).get("analysis")
               in ("answers", "effect")][:2]  # fmt: skip
    # every warning stays on the first screen; the rest fill it up to five
    warnings = [t for t in takeaways if t["importance"] == 5 and t not in answers]
    chosen = [*answers, *warnings]
    return [*chosen, *(t for t in takeaways if t not in chosen)][: max(5, len(chosen))]


def _comparisons(h: Held, made: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sens = made["sensitivity"]["rows"]
    scores = [r for r in made["scores"]["rows"] if r.get("analysis") == "main"]
    return {
        "expected_and_measured": [{k: r.get(k) for k in (
            "result", "size_that_matters", "expected_detectable", "measured_estimate",
            "expected_se", "measured_se", "se_ratio", "expected_power", "measured_power",
            "measured_power_t")} for r in sens],
        "main_and_forks": made["forks"]["rows"],
        "models_and_baseline": [r for r in scores if r.get("role") in ("baseline", "compared")],
        "models_and_rivals": [r for r in scores if r.get("role") in ("rival", "compared")]
        if any(r.get("role") == "rival" for r in scores) else [],
        "development_and_sealed": made["development_and_sealed"]["rows"] or [
            {k: c.get(k) for k in ("design", "part", "status", "scope_rows", "development_rows",
                                   "sealed_rows")} for c in h.coverage],
        "result_and_literature": list(h.found.get("literature") or []),
        "plan_and_done": [{k: x.get(k) for k in ("kind", "id", "name", "state", "why")}
                          for x in h.promises],
    }  # fmt: skip


def take_away(h: Held) -> list[dict[str, Any]]:
    """The files, each with whether it can be made now and, if not, how to make it so."""
    package = h.extra.get("package")
    out = []
    for f in listed():
        available, why = True, None
        if not h.handed:
            available, why = False, "No locked design was handed on yet."
        elif f["name"] == "research-package.zip" and package is None:
            available = False
            why = (
                "No research package is assembled yet: read the results, then assemble it "
                "in the package phase (POST execution/package with a title)."
            )
        out.append({**f, "available": available, "why_not": why})
    return out


def overview(h: Held) -> dict[str, Any]:
    analyses = [_made(h, make) for make in ANALYSES]
    made = {a["key"]: a for a in analyses}
    takeaways = _takeaways(h, made)
    runs = Counter(c.get("status") for c in h.coverage)
    work = {"designs": len(h.designs), "runs_planned": len(h.coverage),
            "runs_finished": runs.get("finished", 0),
            "forks_run": sum(1 for k in h.runs if k[2] is not None),
            "explorations": len(made["explorations"]["rows"]),
            "review_points": len(made["reviews"]["rows"]),
            "deviations": len(h.deviations),
            "rows": h.data.get("rows")}  # fmt: skip
    package = h.extra.get("package")
    answered = [{"hypothesis": a["hypothesis"], "member": a["member"], "answer": a["answer"],
                 "in_words": a["in_words"], "level": a["level"], "results": a["results"],
                 "size_that_matters": a["size_that_matters"]}
                for a in made["answers"]["rows"]]  # fmt: skip
    # the level of what is answered: a first look kept beside a final check does not lower it
    levels = [a["level"] for a in answered] or [r.get("level") for r in h.results]
    level = weakest(levels) if levels else None
    versions = (h.found.get("trace") or {}).get("data_versions") or []
    body = {
        "headline": {
            # one version for the whole family, or none can be named for a number
            "data_version": versions[0]["dataset_sha256"] if len(versions) == 1 else None,
            "data_versions_read": versions,
            "questions": [d.get("question") for d in h.designs],
            "answers": answered,
            "level": level,
            "sealed_opened": h.found.get("seal") is not None,
            "work": work,
        },
        "takeaways": takeaways,
        "journey": timeline.journey(h.visits),
        "analyses": analyses,
        "comparisons": _comparisons(h, made),
        "use": {
            "level": level,
            "levels": sorted({str(r.get("level") or NO_LEVEL) for r in h.results}),
            "ceilings": [
                {"design": d.get("design"), **(d.get("ceiling") or {})} for d in h.designs
            ],
            "limits": list(h.limitations),
            "package": None
            if package is None
            else {k: package.get(k) for k in ("object_id", "version", "sha256", "stale")},
        },  # fmt: skip
        "next": {
            "round_two": [
                {
                    "hypothesis": a["hypothesis"],
                    "draft": a.get("round_two"),
                    "approved": a.get("round_two_approved"),
                }
                for a in made["answers"]["rows"]
                if a.get("round_two")
            ],
            "open_points": [r for r in made["reviews"]["rows"] if not r["taken_up"]],
        },  # fmt: skip
        "failed": list(h.failed),
        "report": h.report,
        "effort": h.effort,
        "take_away": take_away(h),
    }
    top = _top(takeaways)
    first = {
        "what_it_is": "; ".join(str(d.get("question")) for d in h.designs)
        or "No locked design was handed on yet",
        "about": "The locked plan carried out as it was locked, and what its results answer.",
        "what_was_done": f"{work['runs_finished']} of {work['runs_planned']} planned runs "
        f"finished; {_count(work['forks_run'], 'alternative')} run; "
        f"{_count(work['explorations'], 'analysis', 'analyses')} beside the plan; "
        f"{_count(work['review_points'], 'point')} from the independent review",
        "answer": answered,
        "level": level,
        "beside_the_answer": _shown("folds", analysis="main"),
        "most_important": [{k: t.get(k) for k in ("text", "why", "importance", "figure",
                                                  "level")} for t in top],
        "more_takeaways": len(takeaways) - len(top),
        "usable_for": level,
        "what_next": [t["text"] for t in takeaways if t["importance"] >= 3
                      and t["kind"] in ("warning", "open")],
    }  # fmt: skip
    return {"first_screen": first, **body}


#: phase -> the parts it gathered; each is ``(key, read)``
PARTS: dict[str, tuple[tuple[str, Any], ...]] = {
    "receive": (
        ("designs", lambda h: h.designs),
        ("question", lambda h: h.question),
        ("data", lambda h: h.data),
    ),
    "run": (
        ("coverage", lambda h: h.coverage),
        ("runs", lambda h: (h.found.get("trace") or {}).get("runs")),
        ("not_computed", lambda h: h.found.get("not_computed")),
    ),
    "confirm": (
        ("seal", lambda h: h.found.get("seal")),
        ("seal_warnings", lambda h: h.extra.get("seal_warnings")),
    ),
    "read": (
        ("results", lambda h: h.results),
        ("answers", lambda h: h.answers),
        ("explorations", lambda h: h.explored),
        ("reviews", lambda h: h.reviews),
        ("deviations", lambda h: h.deviations),
        ("conclusions", lambda h: h.found.get("conclusions")),
        ("drafts", lambda h: h.found.get("drafts")),
        ("literature", lambda h: h.found.get("literature")),
    ),
    "package": (
        ("figures", lambda h: h.figures),
        ("tables", lambda h: h.tables),
        ("promises", lambda h: h.promises),
        ("reporting", lambda h: h.found.get("reporting")),
        ("limitations", lambda h: h.limitations),
        ("trace", lambda h: h.found.get("trace")),
        ("effort", lambda h: h.effort),
    ),
}


def from_runs(overview: dict[str, Any]) -> bool:
    """Whether an overview holds a number derived from a run's result: a row of an analysis of
    the results, or a takeaway that rests on one. What the rows of the data look like, how many
    there are and what the plan promised do not count."""
    return any(
        a["rows"] and a["key"] not in NOT_FROM_RESULTS for a in overview.get("analyses") or []
    )


def phases_of(h: Held) -> dict[str, Any]:
    done = timeline.by_phase(h.visits)
    out = {}
    for phase, parts in PARTS.items():
        found = []
        for key, read in parts:
            found.append((key, guard.call(f"part {key} of {phase}", lambda r=read: r(h),
                                          None, h.failed)))  # fmt: skip
        out[phase] = {
            "ran": done.get(phase, []),
            "parts": [{"key": k, "section": phase, "data": d} for k, d in found
                      if d not in (None, [], {})],
        }  # fmt: skip
    return out


def results(
    found: dict[str, Any] | None, rows: list[dict[str, Any]], extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """``{phases, overview}`` of the Execution Workspace. ``found``: the contents of its research
    package as they stand (``contents.build``), None when no design is handed on yet; ``rows``:
    its Study Record (``record.record_item``); ``extra``: what the state adds
    (``seal_warnings``, ``running``, ``interrupted``, ``package``)."""
    h = Held(found, rows, extra)
    phases = phases_of(h)  # first: a part that fails is named in the overview's takeaways
    return {"phases": phases, "overview": overview(h)}
