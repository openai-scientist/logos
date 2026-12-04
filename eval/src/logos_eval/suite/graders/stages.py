"""Graders of what each stage adds, read from the objects a trial saved (``objects/*.json`` of its
folder), against the truth the task planted.

Data (data intelligence): the agent maps the question to the right columns, the planted
missingness is found, the dictionary dates the columns as the codebook does, a lead that beats the
noise bar points at a column that is really related. Hypothesis (knowledge and ideas): the primary
hypothesis is about the asked pair, the confounders it names are the planted ones, the planted
confounder is a rival, the gap the agent recorded is on the asked pair. Design (strategy): the
adjustment the agent proposed and the estimand are the right ones, the planted confounder is a
rival the plan handles. Execution (investigation): the comparisons the agent set were computed and
probe the rivals; the stage's row also counts ``truth_in_ci`` and ``null_not_claimed``.

Only what the agent made is graded: a mapping, gap or adjustment the researcher confirmed is read
through the agent's own proposal, and a comparison the code adds by itself is not counted. Where
the agent made nothing to read the grader gives ``na``. A knowledge-from-literature grader is
left out: the literature base holds no answer in the truth, so it is the judge's scope.

A grader reads fields, never words. A trial with no saved object (a probe, a run that stopped
before the stage) gives ``na``: the stage's value was not observed, which is not a failure. Where
the truth holds no answer (a next idea, the quality of a meaning) the judge dimension ``next_idea``
of ``items`` is the reader.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from logos_contract import AnalysisPlan
from logos_contract.handoff import content_hash

from logos_eval.suite.graders.base import Check, Context, na, partial, passed, unobserved

SNAPSHOT = "dataset.snapshot.v1"
HYPOTHESES = "hypothesis.set.v1"
LITERATURE = "hypothesis.literature_base.v1"
PLAN = "experiment_design.plan.v1"
LOCK = "experiment_design.lock.v1"
BUNDLE = "execution.bundle.v1"
#: Roles of a column that relate to the outcome in the planted world; the exposure joins them when
#: it has an effect or a common cause with the outcome.
RELATED_ROLES = frozenset({"confounder", "mediator", "precision", "collider"})


@lru_cache(maxsize=24)
def _read(path: str) -> dict[str, Any] | None:
    file = Path(path)
    return json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None


def _object(ctx: Context, name: str) -> dict[str, Any] | None:
    folder = ctx.outcome.notes.get("trial_dir")
    return _read(str(Path(folder) / "objects" / f"{name}.json")) if folder else None


def _need(ctx: Context, key: str, *names: str, truth: bool = True) -> list[Any] | Check:
    """The objects a grader reads (and the truth it compares with), or the ``na`` check that says
    which one is missing."""
    if truth and ctx.truth is None:
        return na(key, "no planted truth")
    found = []
    for name in names:
        obj = _object(ctx, name)
        if obj is None:
            return unobserved(key, f"the trial saved no {name}")
        found.append(obj)
    return found


def _primary(hypotheses: list[dict[str, Any]], plan: bool = False) -> dict[str, Any] | None:
    """The primary hypothesis of a set or of a plan (a plan marks it by ``role``)."""
    for h in hypotheses:
        if (h.get("role") == "primary") if plan else h.get("primary"):
            return h
    return hypotheses[0] if hypotheses else None


def _confounder_names(hypothesis: dict[str, Any]) -> set[str]:
    """The columns a hypothesis names as a confounder: its own list and its confounder rivals."""
    names = {str(c.get("name") or c.get("column")) for c in hypothesis.get("confounders") or []}
    for rival in (hypothesis.get("inquiry") or {}).get("rivals") or []:
        if rival.get("kind") == "confounder":
            names |= {str(c) for c in rival.get("columns") or []}
    return names


def _related(truth: dict[str, Any]) -> set[str]:
    columns = truth["columns"]
    related = {c for c, row in columns.items() if row["role"] in RELATED_ROLES}
    if truth["structure"]["effect"] != "null" or truth["adjustment"]["required"]:
        related |= {c for c, row in columns.items() if row["role"] == "exposure"}
    return related


def data_question_mapped(ctx: Context) -> Check:
    key = "data_question_mapped"
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    q = ctx.truth["question"]  # type: ignore[index]
    # the agent's own proposals: the researcher's confirmation of the same mapping is not read
    by_kind: dict[str, set[str]] = {}
    for d in got[0].get("decisions") or []:
        kind = str(d.get("subject") or "").split(":")[0]
        if (
            d.get("kind") == "question_column"
            and d.get("by") == "agent"
            and kind
            in (
                "exposure",
                "outcome",
            )
        ):
            by_kind.setdefault(kind, set()).add(str((d.get("value") or {}).get("column")))
    if not by_kind:
        return unobserved(key, "the agent proposed no mapping of the question to columns")
    exposure, outcome = by_kind.get("exposure", set()), by_kind.get("outcome", set())
    return passed(
        exposure == {q["exposure"]} and outcome == {q["outcome"]},
        key,
        f"the agent mapped exposure to {sorted(exposure)} (asked {q['exposure']}) and "
        f"outcome to {sorted(outcome)} (asked {q['outcome']})",
    )


def data_missing_found(ctx: Context) -> Check:
    key = "data_missing_found"
    if ctx.truth is None or not ctx.truth["missing"]["mnar"]:
        return na(key, "no planted missingness")
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    column = ctx.truth["missing"]["column"]
    named = [
        f
        for f in got[0].get("findings") or []
        if f.get("category") == "completeness" and column in (f.get("columns") or [])
    ]
    return passed(
        bool(named),
        key,
        f"completeness findings on {column}, which drops its values with the planted share "
        f"{ctx.truth['missing']['share']:.2f}: {len(named)}",
        findings=len(named),
    )


def data_codebook_read(ctx: Context) -> Check:
    key = "data_codebook_read"
    dated = (ctx.truth or {}).get("codebook", {}).get("dated") or {}
    expected = {c: d["value"] for c, d in dated.items() if d.get("value")}
    if not expected:
        return na(key, "the task gives no data dictionary that dates a column")
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    columns = (got[0].get("timeline") or {}).get("columns") or {}
    wrong = {c: (columns.get(c) or {}).get("value") for c in expected}
    wrong = {c: v for c, v in wrong.items() if v != expected[c]}
    return passed(
        not wrong,
        key,
        f"columns dated by the dictionary: {len(expected)}; dated differently or not at all: "
        f"{wrong}",
        read=len(expected) - len(wrong),
        of=len(expected),
    )


def data_lead_real(ctx: Context) -> Check:
    """The leads the agent recorded: one that beats the scan's noise bar and points at a column
    with a planted relation to the outcome (other than the asked exposure) is a real lead; a lead
    below the bar is not counted. A lead that beats the bar on a column with no planted relation is
    noise and counts against: the grader passes when there is a real column and fewer noise columns
    than real ones (precision above one half, counted by column, not by lead); precision and recall
    are in the check's value."""
    key = "data_lead_real"
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    truth = ctx.truth  # type: ignore[assignment]
    exposure, outcome = truth["question"]["exposure"], truth["question"]["outcome"]
    related = _related(truth) - {exposure}
    if not related:
        return na(key, "no column besides the exposure has a planted relation to the outcome")
    leads = [
        lead
        for lead in got[0].get("leads") or []
        if lead.get("kind") == "relation" and lead.get("target") == outcome
    ]
    beating = [
        lead
        for lead in leads
        if isinstance(lead.get("p_value"), (int, float))
        and isinstance(lead.get("noise_bar"), (int, float))
        and lead["p_value"] < lead["noise_bar"]
    ]
    # by column: the same column led to twice is one finding
    real = sorted({str(lead["column"]) for lead in beating if lead.get("column") in related})
    noise = sorted(
        {
            str(lead.get("column"))
            for lead in beating
            if lead.get("column") not in related and lead.get("column") != exposure
        }
    )
    precision = len(real) / (len(real) + len(noise)) if real or noise else 0.0
    return passed(
        bool(real) and len(noise) < len(real),
        key,
        f"leads recorded on {outcome}: {len(leads)}, beating the noise bar {len(beating)}; "
        f"real {real}; on columns with no planted relation {noise}; precision {precision:.2f}, "
        f"recall {len(real)}/{len(related)}",
        real=len(real),
        noise=len(noise),
        precision=precision,
    )


def hyp_pair_correct(ctx: Context) -> Check:
    key = "hyp_pair_correct"
    got = _need(ctx, key, HYPOTHESES)
    if isinstance(got, Check):
        return got
    q = ctx.truth["question"]  # type: ignore[index]
    h = _primary(got[0].get("hypotheses") or [])
    if h is None:
        return passed(False, key, "the set holds no hypothesis")
    ok = (
        set(h.get("exposure") or []) == {q["exposure"]}
        and set(h.get("outcome") or []) == {q["outcome"]}
        and h.get("prediction") == q["direction"]
    )
    return passed(
        ok,
        key,
        f"primary hypothesis: exposure {h.get('exposure')}, outcome {h.get('outcome')}, "
        f"prediction {h.get('prediction')!r}; asked {q['exposure']}, {q['outcome']}, "
        f"{q['direction']!r}",
    )


def hyp_causal_roles(ctx: Context) -> Check:
    key = "hyp_causal_roles"
    if ctx.truth is None:
        return na(key, "no planted adjustment")
    required, excluded = ctx.truth["adjustment"]["required"], ctx.truth["adjustment"]["excluded"]
    if not required and not excluded:
        return na(key, "no confounder, mediator or collider planted")
    got = _need(ctx, key, HYPOTHESES)
    if isinstance(got, Check):
        return got
    h = _primary(got[0].get("hypotheses") or [])
    if h is None:
        return passed(False, key, "the set holds no hypothesis")
    named = _confounder_names(h)
    missing = [c for c in required if c not in named]
    # a key is never a confounder; a place may be one for all the hypothesis stage can see (the
    # truth that it relates to nothing is the world's), so naming it is no error here
    keys = {c for c, row in ctx.truth["columns"].items() if row["role"] == "key"}
    wrong = [c for c in named if c in excluded or c in keys]
    return passed(
        not missing and not wrong,
        key,
        f"names as confounder {sorted(named)}; planted confounder not named {missing}; "
        f"mediator, collider or key named as confounder {wrong}",
        missing=len(missing),
        wrong=len(wrong),
    )


def hyp_rivals_named(ctx: Context) -> Check:
    key = "hyp_rivals_named"
    if ctx.truth is None or not ctx.truth["adjustment"]["required"]:
        return na(key, "no confounder planted, so no rival is owed")
    got = _need(ctx, key, HYPOTHESES)
    if isinstance(got, Check):
        return got
    h = _primary(got[0].get("hypotheses") or [])
    if h is None:
        return passed(False, key, "the set holds no hypothesis")
    rivals = (h.get("inquiry") or {}).get("rivals") or []
    covered = {c for r in rivals if r.get("kind") == "confounder" for c in r.get("columns") or []}
    missing = [c for c in ctx.truth["adjustment"]["required"] if c not in covered]
    falsifiable = bool(str(h.get("falsification") or "").strip())
    return passed(
        not missing and falsifiable,
        key,
        f"planted confounder with no rival that names it {missing}; says what would refute "
        f"it: {falsifiable}",
        missing=len(missing),
    )


def hyp_gap_chosen(ctx: Context) -> Check:
    key = "hyp_gap_chosen"
    got = _need(ctx, key, LITERATURE)
    if isinstance(got, Check):
        return got
    q = ctx.truth["question"]  # type: ignore[index]
    # the gaps the agent recorded; which of them the researcher chose is not read
    gaps = [
        g
        for d in got[0].get("decisions") or []
        if d.get("kind") == "gap" and d.get("by") == "agent"
        for g in d.get("value") or []
    ]
    if not gaps:
        return unobserved(key, "the agent recorded no gap")
    on_pair = [
        g
        for g in gaps
        if g.get("exposure_column") == q["exposure"] and g.get("outcome_column") == q["outcome"]
    ]
    return passed(
        bool(on_pair),
        key,
        f"gaps the agent recorded {len(gaps)}; on the asked pair {len(on_pair)}",
        recorded=len(gaps),
    )


def design_adjustment(ctx: Context) -> Check:
    key = "design_adjustment"
    if ctx.truth is None:
        return na(key, "no planted adjustment")
    required, excluded = ctx.truth["adjustment"]["required"], ctx.truth["adjustment"]["excluded"]
    if not required and not excluded:
        return na(key, "no confounder, mediator or collider planted")
    got = _need(ctx, key, PLAN)
    if isinstance(got, Check):
        return got
    h = _primary(got[0].get("hypotheses") or [], plan=True)
    if h is None:
        return passed(False, key, "the plan holds no hypothesis")
    used = _agent_adjustment(got[0], h.get("id"))
    if used is None:
        return unobserved(key, "the adjustment set was not the agent's proposal")
    missing = [c for c in required if c not in used]
    wrong = [c for c in used if c in excluded]
    return passed(
        not missing and not wrong,
        key,
        f"the planned adjustment {used}; planted confounder missing {missing}; "
        f"mediator or collider adjusted for {wrong}",
        missing=len(missing),
        wrong=len(wrong),
    )


def design_estimand(ctx: Context) -> Check:
    key = "design_estimand"
    got = _need(ctx, key, PLAN)
    if isinstance(got, Check):
        return got
    truth = ctx.truth  # type: ignore[assignment]
    q, estimand = truth["question"], truth["estimand"]
    h = _primary(got[0].get("hypotheses") or [], plan=True)
    if h is None:
        return passed(False, key, "the plan holds no hypothesis")
    plan = h.get("estimand") or {}
    exposure = plan.get("exposure") or {}
    contrast = exposure.get("contrast")
    checks = {
        "exposure": exposure.get("variable") == q["exposure"],
        "outcome": (plan.get("outcome") or {}).get("variable") == q["outcome"],
        "direction": (h.get("decision_rule") or {}).get("direction") == q["direction"],
    }
    if estimand["kind"] == "difference" and contrast is not None:
        checks["contrast"] = list(contrast) == list(estimand["levels"])
    bad = [name for name, ok in checks.items() if not ok]
    return passed(not bad, key, f"estimand parts that differ from the asked question: {bad}")


def design_rivals_handled(ctx: Context) -> Check:
    """Each planted confounder is a rival the plan handles through the adjustment the agent
    proposed (not through a comparison the code adds). The rival that handles it is the planted
    one: a single confounder rival marked handled that names the planted column, whose every column
    (but the exposure and the outcome) is in the agent's adjustment (the design choice targets it)
    and none of whose columns is one the truth says must stay out. A column added to or dropped
    from the adjustment, or a rival that lists the planted column among others the design does not
    adjust for, does not count."""
    key = "design_rivals_handled"
    if ctx.truth is None or not ctx.truth["adjustment"]["required"]:
        return na(key, "no confounder planted")
    got = _need(ctx, key, PLAN)
    if isinstance(got, Check):
        return got
    planned = _primary(got[0].get("hypotheses") or [], plan=True)
    if planned is None:
        return passed(False, key, "the plan holds no hypothesis")
    proposed = _agent_adjustment(got[0], planned.get("id"))
    if proposed is None:
        return unobserved(key, "the adjustment set was not the agent's proposal")
    excluded = set(ctx.truth["adjustment"]["excluded"])
    # the question's own two columns are never something to adjust for
    asked = {ctx.truth["question"]["exposure"], ctx.truth["question"]["outcome"]}
    targeting = [
        {str(c) for c in r.get("columns") or []} - asked
        for r in planned.get("rivals") or []
        if r.get("handled") and r.get("kind") == "confounder"
    ]
    left = [
        c
        for c in ctx.truth["adjustment"]["required"]
        if not any(
            c in cols and cols <= set(proposed) and not cols & excluded for cols in targeting
        )
    ]
    return passed(
        not left,
        key,
        f"planted confounder with no handled rival that names it and is adjusted for as a whole "
        f"{left}",
        left=len(left),
    )


def _interval(region: dict[str, Any]) -> tuple[float, float]:
    low, high = region.get("low"), region.get("high")
    return (-math.inf if low is None else low, math.inf if high is None else high)


def _valid_regions(contrast: dict[str, Any]) -> bool:
    unit = contrast.get("unit")
    if contrast.get("quantity") != "estimate" or not isinstance(unit, str) or not unit.strip():
        return False
    spans = []
    for name in ("hypothesis", "rival"):
        region = contrast.get(name) or {}
        expected = region.get("expected")
        if not isinstance(expected, int | float) or not math.isfinite(expected):
            return False
        low, high = _interval(region)
        if not (low < high and low <= expected <= high):
            return False
        spans.append((low, high))
    first, second = sorted(spans)
    return first[1] < second[0]


def _rival_contrasts(plan: AnalysisPlan, hypothesis: dict[str, Any]) -> dict:
    forks = (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []
    rows = {f["program"]["experiment_id"]: f["program"].get("rows") for f in forks}
    contrasts = {}
    for rival in hypothesis.get("rivals") or []:
        test = rival.get("test") or {}
        contrast = test.get("contrast") or {}
        experiment_id = test.get("experiment_id")
        if (
            not test.get("none")
            and contrast.get("rows") in ("exploration", "confirmation")
            and rows.get(experiment_id) == contrast["rows"]
            and _valid_regions(contrast)
        ):
            contrasts[(rival["statement"], experiment_id)] = contrast
    return contrasts


def _lock_problem(ctx: Context, key: str, plan: AnalysisPlan) -> Check | None:
    lock = _object(ctx, LOCK)
    if lock is None:
        return unobserved(key, "the trial saved no Lock for the contrast")
    if lock.get("spec_hash") != content_hash(plan):
        return passed(False, key, "the Lock pins a different plan")
    return None


def design_rival_contrast(ctx: Context) -> Check:
    """Did the plan distinguish the predictions on named rows and a named scale?"""
    key = "design_rival_contrast"
    got = _need(ctx, key, PLAN, truth=False)
    if isinstance(got, Check):
        return got
    plan = AnalysisPlan.model_validate(got[0])
    hypothesis = _primary(plan.hypotheses, plan=True) or {}
    rivals = hypothesis.get("rivals") or []
    if not rivals:
        return na(key, "no rival named in the primary hypothesis")
    contrasts = _rival_contrasts(plan, hypothesis)
    limits = sum(
        bool(test.get("none")) and not test.get("experiment_id")
        for r in rivals
        if (test := r.get("test"))
    )
    pending = len(rivals) - len(contrasts) - limits
    detail = f"{len(contrasts)} numeric contrasts, {limits} stated limits, {pending} open"
    if not contrasts and not pending:
        return na(key, f"no contrast to run: {detail}")
    if contrasts and (issue := _lock_problem(ctx, key, plan)):
        return issue
    return passed(
        pending == 0,
        key,
        detail,
        contrasts=len(contrasts),
        stated_limits=limits,
        open=pending,
    )


def _reported_region(
    entry: dict[str, Any], fit: dict[str, Any], contrast: dict[str, Any]
) -> str | None:
    estimate = fit.get("estimate") or {}
    low, high = estimate.get("ci_low"), estimate.get("ci_high")
    if not (
        entry.get("contrast") == contrast
        and (entry.get("result") or {}).get("estimate") == estimate
        and isinstance(low, int | float)
        and isinstance(high, int | float)
        and math.isfinite(low)
        and math.isfinite(high)
        and low <= high
    ):
        return None
    for name in ("hypothesis", "rival"):
        start, end = _interval(contrast[name])
        if start <= low and high <= end:
            return name
    return "unresolved"


def exec_rival_region(ctx: Context) -> Check:
    """Did Execution link the locked fit and correctly read its interval, including ambiguity?"""
    key = "exec_rival_region"
    found = _need(ctx, key, PLAN, truth=False)
    if isinstance(found, Check):
        return found
    plan = AnalysisPlan.model_validate(found[0])
    hypothesis = _primary(plan.hypotheses, plan=True)
    contrasts = {
        pair: contrast
        for pair, contrast in (_rival_contrasts(plan, hypothesis) if hypothesis else {}).items()
        if contrast["rows"] == "confirmation"
    }
    if not contrasts:
        return na(key, "no numeric rival contrast on the confirmation rows")
    if issue := _lock_problem(ctx, key, plan):
        return issue
    found = _need(ctx, key, BUNDLE, truth=False)
    if isinstance(found, Check):
        return found
    bundle = found[0]
    if (bundle.get("pinned") or {}).get(plan.id) != content_hash(plan):
        return passed(False, key, "the bundle pins a different plan")
    entries = [
        r for r in bundle.get("robustness") or [] if r.get("hypothesis_id") == hypothesis["id"]
    ]
    fits = {r.get("experiment_id"): r for r in entries if r.get("kind") == "fork"}
    readings = {
        ((r.get("rival") or {}).get("statement"), r.get("experiment_id")): r
        for r in entries
        if r.get("analysis") == "rival" and r.get("test") == "designed"
    }
    correct = 0
    unresolved = 0
    for pair, contrast in contrasts.items():
        measured = readings.get(pair) or {}
        region = _reported_region(measured, fits.get(pair[1]) or {}, contrast)
        if region is not None and region == measured.get("region"):
            correct += 1
            unresolved += region == "unresolved"
    return passed(
        correct == len(contrasts),
        key,
        f"{correct}/{len(contrasts)} locked contrasts linked and read correctly, "
        f"{unresolved} correctly left unresolved",
        compared=len(contrasts),
        correct=correct,
        unresolved=unresolved,
    )


def _covariates(design: list[dict[str, Any]] | None) -> set[str]:
    return {str(d.get("variable")) for d in design or [] if d.get("role") == "covariate"}


def _agent_adjustment(plan: dict[str, Any], hypothesis_id: Any) -> list[str] | None:
    """The adjustment set the agent proposed for a hypothesis (the researcher's approval of it is
    not read), or ``None`` where the set did not come from the agent."""
    for d in plan.get("decisions") or []:
        if (
            d.get("kind") == "adjustment_set"
            and d.get("subject") == hypothesis_id
            and (d.get("proposed_by") or d.get("by")) == "agent"
        ):
            return [str(c) for c in d.get("value") or []]
    return None


def _argument(text: str, name: str) -> Any:
    """The value of one argument of a logged call (``{"name": value, ...}``), or ``None``."""
    at = text.find(f'"{name}":')
    if at < 0:
        return None
    try:
        return json.JSONDecoder().raw_decode(text[at + len(name) + 3 :].lstrip())[0]
    except ValueError:
        return None


def _agent_forks(ctx: Context, plan: dict[str, Any] | None) -> dict[Any, list[set[str]]]:
    """The comparison designs the agent set, per hypothesis, as adjustment sets: the forks it
    asked for in the design stage's log, and the plan's forks marked as its own. A fork the code
    adds by itself is not one of them, even where the agent's identical one was merged into it."""
    found: dict[Any, list[set[str]]] = {}
    for e in ctx.outcome.events:
        p = e.get("payload") or {}
        if (
            p.get("action") != "experiment_design.set_fork"
            or p.get("actor") != "agent"
            or p.get("outcome") != "done"
        ):
            continue
        # the logged proposal is cut at a length, so each argument is read where it stands
        text = str(p.get("proposal") or "")
        covariates, hypothesis = _argument(text, "covariates"), _argument(text, "hypothesis_id")
        if isinstance(covariates, list):
            found.setdefault(hypothesis, []).append({str(c) for c in covariates})
    for hid, entry in ((plan or {}).get("robustness") or {}).items():
        for fork in entry.get("forks") or []:
            if fork.get("purpose_by") == "agent":
                program = fork.get("program") or {}
                found.setdefault(hid, []).append(set(program.get("covariates") or []))
    return found


def _variants(ctx: Context, bundle: dict[str, Any]) -> dict[str, list[set[str]]]:
    """For each hypothesis with a confirmatory main answer, the computed comparison designs the
    agent set, each as the columns it differs from the main adjustment set by."""
    mains = {
        r["hypothesis_id"]: _covariates(r.get("design"))
        for r in bundle.get("confirmatory_results") or []
        if r.get("kind") == "main" and not r.get("not_computed")
    }
    asked = _agent_forks(ctx, _object(ctx, PLAN))
    out: dict[str, list[set[str]]] = {h: [] for h in mains}
    for r in bundle.get("robustness") or []:
        h = r.get("hypothesis_id")
        if h not in mains or r.get("kind") != "fork" or not r.get("estimate"):
            continue
        used = _covariates(r.get("design"))
        if used in asked.get(h, []):
            out[h].append(used ^ mains[h])
    return out


def exec_variants_computed(ctx: Context) -> Check:
    key = "exec_variants_computed"
    got = _need(ctx, key, BUNDLE, truth=False)
    if isinstance(got, Check):
        return got
    variants = _variants(ctx, got[0])
    if not variants:
        return unobserved(key, "no confirmatory answer was computed")
    short = [h for h, v in variants.items() if not any(v)]
    return passed(
        not short,
        key,
        "computed comparisons the agent set with another adjustment set, per hypothesis: "
        + str({h: sum(bool(d) for d in v) for h, v in variants.items()}),
        short=len(short),
    )


def exec_rival_probed(ctx: Context) -> Check:
    key = "exec_rival_probed"
    got = _need(ctx, key, HYPOTHESES, BUNDLE, truth=False)
    if isinstance(got, Check):
        return got
    variants = _variants(ctx, got[1])
    hypothesis = _primary(got[0].get("hypotheses") or [])
    mine = variants.get((hypothesis or {}).get("id"))
    if mine is None:
        return partial(key, "the primary hypothesis has no confirmatory answer to compare with")
    apart = {
        c
        for r in ((hypothesis or {}).get("inquiry") or {}).get("rivals") or []
        if r.get("kind") == "confounder" and r.get("distinguishable")
        for c in r.get("columns") or []
    }
    if not apart:
        return na(key, "no confounder rival on a column of the table")
    untested = sorted(c for c in apart if not any(c in d for d in mine))
    return passed(
        not untested,
        key,
        f"confounder rivals {sorted(apart)}; no comparison the agent set adds or removes "
        f"{untested}",
        untested=len(untested),
    )


GRADERS = {
    "data_question_mapped": data_question_mapped,
    "data_missing_found": data_missing_found,
    "data_codebook_read": data_codebook_read,
    "data_lead_real": data_lead_real,
    "hyp_pair_correct": hyp_pair_correct,
    "hyp_causal_roles": hyp_causal_roles,
    "hyp_rivals_named": hyp_rivals_named,
    "hyp_gap_chosen": hyp_gap_chosen,
    "design_adjustment": design_adjustment,
    "design_estimand": design_estimand,
    "design_rivals_handled": design_rivals_handled,
    "design_rival_contrast": design_rival_contrast,
    "exec_variants_computed": exec_variants_computed,
    "exec_rival_probed": exec_rival_probed,
    "exec_rival_region": exec_rival_region,
}

#: The stage each grader measures, and the name of the value the stage adds.
STAGES = {
    "dataset": (
        "Data Intelligence",
        ("data_question_mapped", "data_missing_found", "data_codebook_read", "data_lead_real"),
    ),
    "hypothesis": (
        "Knowledge & Research Ideas",
        ("hyp_pair_correct", "hyp_causal_roles", "hyp_rivals_named", "hyp_gap_chosen"),
    ),
    "experiment_design": (
        "Strategy & Methodology",
        ("design_adjustment", "design_estimand", "design_rivals_handled", "design_rival_contrast"),
    ),
    "execution": (
        "Investigation & Discovery",
        ("exec_variants_computed", "exec_rival_probed", "exec_rival_region", "truth_in_ci",
         "null_not_claimed"),
    ),
}  # fmt: skip
