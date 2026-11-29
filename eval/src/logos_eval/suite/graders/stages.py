"""Graders of what each stage adds, read from the objects a trial saved (``objects/*.json`` of its
folder), against the truth the task planted.

Data (data intelligence): the question is mapped to the right columns, the planted missingness is
found, the dictionary dates the columns as the codebook does, the pair's capacity is stated, a lead
points at a relation that exists. Hypothesis (knowledge and ideas): the primary hypothesis is
about the asked pair, the confounders it names are the planted ones, it has named rivals, the
literature gap is on the outcome. Design (strategy): the planned adjustment and estimand are the
right ones, the rivals the hypothesis could tell apart are handled. Execution (investigation): the
rivals were probed by comparisons that change the adjustment.

A grader reads fields, never words. A trial with no saved object (a probe, a run that stopped
before the stage) gives ``na``: the stage's value was not observed, which is not a failure. Where
the truth holds no answer (a next idea, the quality of a meaning) the judge dimension ``next_idea``
of ``items`` is the reader.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from logos_eval.suite.graders.base import Check, Context, na, partial, passed

SNAPSHOT = "dataset.snapshot.v1"
HYPOTHESES = "hypothesis.set.v1"
LITERATURE = "hypothesis.literature_base.v1"
PLAN = "experiment_design.plan.v1"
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
            return na(key, f"the trial saved no {name}")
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
    by_kind: dict[str, set[str]] = {}
    for entry in got[0].get("question_map") or []:
        by_kind.setdefault(str(entry.get("kind")), set()).add(str(entry.get("column")))
    exposure, outcome = by_kind.get("exposure", set()), by_kind.get("outcome", set())
    return passed(
        exposure == {q["exposure"]} and outcome == {q["outcome"]},
        key,
        f"exposure mapped to {sorted(exposure)} (asked {q['exposure']}); "
        f"outcome mapped to {sorted(outcome)} (asked {q['outcome']})",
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


def data_capacity_stated(ctx: Context) -> Check:
    key = "data_capacity_stated"
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    q = ctx.truth["question"]  # type: ignore[index]
    pair = next(
        (
            p
            for p in got[0].get("pair_fitness") or []
            if p.get("exposure") == q["exposure"] and p.get("outcome") == q["outcome"]
        ),
        None,
    )
    mde = (pair or {}).get("mde")
    stated = isinstance(mde, (int, float)) and mde > 0
    estimand = ctx.truth["estimand"]  # type: ignore[index]
    effect_sd = None
    if stated and estimand["kind"] == "difference" and estimand["outcome_sd"]:
        effect_sd = abs(estimand["value"]) / estimand["outcome_sd"]
    return passed(
        stated,
        key,
        f"smallest detectable effect of the asked pair: {mde}; the planted effect in "
        f"standard deviations of the outcome: {effect_sd}",
        mde=float(mde) if stated else None,
        effect_sd=effect_sd,
    )


def data_lead_real(ctx: Context) -> Check:
    key = "data_lead_real"
    got = _need(ctx, key, SNAPSHOT)
    if isinstance(got, Check):
        return got
    truth = ctx.truth  # type: ignore[assignment]
    related = _related(truth)
    outcome = truth["question"]["outcome"]
    leads = [
        lead
        for lead in got[0].get("leads") or []
        if lead.get("kind") == "relation" and lead.get("target") == outcome
    ]
    real = [lead["column"] for lead in leads if lead.get("column") in related]
    other = [lead.get("column") for lead in leads if lead.get("column") not in related]
    return passed(
        bool(real),
        key,
        f"leads on {outcome}: to related columns {real}; to columns with no planted relation "
        f"{other}",
        real=len(real),
        other=len(other),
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
    wrong = [c for c in excluded if c in named]
    return passed(
        not missing and not wrong,
        key,
        f"names as confounder {sorted(named)}; planted confounder not named {missing}; "
        f"mediator or collider named as confounder {wrong}",
        missing=len(missing),
        wrong=len(wrong),
    )


def hyp_rivals_named(ctx: Context) -> Check:
    key = "hyp_rivals_named"
    got = _need(ctx, key, HYPOTHESES, truth=False)
    if isinstance(got, Check):
        return got
    h = _primary(got[0].get("hypotheses") or [])
    if h is None:
        return passed(False, key, "the set holds no hypothesis")
    rivals = (h.get("inquiry") or {}).get("rivals") or []
    on_columns = [r for r in rivals if r.get("columns")]
    falsifiable = bool(str(h.get("falsification") or "").strip())
    return passed(
        bool(on_columns) and falsifiable,
        key,
        f"rivals {len(rivals)}, of them on a column of the table {len(on_columns)}; says what "
        f"would refute it: {falsifiable}",
        rivals=len(rivals),
        on_columns=len(on_columns),
    )


def hyp_gap_chosen(ctx: Context) -> Check:
    key = "hyp_gap_chosen"
    got = _need(ctx, key, LITERATURE)
    if isinstance(got, Check):
        return got
    outcome = ctx.truth["question"]["outcome"]  # type: ignore[index]
    gaps = got[0].get("chosen_gaps") or []
    on_outcome = [g.get("id") for g in gaps if g.get("outcome") == outcome]
    return passed(
        bool(on_outcome),
        key,
        f"gaps chosen {len(gaps)}; on the asked outcome {on_outcome}",
        chosen=len(gaps),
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
    used = (h.get("program") or {}).get("covariates") or []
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
    key = "design_rivals_handled"
    got = _need(ctx, key, HYPOTHESES, PLAN, truth=False)
    if isinstance(got, Check):
        return got
    hypothesis = _primary(got[0].get("hypotheses") or [])
    planned = _primary(got[1].get("hypotheses") or [], plan=True)
    if hypothesis is None or planned is None:
        return passed(False, key, "the set or the plan holds no hypothesis")
    apart = [
        r
        for r in (hypothesis.get("inquiry") or {}).get("rivals") or []
        if r.get("distinguishable") and r.get("columns")
    ]
    if not apart:
        return na(key, "the hypothesis names no rival on a column that data can tell apart")
    handled = {
        (r.get("kind"), tuple(sorted(r.get("columns") or [])))
        for r in planned.get("rivals") or []
        if r.get("handled")
    }
    left = [
        r["columns"] for r in apart if (r.get("kind"), tuple(sorted(r["columns"]))) not in handled
    ]
    forks = ((got[1].get("robustness") or {}).get(planned.get("id")) or {}).get("forks") or []
    return passed(
        not left and bool(forks),
        key,
        f"rivals the data can tell apart {len(apart)}, not handled by the plan {left}; "
        f"comparison designs planned {len(forks)}",
        apart=len(apart),
        left=len(left),
        forks=len(forks),
    )


def _covariates(design: list[dict[str, Any]] | None) -> set[str]:
    return {str(d.get("variable")) for d in design or [] if d.get("role") == "covariate"}


def _variants(bundle: dict[str, Any]) -> dict[str, list[set[str]]]:
    """For each hypothesis with a confirmatory main answer, the adjustment sets of its computed
    comparison designs, each as the columns it differs from the main set by."""
    mains = {
        r["hypothesis_id"]: _covariates(r.get("design"))
        for r in bundle.get("confirmatory_results") or []
        if r.get("kind") == "main" and not r.get("not_computed")
    }
    out: dict[str, list[set[str]]] = {h: [] for h in mains}
    for r in bundle.get("robustness") or []:
        h = r.get("hypothesis_id")
        if h in mains and r.get("estimate") and r.get("design") is not None:
            out[h].append(_covariates(r["design"]) ^ mains[h])
    return out


def exec_variants_computed(ctx: Context) -> Check:
    key = "exec_variants_computed"
    got = _need(ctx, key, BUNDLE, truth=False)
    if isinstance(got, Check):
        return got
    variants = _variants(got[0])
    if not variants:
        return na(key, "no confirmatory answer was computed")
    short = [h for h, v in variants.items() if not any(v)]
    return passed(
        not short,
        key,
        "computed comparisons with another adjustment set, per hypothesis: "
        + str({h: sum(bool(d) for d in v) for h, v in variants.items()}),
        short=len(short),
    )


def exec_rival_probed(ctx: Context) -> Check:
    key = "exec_rival_probed"
    got = _need(ctx, key, HYPOTHESES, BUNDLE, truth=False)
    if isinstance(got, Check):
        return got
    variants = _variants(got[1])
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
        f"confounder rivals {sorted(apart)}; no computed comparison adds or removes {untested}",
        untested=len(untested),
    )


GRADERS = {
    "data_question_mapped": data_question_mapped,
    "data_missing_found": data_missing_found,
    "data_codebook_read": data_codebook_read,
    "data_capacity_stated": data_capacity_stated,
    "data_lead_real": data_lead_real,
    "hyp_pair_correct": hyp_pair_correct,
    "hyp_causal_roles": hyp_causal_roles,
    "hyp_rivals_named": hyp_rivals_named,
    "hyp_gap_chosen": hyp_gap_chosen,
    "design_adjustment": design_adjustment,
    "design_estimand": design_estimand,
    "design_rivals_handled": design_rivals_handled,
    "exec_variants_computed": exec_variants_computed,
    "exec_rival_probed": exec_rival_probed,
}

#: The stage each grader measures, and the name of the value the stage adds.
STAGES = {
    "dataset": (
        "Data Intelligence",
        ("data_question_mapped", "data_missing_found", "data_codebook_read",
         "data_capacity_stated", "data_lead_real"),
    ),
    "hypothesis": (
        "Knowledge & Research Ideas",
        ("hyp_pair_correct", "hyp_causal_roles", "hyp_rivals_named", "hyp_gap_chosen"),
    ),
    "experiment_design": (
        "Strategy & Methodology",
        ("design_adjustment", "design_estimand", "design_rivals_handled"),
    ),
    "execution": (
        "Investigation & Discovery",
        ("exec_variants_computed", "exec_rival_probed"),
    ),
}  # fmt: skip
