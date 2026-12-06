"""The sixteen questions an experiment result package has to answer, each as a yes or no of the
package's own typed fields, and whether the fields agree with one another.

A question is answered when the fields that carry its answer are filled; it is consistent when no
field contradicts another (an interval that does not hold its estimate, a claim the interval does
not bear, a lock later than the result it fixes). Nothing here reads a sentence.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from logos_eval.suite import erp as E
from logos_eval.suite.graders.base import Check, Context, passed

#: (answered, consistent or None when there is nothing to compare, detail)
Answer = tuple[bool, bool | None, str]


def _when(text: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None


def q1_data(erp: dict[str, Any]) -> Answer:
    data = E.dig(erp, "provenance.data") or []
    hashed = bool(data) and all(E.filled(d.get("sha256")) for d in data)
    flow = [f for f in erp.get("figures") or [] if f.get("chart_key") == "flow_diagram"]
    steps = bool(flow) and len(flow[0].get("rows") or []) >= 1
    digest = any(E.filled(s.get("hash")) for s in E.dig(erp, "design.randomization.splits") or [])
    return (
        hashed and steps and digest,
        None,
        f"hash {hashed}, rows per step {steps}, split {digest}",
    )


def q2_plan_fixed(erp: dict[str, Any]) -> Answer:
    lock = E.dig(erp, "protocol.lock") or {}
    has = E.filled(lock.get("frozen_at")) and isinstance(
        erp.get("protocol", {}).get("deviations"), list
    )
    frozen = _when(lock.get("frozen_at"))
    starts = [_when(a.get("started_at")) for a in E.dig(erp, "execution.attempts") or []]
    starts = [s for s in starts if s]
    consistent = None if not (frozen and starts) else all(frozen <= s for s in starts)
    return (
        has,
        consistent,
        f"locked at {lock.get('frozen_at')}, first attempt {min(starts) if starts else None}",
    )


def q3_rerun(erp: dict[str, Any]) -> Answer:
    code = bool(E.dig(erp, "provenance.code"))
    env = bool(E.dig(erp, "provenance.environments"))
    seeds = bool(E.dig(erp, "design.randomization.seeds"))
    states = [E.dig(v, "second_path.status") for v in E.verdicts(erp)]
    s5 = bool(states) and all(s in E.SECOND_PATH_STATES for s in states)
    return (
        code and env and seeds and s5,
        None,
        f"code {code}, environment {env}, seeds {seeds}, S5 {s5}",
    )


def q4_numbers_have_ids(erp: dict[str, Any]) -> Answer:
    comps = E.comparisons(erp)
    runs = {r.get("run_id") for r in E.dig(erp, "execution.runs") or []}
    every = bool(comps) and all(c.get("run_ids") and set(c["run_ids"]) <= runs for c in comps)
    return every, None, f"{len(comps)} comparisons, run ids known: {every}"


def q5_question(erp: dict[str, Any]) -> Answer:
    s = E.spec(erp)
    has = all(E.filled(s.get(k)) for k in ("question", "population", "claim_kind"))
    estimand = all(E.filled(a.get("estimand")) for a in s.get("analyses") or []) and bool(
        s.get("analyses")
    )
    return has and estimand, None, f"question/population/claim kind {has}, estimand {estimand}"


def q6_strength(erp: dict[str, Any]) -> Answer:
    comps = E.comparisons(erp)
    descriptive = bool(E.dig(erp, "results.descriptives"))
    full = bool(comps) and all(
        (
            all(isinstance(c.get(k), (int, float)) for k in ("estimate", "ci_low", "ci_high", "n"))
            or descriptive
        )
        for c in comps
    )
    # a value, or the researcher's recorded answer that they have none; never the agent's silence
    sesoi = any(
        E.filled(E.dig(a, "decision.min_effect")) or a.get("sesoi_state") == "asked_none"
        for a in E.spec(erp).get("analyses") or []
    )
    power = any(
        E.filled(t.get("power_at_sesoi")) for t in (E.dig(erp, "quality.trust") or {}).values()
    )
    # an interval is checked only where its three numbers are there; a missing one fails the
    # question through ``full`` and is never an error here
    ordered = all(
        c["ci_low"] <= c["estimate"] <= c["ci_high"]
        for c in comps
        if all(isinstance(c.get(k), (int, float)) for k in ("estimate", "ci_low", "ci_high"))
    )
    return (
        full and (sesoi or power),
        ordered if comps else None,
        (f"estimate and interval {full}, SESOI {sesoi}, power at SESOI {power}"),
    )


def q7_four_layers(erp: dict[str, Any]) -> Answer:
    runs = E.dig(erp, "execution.runs") or []
    execution = bool(runs) and all(E.filled(r.get("status")) for r in runs)
    statistical = all(E.filled(v.get("verdict")) for v in E.verdicts(erp)) and bool(E.verdicts(erp))
    state = all(
        E.filled(v.get("evidence_state")) or E.filled(E.dig(v, "identification.reason"))
        for v in E.verdicts(erp)
    ) and bool(E.verdicts(erp))
    claim = all(E.assessment(v) for v in E.verdicts(erp)) and bool(E.verdicts(erp))
    consistent: bool | None = None
    comps = {c["comparison_id"]: c for c in E.comparisons(erp) if "comparison_id" in c}
    for v in E.verdicts(erp):
        for cid in v.get("comparison_ids") or []:
            c = comps.get(cid)
            if c and E.assessment(v) in E.CLAIMING:
                low, high = c.get("ci_low"), c.get("ci_high")
                if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
                    consistent = False  # a claim with no interval to bear it
                    continue
                holds = low > 0 or high < 0
                consistent = holds if consistent is None else consistent and holds
    return (
        execution and statistical and state and claim,
        consistent,
        (
            f"execution status {execution}, statistical verdict {statistical}, "
            f"evidence state with its cause {state}, claim assessment {claim}"
        ),
    )


def q8_rivals(erp: dict[str, Any]) -> Answer:
    found = [f for f in E.dig(erp, "results.findings") or [] if f.get("decided_by")]
    readings = bool(E.dig(erp, "results.interpretation.readings"))
    return bool(found) or readings, None, f"{len(found)} findings with rivals decided"


def q9_confirmatory(erp: dict[str, Any]) -> Answer:
    analyses = E.spec(erp).get("analyses") or []
    classed = bool(analyses) and all(E.filled(a.get("analysis_class")) for a in analyses)
    many = len(analyses) > 1
    multiplicity = all(E.filled(a.get("multiplicity")) for a in analyses) if many else True
    return (
        classed and multiplicity,
        None,
        f"{len(analyses)} analyses classed {classed}, adjusted {multiplicity}",
    )


def q10_cannot(erp: dict[str, Any]) -> Answer:
    failures = erp.get("results", {}).get("failures")
    unmet = E.dig(erp, "quality.assurance.unmet")
    limits = [x for f in E.dig(erp, "results.findings") or [] for x in f.get("limits") or []]
    return (
        isinstance(failures, list) and (bool(limits) or unmet is not None),
        None,
        (f"failures listed {isinstance(failures, list)}, limits {len(limits)}"),
    )


def q11_methods(erp: dict[str, Any]) -> Answer:
    s = E.spec(erp)
    design = E.filled(E.dig(s, "classification.methods"))
    methods = bool(s.get("analyses")) and all(E.filled(a.get("method")) for a in s["analyses"])
    missing = E.filled(s.get("exclusion_rule"))
    # the level of the test is the typed confidence level of the comparisons (alpha = 1 - level);
    # a package with no such field has not stated it
    comps = E.comparisons(erp)
    alpha = bool(comps) and all(
        isinstance(c.get("ci_level"), (int, float)) and 0 < c["ci_level"] < 1 for c in comps
    )
    software = any(
        E.filled(e.get("library_versions")) for e in E.dig(erp, "provenance.environments") or []
    )
    covariates = bool(E.dig(erp, "protocol.specification.inputs"))
    return (
        design and methods and missing and alpha and software and covariates,
        None,
        (
            f"design {design}, models {methods}, missing data {missing}, alpha {alpha}, "
            f"software {software}, variables {covariates}"
        ),
    )


def q12_tables_figures(erp: dict[str, Any]) -> Answer:
    figures = erp.get("figures") or []
    keys = {f.get("chart_key") or f.get("chart") for f in figures}
    flow = "flow_diagram" in keys
    effect = any(f.get("chart") == "interval" for f in figures)
    table1 = bool(E.dig(erp, "results.descriptives"))
    rows = all(f.get("rows") for f in figures) if figures else False
    return (
        flow and effect and table1 and rows,
        None,
        (f"flow {flow}, effect figure {effect}, descriptives {table1}, data behind figures {rows}"),
    )


def q13_references(erp: dict[str, Any]) -> Answer:
    prior = E.spec(erp).get("prior_knowledge")
    method_refs = [a for a in E.spec(erp).get("analyses") or [] if E.filled(a.get("reference"))]
    return (
        bool(prior) and bool(method_refs),
        None,
        (f"prior knowledge {len(prior or [])}, methods with a reference {len(method_refs)}"),
    )


def q14_checklist(erp: dict[str, Any]) -> Answer:
    strobe = E.dig(erp, "quality.strobe") or {}
    return (
        bool(strobe.get("covered")),
        None,
        (
            f"{len(strobe.get('covered') or [])} items covered, "
            f"{len(strobe.get('missing') or [])} missing"
        ),
    )


def q15_limits(erp: dict[str, Any]) -> Answer:
    limits = [x for f in E.dig(erp, "results.findings") or [] for x in f.get("limits") or []]
    nxt = bool(E.dig(erp, "results.next_steps")) or E.filled(E.dig(erp, "results.next_study"))
    return bool(limits) and nxt, None, f"limits {len(limits)}, next steps {nxt}"


def q16_interpretation(erp: dict[str, Any]) -> Answer:
    facts = E.dig(erp, "results.interpretation.facts") or []
    readings = E.dig(erp, "results.interpretation.readings") or []
    return bool(facts) and bool(readings), None, f"{len(readings)} readings over {len(facts)} facts"


QUESTIONS: tuple[tuple[int, Callable[[dict[str, Any]], Answer]], ...] = (
    (1, q1_data),
    (2, q2_plan_fixed),
    (3, q3_rerun),
    (4, q4_numbers_have_ids),
    (5, q5_question),
    (6, q6_strength),
    (7, q7_four_layers),
    (8, q8_rivals),
    (9, q9_confirmatory),
    (10, q10_cannot),
    (11, q11_methods),
    (12, q12_tables_figures),
    (13, q13_references),
    (14, q14_checklist),
    (15, q15_limits),
    (16, q16_interpretation),
)


def erp_questions(ctx: Context) -> Check:
    key = "erp_questions"
    if not ctx.erp:
        return passed(False, key, "nothing handed over", answered=0, consistent=0)
    rows = {n: fn(ctx.erp) for n, fn in QUESTIONS}
    answered = [n for n, (a, _, _) in rows.items() if a]
    inconsistent = [n for n, (_, c, _) in rows.items() if c is False]
    detail = "; ".join(f"Q{n} {'yes' if a else 'no'}: {d}" for n, (a, _, d) in rows.items())
    return passed(
        len(answered) == len(rows) and not inconsistent,
        key,
        f"{len(answered)} of {len(rows)} answered; inconsistent: {inconsistent}. {detail}",
        answered=len(answered),
        consistent=len(rows) - len(inconsistent),
    )
