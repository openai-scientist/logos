"""The story of the stage: the estimand, the planned adjustment set and its reasons, the margin and
where it came from, the power at the margin, the lock and the decisions code kept without asking.
Code builds it from the analysis plan, so it reads what the lock pins and nothing else."""

from __future__ import annotations

import re
from typing import Any

from logos_contract.artifacts import StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace, analysis_name

from logos_experiment_design import handoff, ledger
from logos_experiment_design.names import ENGINE_KEY
from logos_experiment_design.science.label import POWER_ADEQUATE
from logos_experiment_design.timing import KEY as TIMING

PLAN = "analysis-plan"
LOCK = "analysis-lock"
CODE_DECIDED = f"{ENGINE_KEY}.code_decided"
STEPS = (
    ("estimands", "Estimands"),
    ("designs", "Design alternatives"),
    ("adjustment", "Adjustment"),
    ("power", "Power"),
    ("twin", "Twin diagnosis"),
    ("programs", "Planned programs"),
    ("sensitivity", "Sensitivity"),
    ("challenges", "Reviewer challenges"),
    ("protocol", "Locked protocol"),
)
#: Where a line of the decision log stands, by a part of its action name.
_DECISION_STEPS = {
    "estimand": "estimands",
    "population": "estimands",
    "covariate": "adjustment",
    "adjust": "adjustment",
    "timing": "adjustment",
    "dag": "adjustment",
    "sesoi": "power",
    "margin": "power",
    "power": "power",
    "diagnos": "twin",
    "twin": "twin",
    "program": "programs",
    "famil": "programs",
    "fork": "sensitivity",
    "sensitivity": "sensitivity",
    "review": "challenges",
    "challenge": "challenges",
}
#: A reference to a confirmatory result, which exists only after the lock.
_LATER = re.compile(r"\{\{ref:[^{}]*\}\}")


def _words(value: Any) -> str:
    return "" if value is None else str(value).replace("_", " ")


def _said(value: Any) -> str:
    return _LATER.sub("computed after the lock", "" if value is None else str(value))


def _tables(b: StoryBuilder, ws: Workspace, plan: Any) -> None:
    """The tables of the plan, one row for each hypothesis, design, column or program."""
    estimands, designs, grounds, notes, programs, forks, requests, rivals = ([] for _ in range(8))
    for h in plan.hypotheses:
        hid = h["id"]
        estimand = h.get("estimand") or {}
        exposure, outcome = estimand.get("exposure") or {}, estimand.get("outcome") or {}
        estimands.append(
            [
                hid,
                _said(h.get("statement")),
                estimand.get("population"),
                exposure.get("variable"),
                exposure.get("contrast"),
                outcome.get("variable"),
                _words(estimand.get("effect_measure")),
                estimand.get("summary_measure"),
                (estimand.get("intercurrent") or {}).get("note"),
            ]
        )
        tried = [("first answer", h["first_answer"])] if h.get("first_answer") else []
        tried += [("tried", d) for d in h.get("tried_designs") or []]
        designs += [
            [
                hid,
                what,
                d.get("covariates") or [],
                d.get("estimate"),
                d.get("ci_low"),
                d.get("ci_high"),
                d.get("n_rows"),
            ]
            for what, d in tried
        ]
        robust = plan.robustness.get(hid) or {}
        for column, g in sorted((robust.get("covariate_grounds") or {}).items()):
            grounds.append(
                [hid, column, _words(g.get("role")), g.get("ground"), _words(g.get("timing")),
                 _words(g.get("by"))]
            )  # fmt: skip
        notes += [[hid, _said(n)] for n in h.get("covariate_notes") or []]
        planned = [h.get("program") or {}]
        planned += [f.get("program") or {} for f in robust.get("forks") or []]
        programs += [
            [
                hid,
                analysis_name(p.get("experiment_id")),
                _words(p.get("family")),
                _words(p.get("role")),
                _words(p.get("rows")),
                p.get("outcome") or [],
                p.get("exposure") or [],
                p.get("covariates") or [],
                p.get("alpha"),
            ]
            for p in planned
            if p
        ]
        forks += [
            [hid, _words(f.get("name")), _said(f.get("change"))] for f in robust.get("forks") or []
        ]
        requests += [
            [hid, r.get("column"), _words(r.get("kind")), _said(r.get("reason"))]
            for r in h.get("sensitivity_requests") or []
        ]
        rivals += [
            [
                hid,
                _words(r.get("kind")),
                _said(r.get("statement")),
                "yes" if r.get("distinguishable") else "no",
                _said(r.get("test") or r.get("distinguishing_note")),
            ]
            for r in h.get("rivals") or []
        ]

    b.at("estimands")
    b.table(
        "estimands",
        "What each hypothesis estimates, and in whom",
        ["name", "statement", "population", "exposure", "contrast", "outcome", "measure",
         "summary", "later events"],
        estimands,
        sources=[PLAN],
    )  # fmt: skip
    b.at("designs")
    b.table(
        "designs",
        "The designs computed on the exploration rows before the plan was fixed",
        ["hypothesis", "design", "adjusted for", "estimate", "lower", "upper", "rows"],
        designs,
        rows_label="exploration",
        sources=[PLAN],
    )
    drawn = [d for d in designs if d[3] is not None]
    if drawn:
        b.figure(
            "design_alternatives",
            {"designs": len(drawn)},
            "The estimate of each design tried on the exploration rows",
            chart="interval",
            rows=[
                {
                    "label": f"{d[0]}, {d[1]}: " + (", ".join(d[2]) if d[2] else "no adjustment"),
                    "value": d[3],
                    "low": d[4],
                    "high": d[5],
                }
                for d in drawn
            ],
            rows_label="exploration",
            sources=[PLAN],
        )
    b.at("adjustment")
    b.table(
        "covariate_grounds",
        "Why each column is adjusted for or left out",
        ["hypothesis", "column", "role", "ground", "timing", "decided by"],
        grounds,
        sources=[PLAN],
    )
    b.table(
        "covariate_notes",
        "What the code noted about the adjustment",
        ["hypothesis", "note"],
        notes,
        sources=[PLAN],
    )
    b.at("programs")
    b.table(
        "programs",
        "The analyses fixed before the confirmation rows are read",
        ["hypothesis", "analysis", "family", "role", "rows", "outcome", "exposure",
         "adjusted for", "alpha"],
        programs,
        sources=[PLAN],
    )  # fmt: skip
    b.table(
        "decision_rules",
        "What code does when an analysis cannot run as planned",
        ["signal", "measure", "rule", "threshold"],
        [
            [
                _words(r.get("signal")),
                _said(r.get("measure")),
                _said(r.get("rule")),
                r.get("threshold"),
            ]
            for r in plan.if_then
        ],
        sources=[PLAN],
    )
    b.at("sensitivity")
    b.table(
        "forks",
        "Other reasonable ways to analyse, run beside the planned one",
        ["hypothesis", "variant", "what changes"],
        forks,
        sources=[PLAN],
    )
    b.table(
        "sensitivity_requests",
        "What the earlier stages asked to be checked",
        ["hypothesis", "column", "kind", "why"],
        requests,
        sources=[PLAN],
    )
    b.at("challenges")
    b.table(
        "challenges",
        "What reviewers and independent readings challenged, and the answer",
        ["about", "severity", "challenge", "state", "answer"],
        [
            [_words(r.subject), c.severity, _said(c.issue), c.state, _said(c.answer)]
            for r in ledger.records(ws)
            for c in r.challenges
        ],
        sources=["ledger"],
    )
    b.table(
        "rivals",
        "Rival explanations and what would tell them apart",
        ["hypothesis", "kind", "explanation", "table can tell them apart", "how"],
        rivals,
        sources=[PLAN],
    )
    b.table(
        "open_gaps",
        "What is still not settled",
        ["gap", "what it means"],
        [[_words(g.get("kind")), _said(g.get("text"))] for g in plan.open_gaps],
        sources=[PLAN],
    )


def _power_references(rule: dict[str, Any]) -> list[dict[str, Any]]:
    """The lines a power curve is read against: the smallest effect of interest with where it
    comes from, and the power a design is called adequate from."""
    found = [
        {
            "axis": "y",
            "value": POWER_ADEQUATE,
            "label": "adequate power",
            "source": "design rule of the diagnosis",
        }
    ]
    if isinstance(rule.get("sesoi"), int | float):
        found.append(
            {
                "axis": "x",
                "value": rule["sesoi"],
                "label": "smallest effect of interest",
                "source": _said(rule.get("sesoi_source")) or "locked decision rule",
            }
        )
    return found


def _power(
    b: StoryBuilder, hid: str, name: str, rule: dict[str, Any], diagnosis: dict[str, Any] | None
) -> None:
    """The power at each margin considered, and what the twin of the data showed."""
    b.at("power")
    points = ((diagnosis or {}).get("sesoi_sensitivity") or {}).get("points") or []
    rows = [{"x": p.get("sesoi"), "y": p.get("power")} for p in points]
    if not rows:
        margins = {m.get("id"): m.get("value") for m in rule.get("sesoi_range") or []}
        points = (rule.get("power_curve") or {}).get("points") or []
        rows = [{"x": margins.get(p.get("id")), "y": p.get("power")} for p in points]
    rows = [r for r in rows if r["x"] is not None and r["y"] is not None]
    if rows:
        b.figure(
            "power_curve",
            {"hypothesis": hid, "points": points},
            f"Power of {name} at each margin considered",
            chart="curve",
            rows=sorted(rows, key=lambda r: r["x"]),
            unit=str(rule.get("sesoi_unit") or "outcome units"),
            sources=[f"hypothesis:{hid}"],
            references=_power_references(rule),
        )
    b.table(
        f"margins.{hid}",
        f"The margins considered for {name} and where each comes from",
        ["margin", "kind", "where it comes from"],
        [
            [m.get("value"), _words(m.get("kind")), _said(m.get("source"))]
            for m in rule.get("sesoi_range") or []
        ],
        sources=[f"hypothesis:{hid}"],
    )
    twin = (diagnosis or {}).get("twin") or {}
    if not twin:
        return
    b.at("twin")
    scope = twin.get("scope") or {}
    power = (diagnosis or {}).get("power") or {}
    found = [["rows of the twin", twin.get("n")], ["power on the twin", power.get("twin_value")]]
    found += [["simulations", power.get("reps")], ["simulation error", power.get("mcse")]]
    found += [[_words(k), v] for k, v in (twin.get("fidelity") or {}).items()]
    found += [["can check", what] for what in scope.get("checks") or []]
    found += [["cannot check", what] for what in scope.get("cannot_check") or []]
    b.table(
        f"twin.{hid}",
        f"What a simulated twin of the data showed about the test of {name}",
        ["aspect", "reading"],
        [row for row in found if row[1] is not None],
        sources=[f"hypothesis:{hid}"],
    )


def _hypothesis(b: StoryBuilder, h: dict[str, Any], diagnosis: dict[str, Any] | None) -> None:
    hid = h["id"]
    source = f"hypothesis:{hid}"
    p = f"h.{hid}"
    name = b.fact(f"{p}.id", hid, source)
    estimand = h.get("estimand") or {}
    exposure = b.fact(f"{p}.exposure", (estimand.get("exposure") or {}).get("variable"), source)
    outcome = b.fact(f"{p}.outcome", (estimand.get("outcome") or {}).get("variable"), source)
    b.fact(f"{p}.effect_measure", estimand.get("effect_measure"), source)
    label = h.get("label")
    label_mark = b.fact(f"{p}.label", label, source)
    reason_mark = b.fact(f"{p}.label_reason", h.get("label_reason"), source)

    b.at("adjustment")
    covariates = (h.get("program") or {}).get("covariates") or []
    b.fact(f"{p}.covariates", len(covariates), source, unit="columns")
    for i, column in enumerate(covariates):
        b.fact(f"{p}.covariate.c{i}", column, source)
    b.figure(
        "adjustment_set",
        {
            "hypothesis": hid,
            "planned": list(covariates),
            "waived": h.get("waived_covariates") or {},
            "added": h.get("added_covariates") or {},
            "reasons": list(h.get("covariate_notes") or []),
        },
        f"The columns planned for the adjustment of {exposure} and {outcome} in {name}",
        chart="table",
        rows=[
            {"column": column, "use": use, "why": _said(why)}
            for use, found in (
                ("planned", dict.fromkeys(covariates, "")),
                ("added", h.get("added_covariates") or {}),
                ("left out", h.get("waived_covariates") or {}),
            )
            for column, why in found.items()
        ],
        sources=[source],
    )
    if dag := h.get("dag"):
        b.figure(
            "dag",
            {"hypothesis": hid, "dag": dag},
            f"Causal diagram of {name}",
            chart="diagram",
            rows=[{"from": a, "to": c} for a, c in dag.get("edges") or []],
            sources=[source],
        )

    b.at("power")
    rule = h.get("decision_rule") or {}
    if rule and rule.get("sesoi") is not None:
        margin = b.fact(f"{p}.margin", rule["sesoi"], source, unit=rule.get("sesoi_unit", ""))
        b.fact(f"{p}.margin_source", rule["sesoi_source"], source)
        b.fact(f"{p}.margin_source_kind", rule["sesoi_source_kind"], source)
        if "mde" in rule:
            b.fact(f"{p}.detectable", rule["mde"], source, unit=rule.get("sesoi_unit", ""))
        if rule.get("sesoi_unconfirmed"):
            b.limitation(
                Validity.construct,
                f"The margin {margin} of {name} comes from an instrument or a convention that "
                "the researcher has not confirmed for this study.",
                source,
            )
    if diagnosis and not diagnosis.get("light"):  # a light diagnosis holds no power
        power = diagnosis["power"]
        b.fact(f"{p}.power", power["value"], source, precision=3)
        b.fact(f"{p}.power_rows", power["n"], source, unit="rows")
    _power(b, hid, name, rule, None if (diagnosis or {}).get("light") else diagnosis)
    b.at("protocol")
    if label == "exploratory":
        b.limitation(
            Validity.statistical_conclusion,
            f"The plan labels {name} {label_mark}: {reason_mark}",
            source,
        )


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws, STEPS, _DECISION_STEPS)
    plan = handoff.build_analysis_plan(ws)
    for h in plan.hypotheses:
        _hypothesis(b, h, plan.design_diagnosis.get("hypotheses", {}).get(h["id"]))
    _tables(b, ws, plan)

    b.at("adjustment")
    for hid, entry in plan.robustness.items():
        if entry.get("timing_confirmed") is False:
            name = b.fact(f"h.{hid}.id", hid, f"hypothesis:{hid}")
            b.limitation(
                Validity.internal,
                f"For {name} the researcher has not confirmed when the columns were measured, so "
                "a column may have been measured after the exposure.",
                f"robustness:{hid}",
            )
        if differs := entry.get("timing_plan_differs"):
            name = b.fact(f"h.{hid}.id", hid, f"hypothesis:{hid}")
            b.limitation(
                Validity.internal,
                f"For {name} the plan does not match the researcher's answer on when "
                f"{', '.join(differs)} was measured, so the main estimate does not follow it.",
                f"robustness:{hid}",
            )
        for line in entry.get("code_decided") or []:
            b.code_decided(
                CODE_DECIDED,
                f"{hid}: {line['decision']} Why: {line['reason']} {line['reopen']}",
                affected=[TIMING],
            )

    b.at("protocol")
    for item in plan.set_aside:
        name = b.fact(f"aside.{item['id']}.id", item["id"], "set_aside")
        why = b.fact(f"aside.{item['id']}.reason", item["reason"], "set_aside")
        b.limitation(Validity.statistical_conclusion, f"{name} is set aside: {why}", "set_aside")

    for h in plan.hypotheses:
        source = f"hypothesis:{h['id']}"
        name = b.fact(f"h.{h['id']}.id", h["id"], source)
        for r in h.get("outcome_requirements") or []:
            what = b.fact(f"h.{h['id']}.requirement.{r['column']}", r["what"], source)
            b.limitation(
                Validity.construct,
                f"The data requires for the outcome of {name}: {what}",
                source,
            )

    structure = plan.family_structure
    if structure:
        b.fact("family.alpha", structure.get("alpha"), PLAN)
        b.fact("family.primary", structure.get("primary"), PLAN)
    if (lock := handoff.build_lock(ws)) is not None:
        b.fact("lock.locked_at", lock.locked_at, LOCK)
        b.fact("lock.spec_hash", lock.spec_hash, LOCK)
        b.fact("lock.locked_by", lock.locked_by, LOCK)
        b.table(
            "lock",
            "The lock of the plan",
            ["aspect", "reading"],
            [
                ["locked at", lock.locked_at],
                ["locked by", lock.locked_by],
                ["in the words given at the lock", _said(lock.teach_back)],
                ["words given by", lock.teach_back_by],
            ],
            sources=[LOCK],
        )
    return b.build()
