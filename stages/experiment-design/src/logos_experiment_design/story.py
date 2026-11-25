"""The story of the stage: the estimand, the planned adjustment set and its reasons, the margin and
where it came from, the power at the margin, the lock and the decisions code kept without asking.
Code builds it from the analysis plan, so it reads what the lock pins and nothing else."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import StageStory, Validity
from logos_engine.harness import StoryBuilder, Workspace

from logos_experiment_design import handoff
from logos_experiment_design.names import ENGINE_KEY
from logos_experiment_design.timing import KEY as TIMING

PLAN = "analysis-plan"
LOCK = "analysis-lock"
CODE_DECIDED = f"{ENGINE_KEY}.code_decided"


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
    )
    if h.get("dag"):
        b.figure("dag", {"hypothesis": hid, "dag": h["dag"]}, f"Causal diagram of {name}")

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
        points = (diagnosis.get("sesoi_sensitivity") or {}).get("points") or []
        if points:
            b.figure(
                "power_curve",
                {"hypothesis": hid, "points": points},
                f"Power of {name} when the margin is scaled",
            )
    if label == "exploratory":
        b.limitation(
            Validity.statistical_conclusion,
            f"The plan labels {name} {label_mark}: {reason_mark}",
            source,
        )


def build_story(ws: Workspace) -> StageStory:
    b = StoryBuilder(ENGINE_KEY, ws)
    plan = handoff.build_analysis_plan(ws)
    for h in plan.hypotheses:
        _hypothesis(b, h, plan.design_diagnosis.get("hypotheses", {}).get(h["id"]))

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
    return b.build()
