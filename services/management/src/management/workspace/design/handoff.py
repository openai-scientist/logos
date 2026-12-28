"""What a locked design hands on, in the shared contract (``logos_contract``): the index of the
experiments Execution runs and the two sections of the experiment result package the design
stage owns, ``protocol`` (what is tested and how it is judged) and ``design`` (how the study was
shaped and diagnosed). The run's experiment design stage publishes the same three objects, so a
reader of the result package reads a Design workspace's plan the same way.

Built only from the Protocol the design was locked with, word for word; every object is checked
by the contract's own models before it leaves."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import ExperimentIndex, IndexedExperiment
from logos_contract.artifacts.experiment_design import AnalysisFamily, RowFilter, Transform
from logos_contract.erp import DESIGN, PROTOCOL, ErpSection
from logos_data.masks import number_text
from logos_design.model import Protocol
from logos_design.standard import standard_of

HYPOTHESIS = "H1"


def hypothesis_id(protocol: Protocol) -> str:
    """The hypothesis's own id from the input document, else the one hypothesis of a plan."""
    return str((protocol.question.hypothesis or {}).get("id") or HYPOTHESIS)


def _alpha(protocol: Protocol) -> float:
    """The level of the test as Execution reads it: the study's level, which Execution shares
    across a family by Holm's step-down itself (as the experiment-design stage hands it on). The
    family's first Holm step (``family.alpha``) only plans the power; handing it on would adjust
    twice."""

    return standard_of(protocol).alpha


_TYPES = {
    "compare_groups": "analysis",
    "describe": "analysis",
    "cluster": "analysis",
    "explore": "analysis",
    "predict": "comparative_benchmark",
    "forecast": "comparative_benchmark",
    "compare_methods": "controlled_experiment",
    "ablation": "ablation",
}


#: The metric that asks a logistic regression for its average marginal effect: the risk
#: difference standardized over the analysed rows (g-computation).
STANDARDIZED_RD = "standardized_risk_difference"


def _groups(protocol: Protocol) -> dict[str, Any] | None:
    """The comparison's two groups as one 0/1 exposure, when they are two sides of one column."""
    from logos_design.parts import group_exposure

    d = protocol.decisions
    if protocol.question_type != "compare_groups" or d.groups is None:
        return None
    return group_exposure(d.groups)


def _family(protocol: Protocol) -> AnalysisFamily | None:
    """The registry family that computes the plan's estimator: a regression on the 0/1 group when
    the plan adjusts or the groups are a threshold, else the difference of shares or of means."""
    if protocol.question_type != "compare_groups":
        return None
    found = _groups(protocol)
    regression = (
        bool(protocol.adjust_for)
        or protocol.decisions.groups is None
        or (found is not None and found["kind"] == "threshold")
    )
    if protocol.data.outcome_kind == "binary":
        return AnalysisFamily.logistic_regression if regression else AnalysisFamily.two_proportion
    return AnalysisFamily.linear_regression if regression else AnalysisFamily.mean_difference


def experiment(protocol: Protocol, design_id: str) -> IndexedExperiment:
    """The one experiment of a design: its configurations, metrics, rows and rule's margin."""
    d = protocol.decisions
    a = protocol.analysis
    v = protocol.validation
    s = standard_of(protocol)
    exposure = sorted(set(d.exposed))
    alpha = _alpha(protocol)
    family = _family(protocol)
    found = _groups(protocol)
    derived: dict[str, Any] = {}
    if found is not None:
        exposure = [str(found["exposure"])]
        derived = {
            "transforms": [Transform(**t) for t in found["transforms"]],  # type: ignore[arg-type]
            "reference_level": str(found["reference"]),
        }
        if found.get("population"):
            derived["population"] = [RowFilter(**f) for f in found["population"]]  # type: ignore[union-attr]
    if protocol.question_type == "compare_groups" and protocol.data.outcome_kind == "binary":
        event = protocol.data.positive_class
        if event is not None:
            derived["event_level"] = (
                number_text(event) if type(event) in (int, float) else str(event).strip()
            )
    metric = a.primary_metric
    if family == AnalysisFamily.logistic_regression:
        metric = STANDARDIZED_RD
    return IndexedExperiment(
        experiment_id=f"{design_id[:8]}-main",
        type=_TYPES[protocol.question_type],  # type: ignore[arg-type]
        hypothesis_ids=[hypothesis_id(protocol)],
        datasets=[protocol.data.clean_version_id],
        baselines=[c.model for c in protocol.matrix if c.role == "baseline"],
        metrics=[m for m in [a.primary_metric, *a.secondary_metrics] if m],
        controls=list(protocol.adjust_for),
        seeds=v.repeats,
        compute_budget=f"{s.execution['budget_minutes']} minutes",
        outcome=[x for x in [d.outcome or protocol.data.outcome] if x],
        exposure=exposure,
        covariates=list(protocol.adjust_for),
        rows="confirmation" if protocol.level == "confirmation" else "exploration",
        plan_section=PROTOCOL,
        role="primary" if protocol.level == "confirmation" else "exploratory",
        family=family,
        alpha=alpha,
        sesoi=a.rule.sesoi,
        sesoi_source=d.sesoi_source
        or (d.sesoi_basis and s.data.get("sesoi_bases", {}).get(d.sesoi_basis)),
        method=a.test,
        metric=metric,
        **derived,
    )


def _hypothesis(protocol: Protocol, program: IndexedExperiment) -> dict[str, Any]:
    e = protocol.estimand
    d = protocol.decisions
    diagnosis = protocol.diagnosis
    return {
        "id": hypothesis_id(protocol),
        "statement": protocol.question.text,
        "claim_type": e.claim if e is not None else protocol.question_type,
        "role": "primary" if protocol.level == "confirmation" else "secondary",
        "estimand": None
        if e is None
        else {
            "population": e.population,
            "unit": e.unit,
            "exposure": {"variable": e.exposure, "contrast": e.contrast},
            "outcome": {"variable": e.outcome},
            "effect_measure": e.measure,
            "summary_measure": e.summary,
            "intercurrent": [x.model_dump(mode="json") for x in e.intercurrent],
        },
        "program": program.model_dump(mode="json", by_alias=True),
        "decision_rule": {
            "template": protocol.analysis.rule.template,
            "rule": protocol.analysis.rule.said(),
            "sesoi": protocol.analysis.rule.sesoi,
            "sesoi_basis": d.sesoi_basis,
            "sesoi_source": d.sesoi_source,
            "power_curve": None
            if diagnosis is None
            else {"points": [p.model_dump(mode="json") for p in diagnosis.curve]},
        },
        "forecast": d.forecast,
        "prior_knowledge": d.known_before,
        "rivals": [r.model_dump(mode="json") for r in protocol.rivals],
        "received": [r.model_dump(mode="json") for r in protocol.received],
        "readings": [r.model_dump(mode="json") for r in protocol.readings],
        "figure_plan": [f.model_dump(mode="json") for f in protocol.figures],
        "table_plan": [t.model_dump(mode="json") for t in protocol.tables],
        "estimator": None
        if protocol.estimator is None
        else protocol.estimator.model_dump(mode="json"),
        "missing_data": None
        if protocol.missing is None
        else protocol.missing.model_dump(mode="json"),
        "balance": None if protocol.balance is None else protocol.balance.model_dump(mode="json"),
        "unmeasured_confounding": None
        if protocol.e_value is None
        else protocol.e_value.model_dump(mode="json"),
        "sample_size": None
        if protocol.sample_size is None
        else protocol.sample_size.model_dump(mode="json"),
        "subgroups": None
        if protocol.subgroups is None
        else protocol.subgroups.model_dump(mode="json"),
    }


def _parts(protocol: Protocol, design_id: str) -> tuple[IndexedExperiment, dict[str, Any]]:
    """One hypothesis's experiment and what the sections say of it."""
    program = experiment(protocol, design_id)
    hid = hypothesis_id(protocol)
    robustness = {
        "forks": [f.model_dump(mode="json") for f in protocol.forks if f.kept],
        "forks_left_out": [f.model_dump(mode="json") for f in protocol.forks if not f.kept],
        "covariate_grounds": {
            r.column: {
                "role": r.role or r.use,
                "ground": r.ground,
                "timing": r.timing,
                "by": r.by,
            }
            for r in protocol.variables
            if r.use in ("adjust", "excluded", "feature")
        },
    }
    return program, {
        "id": hid,
        "hypothesis": _hypothesis(protocol, program),
        "robustness": robustness,
        "diagnosis": None
        if protocol.diagnosis is None
        else protocol.diagnosis.model_dump(mode="json"),
    }


def _family_block(protocol: Protocol) -> dict[str, Any] | None:
    fam = protocol.family
    if fam is None:
        return None
    return {
        "members": [m.model_dump(mode="json") for m in fam.members],
        "primary": fam.primary,
        "combine": fam.combine,
        "combine_set_by": fam.combine_set_by,
        "reason": fam.reason,
        "rule": fam.text,
        "alpha": _alpha(protocol),
        "alpha_planned_power": fam.alpha,
    }


def sections(
    protocol: Protocol, design_id: str, lock: dict[str, Any]
) -> tuple[dict[str, Any], list[ErpSection]]:
    """The experiment index and the ``protocol`` and ``design`` sections of a locked design.
    ``lock``: the hash, who locked it and when."""
    return family_sections([(protocol, design_id, lock)])


def family_sections(
    locked: list[tuple[Protocol, str, dict[str, Any]]],
) -> tuple[dict[str, Any], list[ErpSection]]:
    """The same for the locked designs of one family, read together: one index with an
    experiment per hypothesis, the hypotheses in one ``protocol`` section and how they combine.
    One design is a family of one."""
    import hashlib

    parts = []
    for p, design_id, lock in locked:
        program, info = _parts(p, design_id)
        parts.append({"program": program, "info": info, "protocol": p, "lock": lock})
    first = locked[0][0]
    if len(locked) == 1:
        plan_sha = locked[0][2]["hash"]
    else:
        joined = "".join(x["lock"]["hash"] for x in parts)
        plan_sha = hashlib.sha256(joined.encode()).hexdigest()
    index = ExperimentIndex(plan_sha256=plan_sha, experiments=[x["program"] for x in parts])
    protocol_content = {
        "row_mode": "confirm" if first.level == "confirmation" else "explore",
        "hypotheses": [x["info"]["hypothesis"] for x in parts],
        "robustness": {x["info"]["id"]: x["info"]["robustness"] for x in parts},
        "if_then": [r.model_dump(mode="json") for r in first.if_then],
        "open_gaps": [
            {"kind": "limit", "field": "plan", "text": t}
            for x in parts
            for t in x["protocol"].limits
        ],
        "strategy": None if first.strategy is None else first.strategy.model_dump(mode="json"),
        "family": _family_block(first),
        "lock": {**locked[0][2], "standard": first.standard}
        if len(locked) == 1
        else {
            "standard": first.standard,
            "plans": [{"hypothesis": x["info"]["id"], **x["lock"]} for x in parts],
        },
    }
    design_content = {
        "design_diagnosis": parts[0]["info"]["diagnosis"],
        "design_diagnoses": {x["info"]["id"]: x["info"]["diagnosis"] for x in parts}
        if len(locked) > 1
        else None,
        "family_structure": {
            "comparisons": first.analysis.comparisons,
            "multiplicity": first.analysis.multiplicity,
            "configurations": [c.model_dump(mode="json") for c in first.matrix],
            "hypotheses": len(locked),
        },
        "figure_plan": {
            x["info"]["id"]: [f.model_dump(mode="json") for f in x["protocol"].figures]
            for x in parts
        },
        "validation": first.validation.model_dump(mode="json"),
    }
    built_from = {"protocol": plan_sha}
    return index.model_dump(mode="json", by_alias=True), [
        ErpSection.build(PROTOCOL, {k: v for k, v in protocol_content.items() if v}, built_from),
        ErpSection.build(DESIGN, {k: v for k, v in design_content.items() if v}, built_from),
    ]
