"""A realistic analysis plan on Stack Overflow survey variables, for the report tests."""

import copy
from typing import Any

from logos_contract.handoff import AnalysisPlan

from logos_experiment_design.report.figures import figure_slots
from logos_experiment_design.report.interpretation import interpretation
from logos_experiment_design.report.structure import family_structure

ALPHA = 0.05


def _program(
    hid: str,
    outcome: str,
    exposure: str,
    *,
    family: str,
    role: str,
    covariates: list[str] | None = None,
    reference: str | None = None,
    population: list[dict[str, Any]] | None = None,
    transforms: list[dict[str, Any]] | None = None,
    sesoi: float,
) -> dict[str, Any]:
    return {
        "experiment_id": f"{hid}-main",
        "type": "analysis",
        "hypothesis_ids": [hid],
        "datasets": ["primary"],
        "baselines": [],
        "metrics": [],
        "controls": [],
        "outcome": [outcome],
        "exposure": [exposure],
        "reference_level": reference,
        "covariates": covariates or [],
        "rows": "confirmation",
        "plan_section": f"Hypothesis {hid}",
        "role": role,
        "family": family,
        "alpha": ALPHA,
        "sesoi": sesoi,
        "population": population or [],
        "transforms": transforms or [],
        "fallbacks": [{"when": "not_converged", "use": "rank_difference"}],
    }


def _hypothesis(
    hid: str,
    statement: str,
    claim_type: str,
    role: str,
    label: str,
    exposure: str,
    outcome: str,
    contrast: Any,
    program: dict[str, Any],
    sesoi: float,
    dag: dict[str, Any] | None = None,
    transform: str | None = None,
) -> dict[str, Any]:
    rule = {
        "alpha": ALPHA,
        "sesoi": sesoi,
        "sesoi_source": "half a scale point on the satisfaction scale",
        "direction": "> 0",
        "metric": "difference in means",
    }
    protocol = (
        {
            "eligibility": "Professional developers with a reported job satisfaction",
            "treatment_strategies": "Fully remote work compared with in-person work",
            "assignment": "Observed work arrangement, adjusted for the covariates",
            "time_zero": "Survey response date",
            "follow_up": "None: a cross-sectional survey",
            "outcome": "Job satisfaction on the survey scale",
            "causal_contrast": "Average difference between the two strategies",
            "assumptions": "No unmeasured confounding given the adjustment set",
        }
        if claim_type == "causal"
        else {
            "population": "Respondents with complete answers",
            "variables": f"{exposure} and {outcome}",
            "summary": "Difference between the groups",
        }
    )
    return {
        "id": hid,
        "claim_key": f"claim-{hid.lower()}",
        "statement": statement,
        "claim_type": claim_type,
        "role": role,
        "label": label,
        "label_reason": "power at the SESOI is high enough"
        if label == "confirmatory"
        else "power at the SESOI is below the floor",
        "estimand": {
            "population": "Professional developers who answered the survey",
            "exposure": {"variable": exposure, "contrast": contrast},
            "outcome": {"variable": outcome, "transform": transform},
            "intercurrent": {"strategy": "while_on_treatment", "note": "No change of arrangement"},
            "effect_measure": "mean_difference",
            "summary_measure": "difference in means",
        },
        "protocol": protocol,
        "dag": dag,
        "program": program,
        "decision_rule": rule,
        "interpretation": interpretation(hid, rule, label),
    }


def _diagnosis_entry(program: dict[str, Any], sesoi: float, power: float) -> dict[str, Any]:
    return {
        "program_sha256": "a" * 64,
        "sesoi": sesoi,
        "metric": "difference in means",
        "alpha": ALPHA,
        "twin": {
            "releases": ["release-1"],
            "n": 4200,
            "seed": 11,
            "fidelity": {"marginal_max_tv": 0.0123456, "correlation_max_abs_diff": 0.0345678},
            "relations": "rank correlations among the variables other than the outcome",
        },
        "planted": {
            "gamma": 0.31234,
            "theta": sesoi,
            "reps": 200,
            "coverage": 0.945,
            "bias": 0.00123,
            "mcse_bias": 0.0021,
            "mean_estimate": sesoi + 0.00123,
        },
        "power": {"value": power, "reps": 200, "mcse": 0.0141, "n": 4200},
        "null": {
            "measured_on": "null_replicates",
            "replicates": 200,
            "false_positive_rate": 0.048,
            "mcse": 0.0151,
        },
        "closed_form": {"calculator": "two_sample_t", "power": power - 0.01},
        "golden": {"sha256": "b" * 64, "estimate": {"estimate": 0.4}},
        "split": {"kind": "random", "n_confirmation": 4200, "agrees": True, "reason": "same size"},
        "seconds": 12.5,
        "stopped_by_time_cap": False,
    }


def build_plan() -> AnalysisPlan:
    dag = {
        "nodes": [
            {"name": "RemoteWork", "measured": True},
            {"name": "JobSat", "measured": True},
            {"name": "Age", "measured": True},
            {"name": "Culture", "measured": False},
        ],
        "edges": [["Age", "RemoteWork"], ["Age", "JobSat"], ["RemoteWork", "JobSat"]],
        "adjustment_set": ["Age"],
    }
    p1 = _program(
        "H1",
        "JobSat",
        "RemoteWork",
        family="linear_regression",
        role="primary",
        covariates=["Age"],
        reference="In-person",
        sesoi=0.5,
    )
    p2 = _program(
        "H2",
        "ConvertedCompYearly",
        "RemoteWork",
        family="mean_difference",
        role="secondary",
        reference="In-person",
        sesoi=0.1,
        population=[
            {"variable": "ConvertedCompYearly", "levels": [], "min": 1000.0, "max": 1000000.0}
        ],
        transforms=[
            {"kind": "log", "variables": ["ConvertedCompYearly"], "levels": [], "into": None}
        ],
    )
    p3 = _program(
        "H3",
        "JobSat",
        "AISelect",
        family="anova",
        role="secondary",
        sesoi=0.3,
    )
    hypotheses = [
        _hypothesis(
            "H1",
            "Remote work raises job satisfaction.",
            "causal",
            "primary",
            "confirmatory",
            "RemoteWork",
            "JobSat",
            ["In-person", "Remote"],
            p1,
            0.5,
            dag=dag,
        ),
        _hypothesis(
            "H2",
            "Remote workers earn more.",
            "association",
            "secondary",
            "confirmatory",
            "RemoteWork",
            "ConvertedCompYearly",
            ["In-person", "Remote"],
            p2,
            0.1,
            transform="log",
        ),
        _hypothesis(
            "H3",
            "AI tool use is linked to job satisfaction.",
            "association",
            "secondary",
            "exploratory",
            "AISelect",
            "JobSat",
            "per unit",
            p3,
            0.3,
        ),
    ]
    robustness = {
        item["id"]: {
            "forks": [
                {
                    "name": "rank test",
                    "change": "use the rank-based family",
                    "program": {**item["program"], "family": "rank_difference"},
                }
            ],
            "negative_control": {"variable": "Employment", "reason": "should not depend on it"}
            if item["id"] != "H3"
            else {"none_reason": "no variable is plausibly unrelated"},
            "sensitivity": {"method": "confounding_evalue"} if item["id"] == "H1" else None,
            "missing_data": {
                "strategy": "complete_case",
                "mechanism_note": "Missing answers are assumed unrelated to the outcome.",
                "anomaly_ids": [],
            },
        }
        for item in hypotheses
    }
    diagnosis = {
        "releases": [
            {
                "id": "release-1",
                "job_id": "job-1",
                "op": "relations",
                "columns": ["RemoteWork", "JobSat", "Age", "ConvertedCompYearly", "AISelect"],
                "related": ["RemoteWork", "Age", "AISelect"],
                "population": [],
                "answer_sha256": "c" * 64,
                "at": "2026-10-27T10:00:00Z",
            }
        ],
        "hypotheses": {
            "H1": _diagnosis_entry(p1, 0.5, 0.91),
            "H2": _diagnosis_entry(p2, 0.1, 0.88),
            "H3": _diagnosis_entry(p3, 0.3, 0.55),
        },
    }
    return AnalysisPlan(
        id="analysis-plan",
        version=1,
        pinned={"snapshot-1": "d" * 64, "set-1": "e" * 64},
        hypotheses=hypotheses,
        robustness=robustness,
        design_diagnosis=diagnosis,
        external_validation={
            "H1": {
                "source_id": "survey-2023",
                "column_map": {"RemoteWork": "Remote", "JobSat": "Satisfaction"},
                "when": "after_primary_result",
            }
        },
        figure_slots=figure_slots(hypotheses),
        family_structure=family_structure(hypotheses, ALPHA),
    )


def edited(plan: AnalysisPlan, **changes: Any) -> AnalysisPlan:
    """A copy of the plan with some top-level fields replaced."""
    data = copy.deepcopy(plan.model_dump())
    data.update(changes)
    return AnalysisPlan(**data)
