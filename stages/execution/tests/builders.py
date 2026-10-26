"""Small valid objects for the tests."""

from __future__ import annotations

from logos_contract import EvidenceRecord
from logos_contract.artifacts import DataCard, Hypothesis
from logos_contract.artifacts.experiment_design import IndexedExperiment
from logos_contract.jobs import (
    DiagnosticResult,
    Estimate,
    NegativeControl,
    RowResult,
    VariantResult,
)


def experiment(experiment_id="E1", **over) -> IndexedExperiment:
    fields = {
        "experiment_id": experiment_id,
        "type": "analysis",
        "hypothesis_ids": ["H1"],
        "datasets": ["D1"],
        "baselines": [],
        "metrics": ["m"],
        "controls": [],
        "outcome": ["y"],
        "exposure": ["x"],
        "rows": "confirmation",
        "plan_section": "3",
        "role": "primary",
        "family": "mean_difference",
        "alpha": 0.05,
        "sesoi": 0.2,
    }
    return IndexedExperiment.model_validate({**fields, **over})


def hypothesis(hypothesis_id="H1", prediction="> 0", **over) -> Hypothesis:
    fields = {
        "id": hypothesis_id,
        "statement": "x raises y",
        "prediction": prediction,
        "falsify": {"text": "no effect", "zone": [None, 0.0], "unit": "points"},
    }
    return Hypothesis.model_validate({**fields, **over})


def estimate(value=0.5, low=0.3, high=0.7, p=0.001, metric="mean_difference", **over) -> Estimate:
    fields = {
        "metric": metric,
        "value": value,
        "ci_low": low,
        "ci_high": high,
        "ci90_low": low,
        "ci90_high": high,
        "p_value": p,
        "n_used": 100,
    }
    return Estimate.model_validate({**fields, **over})


def row(experiment_id="E1", est: Estimate | None = None, **over) -> RowResult:
    fields = {
        "experiment_id": experiment_id,
        "status": "computed",
        "family": "mean_difference",
        "estimate": est or estimate(),
    }
    return RowResult.model_validate({**fields, **over})


def not_computed(experiment_id="E1", reason="levels") -> RowResult:
    return RowResult(
        experiment_id=experiment_id,
        status="not_computed",
        reason=reason,
        family="mean_difference",
    )


def variant(est: Estimate, kind="no_covariates") -> VariantResult:
    return VariantResult(variant=kind, status="computed", estimate=est)


def bad_diagnostic() -> DiagnosticResult:
    return DiagnosticResult(check="vif_above_10", value=12.0, bad=True)


def control(k=20, n_significant=1) -> NegativeControl:
    return NegativeControl(k=k, n_significant=n_significant)


def card(design: dict | None = None) -> DataCard:
    return DataCard.model_validate(
        {
            "design": design,
            "title": "Survey",
            "n_rows": 10,
            "n_columns": 2,
            "source": {"filename": "s.csv", "format": "csv", "sha256": "a" * 64},
            "variables": [
                {
                    "name": name,
                    "position": i,
                    "type": "numeric",
                    "measure": "scale",
                    "measure_source": "code",
                    "summary": {"n_valid": 10, "n_missing": 0},
                }
                for i, name in enumerate(["x", "y"])
            ],
        }
    )


def record(record_id="R1", **over) -> EvidenceRecord:
    fields = {
        "record_id": record_id,
        "analysis_id": record_id,
        "hypothesis_ids": ["H1"],
        "role": "primary",
        "verdict": "supported",
        "reason": "p_and_direction",
        "confirmatory": True,
        "grade": "A",
        "seal_id": "seal-1",
        "spec_sha256": "s" * 64,
        "snapshot_sha256": "n" * 64,
    }
    return EvidenceRecord.model_validate({**fields, **over})
