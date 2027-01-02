""" "Ask why" without a model: what the design chose for a field, who set it, why, what
was not allowed and why, and what the field's step teaches. The assistant answers from this same
payload when it is available; when it is not, the screen shows it as it is."""

from __future__ import annotations

from typing import Any

from logos_design import comparisons
from logos_design.model import Protocol
from logos_design.standard import Standard, load

#: The step each field is decided at.
STEP_OF = {
    "level": "estimand",
    "question": "estimand",
    "outcome": "estimand",
    "population": "estimand",
    "intercurrent": "estimand",
    "primary_metric": "estimand",
    "groups": "estimand",
    "exposure": "estimand",
    "horizon": "estimand",
    "target": "rule",
    "full_against_baseline": "analysis",
    "own_methods": "analysis",
    "rival_checks": "robustness",
    "diagram": "variables",
    "prior_evidence": "rule",
    "estimand": "estimand",
    "variables": "variables",
    "features": "variables",
    "known_before": "rows",
    "assignment": "rows",
    "drawn_share": "rows",
    "missing_mechanism": "rows",
    "missing_reason": "rows",
    "missing": "rows",
    "balance": "variables",
    "validation": "rows",
    "strategy": "rows",
    "arms": "analysis",
    "feature_sets": "analysis",
    "matrix": "analysis",
    "analysis.test": "analysis",
    "analysis.multiplicity": "analysis",
    "if_then": "analysis",
    "sesoi": "rule",
    "forecast": "rule",
    "analysis.rule": "rule",
    "precision": "power",
    "diagnosis": "power",
    "sample_size": "power",
    "readings": "rule",
    "figures": "rule",
    "tables": "rule",
    "family": "rule",
    "forks": "robustness",
    "rivals": "robustness",
    "analysis.sensitivity": "robustness",
    "e_value": "robustness",
    "subgroups": "robustness",
    "dry_run": "dry_run",
    "run_function": "dry_run",
    "critique": "lock",
    "statement": "lock",
}
STEPS = (
    "estimand",
    "variables",
    "rows",
    "analysis",
    "rule",
    "power",
    "robustness",
    "dry_run",
    "lock",
)


def step_of(field: str) -> str:
    if field.startswith(("code:", "critic:")):
        return "lock"  # an item of the critique is answered at the end
    for key in sorted(STEP_OF, key=len, reverse=True):
        if field.startswith(key):
            return STEP_OF[key]
    return "estimand"


def why(protocol: Protocol | None, field: str, standard: Standard | None = None) -> dict[str, Any]:
    s = standard or (load(protocol.standard) if protocol else load())
    step = step_of(field)
    out: dict[str, Any] = {"field": field, "step": step, "teach": s.step(step)}
    if protocol is None:
        return out
    choice = next((c for c in protocol.choices if c.field == field), None)
    if choice is None:
        choice = next((c for c in protocol.choices if c.field.startswith(field)), None)
    if choice is not None:
        out["choice"] = choice.model_dump(mode="json")
    texts: list[str] = []
    a = protocol.analysis
    if field in ("primary_metric", "analysis") and a.primary_metric:
        texts.append(s.metric_why(a.primary_metric))
    if field.startswith("validation"):
        texts.append(s.scheme_why(protocol.validation.scheme, protocol.data.file_order_only()))
    if field.startswith("analysis.test"):
        texts.append(comparisons.TESTS[a.test].why if a.test in comparisons.TESTS else "")
    if field.startswith("analysis.sensitivity") or field == "sensitivity":
        texts += [f"{x.replace('_', ' ')}: {s.sensitivity_why(x)}" for x in a.sensitivity]
    if field.startswith("analysis.rule"):
        texts.append(a.rule.said())
    if field == "balance" and protocol.balance is not None:
        out["balance"] = protocol.balance.model_dump(mode="json")
    if field == "precision" and protocol.precision is not None:
        texts.append(protocol.precision.note)
    if field.startswith("diagnosis") and protocol.diagnosis is not None:
        texts.append(protocol.diagnosis.note)
    if field.startswith("sesoi_basis") and protocol.decisions.sesoi_basis:
        texts.append(s.data.get("sesoi_bases", {}).get(protocol.decisions.sesoi_basis, ""))
    if field.startswith("estimand") and protocol.estimand is not None:
        texts.append(s.data.get("claims", {}).get(protocol.estimand.claim, ""))
    if field.startswith("matrix") or field in ("arms", "feature_sets"):
        texts.append(s.models["why"]["baseline"])
        texts.append(s.models["why"]["menu"])
    out["standard"] = [t for t in texts if t]
    return out
