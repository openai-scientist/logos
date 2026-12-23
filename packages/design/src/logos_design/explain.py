""" "Ask why" without a model (EX-ED-23): what the design chose for a field, who set it, why, what
was not allowed and why, and what the field's step teaches. The assistant answers from this same
payload when it is available; when it is not, the screen shows it as it is."""

from __future__ import annotations

from typing import Any

from logos_design import comparisons
from logos_design.model import Protocol
from logos_design.standard import Standard, load

#: The step each field is decided at (ED spec, section 6).
STEP_OF = {
    "level": "B0",
    "question": "B0",
    "outcome": "B1",
    "primary_metric": "B1",
    "sesoi": "B1",
    "groups": "B1",
    "variables": "B1",
    "features": "B1",
    "arms": "B2",
    "feature_sets": "B2",
    "matrix": "B2",
    "validation": "B3",
    "analysis.test": "B4",
    "analysis.multiplicity": "B4",
    "analysis.rule": "B4",
    "precision": "B4",
    "dry_run": "B5",
    "run_function": "B5",
    "critique": "B6",
    "statement": "B6",
}


#: The step each field is decided at under a nine-step standard (ed-1.2, ed-methods.html).
NINE_STEP_OF = {
    "level": "S1",
    "question": "S1",
    "outcome": "S1",
    "population": "S1",
    "intercurrent": "S1",
    "primary_metric": "S1",
    "groups": "S1",
    "estimand": "S1",
    "variables": "S2",
    "features": "S2",
    "known_before": "S3",
    "missing_mechanism": "S3",
    "missing_reason": "S3",
    "missing": "S3",
    "balance": "S2",
    "validation": "S3",
    "strategy": "S3",
    "arms": "S4",
    "feature_sets": "S4",
    "matrix": "S4",
    "analysis.test": "S4",
    "analysis.multiplicity": "S4",
    "if_then": "S4",
    "sesoi": "S5",
    "forecast": "S5",
    "analysis.rule": "S5",
    "precision": "S6",
    "diagnosis": "S6",
    "sample_size": "S6",
    "readings": "S5",
    "figures": "S5",
    "tables": "S5",
    "family": "S5",
    "forks": "S7",
    "rivals": "S7",
    "analysis.sensitivity": "S7",
    "e_value": "S7",
    "subgroups": "S7",
    "dry_run": "S8",
    "run_function": "S8",
    "critique": "S9",
    "statement": "S9",
}
NINE_STEPS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9")
SEVEN_STEPS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")


def nine(standard: Standard) -> bool:
    return "S1" in standard.data.get("steps", {})


def step_of(field: str, *, nine_steps: bool = False) -> str:
    table = NINE_STEP_OF if nine_steps else STEP_OF
    if field.startswith(("code:", "critic:")):
        return "S9" if nine_steps else "B6"  # an item of the critique is answered at the end
    for key in sorted(table, key=len, reverse=True):
        if field == key or field.startswith(key + ".") or field.startswith(key):
            return table[key]
    return "S1" if nine_steps else "B1"


def why(protocol: Protocol | None, field: str, standard: Standard | None = None) -> dict[str, Any]:
    s = standard or load(protocol.standard if protocol else "ed-1.0")
    step = step_of(field, nine_steps=nine(s))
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
