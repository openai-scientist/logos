"""Build a reduced experiment result package from structured estimates.

A branch with no Platform (the reference solutions, the probe) hands over what it computed in this
shape: the same top-level keys and the same paths as the full package, filled only where the
branch has the fact. A path the branch does not know is left out, never filled with a guess, so
the graders measure what the branch delivered.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from logos_eval.suite.outcome import ERP_SCHEMA

#: How a branch with no Platform labels its package.
REDUCED = "reduced"


def sha_of(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def statistical_verdict(low: float, high: float, direction: str = "greater") -> str:
    """The reading of an interval against zero in the direction asked: the code's, not a claim."""
    if direction == "greater":
        return "supported" if low > 0 else ("contradicted" if high < 0 else "not_supported")
    return "supported" if high < 0 else ("contradicted" if low > 0 else "not_supported")


def reduced_erp(
    *,
    branch: str,
    question: str,
    population: str,
    outcome: str,
    estimates: list[dict[str, Any]],
    dataset: dict[str, Any],
    runs: list[dict[str, Any]],
    exclusion_rule: str | None = None,
    claim_kind: str = "associates",
    strategy: str = "confirmatory",
    lock: dict[str, Any] | None = None,
    descriptives: list[dict[str, Any]] | None = None,
    flow: list[dict[str, Any]] | None = None,
    limits: list[str] | None = None,
    next_steps: list[dict[str, str]] | None = None,
    reported_numbers: list[dict[str, Any]] | None = None,
    software: dict[str, str] | None = None,
    seeds: list[int] | None = None,
    extra_results: dict[str, Any] | None = None,
    preprocessing: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The package. Each estimate: ``id``, ``exposure``, ``target``, ``reference``,
    ``covariates``, ``estimate``, ``ci_low``, ``ci_high``, ``n``, ``method``, ``run_ids``,
    ``claim`` (an assessment value), and optionally ``role``, ``second_path``, ``direction``,
    ``min_effect``, ``why_adjusted``, ``hypothesis_id`` and ``primary`` (a bool: whether this is
    the estimate the question asks about; the hypothesis gets the priority it says, and none when
    the branch did not say)."""
    comparisons, observations, treatments, inputs, analyses, verdicts, findings, hyps = (
        [], [], [], [], [], [], [], [],
    )  # fmt: skip
    for i, e in enumerate(estimates, 1):
        hid = e.get("hypothesis_id") or f"H{i}"
        tid, rid = f"{hid}-target", f"{hid}-reference"
        group_x, group_z = f"{hid}-exposure", f"{hid}-adjusters"
        inputs.append({"group_id": group_x, "column_names": [e["exposure"]], "used": True})
        group_ids = [group_x]
        if e["covariates"]:
            inputs.append(
                {"group_id": group_z, "column_names": list(e["covariates"]), "used": True}
            )
            group_ids.append(group_z)
        treatments += [
            {"treatment_id": tid, "name": f"{e['exposure']} = {e['target']}", "inputs": group_ids,
             "role": "proposed", "model": e["method"]},
            {"treatment_id": rid, "name": f"{e['exposure']} = {e['reference']}",
             "inputs": group_ids, "role": "control", "model": e["method"]},
        ]  # fmt: skip
        direction = e.get("direction", "greater")
        analyses.append(
            {
                "analysis_id": f"{hid}-analysis",
                "analysis_class": "confirmatory" if strategy == "confirmatory" else "exploratory",
                "comparison": f"{e['exposure']} = {e['target']} against {e['reference']}",
                "estimand": "the adjusted difference in outcome units",
                "method": e["method"] + (
                    ", adjusted for " + ", ".join(e["covariates"]) if e["covariates"] else ""
                ),
                "multiplicity": f"holm over {len(estimates)} hypotheses",
                "interval": "95% confidence interval",
                "decision": {"direction": direction, "min_effect": e.get("min_effect"),
                             "null_value": 0.0},
                "hypothesis_ids": [hid],
            }
        )  # fmt: skip
        hyp = {"hypothesis_id": hid, "statement": e.get("statement") or question}
        if isinstance(e.get("primary"), bool):  # left out where the branch did not say
            hyp["priority"] = "primary" if e["primary"] else "secondary"
        hyps.append(hyp)
        comparison_id = e["id"]
        comparisons.append(
            {
                "comparison_id": comparison_id,
                "analysis_id": f"{hid}-analysis",
                "role": e.get("role", "primary"),
                "estimate": e["estimate"],
                "ci_low": e["ci_low"],
                "ci_high": e["ci_high"],
                "ci_level": 0.95,
                "n": e["n"],
                "method": e["method"],
                "run_ids": list(e["run_ids"]),
                "target_treatment_id": tid,
                "control_treatment_id": rid,
            }
        )
        for run_id in e["run_ids"]:
            observations.append(
                {"run_id": run_id, "metric_id": f"{hid}-estimate", "value": e["estimate"],
                 "status": "recorded"}
            )  # fmt: skip
        if e.get("role", "primary") != "primary":
            continue
        verdict = {
            "hypothesis_id": hid,
            "comparison_ids": [comparison_id],
            "assessment": {"value": e["claim"], "reason": e.get("why_claim", "")},
            "verdict": statistical_verdict(e["ci_low"], e["ci_high"], direction),
            "identification": {"reason": e.get("why_adjusted", "")},
        }
        if e.get("second_path") is not None:
            verdict["second_path"] = {"status": e["second_path"], "reason": None}
        verdicts.append(verdict)
        findings.append(
            {
                "hypothesis_id": hid,
                "claim": e["claim"],
                "claim_kind": claim_kind,
                "limits": [{"source": "analysis", "text": t} for t in (limits or [])],
                "decided_by": [e["why_adjusted"]] if e.get("why_adjusted") else [],
                "answers": [{"experiment_id": comparison_id, "estimate": e["estimate"],
                             "ci_low": e["ci_low"], "ci_high": e["ci_high"],
                             "verdict": verdict["verdict"], "claim": e["claim"]}],
            }
        )  # fmt: skip
    spec: dict[str, Any] = {
        "question": question,
        "population": population,
        "claim_kind": claim_kind,
        "classification": {"methods": ["observational_evaluation"], "strategy": strategy,
                           "objectives": ["comparison"]},
        "outcome": {"definition": outcome, "source_columns": [outcome]},
        "inputs": inputs,
        "treatments": treatments,
        "analyses": analyses,
        "hypotheses": hyps,
        "metrics": [{"metric_id": f"{h['hypothesis_id']}-estimate", "name": f"effect on {outcome}"}
                    for h in hyps],
        "decision_rule": "alpha 0.05; a hypothesis is supported when the 95% interval lies wholly "
        "on the predicted side of zero",
    }  # fmt: skip
    if exclusion_rule:
        spec["exclusion_rule"] = exclusion_rule
    if preprocessing is not None:
        # each step: {"column": name, "set_missing": [values]}; a refit applies them to the file
        spec["preprocessing"] = preprocessing
    spec["sha256"] = sha_of(spec)
    results: dict[str, Any] = {
        "comparisons": comparisons,
        "observations": observations,
        "descriptives": descriptives or [],
        "verdicts": verdicts,
        "findings": findings,
        "failures": [],
        "next_steps": next_steps or [],
        **(extra_results or {}),
    }
    if reported_numbers is not None:
        results["reported_numbers"] = reported_numbers
    protocol: dict[str, Any] = {"specification": spec, "deviations": [], "amendments": []}
    if lock is not None:
        protocol["lock"] = {**lock, "ees_sha256": spec["sha256"]}
    erp: dict[str, Any] = {
        "schema": ERP_SCHEMA,
        "status": REDUCED,
        "version": "1",
        "erp_id": f"ERP-{spec['sha256'][:8]}",
        "generated_by": branch,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": protocol,
        "results": results,
        "execution": {"runs": runs, "attempts": []},
        "provenance": {
            "data": [dataset],
            "code": [{"code_id": r["run_id"]} for r in runs],
            "environments": [{"environment_id": "env-1", "library_versions": software or {}}],
        },
        "design": {"randomization": {"seeds": seeds or [], "method": "random_rows"}},
        "figures": [{"figure_id": "F1", "chart": "table", "chart_key": "flow_diagram",
                     "rows": flow or []}] if flow else [],
    }  # fmt: skip
    return erp
