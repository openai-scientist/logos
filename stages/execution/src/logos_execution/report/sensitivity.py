"""The sensitivity of each confirmatory result to unmeasured confounding, for the result package.

The numbers are the E-values of ``report.evalue``, which reads each estimate on the scale the
calculators of ``logos_analysis.confounding`` take. This module only states, for each confirmatory
comparison, the E-value computed or the reason none could be: a claim that is not causal, a
metric with no valid conversion, a contrast that could not be read. It never guesses a number.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from logos_contract.handoff import AnalysisPlan, EvidenceBundle

_KINDS = ("confounding_evalue", "confounding_evalue_gap")


def confounding_sensitivity(
    plan: AnalysisPlan, bundle: EvidenceBundle, compared: Collection[str]
) -> list[dict[str, Any]]:
    """One entry for each confirmatory hypothesis whose main program has a comparison in
    ``compared``, in plan order."""
    entries: Mapping[str, Mapping[str, Any]] = {
        e["hypothesis_id"]: e for e in bundle.robustness if e.get("kind") in _KINDS
    }
    found: list[dict[str, Any]] = []
    for hypothesis in plan.hypotheses:
        hid, comparison_id = hypothesis["id"], hypothesis["program"]["experiment_id"]
        if hypothesis.get("label") != "confirmatory" or comparison_id not in compared:
            continue
        base = {"comparison_id": comparison_id, "hypothesis_id": hid}
        entry = entries.get(hid)
        if hypothesis["claim_type"] != "causal":
            reason = "the claim is not causal, so unmeasured confounding is not read for it"
        elif entry is None:
            reason = "no E-value was recorded for this result"
        elif entry["kind"] == "confounding_evalue_gap":
            reason = entry["reason"]
        else:
            found.append(
                {
                    **base,
                    "status": "computed",
                    "measure": entry["measure"],
                    "contrast": entry["contrast"],
                    "evalue_point": entry["point"],
                    "evalue_limit": entry["interval"],
                    "conversion": entry.get("conversion"),
                }
            )
            continue
        found.append({**base, "status": "not_computed", "reason": reason})
    return found
