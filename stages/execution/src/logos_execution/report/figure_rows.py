"""The figures of the result package that come from Table 1 and the comparisons.

Every row repeats the value of a record the figure cites, and a row never holds a missing
number: a figure with no complete row is not made. The outcome appears only when Table 1 listed
it, which it does not while the confirmation rows are sealed."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

_OUTCOME = "outcome"


def outcome_figures(
    table_one_entries: Sequence[Mapping[str, Any]],
    descriptives: Sequence[Mapping[str, Any]],
    units: Mapping[str, str],
    hypothesis_of: Mapping[str, str],
    run_ids: set[str],
) -> list[dict[str, Any]]:
    """One figure per hypothesis whose Table 1 lists the outcome: the outcome in each exposure
    group. A numeric outcome gives the mean and the standard deviation; a categorical one gives the
    share of each level."""
    value_of = {d["descriptive_id"]: d["value"] for d in descriptives}
    found: list[dict[str, Any]] = []
    for table in table_one_entries:
        entry = table["experiment_id"]
        if entry not in run_ids:
            continue
        hid = hypothesis_of[entry]
        rows: list[dict[str, Any]] = []
        sources: list[str] = []
        numeric = True
        for group in table["groups"]:
            base = f"{entry}-table-one-{group['label']}"
            for column in group["columns"]:
                if column.get("role") != _OUTCOME:
                    continue
                numeric = column["kind"] == "numeric"
                if numeric:
                    mean_id = f"{base}-{column['column']}-mean"
                    if mean_id not in value_of:
                        continue
                    row = {"group": group["label"], "n": column["n"], "mean": value_of[mean_id]}
                    sources.append(mean_id)
                    sd_id = f"{base}-{column['column']}-sd"
                    if sd_id in value_of:
                        row["sd"] = value_of[sd_id]
                        sources.append(sd_id)
                    rows.append(row)
                else:
                    for level in column["levels"]:
                        share_id = f"{base}-{column['column']}-share of {level['label']}"
                        if share_id in value_of:
                            rows.append(
                                {
                                    "group": group["label"],
                                    "level": str(level["label"]),
                                    "share": value_of[share_id],
                                }
                            )
                            sources.append(share_id)
        if not rows:
            continue
        found.append(
            {
                "figure_id": f"{hid}-outcome-by-group",
                "title": f"Outcome by {table['exposure']} group, confirmation rows",
                "chart": "bar",
                "x": {"field": "group", "label": str(table["exposure"]), "unit": None},
                "y": {
                    "field": "mean" if numeric else "share",
                    "label": "Mean of the outcome" if numeric else "Share of the group",
                    "unit": units.get(hid) if numeric else "share",
                },
                "group": None if numeric else "level",
                "rows": rows,
                "source_ids": sources,
            }
        )
    return found


def estimate_figures(
    comparisons: Sequence[Mapping[str, Any]],
    analyses: Sequence[Mapping[str, Any]],
    hypothesis_of: Mapping[str, str],
    units: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One figure per hypothesis: its main estimate first, then each robustness fork, with the
    interval and the margin the plan decided by. A comparison whose interval was not computed has
    no row; a hypothesis with no row has no figure."""
    decision_of = {
        h: a.get("decision") or {} for a in analyses for h in a.get("hypothesis_ids") or []
    }
    by_hypothesis: dict[str, list[Mapping[str, Any]]] = {}
    for c in sorted(comparisons, key=lambda c: c["role"] != "primary"):
        by_hypothesis.setdefault(hypothesis_of[c["comparison_id"]], []).append(c)
    found: list[dict[str, Any]] = []
    for hid, own in by_hypothesis.items():
        decision = decision_of.get(hid) or {}
        rows = [
            {
                "comparison_id": c["comparison_id"],
                "label": str(c["label"]),
                "estimate": c["estimate"],
                "ci_low": c["ci_low"],
                "ci_high": c["ci_high"],
                "null_value": decision.get("null_value"),
                "margin": decision.get("min_effect"),
            }
            for c in own
            if None not in (c["estimate"], c["ci_low"], c["ci_high"])
        ]
        if not rows:
            continue
        found.append(
            {
                "figure_id": f"{hid}-estimate-interval",
                "title": f"Estimate and interval of {hid}, with its margin",
                "chart": "interval",
                "x": {"field": "label", "label": "Analysis", "unit": None},
                "y": {
                    "field": "estimate",
                    "label": "Estimate",
                    "unit": (units or {}).get(hid),
                },
                "group": None,
                "rows": rows,
                "source_ids": [r["comparison_id"] for r in rows],
            }
        )
    return found
