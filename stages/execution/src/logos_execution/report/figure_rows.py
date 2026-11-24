"""The figures of the result package that come from Table 1 and the comparisons.

Every row repeats the value of a record the figure cites, and a row never holds a missing
number: a figure with no complete row is not made. The outcome appears only when Table 1 listed
it, which it does not while the confirmation rows are sealed."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL

_OUTCOME = "outcome"
#: The percentile descriptives of a Table 1 column and the row field each fills, in row order.
_QUANTILE_FIELDS = (
    ("p25", "q25"),
    ("median", "median"),
    ("p75", "q75"),
    ("p5", "q05"),
    ("p95", "q95"),
)
_EXPLORE, _CONFIRM = "explore", "confirm"


def outcome_figures(
    table_one_entries: Sequence[Mapping[str, Any]],
    descriptives: Sequence[Mapping[str, Any]],
    units: Mapping[str, str],
    hypothesis_of: Mapping[str, str],
    run_ids: set[str],
) -> list[dict[str, Any]]:
    """One figure per hypothesis whose Table 1 lists the outcome: the outcome in each exposure
    group. A numeric outcome is a ``distribution``: the rows, the mean and the standard deviation
    of each group and the quartiles and the 5th and 95th percentiles of a group that the
    firewall's statistics floor lets leave (``logos_tables.ops.table_one`` leaves out a group
    under it, so a small group has no quantile column here). A categorical one is a
    ``proportion``: the share of each level with its Wilson 95% interval. A numeric outcome also
    gives a second ``distribution`` figure, the rows of each group in bins shared by the groups; a
    bin that holds fewer rows than the limit, and an empty one, has no row."""
    value_of = {d["descriptive_id"]: d["value"] for d in descriptives}
    found: list[dict[str, Any]] = []
    for table in table_one_entries:
        entry = table["experiment_id"]
        if entry not in run_ids:
            continue
        hid = hypothesis_of[entry]
        rows: list[dict[str, Any]] = []
        sources: list[str] = []
        bin_rows: list[dict[str, Any]] = []
        bin_sources: list[str] = []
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
                    row = {"group": group["label"], "n": column["n"]}
                    for word, field in _QUANTILE_FIELDS:
                        quantile_id = f"{base}-{column['column']}-{word}"
                        if quantile_id in value_of:
                            row[field] = value_of[quantile_id]
                            sources.append(quantile_id)
                    row["mean"] = value_of[mean_id]
                    sources.append(mean_id)
                    sd_id = f"{base}-{column['column']}-sd"
                    if sd_id in value_of:
                        row["sd"] = value_of[sd_id]
                        sources.append(sd_id)
                    rows.append(row)
                    bins = column.get("bins") or {}
                    edges = [
                        -e["abs"] if e["negative"] else e["abs"] for e in bins.get("edges", [])
                    ]
                    for i, count in enumerate(bins.get("counts") or []):
                        # a bin under the limit has no count and no row
                        if count is None:
                            continue
                        bin_rows.append(
                            {
                                "group": group["label"],
                                "bin_low": edges[i] if i > 0 else None,
                                "bin_high": edges[i + 1] if i < len(edges) - 2 else None,
                                "count": count,
                            }
                        )
                        bin_sources.append(f"{base}-{column['column']}-bin-{i}")
                else:
                    for level in column["levels"]:
                        share_id = f"{base}-{column['column']}-share of {level['label']}"
                        if share_id in value_of:
                            row = {
                                "group": group["label"],
                                "level": str(level["label"]),
                                "n": column["n"],
                                "p": value_of[share_id],
                            }
                            sources.append(share_id)
                            for side in ("low", "high"):
                                edge_id = f"{share_id} ci {side}"
                                if edge_id in value_of:
                                    row[f"ci_{side}"] = value_of[edge_id]
                                    sources.append(edge_id)
                            rows.append(row)
        if not rows:
            continue
        found.append(
            {
                "figure_id": f"{hid}-outcome-by-group",
                "title": f"Outcome by {table['exposure']} group, confirmation rows",
                "chart": "bar",
                "kind": "distribution" if numeric else "proportion",
                "interval": "mean ± SD" if numeric else "95% CI",
                "x": {"field": "group", "label": str(table["exposure"]), "unit": None},
                "y": {
                    "field": "mean" if numeric else "p",
                    "label": "Mean of the outcome" if numeric else "Share of the group",
                    "unit": units.get(hid) if numeric else "share",
                },
                "group": None if numeric else "level",
                "rows": rows,
                "source_ids": sources,
            }
        )
        if numeric and bin_sources:
            found.append(
                {
                    "figure_id": f"{hid}-outcome-bins",
                    "title": f"Outcome histogram by {table['exposure']} group, confirmation rows",
                    "chart": "bar",
                    "kind": "distribution",
                    "x": {"field": "bin_low", "label": "Outcome", "unit": units.get(hid)},
                    "y": {"field": "count", "label": "Rows", "unit": "rows"},
                    "group": "group",
                    "rows": bin_rows,
                    "source_ids": bin_sources,
                }
            )
    return found


def estimate_figures(
    comparisons: Sequence[Mapping[str, Any]],
    analyses: Sequence[Mapping[str, Any]],
    hypothesis_of: Mapping[str, str],
    units: Mapping[str, str] | None = None,
    tree: Mapping[str, Any] | None = None,
    labels: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """One ``estimates`` figure per hypothesis: the nodes the explore round chose, when the
    package carries its tree (round ``explore``, the exploration rows), then the main estimate and
    each robustness fork of the confirmation (round ``confirm``), with the interval and the margin
    the plan decided by. ``labels`` names a comparison in the package's language where its own
    label is only an id. A comparison whose interval was not computed has no row, and neither has
    a chosen node that computed none; a hypothesis with no row has no figure."""
    decision_of = {
        h: a.get("decision") or {} for a in analyses for h in a.get("hypothesis_ids") or []
    }
    by_hypothesis: dict[str, list[Mapping[str, Any]]] = {}
    for c in sorted(comparisons, key=lambda c: c["role"] != "primary"):
        by_hypothesis.setdefault(hypothesis_of[c["comparison_id"]], []).append(c)
    found: list[dict[str, Any]] = []
    for hid, own in by_hypothesis.items():
        decision = decision_of.get(hid) or {}
        explored = [
            {
                "node_id": n["node_id"],
                "label": _node_label(n),
                "round": _EXPLORE,
                "role": "chosen",
                "estimate": n["estimate"]["value"],
                "ci_low": n["estimate"]["ci_low"],
                "ci_high": n["estimate"]["ci_high"],
                "null_value": decision.get("null_value"),
                "margin": decision.get("min_effect"),
            }
            for n in _nodes(tree, hid)
            if n["status"] == "chosen"
        ]
        confirmed = [
            {
                "comparison_id": c["comparison_id"],
                "label": (labels or {}).get(c["comparison_id"], str(c["label"])),
                "round": _CONFIRM,
                "role": c["role"],
                "estimate": c["estimate"],
                "ci_low": c["ci_low"],
                "ci_high": c["ci_high"],
                "null_value": decision.get("null_value"),
                "margin": decision.get("min_effect"),
            }
            for c in own
            if None not in (c["estimate"], c["ci_low"], c["ci_high"])
        ]
        if not confirmed:
            continue
        level = next((c["ci_level"] for c in own if c.get("ci_level")), CI_LEVEL)
        found.append(
            {
                "figure_id": f"{hid}-estimate-interval",
                "title": f"Estimate and interval of {hid}, with its margin",
                "chart": "interval",
                "kind": "estimates",
                "reference": decision.get("null_value"),
                "interval": f"{level:.0%} CI",
                "x": {"field": "label", "label": "Analysis", "unit": None},
                "y": {
                    "field": "estimate",
                    "label": "Estimate",
                    "unit": (units or {}).get(hid),
                },
                "group": None,
                "rows": [*explored, *confirmed],
                # a chosen node's estimate is a record of the research tree the package carries;
                # the hypothesis names whose tries they are
                "source_ids": [r["comparison_id"] for r in confirmed] + ([hid] if explored else []),
            }
        )
    return found


def _nodes(tree: Mapping[str, Any] | None, hid: str) -> list[Mapping[str, Any]]:
    """The nodes of ``tree`` for hypothesis ``hid`` that computed an estimate with its interval."""
    return [
        n
        for n in (tree or {}).get("nodes") or []
        if n.get("hypothesis_id") == hid
        and all(
            (n.get("estimate") or {}).get(k) is not None for k in ("value", "ci_low", "ci_high")
        )
    ]


def _node_label(node: Mapping[str, Any]) -> str:
    """What the node computed, as the sentence of its ``line`` names it (between the hypothesis and
    the first colon), then its id: two nodes may compute the same way."""
    named = str(node.get("line") or "").partition(": ")[0].partition(" · ")[2].strip()
    return f"{named} ({node['node_id']})" if named else str(node["node_id"])


def tree_figures(
    tree: Mapping[str, Any] | None, held: Collection[str] | None = None
) -> list[dict[str, Any]]:
    """One ``tree`` figure per hypothesis: every node of the explore round that computed an
    estimate with its interval, with its kind and status (a node that failed has none and no row).
    The rows are the node records of the package's research tree: exploration rows only. With
    ``held``, only the hypotheses the package holds get a figure: a hypothesis explored but not
    carried to the confirmation is not one of the package's sources, and its nodes stay in the
    research tree."""
    found: list[dict[str, Any]] = []
    for hid in dict.fromkeys(n.get("hypothesis_id") for n in (tree or {}).get("nodes") or []):
        if hid is None or (held is not None and hid not in held):
            continue
        if not (own := _nodes(tree, hid)):
            continue
        found.append(
            {
                "figure_id": f"{hid}-research-tree",
                "title": f"Estimates of the directions tried for {hid}, exploration rows",
                "chart": "interval",
                "kind": "tree",
                "interval": f"{CI_LEVEL:.0%} CI",
                "x": {"field": "label", "label": "Direction", "unit": None},
                "y": {"field": "estimate", "label": "Estimate", "unit": None},
                "group": None,
                "rows": [
                    {
                        "node_id": n["node_id"],
                        "label": _node_label(n),
                        "round": _EXPLORE,
                        "kind": n["kind"],
                        "status": n["status"],
                        "estimate": n["estimate"]["value"],
                        "ci_low": n["estimate"]["ci_low"],
                        "ci_high": n["estimate"]["ci_high"],
                    }
                    for n in own
                ],
                "source_ids": [hid],
            }
        )
    return found


def sensitivity_figures(
    sensitivity: Sequence[Mapping[str, Any]], labels: Mapping[str, str]
) -> list[dict[str, Any]]:
    """One ``sensitivity`` figure for the E-values that were computed: for each comparison the
    strength of confounding that would explain its estimate (point) and its interval limit away
    (bound). A comparison with no E-value has no row."""
    rows = [
        {
            "comparison_id": s["comparison_id"],
            "label": labels.get(s["comparison_id"], s["comparison_id"]),
            "evalue_point": s["evalue_point"],
            "evalue_limit": s["evalue_limit"],
        }
        for s in sensitivity
        if s["status"] == "computed" and None not in (s["evalue_point"], s["evalue_limit"])
    ]
    if not rows:
        return []
    return [
        {
            "figure_id": "evalue",
            "title": "E-value of each comparison: the confounding that would explain it away",
            "chart": "table",
            "kind": "sensitivity",
            "reference": 1,
            "x": {"field": "label", "label": "Analysis", "unit": None},
            "y": {"field": "evalue_point", "label": "E-value", "unit": "risk ratio"},
            "group": None,
            "rows": rows,
            "source_ids": [r["comparison_id"] for r in rows],
        }
    ]
