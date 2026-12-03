"""The figures of the result package that come from Table 1 and the comparisons.

Every row repeats the value of a record the figure cites, and a row never holds a missing
number: a figure with no complete row is not made. The outcome appears only when Table 1 listed
it, which it does not while the confirmation rows are sealed."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from logos_analysis.registry.core import CI_LEVEL
from logos_tables.blind_review import IMBALANCE_AT

from logos_execution.report.plain_names import PlainNames
from logos_execution.report_words import say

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
    plain: PlainNames | None = None,
) -> list[dict[str, Any]]:
    """One figure per hypothesis whose Table 1 lists the outcome: the outcome in each exposure
    group. A numeric outcome is a ``distribution``: the rows, the mean and the standard deviation
    of each group and the quartiles and the 5th and 95th percentiles of a group that the
    firewall's statistics floor lets leave (``logos_tables.ops.table_one`` leaves out a group
    under it, so a small group has no quantile column here). A categorical one is a
    ``proportion``: the share of each level with its Wilson 95% interval. A numeric outcome also
    gives a second ``distribution`` figure, the rows of each group in bins shared by the groups; a
    bin that holds fewer rows than the limit, and an empty one, has no row. ``plain`` gives each
    group, the exposure and the outcome the plain name the dataset dictionary has for it."""
    value_of = {d["descriptive_id"]: d["value"] for d in descriptives}
    plain = plain or PlainNames([])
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
        outcome_name = None
        exposure = str(table["exposure"])
        plain.know(exposure, [g["label"] for g in table["groups"]])
        for group in table["groups"]:
            base = f"{entry}-table-one-{group['label']}"
            shown = plain.level(exposure, group["label"])
            for column in group["columns"]:
                if column.get("role") != _OUTCOME:
                    continue
                numeric = column["kind"] == "numeric"
                outcome_name = column["column"]
                if numeric:
                    mean_id = f"{base}-{column['column']}-mean"
                    if mean_id not in value_of:
                        continue
                    row = {"group": group["label"], "group_label": shown, "n": column["n"]}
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
                                "group_label": shown,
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
                                "group_label": shown,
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
                "x": {"field": "group", "label": plain.column(exposure), "unit": None},
                "y": {
                    "field": "mean" if numeric else "p",
                    "label": (
                        plain.column(outcome_name)
                        if numeric and outcome_name
                        else "Mean of the outcome"
                        if numeric
                        else "Share of the group"
                    ),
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
                    "x": {
                        "field": "bin_low",
                        "label": plain.column(outcome_name) if outcome_name else "Outcome",
                        "unit": units.get(hid),
                    },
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
    lang: str = "en",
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
                "x": {"field": "label", "label": say("figure_analysis", lang), "unit": None},
                "y": {
                    "field": "estimate",
                    "label": say("figure_estimate", lang),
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
    tree: Mapping[str, Any] | None, held: Collection[str] | None = None, lang: str = "en"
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
                "x": {"field": "label", "label": say("figure_direction", lang), "unit": None},
                "y": {"field": "estimate", "label": say("figure_estimate", lang), "unit": None},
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
            "layout": "evalue",
            "reference": 1,
            "x": {"field": "label", "label": "Analysis", "unit": None},
            "y": {"field": "evalue_point", "label": "E-value", "unit": "risk ratio"},
            "group": None,
            "rows": rows,
            "source_ids": [r["comparison_id"] for r in rows],
        }
    ]


def set_figures(
    sets: Mapping[str, Mapping[str, Any]],
    robustness: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]],
    analyses: Sequence[Mapping[str, Any]],
    hypothesis_of: Mapping[str, str],
    run_ids: set[str],
    units: Mapping[str, str],
    plain: PlainNames,
    lang: str = "en",
) -> list[dict[str, Any]]:
    """The figures of the richer sets of each hypothesis whose main program has a run in the
    package: ``balance`` (the standardised difference of each covariate, read against 0.1),
    ``estimates`` of the subgroups, a ``sensitivity`` specification curve (the estimate for each
    subset of the adjustment set, with the covariates each holds) and a ``sensitivity``
    permutation null (the t of each permutation in bins, with the observed t). A figure with no
    row is not made, and a level a group is too small to estimate has a row with no number. The
    rows are computed values; none of them feeds a verdict."""
    decision_of = {
        h: a.get("decision") or {} for a in analyses for h in a.get("hypothesis_ids") or []
    }
    primary = {hypothesis_of[c["comparison_id"]]: c for c in comparisons if c["role"] == "primary"}
    estimate_word = say("figure_estimate", lang)
    found: list[dict[str, Any]] = []
    for hid, record in sets.items():
        if record.get("experiment_id") not in run_ids:
            continue
        reference = (decision_of.get(hid) or {}).get("null_value")
        level = (primary.get(hid) or {}).get("ci_level") or CI_LEVEL
        interval = f"{level:.0%} CI"
        exposure = record.get("exposure")
        balance = (record.get("balance") or {}).get("rows") or []
        if balance:
            found.append(
                {
                    "figure_id": f"{hid}-balance",
                    "title": f"Covariate balance between the {exposure} groups, confirmation rows",
                    "chart": "bar",
                    "kind": "balance",
                    "reference": IMBALANCE_AT,
                    # the value on y, as in every other bar figure: a reader of the package
                    # takes the y field of a bar as its number
                    "x": {"field": "label", "label": "Covariate", "unit": None},
                    "y": {"field": "smd", "label": say("figure_smd", lang), "unit": None},
                    "group": None,
                    "rows": [
                        {
                            "covariate": r["covariate"],
                            "label": plain.column(r["covariate"]),
                            "round": _CONFIRM,
                            "smd": r["smd"],
                        }
                        for r in balance
                    ],
                    "source_ids": [hid],
                }
            )
        for name in {s["covariate"] for s in record.get("subgroups") or []}:
            plain.know(name, [s["level"] for s in record["subgroups"] if s["covariate"] == name])
        subgroups = [
            {
                "covariate": s["covariate"],
                "covariate_label": plain.column(s["covariate"]),
                "level": s["level"],
                "level_label": plain.level(s["covariate"], s["level"]),
                "label": (
                    f"{plain.column(s['covariate'])}: {plain.level(s['covariate'], s['level'])}"
                ),
                "round": _CONFIRM,
                "role": "subgroup",
                "n": s.get("n"),
                "estimate": s.get("estimate"),
                "ci_low": s.get("ci_low"),
                "ci_high": s.get("ci_high"),
                **({"note": say("figure_too_few", lang)} if s.get("too_few") else {}),
            }
            for s in record.get("subgroups") or []
        ]
        overall = primary.get(hid)
        if any(s["estimate"] is not None for s in subgroups) and overall is not None:
            found.append(
                {
                    "figure_id": f"{hid}-subgroups",
                    "title": f"Estimate of {hid} within levels of each covariate, confirmation "
                    "rows",
                    "chart": "interval",
                    "kind": "estimates",
                    "reference": reference,
                    "interval": interval,
                    "x": {"field": "label", "label": say("figure_subgroup", lang), "unit": None},
                    "y": {"field": "estimate", "label": estimate_word, "unit": units.get(hid)},
                    "group": None,
                    "rows": [
                        {
                            "label": say("figure_overall", lang),
                            "round": _CONFIRM,
                            "role": "overall",
                            "n": record.get("n"),
                            "estimate": overall["estimate"],
                            "ci_low": overall["ci_low"],
                            "ci_high": overall["ci_high"],
                        },
                        *subgroups,
                    ],
                    "source_ids": [hid],
                }
            )
        curve = record.get("spec_curve") or {}
        ordered = sorted(curve.get("rows") or [], key=lambda r: r["estimate"])
        if ordered:
            found.append(
                {
                    "figure_id": f"{hid}-specification-curve",
                    "title": (
                        f"Estimate of {hid} for each subset of its covariates, confirmation rows"
                    ),
                    "chart": "scatter",
                    "kind": "sensitivity",
                    "layout": "spec_curve",
                    "reference": reference,
                    "interval": interval,
                    "x": {"field": "spec", "label": say("figure_spec_x", lang), "unit": None},
                    "y": {"field": "estimate", "label": estimate_word, "unit": units.get(hid)},
                    "group": None,
                    "rows": [{"spec": i, "round": _CONFIRM, **r} for i, r in enumerate(ordered, 1)],
                    "source_ids": [hid],
                }
            )
    for entry in robustness:
        shown = (entry.get("null") or {}) if entry.get("kind") == "freedman_lane" else {}
        hid = entry.get("hypothesis_id")
        if not shown.get("bins") or entry.get("experiment_id") is None or hid is None:
            continue
        found.append(
            {
                "figure_id": f"{hid}-permutation-null",
                "title": f"Permutation null of the exposure's t statistic for {hid}",
                "chart": "bar",
                "kind": "sensitivity",
                "layout": "permutation_null",
                "x": {"field": "bin_low", "label": say("figure_null_x", lang), "unit": None},
                "y": {
                    "field": "permutations",
                    "label": say("figure_null_y", lang),
                    "unit": "permutations",
                },
                "group": None,
                "rows": [
                    *shown["bins"],
                    {
                        "role": "observed",
                        "observed": shown["observed"],
                        "p_value": entry["p_value"],
                    },
                ],
                "source_ids": [hid],
            }
        )
    return found
