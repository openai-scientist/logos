"""Small, deterministic display projections of the existing data studio reads."""

from typing import Any

from logos_data.kinds import NOT_PROBLEMS

from management.workspace.data import service

GROUPS = (
    "missing",
    "duplicates",
    "unusual values",
    "labels",
    "pattern shifts",
    "relationships",
    "other",
)


def _group(finding: dict[str, Any]) -> str:
    text = f"{finding.get('check', '')} {finding.get('kind', '')}".lower()
    for group, words in (
        ("missing", ("missing", "null", "sentinel", "end_code", "suspect_code")),
        ("duplicates", ("duplicate",)),
        ("labels", ("label", "sparse_categor", "sparse_level")),
        ("pattern shifts", ("shift", "drift", "change_point")),
        (
            "relationships",
            ("association", "correlation", "relationship", "collinear", "linear_combination"),
        ),
        ("unusual values", ("outlier", "unusual", "anomal", "range", "extreme")),
    ):
        if any(word in text for word in words):
            return group
    return "other"


def _pick(item: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    return {key: item[key] for key in fields if key in item}


def _excerpt(value: Any, limit: int = 180) -> tuple[str | None, bool]:
    if not isinstance(value, str):
        return None, False
    return (value[:limit] + "…", True) if len(value) > limit else (value, False)


def _display(value: Any, field: str) -> dict[str, Any]:
    text, truncated = _excerpt(value)
    return {field: text, f"{field}_excerpt": truncated}


def _step_display(reason: Any) -> dict[str, Any]:
    display = {"reason": reason if isinstance(reason, str) else None}
    if not isinstance(reason, str):
        return display
    prefix, marker, suffix = reason.rpartition(" Alternative: ")
    alternative, separator, why = suffix.partition(". Not chosen because: ")
    if marker and separator and prefix and alternative and why.endswith(".") and why[:-1]:
        display.update(reason=prefix, alternative=alternative, not_chosen_because=why[:-1])
    return display


def _observations(eda: Any) -> list[dict[str, Any]]:
    items = eda.get("items") if isinstance(eda, dict) else None
    if not isinstance(items, list):
        return []
    observations = []
    for item in items:
        if (
            not isinstance(item, dict)
            or item.get("gated")
            or not isinstance(item.get("spec"), dict)
            or not item["spec"]
        ):
            continue
        explanation = item.get("explanation")
        if not isinstance(explanation, dict) or not isinstance(explanation.get("see"), str):
            continue
        if not explanation["see"]:
            continue
        observations.append(
            {
                "text": explanation["see"],
                "title": item.get("title"),
                "columns": item.get("columns", []),
                "based_on": item.get("based_on", []),
                "source": "saved_eda",
                "n": item.get("n"),
                "part": item.get("part"),
            }
        )
        if len(observations) == 3:
            break
    return observations


def diagnose(findings: list[dict[str, Any]], steps: list[dict[str, Any]] = ()) -> dict[str, Any]:
    groups = {name: [] for name in GROUPS}
    for finding in findings:
        item = _pick(
            finding,
            (
                "id",
                "version",
                "check",
                "kind",
                "columns",
                "status",
                "reason",
                "source",
                "part",
                "based_on",
                "documented",
                "stale",
                "counts",
                "statistics",
            ),
        )
        item["display"] = _display(finding.get("reason"), "reason")
        item["treatments"] = [
            s.get("id")
            for s in steps
            if s.get("state") == "approved"
            and finding.get("id")
            and finding["id"] in (s.get("findings") or [])
        ]
        groups[_group(finding)].append(item)
    actionable = [
        f for f in findings if f.get("kind") not in NOT_PROBLEMS and f.get("source") != "rejected"
    ]
    classified = sum(f.get("status") in ("error", "signal") for f in actionable)
    treated_ids = {
        finding
        for step in steps
        if step.get("state") == "approved"
        for finding in (step.get("findings") or [])
    }
    return {
        "groups": groups,
        "total": len(actionable),
        "classified": classified,
        "open": len(actionable) - classified,
        "other_results": len(findings) - len(actionable),
        "signals": sum(f.get("status") == "signal" for f in actionable),
        "treated": sum(f.get("id") in treated_ids for f in actionable),
    }


def summarize(record, published: bool, critique: dict[str, Any] | None, checks, eda):
    # Imported here so the review projection remains owned by its own module.
    from management.workspace.data.studio_review import review_summary

    progress = service.progress(record, published, critique)
    has_data = service._work_or_none(record) is not None
    dictionary = (
        service.dictionary(record) if has_data else {"columns": [], "documents": [], "extracts": []}
    )
    findings = service.findings(record) if has_data else []
    steps = service.steps(record)
    context = service.data_context(record)
    return {
        "brief": None
        if context is None
        else _pick(
            context,
            (
                "id",
                "version",
                "domain",
                "certainty",
                "datasheet",
                "evidence",
                "alternatives",
                "reason",
                "stale",
            ),
        ),
        "dictionary": {
            "columns": [
                {
                    **_pick(
                        c,
                        (
                            "id",
                            "version",
                            "column",
                            "meaning",
                            "unit",
                            "role",
                            "sourced",
                            "label",
                            "document",
                            "confirmed_by",
                            "stale",
                        ),
                    ),
                    "display": _display(c.get("meaning"), "meaning"),
                }
                for c in dictionary.get("columns", [])
            ],
            "document_count": len(dictionary.get("documents", [])),
            "extract_count": len(dictionary.get("extracts", [])),
        },
        "survey": None
        if not isinstance(checks, dict)
        else _pick(
            checks,
            (
                "dataset_version",
                "dataset_name",
                "rows",
                "columns",
                "outcome",
                "findings",
                "clear",
                "skipped",
                "affected_columns",
                "by_check",
                "recommendation",
                "looks",
            ),
        ),
        "diagnose": diagnose(findings, steps),
        "treat": {
            "steps": [
                {
                    **_pick(
                        s,
                        (
                            "id",
                            "version",
                            "kind",
                            "step_class",
                            "columns",
                            "params",
                            "findings",
                            "reason",
                            "state",
                            "reviewer",
                            "review_reason",
                            "evidence",
                            "basis",
                            "approved_by",
                            "stale",
                        ),
                    ),
                    "display": _step_display(s.get("reason")),
                }
                for s in steps
            ]
        },
        "eda": {"observations": _observations(eda)},
        "readiness": progress.get("readiness"),
        "review": review_summary(record, critique, published),
    }
