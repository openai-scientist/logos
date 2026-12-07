"""Phase 7: whether a clean version is clean, by the five conditions code can check.

1. ``findings``: every finding of the data version has a treatment: fixed by a step of the
   recipe, kept as a signal, rejected with evidence, or unknown and listed as a limitation. A
   finding classified as an error that no step fixes fails the condition.
2. ``steps``: every step of the recipe keeps the outcome rule, and passed the row-locality test,
   or (adding or dropping rows) was measured by its effect, or learns from the data and was
   approved by a person; the label lists the steps that learn from the data.
3. ``rebuild``: layer 2 built again in a new process from layer 0 and the recipe has the hash
   recorded, and the recipe has the hash recorded.
4. ``rerun``: the suite run again on layer 2 finds nothing new that is not handled. A new finding
   is recorded; once classified or rejected it is handled.
5. ``coverage``: the coverage card gives every kind of error of the catalogue a state.

The label says "Sạch vN theo bộ kiểm tra X, còn K giới hạn", K being the unknown findings plus the
kinds of error not checked; or which conditions do not hold. Findings that relate a column to the
outcome are hypotheses for phase 6, not problems of the data, and are no limitation."""

from __future__ import annotations

from typing import Any

from logos_data.cleaning import LEARNS, Cleaning, current, describe
from logos_data.coverage import unchecked
from logos_data.findings import CLEAR, SKIPPED
from logos_data.impact import findings_of, signature
from logos_data.objects import CleanVersion, Finding, Step, Verification
from logos_data.rebuild import RebuildError, rebuild_elsewhere, recipe_sha256
from logos_data.steps import StepRefused, outcome_rule

#: Kinds that describe the outcome or a relation with it: read in phase 6, never a limitation.
INFORMATIONAL = ("outcome_profile", "noise_reference", "outcome_association")

NAMES = {
    "findings": "mọi phát hiện đã có xử lý",
    "steps": "mọi bước học từ dữ liệu đã có người duyệt, không bước nào chạm quan hệ với outcome",
    "rebuild": "dựng lại được từ gốc và công thức",
    "rerun": "chạy lại bộ kiểm tra không ra phát hiện mới chưa xử lý",
    "coverage": "phiếu phủ ghi rõ loại lỗi chưa kiểm",
}


def _problems(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.kind not in (CLEAR, SKIPPED, *INFORMATIONAL)]


def _treatments(cleaning: Cleaning, version: CleanVersion) -> tuple[dict, list[Finding]]:
    fixed: set[str] = set()
    for entry in version.recipe:
        step = next(s for s in cleaning.record.items(Step) if s.id == entry["step"])
        fixed.update(step.findings)  # type: ignore[attr-defined]
    detail: dict[str, Any] = {
        "fixed": 0,
        "signal": 0,
        "rejected": 0,
        "unknown": 0,
        "errors_unfixed": [],
    }
    unknown: list[Finding] = []
    for f in _problems(cleaning.findings()):
        lineage = {f.id, *f.based_on}
        if f.source == "rejected":
            detail["rejected"] += 1
        elif lineage & fixed:
            detail["fixed"] += 1
        elif f.status == "signal":
            detail["signal"] += 1
        elif f.status == "error":
            detail["errors_unfixed"].append(f.id)
        else:
            detail["unknown"] += 1
            unknown.append(f)
    return detail, unknown


def _steps(cleaning: Cleaning, version: CleanVersion) -> dict[str, Any]:
    failing, learning = [], []
    for entry in version.recipe:
        step = next(s for s in cleaning.record.items(Step) if s.id == entry["step"])
        local = step.locality.get("local")  # type: ignore[attr-defined]
        learns = local is False and step.locality.get("label") == LEARNS  # type: ignore[attr-defined]
        reviewed = bool(step.reviewer)  # type: ignore[attr-defined]
        ok = local is True or (local is None and step.step_class == "rows") or (learns and reviewed)  # type: ignore[attr-defined]
        try:
            outcome_rule(step.kind, step.columns, step.params, version.outcome, step.derived_from)  # type: ignore[attr-defined]
        except StepRefused as refused:
            failing.append({"step": step.id, "reason": refused.reason})
            continue
        if not ok:
            failing.append({"step": step.id, "reason": "no_locality_pass_or_review"})
        if learns:
            learning.append(
                {
                    "step": step.id,
                    "described": describe(entry),
                    "learned_from": step.locality.get("learned_from"),  # type: ignore[attr-defined]
                    "reviewer": step.reviewer,  # type: ignore[attr-defined]
                }
            )
    return {
        "holds": not failing,
        "failing": failing,
        "steps": len(version.recipe),
        "learning": learning,
    }


def _rerun(cleaning: Cleaning, version: CleanVersion) -> tuple[dict[str, Any], list[Finding]]:
    clean = cleaning.tier2(version)
    found = findings_of(
        clean, cleaning.version, cleaning.ingested.readable, version.outcome, cleaning.p
    )
    known = {signature(f) for f in _problems(cleaning.findings())}
    recorded = [f for f in cleaning.record.items(Finding) if version.id in f.based_on]
    latest = current(recorded)  # type: ignore[arg-type]
    handled = {signature(f) for f in latest if f.status != "unknown" or f.source == "rejected"}
    new: list[Finding] = []
    for f in _problems(found):
        if signature(f) in known:
            continue
        mine = Finding(**{**f.model_dump(exclude={"id", "based_on"}), "based_on": [version.id]})
        if not any(r.id == mine.id or mine.id in r.based_on for r in recorded):
            cleaning.record.append(mine)
        if signature(f) not in handled:
            new.append(mine)
    detail = {
        "holds": not new,
        "findings_tier2": len(_problems(found)),
        "new_unhandled": [
            {"id": f.id, "check": f.check, "kind": f.kind, "columns": f.columns} for f in new
        ],
    }
    return detail, new


def verify(cleaning: Cleaning, version: CleanVersion) -> Verification:
    """The five conditions on ``version``, recorded with its label."""
    treated, unknown = _treatments(cleaning, version)
    conditions: list[dict[str, Any]] = [
        {"name": "findings", "holds": not treated["errors_unfixed"], **treated}
    ]
    conditions.append({"name": "steps", **_steps(cleaning, version)})
    rebuilt: str | None = None
    try:
        data = cleaning.record.raw(cleaning.version.raw_sha256)
        name = str(cleaning.version.reader_options["file_name"])
        built = rebuild_elsewhere(data, name, version.recipe, version.outcome)
        rebuilt = built["tier2_sha256"]
        recipe_same = recipe_sha256(version.recipe) == version.recipe_sha256
        conditions.append(
            {
                "name": "rebuild",
                "holds": rebuilt == version.tier2_sha256 and recipe_same,
                "recorded_sha256": version.tier2_sha256,
                "rebuilt_sha256": rebuilt,
                "recipe_matches": recipe_same,
                "tier1_matches": built["tier1_sha256"] == version.tier1_sha256,
            }
        )
    except (RebuildError, KeyError) as error:
        conditions.append({"name": "rebuild", "holds": False, "error": str(error)})
    rerun, _new = _rerun(cleaning, version)
    conditions.append({"name": "rerun", **rerun})
    card = cleaning.coverage()
    gaps = unchecked(card)
    states = {e["kind"]: e["state"] for e in card.entries}
    conditions.append(
        {
            "name": "coverage",
            "holds": all(s in ("checked", "not_applicable", "unchecked") for s in states.values()),
            "coverage": card.id,
            "unchecked": [e["kind"] for e in gaps],
        }
    )
    limitations = [
        {"kind": "finding", "id": f.id, "check": f.check, "finding": f.kind, "columns": f.columns}
        for f in unknown
    ] + [{"kind": "coverage", "error": e["kind"], "name": e["name"]} for e in gaps]
    limitations += [
        {"kind": "limitation", "id": x.id, "limitation": x.kind, "text": x.text}
        for x in cleaning.limitations()
    ]
    failing = [c["name"] for c in conditions if not c["holds"]]
    if failing:
        label = f"Chưa sạch v{version.number}: chưa đạt " + "; ".join(
            f"{name} ({NAMES[name]})" for name in failing
        )
    else:
        label = (
            f"Sạch v{version.number} theo bộ kiểm tra {version.suite_version}, "
            f"còn {len(limitations)} giới hạn"
        )
        learning = next(c for c in conditions if c["name"] == "steps")["learning"]
        if learning:
            label += f"; {LEARNS}: " + ", ".join(
                f"{x['described']} trên phần {x['learned_from']}" for x in learning
            )
    result = Verification(
        clean_version=version.id,
        conditions=conditions,
        rebuilt_sha256=rebuilt,
        limitations=limitations,
        clean=not failing,
        label=label,
        based_on=[version.id, card.id],
    )
    cleaning.record.append(result)
    return result
