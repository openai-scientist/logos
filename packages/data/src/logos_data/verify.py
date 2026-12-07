"""Phase 7: whether a clean version is clean, by the five conditions code can check.

1. ``findings``: every finding of the data version has a treatment: fixed by a step of the
   recipe (the step answers it and the suite run on layer 2 no longer finds it), kept as a
   signal, rejected with evidence, or unknown and listed as a limitation. A finding classified
   as an error that no step fixes fails the condition. So does a finding a step answers that the
   suite run on layer 2 cannot see (it reads the outcome, or the agent added it): it is not
   checked again, and listed as a limitation.
2. ``steps``: every step of the recipe keeps the outcome rule, and passed the row-locality test,
   or (adding or dropping rows) was measured by its effect, or learns from the data and was
   approved by a person (an ``agent:`` reviewer is no person); the label lists the steps that
   learn from the data.
3. ``rebuild``: layer 2 built again in a new process from layer 0 and the recipe has the hash
   recorded, and the recipe has the hash recorded. A recipe with a step written as code is built
   again by running that code again in the sandbox, never from what a run kept; such a step only
   guarantees that it can be built again, and the label lists that as a limitation.
4. ``rerun``: the suite run again on layer 2 finds nothing new that is not handled. A finding a
   step answered and layer 2 still shows is new too. A new finding is recorded; once classified
   or rejected it is handled.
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
from logos_data.layers import frame_sha256
from logos_data.objects import CleanVersion, Finding, Step, Verification
from logos_data.rebuild import RebuildError, readable_from_bytes, rebuild_elsewhere, recipe_sha256
from logos_data.steps import CODE, StepRefused, apply_recipe, fresh, outcome_rule

CODE_LIMITATION = "code_step_rebuild_only"
CODE_LIMITATION_TEXT = (
    "Bước do agent viết code chỉ dựng lại được: chạy lại trong sandbox ra cùng digest, "
    "không có bảo đảm nào khác như bước trong danh mục"
)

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


def _claimed(cleaning: Cleaning, version: CleanVersion) -> set[str]:
    """The findings the steps of the recipe say they answer."""
    claimed: set[str] = set()
    for entry in version.recipe:
        step = next(s for s in cleaning.record.items(Step) if s.id == entry["step"])
        claimed.update(step.findings)  # type: ignore[attr-defined]
    return claimed


def _answered(f: Finding, claimed: set[str]) -> bool:
    return bool({f.id, *f.based_on} & claimed)


def _treatments(
    cleaning: Cleaning, version: CleanVersion, found: list[Finding]
) -> tuple[dict, list[Finding], list[Finding]]:
    claimed = _claimed(cleaning, version)
    still = {signature(f) for f in _problems(found)}
    detail: dict[str, Any] = {
        "fixed": 0,
        "signal": 0,
        "rejected": 0,
        "unknown": 0,
        "errors_unfixed": [],
        "not_rechecked": [],
    }
    unknown: list[Finding] = []
    unseen: list[Finding] = []
    for f in _problems(cleaning.findings()):
        if f.source == "rejected":
            detail["rejected"] += 1
        elif _answered(f, claimed) and (f.source == "agent" or f.reads_outcome):
            # the rerun reads no outcome and runs no check of the agent: its silence says nothing
            detail["not_rechecked"].append(f.id)
            unseen.append(f)
        elif _answered(f, claimed) and signature(f) not in still:
            detail["fixed"] += 1
        elif f.status == "signal":
            detail["signal"] += 1
        elif f.status == "error":
            detail["errors_unfixed"].append(f.id)
        else:
            detail["unknown"] += 1
            unknown.append(f)
    return detail, unknown, unseen


def _steps(cleaning: Cleaning, version: CleanVersion) -> dict[str, Any]:
    failing, learning = [], []
    for entry in version.recipe:
        step = next(s for s in cleaning.record.items(Step) if s.id == entry["step"])
        local = step.locality.get("local")  # type: ignore[attr-defined]
        learns = local is False and step.locality.get("label") == LEARNS  # type: ignore[attr-defined]
        reviewer = step.reviewer or ""  # type: ignore[attr-defined]
        reviewed = bool(reviewer) and not reviewer.startswith("agent:")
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


def _rerun(
    cleaning: Cleaning, version: CleanVersion, found: list[Finding]
) -> tuple[dict[str, Any], list[Finding]]:
    # a finding of layer 1 is known on layer 2 unless a step answered it: then layer 2 must not
    # show it, and showing it is new
    claimed = _claimed(cleaning, version)
    known = {
        signature(f)
        for f in _problems(cleaning.findings())
        if f.source == "rejected" or not _answered(f, claimed)
    }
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
    found = findings_of(
        cleaning.tier2(version),
        cleaning.version,
        cleaning.ingested.readable,
        version.outcome,
        cleaning.p,
    )
    treated, unknown, unseen = _treatments(cleaning, version, found)
    holds = not treated["errors_unfixed"] and not treated["not_rechecked"]
    conditions: list[dict[str, Any]] = [{"name": "findings", "holds": holds, **treated}]
    conditions.append({"name": "steps", **_steps(cleaning, version)})
    rebuilt: str | None = None
    try:
        data = cleaning.record.raw(cleaning.version.raw_sha256)
        name = str(cleaning.version.reader_options["file_name"])
        code = sum(1 for e in version.recipe if e["kind"] == CODE)
        if code:
            # the code runs only in the sandbox: layer 1 in a new process, then the recipe with
            # every step written as code run again there
            built = rebuild_elsewhere(data, name, [], version.outcome)
            with fresh():
                rebuilt = frame_sha256(
                    apply_recipe(
                        readable_from_bytes(data, name).frame, version.recipe, version.outcome
                    )
                )
            cleaning.add_limitation(CODE_LIMITATION, CODE_LIMITATION_TEXT)
        else:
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
                **({"code_steps": code, "rebuilt_in": "sandbox"} if code else {}),
            }
        )
    except (RebuildError, StepRefused, KeyError) as error:
        conditions.append({"name": "rebuild", "holds": False, "error": str(error)})
    rerun, _new = _rerun(cleaning, version, found)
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
        {
            "kind": "finding",
            "id": f.id,
            "check": f.check,
            "finding": f.kind,
            "columns": f.columns,
            **({"note": "chưa kiểm lại"} if f.id in treated["not_rechecked"] else {}),
        }
        for f in [*unknown, *unseen]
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
