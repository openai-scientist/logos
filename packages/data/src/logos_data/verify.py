"""Phase 7: whether a clean version is clean, by the four conditions code can check.

1. ``findings``: every finding of the data version has a treatment: fixed by a step of the
   recipe (the step answers it and the suite run on layer 2 no longer finds it), kept as a
   signal, rejected with evidence, or unknown and listed as a limitation. A finding classified
   as an error that no step fixes fails the condition. So does a finding a step answers that the
   suite run on layer 2 cannot see (it reads the outcome, or the agent added it): it is not
   checked again, and listed as a limitation.
2. ``steps``: every step of the recipe keeps the outcome rule, and passed the row-locality test,
   or (adding or dropping rows) was measured by its effect. A step that learns from the data
   fails, whoever approved it: layer 2 learns no parameter, such a step is fitted in the fold.
3. ``rebuild``: layer 2 built again in a new process from layer 0 and the recipe has the hash
   recorded, and the recipe has the hash recorded. A recipe with a step written as code is built
   again by running that code again in the sandbox, never from what a run kept; such a step only
   guarantees that it can be built again, and the label lists that as a limitation.
4. ``rerun``: the suite run again on layer 2 finds nothing new that is not handled. A finding a
   step answered and layer 2 still shows is new too. A new finding is recorded; once classified
   or rejected it is handled.

A finding is fixed only when a step names it (its ``findings``): a finding that is gone from layer
2 because rows or columns went, with no step naming it, keeps its status. The ``steps`` condition
gives, for each step, the rows it dropped, the cells it changed and the columns it dropped and
added, and the label gives the totals.

The coverage card is no condition: every kind of error it does not check is a limitation. The
label says "Sạch vN theo bộ kiểm tra X, còn K giới hạn", K being the unknown findings that touch
the question (``coverage.columns_in_use``; the others are on the card under ``see_also``) plus the
kinds of error not checked; or which conditions do not hold. Findings that relate a column to the
outcome are hypotheses for phase 6, not problems of the data, and are no limitation."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from logos_data.cleaning import Cleaning, current
from logos_data.coverage import INFORMATIONAL, unchecked
from logos_data.findings import CLEAR, SKIPPED
from logos_data.impact import findings_of, frame_change, signature
from logos_data.layers import frame_sha256
from logos_data.objects import CleanVersion, Finding, Verification
from logos_data.rebuild import RebuildError, readable_from_bytes, rebuild_elsewhere, recipe_sha256
from logos_data.steps import (
    CATALOGUE,
    CODE,
    StepRefused,
    apply_recipe,
    apply_step,
    fresh,
    outcome_rule,
)

CODE_LIMITATION = "code_step_rebuild_only"
CODE_LIMITATION_TEXT = (
    "Bước do agent viết code chỉ dựng lại được: chạy lại trong sandbox ra cùng digest, "
    "không có bảo đảm nào khác như bước trong danh mục"
)

NAMES = {
    "findings": "mọi phát hiện đã có xử lý",
    "steps": "không bước nào học từ dữ liệu hay chạm quan hệ với outcome",
    "rebuild": "dựng lại được từ gốc và công thức",
    "rerun": "chạy lại bộ kiểm tra không ra phát hiện mới chưa xử lý",
}


def _problems(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.kind not in (CLEAR, SKIPPED, *INFORMATIONAL)]


def _claimed(cleaning: Cleaning, version: CleanVersion) -> set[str]:
    """The findings the steps of the recipe say they answer."""
    claimed: set[str] = set()
    for entry in version.recipe:
        step = cleaning.step(entry["step"])
        claimed.update(step.findings)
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
    failing = []
    for entry in version.recipe:
        step = cleaning.step(entry["step"])
        local = step.locality.get("local")  # type: ignore[attr-defined]
        try:
            for outcome in version.outcome_columns():
                outcome_rule(step.kind, step.columns, step.params, outcome, step.derived_from)  # type: ignore[attr-defined]
        except StepRefused as refused:
            failing.append({"step": step.id, "reason": refused.reason})
            continue
        if step.kind in CATALOGUE and CATALOGUE[step.kind].learns:  # type: ignore[attr-defined]
            failing.append({"step": step.id, "reason": "learns_from_the_data"})
        elif not (local is True or (local is None and step.step_class == "rows")):  # type: ignore[attr-defined]
            failing.append({"step": step.id, "reason": "no_locality_pass"})
    return {
        "holds": not failing,
        "failing": failing,
        "steps": len(version.recipe),
        "changes": _changes(cleaning, version),
    }


def _changes(cleaning: Cleaning, version: CleanVersion) -> list[dict[str, Any]]:
    """What each step of the recipe changed, applied in turn to layer 1."""
    out: list[dict[str, Any]] = []
    frame = cleaning.frame
    outcomes = version.outcome_columns()
    for entry in version.recipe:
        try:
            after = apply_step(frame, entry, outcomes)
        except StepRefused:
            break  # the rebuild condition reports a step that cannot be applied
        change = frame_change(frame, after, outcomes)
        out.append(
            {
                "step": entry["step"],
                "kind": entry["kind"],
                "rows_dropped": change["rows_dropped"],
                "cells_changed": change["cells_changed"],
                "columns_dropped": change["columns_removed"],
                "columns_added": change["columns_added"],
            }
        )
        frame = after
    return out


def _changed_text(changes: list[dict[str, Any]]) -> str:
    rows = sum(c["rows_dropped"] for c in changes)
    cells = sum(c["cells_changed"] for c in changes)
    columns = sum(len(c["columns_dropped"]) for c in changes)
    return (
        f"changed: {rows} rows dropped, {cells} cells changed, {columns} columns dropped "
        f"by {len(changes)} steps"
    )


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


#: the suite's findings on a layer 2, by what they depend on: the data version, the layer's
#: digest, the columns set aside and the parameters. Verifying a version again with nothing of
#: these changed reads them here instead of running the suite again.
_TIER2_FOUND: OrderedDict[tuple[str, ...], list[Finding]] = OrderedDict()
TIER2_FOUND_KEPT = 8


def _suite_on_tier2(cleaning: Cleaning, version: CleanVersion, aside: list[str]) -> list[Finding]:
    key = (
        cleaning.version.id,
        version.tier2_sha256,
        version.suite_version,
        *sorted(set(aside)),
        repr(cleaning.p),
    )
    if key not in _TIER2_FOUND:
        _TIER2_FOUND[key] = findings_of(
            cleaning.tier2(version), cleaning.version, cleaning.ingested.readable, aside,
            cleaning.p,
        )  # fmt: skip
        while len(_TIER2_FOUND) > TIER2_FOUND_KEPT:
            _TIER2_FOUND.popitem(last=False)
    _TIER2_FOUND.move_to_end(key)
    return list(_TIER2_FOUND[key])


def verify(cleaning: Cleaning, version: CleanVersion) -> Verification:
    """The five conditions on ``version``, recorded with its label. Layer 2 is built again
    with every outcome the version's steps were kept from (``outcome_columns``) hidden, and the
    raw file read with the header the data version was read with."""
    outcomes = version.outcome_columns()
    found = _suite_on_tier2(cleaning, version, [*outcomes, *cleaning.protected])
    treated, unknown, unseen = _treatments(cleaning, version, found)
    holds = not treated["errors_unfixed"] and not treated["not_rechecked"]
    conditions: list[dict[str, Any]] = [{"name": "findings", "holds": holds, **treated}]
    conditions.append({"name": "steps", **_steps(cleaning, version)})
    rebuilt: str | None = None
    try:
        data = cleaning.record.raw(cleaning.version.raw_sha256)
        name = str(cleaning.version.reader_options["file_name"])
        header = cleaning.version.reader_options.get("header")
        code = sum(1 for e in version.recipe if e["kind"] == CODE)
        if code:
            # the code runs only in the sandbox: layer 1 in a new process, then the recipe with
            # every step written as code run again there
            built = rebuild_elsewhere(data, name, [], outcomes, header)
            with fresh():
                rebuilt = frame_sha256(
                    apply_recipe(
                        readable_from_bytes(data, name, header).frame, version.recipe, outcomes
                    )
                )
            cleaning.add_limitation(CODE_LIMITATION, CODE_LIMITATION_TEXT)
        else:
            built = rebuild_elsewhere(data, name, version.recipe, outcomes, header)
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
    card = cleaning.coverage(version=version, unknown=unknown)
    aside = {e["id"] for e in card.see_also}
    unknown = [f for f in unknown if f.id not in aside]
    gaps = unchecked(card)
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
        {
            "kind": "limitation",
            "id": x.id,
            "limitation": x.kind,
            "text": x.text,
            "columns": list(x.columns),
        }  # fmt: skip
        for x in cleaning.limitations()
    ]
    failing = [c["name"] for c in conditions if not c["holds"]]
    changed = _changed_text(next(c for c in conditions if c["name"] == "steps")["changes"])
    if failing:
        label = f"Chưa sạch v{version.number}: chưa đạt " + "; ".join(
            f"{name} ({NAMES[name]})" for name in failing
        )
    else:
        label = (
            f"Sạch v{version.number} theo bộ kiểm tra {version.suite_version}, "
            f"còn {len(limitations)} giới hạn"
        )
    label += f"; {changed}"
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
