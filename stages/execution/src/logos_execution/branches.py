"""The execution side of the if-then tree of the plan: code measures each signal before the unseal
(no estimate is read), runs the branch the plan registered for it and records which branch fired.

A signal the plan has no branch for is a deviation, recorded as one. A branch the plan marks
deferred is recorded as deferred and changes nothing. The send-back branch is a problem that ends
the run before the unseal through the blind end, so the fallback of the blind end still applies."""

from __future__ import annotations

from collections.abc import Mapping
from statistics import NormalDist
from typing import Any

from logos_contract.artifacts import IndexedExperiment, Transform
from logos_contract.handoff import AnalysisPlan, BranchSignal
from logos_engine.harness import Actor, Workspace

from logos_execution.workspace import hypothesis_of as plan_hypothesis
from logos_execution.workspace import listing, mapping, now, plan_of, put

#: The statuses of a tree entry.
REGISTERED, DEFERRED = "registered", "deferred"
#: What a recorded branch did.
APPLIED, NOT_APPLIED, DEFERRED_RESULT = "applied", "not_applied", "deferred"
SENT_BACK, KEPT, FALLBACK_RAN = "send_back", "kept", "fallback_ran"
#: The workspace objects: the branches that fired, the merges to apply to a program, and the
#: sentences of the send-back branch.
LOG, MERGES, PROBLEMS = "branches", "branch_merges", "branch_problems"


def tree_of(plan: AnalysisPlan) -> dict[str, dict[str, Any]]:
    """The entries of the plan's tree by signal; empty for a plan that registered none."""
    return {entry["signal"]: entry for entry in plan.if_then}


def _registered(plan: AnalysisPlan, signal: BranchSignal) -> dict[str, Any] | None:
    entry = tree_of(plan).get(signal.value)
    return entry if entry and entry.get("status") == REGISTERED else None


def sparse_threshold(plan: AnalysisPlan) -> int | None:
    """The rows under which a level is sparse, when the plan registers a branch for it."""
    entry = _registered(plan, BranchSignal.sparse_level)
    return None if entry is None else int(entry["threshold"])


def separation_rows(plan: AnalysisPlan) -> int | None:
    """The rows under which a level of a categorical covariate is merged when a fit separates,
    when the plan registers that branch."""
    entry = _registered(plan, BranchSignal.separation)
    return None if entry is None else int(entry["threshold"])


def freedman_lane_registered(plan: AnalysisPlan) -> bool:
    """Whether the plan registers the Freedman-Lane test as a robustness analysis."""
    return _registered(plan, BranchSignal.linear_with_covariates) is not None


def drift_tolerance(plan: AnalysisPlan, default: float) -> float:
    """The share by which the rows may differ from the plan: the tree's, else the setting's."""
    entry = _registered(plan, BranchSignal.row_count_drift)
    return default if entry is None else float(entry["threshold"])


def _record(
    ws: Workspace,
    signal: BranchSignal,
    experiment_id: str,
    hypothesis_id: str,
    branch: str,
    result: str,
    detail: str,
) -> None:
    put(
        ws,
        LOG,
        [
            *listing(ws, LOG),
            {
                "signal": signal.value,
                "experiment_id": experiment_id,
                "hypothesis_id": hypothesis_id,
                "branch": branch,
                "result": result,
                "detail": detail,
                "at": now(),
            },
        ],
    )


def _deviate(ws: Workspace, what: str, why: str) -> None:
    entry = {"what": what, "why": why, "at": now(), "actor": Actor.code.value}
    put(ws, "deviations", [*listing(ws, "deviations"), entry])


def power_at_rows(power: float, planned_n: int, rows: int, alpha: float) -> float:
    """The power of the design at ``rows`` rows when it was ``power`` at ``planned_n``: the
    standard error moves with the square root of the rows, so the distance of the margin from
    zero in standard errors moves with it (the same normal approximation as the realised power).
    It reads no outcome."""
    normal = NormalDist()
    z = normal.inv_cdf(1 - alpha / 2)
    kept = min(max(power, 1e-9), 1 - 1e-9)
    reach = (normal.inv_cdf(kept) + z) * (rows / planned_n) ** 0.5 - z
    return normal.cdf(reach)


def _alpha_of(plan: AnalysisPlan, hid: str) -> float:
    return float(((plan_hypothesis(plan, hid) or {}).get("decision_rule") or {}).get("alpha", 0.05))


def _drift_branch(
    ws: Workspace, plan: AnalysisPlan, entry: dict[str, Any], hypothesis_of: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Run the row-count branch on each drift item; returns the items marked as handled."""
    handled: list[dict[str, Any]] = []
    diagnosed = plan.design_diagnosis.get("hypotheses") or {}
    floor = float(entry.get("power_floor") or 0)
    for item in listing(ws, "drift"):
        hid = hypothesis_of[item["experiment_id"]]
        found = diagnosed.get(hid) or {}
        power = (found.get("power") or {}).get("value")
        rows = round(item["planned_n"] * (1 + item["drift"]))
        if power is None or rows <= 0:
            handled.append(item)
            _record(
                ws,
                BranchSignal.row_count_drift,
                item["experiment_id"],
                hid,
                entry["branch"],
                NOT_APPLIED,
                "the design diagnosis holds no power to compute again",
            )
            continue
        alpha = found.get("alpha") or _alpha_of(plan, hid)
        reached = power_at_rows(float(power), int(item["planned_n"]), rows, float(alpha))
        sentence = (
            f"{item['experiment_id']} analyses {rows} rows against the planned "
            f"{item['planned_n']}; the power of the design at these rows is {reached:.3f} "
            f"against the floor {floor:g}"
        )
        if reached < floor:
            _record(
                ws,
                BranchSignal.row_count_drift,
                item["experiment_id"],
                hid,
                entry["branch"],
                SENT_BACK,
                sentence,
            )
            put(ws, PROBLEMS, [*listing(ws, PROBLEMS), sentence])
        else:
            _record(
                ws,
                BranchSignal.row_count_drift,
                item["experiment_id"],
                hid,
                entry["branch"],
                KEPT,
                sentence,
            )
        handled.append(item)
    return handled


def merge_of(sparse: Mapping[str, Any], program: IndexedExperiment) -> tuple[list[str] | None, str]:
    """The levels the merge rule of the plan merges for one sparse variable, or None with the
    reason the merge is not applied."""
    levels = [name for name, _ in sparse["levels"]]
    if len(levels) == 1:
        if sparse["smallest_other"] is None:
            return None, "the variable has one level"
        levels.append(sparse["smallest_other"])
    if len(levels) >= sparse["levels_total"]:
        return None, "the merge would leave fewer than two levels"
    held = {program.reference_level, program.event_level} - {None}
    if sparse["variable"] in program.exposure and held & set(levels):
        return None, "the merge would merge the reference level or the event level"
    return levels, ""


def _sparse_branch(
    ws: Workspace,
    entry: dict[str, Any],
    experiment_id: str,
    hid: str,
    run: Mapping[str, Any],
    program: IndexedExperiment,
) -> None:
    merges: list[dict[str, Any]] = []
    for sparse in (run.get("signals") or {}).get("sparse") or []:
        levels, why = merge_of(sparse, program)
        named = ", ".join(f"{name} ({rows})" for name, rows in sparse["levels"])
        text = f"{sparse['variable']} has levels with fewer than {entry['threshold']} rows: {named}"
        if levels is None:
            _record(
                ws,
                BranchSignal.sparse_level,
                experiment_id,
                hid,
                entry["branch"],
                NOT_APPLIED,
                f"{text}; not merged: {why}",
            )
            _deviate(
                ws,
                f"{experiment_id}: the registered merge of sparse levels was not applied",
                f"{text}; {why}",
            )
            continue
        merges.append(
            Transform(kind="collapse", variables=[sparse["variable"]], levels=levels).model_dump(
                mode="json"
            )
        )
        _record(
            ws,
            BranchSignal.sparse_level,
            experiment_id,
            hid,
            entry["branch"],
            APPLIED,
            f"{text}; merged {' + '.join(levels)} into one level",
        )
    if merges:
        put(ws, MERGES, {**mapping(ws, MERGES), experiment_id: merges})


def follow(
    ws: Workspace,
    hypothesis_of: Mapping[str, str],
    programs_of: Mapping[str, IndexedExperiment],
) -> None:
    """Run the branch of every signal the dry runs measured and record it. ``hypothesis_of`` maps a
    program id to its hypothesis and ``programs_of`` a program id to the program that ran."""
    plan = plan_of(ws)
    tree = tree_of(plan)
    put(ws, PROBLEMS, [])
    drift = _registered(plan, BranchSignal.row_count_drift)
    handled = _drift_branch(ws, plan, drift, hypothesis_of) if drift else []
    put(
        ws,
        "drift",
        [{**i, "branch": drift["branch"]} if i in handled else i for i in listing(ws, "drift")],
    )
    for item in listing(ws, "drift"):
        if not item.get("branch"):
            _deviate(
                ws,
                f"{item['experiment_id']}: the rows differ from the planned rows",
                "the plan registers no branch for a difference above "
                f"{item['drift_tolerance']:.0%}",
            )
    sparse = _registered(plan, BranchSignal.sparse_level)
    missing = tree.get(BranchSignal.missing_data.value)
    for experiment_id, run in mapping(ws, "dry_runs").items():
        signals = run.get("signals") or {}
        hid = hypothesis_of.get(experiment_id, "")
        if sparse and experiment_id in programs_of:
            _sparse_branch(ws, sparse, experiment_id, hid, run, programs_of[experiment_id])
        share = signals.get("incomplete_share")
        if missing and share is not None and share > float(missing["threshold"]):
            _record(
                ws,
                BranchSignal.missing_data,
                experiment_id,
                hid,
                missing["branch"],
                DEFERRED_RESULT,
                f"{share:.0%} of the rows have a missing value, above {missing['threshold']:.0%}; "
                f"the branch is deferred: {missing.get('reason', '')}",
            )


def merged(ws: Workspace, entry_id: str, program: IndexedExperiment) -> IndexedExperiment:
    """``program`` with the merges the sparse branch chose for ``entry_id``, appended as collapse
    transforms; the program itself when none was chosen."""
    chosen = mapping(ws, MERGES).get(entry_id)
    if not chosen:
        return program
    extra = [Transform.model_validate(t) for t in chosen]
    return program.model_copy(update={"transforms": [*program.transforms, *extra]})


def record_separation_merges(ws: Workspace, results: Mapping[str, Mapping[str, Any]]) -> None:
    """Record the separation branch for each result fitted again after its rare covariate levels
    were merged. A plan with no tree entry for it merges nothing, so it records nothing."""
    entry = _registered(plan_of(ws), BranchSignal.separation)
    if entry is None:
        return
    seen = {(b["signal"], b["experiment_id"]) for b in listing(ws, LOG)}
    for experiment_id, result in results.items():
        columns = result.get("separation_merged")
        if columns and (BranchSignal.separation.value, experiment_id) not in seen:
            _record(
                ws,
                BranchSignal.separation,
                experiment_id,
                result["hypothesis_id"],
                entry["branch"],
                APPLIED,
                f"the fit separated, so the rare levels of {', '.join(columns)} were merged and "
                "the program's family was fitted again",
            )


def record_fallbacks(ws: Workspace, results: Mapping[str, Mapping[str, Any]]) -> None:
    """Record the non-convergence branch for each result whose declared fallback family ran. The
    fallback is a part of the locked program, so a plan with no tree entry for it records
    nothing."""
    plan = plan_of(ws)
    entry = _registered(plan, BranchSignal.non_convergence)
    if entry is None:
        return
    seen = {(b["signal"], b["experiment_id"]) for b in listing(ws, LOG)}
    for experiment_id, result in results.items():
        key = (BranchSignal.non_convergence.value, experiment_id)
        if result.get("fallback") and key not in seen:
            _record(
                ws,
                BranchSignal.non_convergence,
                experiment_id,
                result["hypothesis_id"],
                entry["branch"],
                FALLBACK_RAN,
                f"the fallback family {result['fallback']} ran instead of the program's family",
            )
