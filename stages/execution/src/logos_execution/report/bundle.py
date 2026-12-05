"""The evidence bundle: the run's whole result, assembled from parts computed elsewhere."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_analysis.registry.contract import version_of
from logos_analysis.verdict import direction_of
from logos_contract.handoff import (
    AnalysisPlan,
    ClaimAcceptance,
    DatasetSnapshot,
    EvidenceBundle,
    LaneCandidate,
    Lock,
    NextStepKind,
    content_hash,
)

from logos_execution.report.judge import metric_mismatch


def _next_step(primary: Mapping[str, Any] | None) -> tuple[NextStepKind | None, str | None]:
    """The next step of the primary hypothesis's row, and why there is none."""
    raw = None if primary is None else primary.get("next_step")
    if raw is None:
        return None, "the interpretation row of the primary hypothesis names no next step"
    try:
        return NextStepKind(raw), None
    except ValueError:
        return None, f"the next step {raw!r} of the primary hypothesis is not a known kind"


#: The type of a deviation that code recorded, by the start of its ``what``. A deviation that the
#: agent reported has the type ``reported``: code cannot classify its words.
RESULT_NOT_USED = "result_not_used"
_DEVIATION_TYPES = (("result of ", RESULT_NOT_USED), ("rerun of ", "technical_rerun"))
_DEVIATION_EFFECT = {
    "result_not_used": "the released result was left out, so the program is judged not computed",
    "technical_rerun": "the program was computed again from the locked plan; the rerun's result "
    "is the one used",
}


def _plan_wording(plan: AnalysisPlan) -> dict[str, tuple[str, str]]:
    """Each id a deviation can name -> (hypothesis id, the locked wording of that part of the
    plan): the statement of a hypothesis and of its main program, the change a fork makes, the
    reason of a negative control."""
    found: dict[str, tuple[str, str]] = {}
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        found[hid] = found[hypothesis["program"]["experiment_id"]] = (hid, hypothesis["statement"])
        robustness = plan.robustness.get(hid) or {}
        for fork in robustness.get("forks") or []:
            found[fork["program"]["experiment_id"]] = (hid, fork["change"])
        control = robustness.get("negative_control") or {}
        if control.get("reason"):
            found[f"{hid}-negative-control"] = (hid, control["reason"])
    return found


def deviation_type(what: str) -> str:
    """The type of a deviation by the start of its ``what``; ``reported`` for any other."""
    return next((t for start, t in _DEVIATION_TYPES if what.startswith(start)), "reported")


def names_id(what: str, plan_id: str) -> bool:
    """Whether the ``what`` of a deviation names ``plan_id`` as a whole id, not as a part of a
    longer one."""
    return re.search(rf"(?<![\w-]){re.escape(plan_id)}(?![\w-])", what) is not None


def _describe_deviation(
    entry: Mapping[str, Any],
    wording: Mapping[str, tuple[str, str]],
    verdicts: Mapping[str, Mapping[str, Any]],
    grades: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """A deviation with its type, the locked wording of every plan part it names and what code
    knows of its effect: the verdict and grade of each hypothesis it touches. The parts are the
    plan ids found in ``what``; an entry that names none says so."""
    described = dict(entry)
    what = str(entry.get("what") or "")
    if not what:
        described.setdefault("type", str(entry.get("kind") or "reported"))
        return described
    kind = deviation_type(what)
    named = [i for i in wording if names_id(what, i)]
    touched = sorted({wording[i][0] for i in named})
    described["type"] = kind
    described["original"] = (
        " | ".join(f"{i}: {wording[i][1]}" for i in named)
        if named
        else "no plan id is named, so no locked wording is attached"
    )
    effect = _DEVIATION_EFFECT.get(kind, "")
    reached = [
        f"{hid} has verdict {verdicts[hid]['verdict']} and grade {grades[hid]['grade']}"
        for hid in touched
        if hid in verdicts and hid in grades
    ]
    described["impact"] = (
        "; ".join(part for part in [effect, *reached] if part)
        or "no hypothesis is named, so the entry does not say which verdict it touches"
    )
    return described


#: The type of the deviation code records when a program's family runs another method version
#: than the plan was locked on.
METHOD_VERSION = "method_version"


def method_version_deviations(plan: AnalysisPlan) -> list[dict[str, Any]]:
    """One deviation per family and locked method version that differs from the version the
    registry runs now, naming every program that recorded it. A program that recorded no version
    is not compared: its family has no method contract, or the plan predates method versions."""
    programs = [
        program
        for hypothesis in plan.hypotheses
        for program in [
            hypothesis["program"],
            *(
                f["program"]
                for f in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []
            ),
        ]
    ]
    changed: dict[tuple[str, int], list[str]] = {}
    for program in programs:
        locked = program.get("method_version")
        if locked is not None and locked != version_of(program.get("family")):
            changed.setdefault((program["family"], locked), []).append(program["experiment_id"])
    found: list[dict[str, Any]] = []
    for (family, locked), ids in changed.items():
        current = version_of(family)
        now = (
            f"the registry now runs version {current}"
            if current is not None
            else "the registry no longer has a method contract for it"
        )
        found.append(
            {
                "kind": METHOD_VERSION,
                "type": METHOD_VERSION,
                "family": family,
                "locked_version": locked,
                "registry_version": current,
                "programs": ids,
                "reason": (
                    f"The plan was locked on method version {locked} of {family} "
                    f"({', '.join(ids)}); {now}, and the programs ran on it."
                ),
            }
        )
    return found


def _control_gaps(
    plan: AnalysisPlan, results: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One gap for each hypothesis whose plan names no negative control or one with no column, and
    for each control the plan names that has no estimate: the control was not
    derived (no result), or its program was not computed. The grade does not read it: a result
    without a control is graded as one the plan never gave a control."""
    found = []
    for hypothesis in plan.hypotheses:
        hid = hypothesis["id"]
        planned = (plan.robustness.get(hid) or {}).get("negative_control")
        named = (planned or {}).get("variable")
        if not named:
            found.append(
                {
                    "kind": "negative_control_gap",
                    "hypothesis_id": hid,
                    "experiment_id": f"{hid}-negative-control",
                    "variable": None,
                    "reason": (
                        "the plan names a negative control with no column"
                        if planned
                        else "the plan names no negative control"
                    )
                    + ", so nothing tested whether this association could come from a source "
                    "other than the exposure",
                }
            )
            continue
        control = next(
            (
                r
                for r in results.values()
                if r.get("kind") == "negative_control" and r["hypothesis_id"] == hid
            ),
            None,
        )
        if control is None:
            why = "the control program was not derived or not run"
        elif control.get("estimate") is None:
            why = str(control.get("not_computed") or "the control program gave no estimate")
        else:
            continue
        found.append(
            {
                "kind": "negative_control_gap",
                "hypothesis_id": hid,
                "experiment_id": f"{hid}-negative-control",
                "variable": named,
                "reason": why,
            }
        )
    return found


def _margin_sensitivity(
    plan: AnalysisPlan, results: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """For each hypothesis whose locked rule holds a range of smallest effects of interest, whether
    the confirmatory interval's bound on the predicted side clears each locked point. Only the
    points the plan holds are read, and the verdict is not changed by them."""
    found = []
    for hypothesis in plan.hypotheses:
        rule = hypothesis.get("decision_rule") or {}
        points = [p for p in rule.get("sesoi_range") or [] if isinstance(p, Mapping)]
        estimate = (results.get(hypothesis["program"]["experiment_id"]) or {}).get("estimate")
        if not points or not estimate or metric_mismatch(estimate, rule):
            continue
        direction = direction_of(rule)
        low, high = estimate["ci_low"], estimate["ci_high"]
        rows = []
        for point in points:
            value = point.get("value")
            if not isinstance(value, int | float):
                continue
            if direction == ">0":
                clears, bound = low > value, low
            elif direction == "<0":
                clears, bound = high < -value, high
            else:
                clears, bound = (low > value or high < -value), (low if low > 0 else high)
            rows.append(
                {
                    "id": point.get("id"),
                    "value": value,
                    "kind": point.get("kind"),
                    "source": point.get("source"),
                    "bound": bound,
                    "clears": clears,
                }
            )
        if rows:
            found.append(
                {
                    "kind": "margin_sensitivity",
                    "hypothesis_id": hypothesis["id"],
                    "direction": direction or None,
                    "points": rows,
                }
            )
    return found


#: The reason of a main result that carries no second computation at all (an amended result, a
#: result stored before the second computation existed).
SECOND_PATH_NOT_RUN = "the second computation did not run for this result"


def _second_path_gaps(results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One gap for each main result whose second computation did not agree or did not run,
    including a result with an estimate that carries no second computation."""
    found = []
    for r in results.values():
        if r.get("kind") != "main":
            continue
        second = r.get("second_path") or {}
        status = second.get("status")
        if status is None and r.get("estimate") is not None:
            status, second = "unproven", {"reason": SECOND_PATH_NOT_RUN}
        if status in ("differs", "unproven"):
            found.append(
                {
                    "kind": "second_path_gap",
                    "hypothesis_id": r["hypothesis_id"],
                    "experiment_id": r["experiment_id"],
                    "status": status,
                    "reason": second.get("reason"),
                }
            )
    return found


def _plan_gaps(plan: AnalysisPlan) -> list[dict[str, Any]]:
    """Each gap the plan was locked with (a part of the design that was not made, a risk the
    independent reviewer raised and nobody settled), so the result carries what the plan lacked."""
    return [
        {
            "kind": "plan_gap",
            "gap_kind": g["kind"],
            "field": g["field"],
            "text": g["text"],
        }
        for g in getattr(plan, "open_gaps", None) or []
    ]


def _robustness(
    verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
    main_ids: set[str],
    evalues: Mapping[str, Mapping[str, Any] | None],
    dry_runs: Mapping[str, Mapping[str, Any]],
    post_hoc: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    flags_of = {
        v["hypothesis_id"]: v.get("flags") or [] for v in verdicts if v["experiment_id"] in main_ids
    }
    for verdict in verdicts:
        if verdict["experiment_id"] in main_ids:
            continue
        result = results.get(verdict["experiment_id"]) or {}
        entries.append(
            {
                "kind": result.get("kind", "fork"),
                "hypothesis_id": verdict["hypothesis_id"],
                "experiment_id": verdict["experiment_id"],
                "verdict": verdict["verdict"],
                "estimate": result.get("estimate"),
                "p": verdict["p"],
                "se_method": result.get("se_method"),
                **({"design": result["design"]} if result.get("design") else {}),
                **({"not_computed": result["not_computed"]} if result.get("not_computed") else {}),
            }
        )
    for result in results.values():
        if result.get("kind") == "negative_control":
            hid = result["hypothesis_id"]
            estimate = result.get("estimate")
            entries.append(
                {
                    "kind": "negative_control",
                    "hypothesis_id": hid,
                    "experiment_id": result["experiment_id"],
                    "estimate": estimate,
                    "p": None if estimate is None else estimate["p_value"],
                    "not_computed": result.get("not_computed"),
                    "associated": "negative_control_associated" in flags_of.get(hid, []),
                }
            )
        if result.get("kind") == "sensitivity":
            entries.append(
                {
                    "kind": "missing_data_sensitivity",
                    "hypothesis_id": result["hypothesis_id"],
                    **result["sensitivity"],
                }
            )
        if result.get("kind") == "freedman_lane":
            entries.append(
                {
                    "kind": "freedman_lane",
                    "hypothesis_id": result["hypothesis_id"],
                    "experiment_id": result["experiment_id"],
                    **result["freedman_lane"],
                }
            )
        if result.get("kind") == "data_doubt":
            entries.append(
                {
                    "kind": "data_doubt_fork",
                    "hypothesis_id": result["hypothesis_id"],
                    "experiment_id": result["experiment_id"],
                    **result["data_doubt"],
                }
            )
    for hid, evalue in evalues.items():
        if evalue is None:
            continue
        if "gap" in evalue:
            entries.append(
                {
                    "kind": "confounding_evalue_gap",
                    "hypothesis_id": hid,
                    "reason": evalue["gap"],
                }
            )
        else:
            entries.append({"kind": "confounding_evalue", "hypothesis_id": hid, **evalue})
    for experiment_id in sorted(main_ids):
        variables = (dry_runs.get(experiment_id) or {}).get("variables")
        if variables is not None:
            entries.append(
                {"kind": "missing_data", "experiment_id": experiment_id, "variables": variables}
            )
    entries += [{"label": "post_hoc", **entry, "kind": "post_hoc"} for entry in post_hoc]
    return entries


def build_bundle(
    *,
    bundle_id: str,
    version: int,
    plan: AnalysisPlan,
    snapshot: DatasetSnapshot,
    lock: Lock,
    verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
    grades: Mapping[str, Mapping[str, Any]],
    evalues: Mapping[str, Mapping[str, Any] | None],
    dry_runs: Mapping[str, Mapping[str, Any]],
    figures: Sequence[Mapping[str, Any]],
    package: Mapping[str, Any],
    replicator: Mapping[str, Any],
    envelope_log: Sequence[Mapping[str, Any]],
    deviation_log: Sequence[Mapping[str, Any]],
    tried_ledger: Sequence[Mapping[str, Any]],
    candidates: Sequence[LaneCandidate],
    post_hoc: Sequence[Mapping[str, Any]] = (),
    screen: Mapping[str, Any] | None = None,
    claim_acceptances: Sequence[Mapping[str, Any]] = (),
    claim_rejections: Sequence[Mapping[str, Any]] = (),
) -> EvidenceBundle:
    """Fill every field of the bundle.

    ``verdicts`` holds the dicts of ``judge`` (main programs) and ``fork_verdict`` (forks and
    replications), each optionally with ``flags``. ``grades`` maps an experiment id to its grade;
    the bundle's ``grade`` keeps the grade of each main program by hypothesis id. The next step is
    the primary hypothesis's row ``next_step``; when it is missing or not a ``NextStepKind``, the
    bundle's ``next_step`` is None and the reason is added to ``deviation_log``, because the
    bundle has no field for gaps.
    """
    main_ids = {h["program"]["experiment_id"] for h in plan.hypotheses}
    mains = [v for v in verdicts if v["experiment_id"] in main_ids]
    primary = next((v for v in mains if v["gate"] == "primary"), None)
    next_step, why = _next_step(primary)
    wording = _plan_wording(plan)
    verdict_of = {v["hypothesis_id"]: v for v in mains}
    grades_of = {v["hypothesis_id"]: grades[v["experiment_id"]] for v in mains}
    deviations = [_describe_deviation(e, wording, verdict_of, grades_of) for e in deviation_log]
    if why is not None:
        deviations.append({"kind": "next_step", "type": "next_step", "reason": why})
    deviations += method_version_deviations(plan)
    return EvidenceBundle(
        id=bundle_id,
        version=version,
        pinned={
            snapshot.id: content_hash(snapshot),
            plan.id: content_hash(plan),
            lock.id: content_hash(lock),
        },
        confirmatory_results=[results[eid] for eid in sorted(main_ids) if eid in results],
        verdicts=[dict(v) for v in verdicts],
        grade={v["hypothesis_id"]: dict(grades[v["experiment_id"]]) for v in mains},
        diagnostics=[
            {"experiment_id": eid, **d}
            for eid, result in sorted(results.items())
            if result.get("kind") in ("main", "fork")
            for d in result.get("diagnostics") or []
        ]
        + [
            {"kind": "missingness_by_arm", **found}
            for eid in sorted(main_ids)
            if (found := (dry_runs.get(eid) or {}).get("missingness"))
        ]
        + ([] if screen is None else [{"kind": "exposure_screen", **screen}]),
        robustness=[
            *_robustness(verdicts, results, main_ids, evalues, dry_runs, post_hoc),
            *_control_gaps(plan, results),
            *_margin_sensitivity(plan, results),
            *_second_path_gaps(results),
            *_plan_gaps(plan),
        ],
        deviation_log=deviations,
        tried_ledger=[dict(entry) for entry in tried_ledger],
        candidates=list(candidates),
        tables_and_figures=[dict(f) for f in figures],
        replication_package=dict(package),
        replicator_report=dict(replicator),
        envelope_log=[dict(entry) for entry in envelope_log],
        next_step=next_step,
        claim_acceptances=[ClaimAcceptance(**a) for a in claim_acceptances],
        claim_rejections=[ClaimAcceptance(**a) for a in claim_rejections],
    )
