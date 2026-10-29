"""The wire records of a run: one per main program, fork, external replication and candidate."""

from __future__ import annotations

import typing
from collections.abc import Mapping, Sequence
from typing import Any

from logos_contract.artifacts.evidence import EvidenceRecord, EvidenceRecords, claim_key
from logos_contract.handoff import AnalysisPlan, ConfirmationTier, LaneCandidate, Lock
from logos_contract.jobs import Diagnostic, DiagnosticResult

# The bundle verdict as the wire verdict.
WIRE_VERDICT = {
    "supported": "supported",
    "trivial": "trivial",
    "contradicted": "not_supported",
    "equivalent": "not_supported",
    "inconclusive": "insufficient",
    "not_computed": "not_tested",
}
_WIRE_CHECKS = frozenset(typing.get_args(Diagnostic))
_KINDS_RECORDED = ("main", "fork", "validation")
_FRESH_TIERS = (ConfirmationTier.reserve, ConfirmationTier.replicated)
_CANDIDATE_REASON = {
    ConfirmationTier.replicated: "confirmed on the reserve rows, then replicated on the "
    "validation source",
    ConfirmationTier.reserve: "confirmed on the reserve rows",
    ConfirmationTier.unsealed_untouched: "checked only on rows already unsealed; not confirmed",
    ConfirmationTier.unsealed_touched: "checked only on rows already unsealed and related "
    "variables were released before; not confirmed",
}


def e_value(p: float | None) -> float | None:
    """``0.5 * p ** -0.5``: the evidence of a p value on rows not used before."""
    if p is None or p <= 0:
        return None
    return 0.5 * p**-0.5


def _programs(plan: AnalysisPlan) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for hypothesis in plan.hypotheses:
        found[hypothesis["program"]["experiment_id"]] = hypothesis["program"]
        for fork in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []:
            found[fork["program"]["experiment_id"]] = fork["program"]
    return found


def _estimate_fields(estimate: Mapping[str, Any] | None) -> dict[str, Any]:
    if estimate is None:
        return {}
    return {
        "metric": estimate["metric"],
        "estimate": estimate["value"],
        "ci_low": estimate["ci_low"],
        "ci_high": estimate["ci_high"],
        "n": estimate["n_used"],
        "p": estimate["p_value"],
    }


def _diagnostics(result: Mapping[str, Any]) -> tuple[list[DiagnosticResult], list[str]]:
    kept: list[DiagnosticResult] = []
    dropped: list[str] = []
    for item in result.get("diagnostics") or []:
        if item["check"] in _WIRE_CHECKS:
            kept.append(DiagnosticResult(**item))
        else:
            dropped.append(f"diagnostic {item['check']} has no wire name and is not recorded")
    return kept, dropped


def _replication_record(
    engine_run_id: str,
    candidate: LaneCandidate,
    grade: Mapping[str, Any],
    common: Mapping[str, Any],
    rows: str,
) -> EvidenceRecord:
    """The record of a replicated candidate's test on the validation source: its own p value, its
    own rows, the claim key and grade of the candidate."""
    details = candidate.details
    test = ((details["card"].get("confirmation") or {}).get("replication")) or {}
    if not test.get("computed"):
        raise ValueError(f"no replication test for the record of {details['experiment_id']}")
    experiment_id = f"{details['experiment_id']}-validation"
    return EvidenceRecord(
        record_id=f"{engine_run_id}/{experiment_id}",
        analysis_id=experiment_id,
        hypothesis_ids=[details["hypothesis_id"]],
        role="exploratory",
        claim_key=candidate.claim_key,
        e_value=e_value(test["p_one_sided"]),
        evidence_rows=rows if e_value(test["p_one_sided"]) is not None else None,
        verdict="supported",
        reason=_CANDIDATE_REASON[ConfirmationTier.replicated],
        confirmatory=False,
        grade=grade["grade"],
        grade_reasons=list(grade["reasons"]),
        metric="interaction_coefficient",
        estimate=test["estimate"],
        n=test["n"],
        p=test["p_one_sided"],
        **common,
    )


def evidence_records(
    engine_run_id: str,
    plan: AnalysisPlan,
    verdicts: Sequence[Mapping[str, Any]],
    results: Mapping[str, Mapping[str, Any]],
    grades: Mapping[str, Mapping[str, Any]],
    lock: Lock,
    candidates: Sequence[LaneCandidate],
    snapshot_sha256: str,
    validation_sha256: Mapping[str, str],
) -> EvidenceRecords:
    """Records for every verdict of a main program, fork or replication, then every candidate.

    ``verdicts`` are the dicts of ``judge`` and ``fork_verdict``, each optionally carrying
    ``flags``. ``grades`` maps an experiment id (a candidate's ``details["experiment_id"]``) to
    its grade. The negative control is a flag, not a record. ``e_value`` is set only where the
    rows are fresh: main programs, replications, and candidates confirmed on the reserve rows or
    on the validation source. ``evidence_rows`` is set with ``e_value`` and names the rows it
    rests on; ``validation_sha256`` maps a hypothesis id to the sha256 of its validation source."""
    programs = _programs(plan)
    by_hypothesis = {h["id"]: h for h in plan.hypotheses}
    primary = plan.family_structure.get("primary")
    common = {
        "rule_id": "verdict/3",
        "grade_rule": "grade/2",
        "seal_id": lock.id,
        "spec_sha256": lock.spec_hash,
        "snapshot_sha256": snapshot_sha256,
        "computed_by": "registry",
    }
    records: list[EvidenceRecord] = []

    def validation_rows(hid: str) -> str:
        if hid not in validation_sha256:
            raise ValueError(f"no validation source digest for the record of {hid}")
        return f"validation:{validation_sha256[hid]}"

    def grade_of(experiment_id: str) -> Mapping[str, Any]:
        if experiment_id not in grades:
            raise ValueError(f"no grade for the record of {experiment_id}")
        return grades[experiment_id]

    for verdict in verdicts:
        experiment_id = verdict["experiment_id"]
        hid = verdict["hypothesis_id"]
        hypothesis = by_hypothesis[hid]
        result = results.get(experiment_id) or {}
        main = experiment_id == hypothesis["program"]["experiment_id"]
        kind = "main" if main else result.get("kind")
        if kind not in _KINDS_RECORDED:
            continue
        program = programs.get(experiment_id) or hypothesis["program"]
        rule = hypothesis["decision_rule"]
        diagnostics, dropped = _diagnostics(result)
        deviations = list(dropped)
        if result.get("fallback") is not None:
            deviations.append(f"fallback used: {result['fallback']}")
        grade = grade_of(experiment_id)
        evidence = e_value(verdict.get("p")) if kind in ("main", "validation") else None
        role = "exploratory" if kind == "fork" else "primary" if hid == primary else "secondary"
        records.append(
            EvidenceRecord(
                record_id=f"{engine_run_id}/{experiment_id}",
                analysis_id=experiment_id,
                hypothesis_ids=[hid],
                role=role,
                family=program.get("family"),
                claim_key=claim_key(program["exposure"], program["outcome"], rule["direction"]),
                e_value=evidence,
                evidence_rows=(
                    None
                    if evidence is None
                    else "confirmatory"
                    if kind == "main"
                    else validation_rows(hid)
                ),
                sesoi=program.get("sesoi", rule.get("sesoi")),
                p_adj=verdict.get("p_adjusted"),
                verdict=WIRE_VERDICT[verdict["verdict"]],
                reason=verdict["reason"],
                flags=list(verdict.get("flags") or []),
                diagnostics=diagnostics,
                confirmatory=kind == "main",
                deviations=deviations,
                grade=grade["grade"],
                grade_reasons=list(grade["reasons"]),
                **_estimate_fields(result.get("estimate")),
                **common,
            )
        )

    for candidate in candidates:
        details = candidate.details
        experiment_id = details["experiment_id"]
        hid = details["hypothesis_id"]
        result = details.get("result") or {}
        estimate = result.get("estimate")
        fresh = candidate.confirmation_tier in _FRESH_TIERS
        p = None if estimate is None else estimate["p_value"]
        evidence = e_value(p) if fresh else None
        grade = grade_of(experiment_id)
        records.append(
            EvidenceRecord(
                record_id=f"{engine_run_id}/{experiment_id}",
                analysis_id=experiment_id,
                hypothesis_ids=[hid],
                role="exploratory",
                claim_key=candidate.claim_key,
                e_value=evidence,
                evidence_rows=None if evidence is None else "reserve",
                p_adj=details.get("p_adjusted"),
                verdict=(
                    "not_tested" if estimate is None else "supported" if fresh else "insufficient"
                ),
                reason=_CANDIDATE_REASON[candidate.confirmation_tier],
                confirmatory=False,
                grade=grade["grade"],
                grade_reasons=list(grade["reasons"]),
                **_estimate_fields(estimate),
                **common,
            )
        )
        if candidate.confirmation_tier is ConfirmationTier.replicated:
            records.append(
                _replication_record(engine_run_id, candidate, grade, common, validation_rows(hid))
            )
    return EvidenceRecords(engine_run_id=engine_run_id, records=records)
