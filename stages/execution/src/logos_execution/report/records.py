"""The wire records of a run: one per main program, fork, external replication and candidate."""

from __future__ import annotations

import sys
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from logos_analysis.registry import REGISTRY
from logos_analysis.registry.core import PKind
from logos_contract.artifacts import AnalysisFamily
from logos_contract.artifacts.evidence import (
    EvidenceRecord,
    EvidenceRecords,
    claim_key,
    claim_scope,
)
from logos_contract.handoff import AnalysisPlan, ConfirmationTier, LaneCandidate, Lock
from logos_contract.jobs import Diagnostic, DiagnosticResult

from logos_execution.report.grade import GRADE_RULE

# The bundle verdict as the wire verdict.
WIRE_VERDICT = {
    "supported": "supported",
    "trivial": "trivial",
    "contradicted": "not_supported",
    "equivalent": "not_supported",
    "size_ruled_out": "not_supported",
    "inconclusive": "insufficient",
    "not_computed": "not_tested",
}
_WIRE_CHECKS = frozenset(typing.get_args(Diagnostic))
_KINDS_RECORDED = ("main", "fork", "validation")
_FRESH_TIERS = (ConfirmationTier.reserve, ConfirmationTier.replicated)
_CANDIDATE_REASON = {
    ConfirmationTier.replicated: "held again on the reserve rows, then replicated on the "
    "validation source",
    ConfirmationTier.reserve: "held again on the reserve rows",
    ConfirmationTier.unsealed_untouched: "checked only on rows already unsealed; not confirmed",
    ConfirmationTier.unsealed_touched: "checked only on rows already unsealed and related "
    "variables were released before; not confirmed",
}


def _order_reason(card: Mapping[str, Any]) -> str:
    """What a screen candidate's reason adds when no confirmed claim orders its exposure before
    the outcome: the association may run from the outcome to the column."""
    if card.get("kind") != "screen" or card.get("order") == "confirmed":
        return ""
    return (
        f"; the order is not confirmed, so {card.get('outcome')} may have acted on "
        f"{card.get('exposure')}"
    )


_UNCONFIRMED_REASON = {
    True: "tested on the reserve rows; not confirmed",
    False: "could not be tested on the reserve rows",
}


@dataclass(frozen=True)
class Unconfirmed:
    """A candidate tested on the reserve rows that earned no tier; ``details`` as in
    ``LaneCandidate``."""

    claim_key: str
    details: Mapping[str, Any]


def e_value(p: float | None) -> float | None:
    """``0.5 * p ** -0.5``: the evidence of a p value on rows not used before. A p value of 0
    (the registry returns it for a very strong result) counts as the smallest positive float."""
    if p is None:
        return None
    return 0.5 * max(p, sys.float_info.min) ** -0.5


def p_kind_of(family: str | None) -> PKind | None:
    """How the registry computes the p value of ``family``; None for a name it does not know."""
    try:
        return REGISTRY[AnalysisFamily(family)].p_kind
    except (KeyError, ValueError):
        return None


def directional_p(
    p: float | None, value: float | None, direction: str, p_kind: PKind | None
) -> float | None:
    """A valid p value for the claimed direction, from the two-sided ``p`` of an estimate whose
    p value is of kind ``p_kind`` (see ``logos_analysis.registry.core.PKind``); None when the
    claim has no valid one-sided p value, so the record has no e-value. A record that is skipped
    would count as a factor of 1, which an e-value product does not allow, so an estimate that
    points the other way gets a p value near 1 and not None.

    ``!=0``: the two-sided ``p`` for every kind. ``>0`` and ``<0``: a ``symmetric`` test gives
    ``p / 2`` when the sign of ``value`` agrees with the direction and ``1 - p / 2`` when it does
    not; an ``exact`` test gives ``p`` (conservative) when it agrees and 1 when it does not; an
    ``omnibus`` test of a non-negative effect gives ``p`` for ``>0`` and None for ``<0``. Any
    other direction (an equivalence claim) and an unknown kind give None."""
    if p is None:
        return None
    direction = "".join(direction.split()).replace("≠", "!=")
    if direction == "!=0":
        return p
    if direction not in (">0", "<0") or p_kind is None:
        return None
    if p_kind == "omnibus":
        return p if direction == ">0" else None
    if value is None:
        return None
    agrees = value > 0 if direction == ">0" else value < 0
    if p_kind == "exact":
        return p if agrees else 1.0
    return p / 2 if agrees else 1 - p / 2


def _programs(plan: AnalysisPlan) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for hypothesis in plan.hypotheses:
        found[hypothesis["program"]["experiment_id"]] = hypothesis["program"]
        for fork in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []:
            found[fork["program"]["experiment_id"]] = fork["program"]
    return found


def _scope(
    hypothesis: Mapping[str, Any],
    program: Mapping[str, Any],
    card: Mapping[str, Any] | None = None,
) -> str:
    """The claim scope of a record: the estimand of its hypothesis and the population filters of
    its program. A candidate card adds its subgroup as one more filter on the modifier; a redesign
    card names the population of its changed design."""
    estimand = hypothesis.get("estimand") or {}
    population = list(
        (card or {}).get("population")
        if (card or {}).get("population") is not None
        else program.get("population") or []
    )
    if card is not None and card.get("modifier"):
        population.append({"variable": card["modifier"], "levels": [str(card.get("level"))]})
    return claim_scope(estimand.get("effect_measure"), estimand.get("summary_measure"), population)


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
    claim: str,
    scope: str,
    details: Mapping[str, Any],
    test: Mapping[str, Any],
    grade: Mapping[str, Any],
    common: Mapping[str, Any],
    rows: str | None,
    replicated: bool,
) -> EvidenceRecord:
    """The record of a candidate's computed test on the validation source, whether or not it
    replicated: its own p value, its own rows, the claim key and grade of the candidate. It is one
    test on fresh rows, so its e-value is not corrected for the candidates tested on the reserve
    rows. It owns its rows whatever its e-value, and has no e-value when it has no rows."""
    experiment_id = f"{details['experiment_id']}-validation"
    return EvidenceRecord(
        record_id=f"{engine_run_id}/{experiment_id}",
        analysis_id=experiment_id,
        hypothesis_ids=[details["hypothesis_id"]],
        role="exploratory",
        claim_key=claim,
        claim_scope=scope,
        e_value=e_value(test["p_one_sided"]) if rows is not None else None,
        evidence_rows=rows,
        verdict="supported" if replicated else "insufficient",
        reason=(
            _CANDIDATE_REASON[ConfirmationTier.replicated]
            if replicated
            else "tested on the validation source; not replicated"
        ),
        confirmatory=False,
        grade=grade["grade"],
        grade_reasons=list(grade["reasons"]),
        metric=(
            "association_coefficient"
            if details["card"].get("kind") == "screen"
            else "interaction_coefficient"
        ),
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
    reserve_tests: int,
    primary_sha256: str | None,
    unconfirmed: Sequence[Unconfirmed] = (),
) -> EvidenceRecords:
    """Records for every verdict of a main program, fork or replication, then every candidate.

    ``verdicts`` are the dicts of ``judge`` and ``fork_verdict``, each optionally carrying
    ``flags``. ``grades`` maps an experiment id (a candidate's ``details["experiment_id"]``) to
    its grade. The negative control is a flag, not a record. ``e_value`` is set only where the
    rows are fresh: main programs, replications, and candidates confirmed on the reserve rows or
    on the validation source. A main or validation record gets the e-value of the valid p in the
    direction of its decision rule (see ``directional_p``, with the p kind of the family that
    computed the result: the declared fallback when one was used); none when the rule claims
    equivalence or an omnibus test claims a negative effect. A reserve candidate's e-value is
    divided by ``reserve_tests``, the number of candidates tested on the same reserve rows
    (e-Bonferroni). ``evidence_rows`` is set on every record whose test used a set of rows,
    whatever its e-value (a fork on the confirmatory rows, a candidate on the reserve rows), and
    names the rows themselves: ``confirmatory:<sha256 of the primary file>:<split digest>``,
    ``reserve:<sha256 of the primary file>:<split digest>`` or
    ``validation:<sha256 of the source>``. ``primary_sha256`` is None when the snapshot names no
    primary file, and then the confirmatory and reserve records have no rows;
    ``validation_sha256`` maps a hypothesis id to the sha256 of its validation source, and a
    hypothesis without one has no validation rows.
    A verdict may also carry the run status of its program (``execution_status``) and, for a
    main program, the assessment of its claim (``assessment``); its record copies both.

    ``unconfirmed`` are the candidates tested on the reserve rows that earned no tier. They get a
    record like a tiered candidate: skipping a failed test would count it as a factor of 1, and
    an e-value product that keeps only the successes is inflated. A computed test on the
    validation source gets its own record whatever its outcome."""
    programs = _programs(plan)
    by_hypothesis = {h["id"]: h for h in plan.hypotheses}
    primary = plan.family_structure.get("primary")
    common = {
        "rule_id": "verdict/5",
        "grade_rule": GRADE_RULE,
        "seal_id": lock.id,
        "spec_sha256": lock.spec_hash,
        "snapshot_sha256": snapshot_sha256,
        "computed_by": "registry",
    }
    records: list[EvidenceRecord] = []
    confirmatory_rows = (
        f"confirmatory:{primary_sha256}:{lock.split_digest}" if primary_sha256 else None
    )
    reserve_rows = f"reserve:{primary_sha256}:{lock.split_digest}" if primary_sha256 else None

    def validation_rows(hid: str) -> str | None:
        digest = validation_sha256.get(hid)
        return f"validation:{digest}" if digest else None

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
        # a main program amended before the unseal claims the population of its amendment
        program = (
            (result.get("amendment") or {}).get("program")
            or programs.get(experiment_id)
            or hypothesis["program"]
        )
        rule = hypothesis["decision_rule"]
        diagnostics, dropped = _diagnostics(result)
        deviations = list(dropped)
        if result.get("fallback") is not None:
            deviations.append(f"fallback used: {result['fallback']}")
        grade = grade_of(experiment_id)
        rows = validation_rows(hid) if kind == "validation" else confirmatory_rows
        evidence = None
        if kind in ("main", "validation") and rows is not None:
            estimate = result.get("estimate")
            evidence = e_value(
                directional_p(
                    verdict.get("p"),
                    None if estimate is None else estimate["value"],
                    str(rule.get("direction") or ""),
                    p_kind_of(result.get("fallback") or program.get("family")),
                )
            )
        role = "exploratory" if kind == "fork" else "primary" if hid == primary else "secondary"
        records.append(
            EvidenceRecord(
                record_id=f"{engine_run_id}/{experiment_id}",
                analysis_id=experiment_id,
                hypothesis_ids=[hid],
                role=role,
                family=program.get("family"),
                claim_key=claim_key(program["exposure"], program["outcome"], rule["direction"]),
                claim_scope=_scope(hypothesis, program),
                e_value=evidence,
                evidence_rows=rows,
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
                execution_status=verdict.get("execution_status"),
                assessment=verdict.get("assessment") if kind == "main" else None,
                second_path=(result.get("second_path") or {}).get("status") if main else None,
                second_path_reason=(result.get("second_path") or {}).get("reason")
                if main
                else None,
                **_estimate_fields(result.get("estimate")),
                **common,
            )
        )

    tried: list[tuple[str, Mapping[str, Any], ConfirmationTier | None]] = [
        (c.claim_key, c.details, c.confirmation_tier) for c in candidates
    ]
    tried += [(u.claim_key, u.details, None) for u in unconfirmed]
    for key, details, tier in tried:
        experiment_id = details["experiment_id"]
        hid = details["hypothesis_id"]
        result = details.get("result") or {}
        estimate = result.get("estimate")
        scope = _scope(by_hypothesis[hid], by_hypothesis[hid]["program"], details["card"])
        # An unconfirmed candidate was tested on the reserve rows, so those rows are fresh too.
        fresh = tier is None or tier in _FRESH_TIERS
        p = None if estimate is None else estimate["p_value"]
        evidence = e_value(p) if fresh else None
        if evidence is not None:
            evidence /= max(reserve_tests, 1)
        grade = grade_of(experiment_id)
        records.append(
            EvidenceRecord(
                record_id=f"{engine_run_id}/{experiment_id}",
                analysis_id=experiment_id,
                hypothesis_ids=[hid],
                role="exploratory",
                claim_key=key,
                claim_scope=scope,
                e_value=evidence,
                evidence_rows=reserve_rows if fresh else None,
                p_adj=details.get("p_adjusted"),
                verdict=(
                    "not_tested"
                    if estimate is None
                    else "supported"
                    if tier in _FRESH_TIERS
                    else "insufficient"
                ),
                reason=(
                    _CANDIDATE_REASON[tier]
                    if tier is not None
                    else _UNCONFIRMED_REASON[estimate is not None]
                )
                + _order_reason(details["card"]),
                confirmatory=False,
                grade=grade["grade"],
                grade_reasons=list(grade["reasons"]),
                **_estimate_fields(estimate),
                **common,
            )
        )
        replication = ((details["card"].get("confirmation") or {}).get("replication")) or {}
        if replication.get("computed"):
            records.append(
                _replication_record(
                    engine_run_id,
                    key,
                    scope,
                    details,
                    replication,
                    grade,
                    common,
                    validation_rows(hid),
                    tier is ConfirmationTier.replicated,
                )
            )
    return EvidenceRecords(engine_run_id=engine_run_id, records=records)
