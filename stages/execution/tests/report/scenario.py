"""A whole run's report inputs, built with the report functions on the so2025 fixture."""

from typing import Any

from logos_analysis.finding import computation_state
from logos_contract.handoff import ConfirmationTier, LaneCandidate

from logos_execution.report.bundle import build_bundle
from logos_execution.report.evalue import Contrast, confounding_evalue
from logos_execution.report.figures import figure_data
from logos_execution.report.grade import grade
from logos_execution.report.judge import flags, fork_verdict, judge
from logos_execution.report.package import replication_package, replicator_report, result_sha256
from tests.report import support as s

SNAPSHOT_SHA = "5" * 64


def candidates() -> list[LaneCandidate]:
    def details(experiment_id: str, p: float) -> dict[str, Any]:
        return {
            "experiment_id": experiment_id,
            "hypothesis_id": "H1",
            "card": {"modifier": "Country", "level": "Germany"},
            "result": s.result(experiment_id, "H1", s.estimate(0.3, 0.1, 0.5, p), kind="candidate"),
            "p_adjusted": p,
        }

    return [
        LaneCandidate(
            claim_key="remotework*country|jobsat|>0",
            confirmation_tier=ConfirmationTier.reserve,
            details=details("C1", 0.01),
        ),
        LaneCandidate(
            claim_key="remotework*orgsize|jobsat|>0",
            confirmation_tier=ConfirmationTier.unsealed_touched,
            details=details("C2", 0.04),
        ),
    ]


def parts() -> dict[str, Any]:
    plan = s.plan()
    results = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED, permutation_p=0.002),
        "H2-main": s.result("H2-main", "H2", s.estimate(0.1, 0.06, 0.14, 0.001)),
        "H3-main": s.result("H3-main", "H3", s.estimate(0.9, 0.6, 1.2, 0.02)),
        "H1-fork-1": s.result("H1-fork-1", "H1", s.INCONCLUSIVE, kind="fork"),
        "H1-validation": s.result(
            "H1-validation", "H1", s.estimate(0.7, 0.5, 0.9, 0.003), kind="validation"
        ),
        "H1-nc": s.result("H1-nc", "H1", s.estimate(0.0, -0.1, 0.1, 0.5), kind="negative_control"),
    }
    verdicts = judge(plan, results)
    forks = [fork_verdict(plan, results[k]) for k in ("H1-fork-1", "H1-validation")]
    for verdict in verdicts:
        main = results[verdict["experiment_id"]]
        control = results["H1-nc"] if verdict["hypothesis_id"] == "H1" else None
        verdict["flags"] = flags(
            verdict["hypothesis_id"],
            verdict["verdict"],
            main,
            forks,
            control,
            verdict["alpha"],
        )
    all_verdicts = [*verdicts, *forks]
    grades = {
        v["experiment_id"]: grade(
            v["verdict"],
            computation_state(results.get(v["experiment_id"])),
            v.get("flags") or [],
            observational=True,
            exploratory=v["experiment_id"] not in ("H1-main", "H2-main", "H3-main"),
        )
        for v in all_verdicts
    }
    grades["C1"] = grade("supported", "computed once", [], True, True)
    grades["C2"] = grade("inconclusive", "computed once", [], True, True)
    entries = [
        {"entry_id": key, "result_sha256": result_sha256(value)}
        for key, value in results.items()
        if value["kind"] != "validation"
    ]
    package = replication_package(
        plan,
        s.lock(),
        s.snapshot(),
        {"primary": "a" * 64, "validation": "b" * 64},
        s.lock().split_digest,
        entries,
        {"permutation": 7},
    )
    dry_runs = {
        "H1-main": {
            "steps": [{"step": "all rows", "rows": 49191}, {"step": "RemoteWork", "rows": 17364}],
            "variables": [{"name": "JobSat", "kind": "numeric", "missing": 120}],
        }
    }
    return {
        "plan": plan,
        "results": results,
        "verdicts": all_verdicts,
        "grades": grades,
        "candidates": candidates(),
        "package": package,
        "entries": entries,
        "dry_runs": dry_runs,
        "evalues": {
            "H1": confounding_evalue(
                s.SUPPORTED, 2.0, "causal", Contrast("one standard deviation of RemoteWork", 1.0)
            ),
            "H2": None,
        },
        "figures": figure_data(plan, results, dry_runs),
    }


def bundle(**over: Any):
    p = parts()
    kwargs: dict[str, Any] = {
        "bundle_id": "bundle-1",
        "version": 1,
        "plan": p["plan"],
        "snapshot": s.snapshot(),
        "lock": s.lock(),
        "verdicts": p["verdicts"],
        "results": p["results"],
        "grades": p["grades"],
        "evalues": p["evalues"],
        "dry_runs": p["dry_runs"],
        "figures": p["figures"],
        "package": p["package"],
        "replicator": replicator_report(p["package"], p["results"]),
        "envelope_log": [{"event": "unseal", "approved_by": "auto"}],
        "deviation_log": [{"kind": "fallback", "reason": "rank_family used in H1-main"}],
        "tried_ledger": [{"procedure": "subgroup_scan", "rows_used": 800, "surprise": True}],
        "candidates": p["candidates"],
        "post_hoc": [{"note": "age tertiles", "p": 0.3}],
    }
    return build_bundle(**{**kwargs, **over}), p
