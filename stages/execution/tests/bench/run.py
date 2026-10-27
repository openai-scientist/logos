"""Run the registry and the judge on every seed of every scenario, then gate the counts."""

from __future__ import annotations

import time
from collections import Counter

from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_contract.artifacts import AnalysisFamily
from logos_contract.jobs import RowResult

from logos_execution.judge_rules import judge_all
from tests.bench import gates
from tests.bench.report import build_report
from tests.bench.scenarios import Case, generate, scenarios, seed_for

DEFAULT_NULL_SEEDS = 1000
DEFAULT_SEEDS = 200
#: No negative control runs in the bench, so the share limit never applies.
MAX_NEGATIVE_CONTROL_SHARE = 1.0


def _row_result(analysis: Analysis) -> RowResult:
    family, experiment_id = analysis.row.family, analysis.row.experiment_id
    try:
        result = estimate(analysis)
    except NotComputedError as failure:
        return RowResult(
            experiment_id=experiment_id, status="not_computed", reason=failure.reason, family=family
        )
    except Exception:  # noqa: BLE001 - the runner reports any other failure as reason "error"
        return RowResult(
            experiment_id=experiment_id, status="not_computed", reason="error", family=family
        )
    return RowResult(experiment_id=experiment_id, status="computed", family=family, estimate=result)


def run_case(case: Case):
    """The judged rows of one seed, target first."""
    return judge_all(
        [analysis.row for analysis in case.analyses],
        list(case.hypotheses),
        [_row_result(analysis) for analysis in case.analyses],
        MAX_NEGATIVE_CONTROL_SHARE,
    )


def run_chunk(family: str, scenario: str, n_seeds: int) -> dict:
    """Counts of one (family, scenario) over its seeds. The counts are plain data, so a worker
    process can return them."""
    verdicts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    null_supported = covered = 0
    for index in range(n_seeds):
        case = generate(AnalysisFamily(family), scenario, seed_for(family, scenario, index))
        target, *nulls = run_case(case)
        verdicts[target.verdict] += 1
        if target.result.status != "computed":
            reasons[str(target.result.reason)] += 1
        null_supported += any(row.verdict == "supported" for row in nulls)
        interval = target.result.estimate
        if case.truth is not None and interval is not None:
            covered += interval.ci_low <= case.truth <= interval.ci_high
    return {
        "family": family,
        "scenario": scenario,
        "seeds": n_seeds,
        "target_verdicts": dict(sorted(verdicts.items())),
        "target_not_computed": dict(sorted(reasons.items())),
        "null_rows_any_supported": null_supported,
        "target_interval_covers_truth": covered,
    }


def gate_of(chunk: dict):
    """The gate of a (family, scenario), or None when the bench only records it."""
    scenario, n = chunk["scenario"], chunk["seeds"]
    supported = chunk["target_verdicts"].get("supported", 0)
    match scenario:
        case "null":
            return gates.false_supported(supported, n)
        case "positive":
            return gates.familywise(chunk["null_rows_any_supported"], n)
        case "reverse":
            return gates.wrong_direction(supported, n)
        case "confounded":
            return gates.confounder_adjusted(supported, n)
        case "equivalence":
            return gates.equivalence(supported, n)
        case "survey":
            return gates.survey_coverage(chunk["target_interval_covers_truth"], n)
    return None


def plan(families: list[AnalysisFamily], null_seeds: int, seeds: int) -> list[tuple[str, str, int]]:
    """Every (family, scenario, number of seeds); the null scenario uses the larger count."""
    return [
        (family.value, scenario, null_seeds if scenario == "null" else seeds)
        for family in families
        for scenario in scenarios(family)
    ]


def run_bench(families: list[AnalysisFamily], null_seeds: int, seeds: int) -> dict:
    """Run the plan in this process and return the report."""
    started = time.monotonic()
    chunks = [run_chunk(*job) for job in plan(families, null_seeds, seeds)]
    for chunk in chunks:
        chunk["gate"] = gate_of(chunk)
    settings = {"null_seeds": null_seeds, "seeds": seeds}
    return build_report(chunks, settings, time.monotonic() - started)
