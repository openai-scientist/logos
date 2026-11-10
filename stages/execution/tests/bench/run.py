"""Run the registry and the judge on every seed of every scenario, then gate the counts."""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from typing import Any

from logos_analysis.registry import Analysis, NotComputedError, estimate
from logos_contract.artifacts import AnalysisFamily, claim_key
from logos_contract.handoff import AnalysisPlan
from logos_experiment_design.families import metric_of
from logos_experiment_design.report.interpretation import interpretation

from logos_execution.report.judge import judge
from tests.bench import gates
from tests.bench.report import build_report
from tests.bench.scenarios import ALPHA, SIGNED, Case, generate, scenarios, seed_for

DEFAULT_NULL_SEEDS = 1000
DEFAULT_SEEDS = 200
#: Worker processes of the full bench; each holds about 150MB.
DEFAULT_WORKERS = 4
#: Seeds of one job, so the larger chunks spread over the workers.
SEEDS_PER_JOB = 50
#: The verdict a hypothesis that predicts no effect ("≈ 0") gets when the interval lies inside
#: the margin: that table names it `supported` and gives `equivalent` no meaning.
EQUIVALENCE_VERDICT = "supported"
#: Environment that keeps each worker's linear algebra library to one thread, so that several
#: workers do not each allocate the buffers of every core.
SINGLE_THREAD = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}


def _plan(case: Case) -> AnalysisPlan:
    """The analysis plan of one seed: the target is the primary hypothesis and the two nulls are
    secondaries; Holm adjusts the p values of all three. The decision rule of each
    hypothesis comes from the scenario; its interpretation table from experiment design."""
    hypotheses = []
    for analysis, hypothesis in zip(case.analyses, case.hypotheses, strict=True):
        rule = {
            "alpha": ALPHA,
            "direction": hypothesis.prediction,
            "metric": metric_of(analysis.row.family.value),
            "sesoi": hypothesis.equivalence_margin,
        }
        hypotheses.append(
            {
                "id": hypothesis.id,
                "claim_key": claim_key(
                    analysis.row.exposure, analysis.row.outcome, hypothesis.prediction
                ),
                "label": "confirmatory",
                "decision_rule": rule,
                "interpretation": interpretation(hypothesis.id, rule, "confirmatory"),
                "program": {"experiment_id": analysis.row.experiment_id},
            }
        )
    return AnalysisPlan(
        id="bench-plan",
        version=1,
        hypotheses=hypotheses,
        family_structure={
            "alpha": ALPHA,
            "gatekeeping": "none",
            "order": [h.id for h in case.hypotheses],
            "primary": case.hypotheses[0].id,
            "secondary_correction": "holm",
        },
    )


def _result(analysis: Analysis, hypothesis_id: str) -> dict[str, Any]:
    """The result dict of one analysis, in the shape the judge reads."""
    result: dict[str, Any] = {
        "experiment_id": analysis.row.experiment_id,
        "hypothesis_id": hypothesis_id,
        "estimate": None,
        "not_computed": None,
    }
    try:
        result["estimate"] = estimate(analysis).model_dump(mode="json")
    except NotComputedError as failure:
        result["not_computed"] = str(failure.reason)
    except Exception:  # noqa: BLE001 - the runner reports any other failure as reason "error"
        result["not_computed"] = "error"
    return result


def run_case(case: Case) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The verdicts of one seed, target first, and the result of the target."""
    results = {
        analysis.row.experiment_id: _result(analysis, hypothesis.id)
        for analysis, hypothesis in zip(case.analyses, case.hypotheses, strict=True)
    }
    verdicts = judge(_plan(case), results)
    return verdicts, results[case.analyses[0].row.experiment_id]


def run_chunk(family: str, scenario: str, n_seeds: int, first: int = 0) -> dict:
    """Counts of one (family, scenario) over the seeds ``first`` to ``first + n_seeds``. The
    counts are plain data, so a worker process can return them."""
    verdicts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    null_supported = covered = 0
    for index in range(first, first + n_seeds):
        case = generate(AnalysisFamily(family), scenario, seed_for(family, scenario, index))
        (target, *nulls), target_result = run_case(case)
        verdicts[target["verdict"]] += 1
        if target_result["estimate"] is None:
            reasons[target_result["not_computed"]] += 1
        null_supported += any(row["verdict"] == "supported" for row in nulls)
        interval = target_result["estimate"]
        if case.truth is not None and interval is not None:
            covered += interval["ci_low"] <= case.truth <= interval["ci_high"]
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
    if n == 0:
        return None
    supported = chunk["target_verdicts"].get("supported", 0)
    match scenario:
        case "null":
            signed = AnalysisFamily(chunk["family"]) in SIGNED
            return gates.false_supported(supported, n, ALPHA / 2 if signed else ALPHA)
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


def merge(parts: list[dict], family: str = "", scenario: str = "") -> dict:
    """One chunk from the counts of its seed ranges; ``family`` and ``scenario`` name a chunk
    that has no range."""
    if not parts:
        return {
            "family": family,
            "scenario": scenario,
            "seeds": 0,
            "target_verdicts": {},
            "target_not_computed": {},
            "null_rows_any_supported": 0,
            "target_interval_covers_truth": 0,
        }
    merged = {**parts[0], "seeds": 0, "null_rows_any_supported": 0}
    merged["target_interval_covers_truth"] = 0
    verdicts: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    for part in parts:
        for key in ("seeds", "null_rows_any_supported", "target_interval_covers_truth"):
            merged[key] += part[key]
        verdicts.update(part["target_verdicts"])
        reasons.update(part["target_not_computed"])
    merged["target_verdicts"] = dict(sorted(verdicts.items()))
    merged["target_not_computed"] = dict(sorted(reasons.items()))
    return merged


@contextmanager
def single_threaded_workers() -> Iterator[None]:
    """Worker processes started inside the block keep the environment of ``SINGLE_THREAD`` unless
    it is set already; the environment of this process is restored on exit."""
    added = {k: v for k, v in SINGLE_THREAD.items() if k not in os.environ}
    os.environ.update(added)
    try:
        yield
    finally:
        for key in added:
            os.environ.pop(key, None)


def run_bench(
    families: list[AnalysisFamily], null_seeds: int, seeds: int, workers: int = 1
) -> dict:
    """Run the plan and return the report. With more than one worker, each chunk is cut into
    ranges of ``SEEDS_PER_JOB`` seeds that run in worker processes; the seeds and so the counts
    are those of one process."""
    started = time.monotonic()
    chunks = plan(families, null_seeds, seeds)
    if workers <= 1:
        chunks = [run_chunk(*job) for job in chunks]
    else:
        jobs = [
            (family, scenario, min(SEEDS_PER_JOB, n - first), first)
            for family, scenario, n in chunks
            for first in range(0, n, SEEDS_PER_JOB)
        ]
        parts: list[dict] = []
        if jobs:
            with single_threaded_workers(), ProcessPoolExecutor(max_workers=workers) as pool:
                parts = list(pool.map(run_chunk, *zip(*jobs, strict=True)))
        chunks = [
            merge(
                [p for p in parts if (p["family"], p["scenario"]) == (family, scenario)],
                family,
                scenario,
            )
            for family, scenario, _ in chunks
        ]
    for chunk in chunks:
        chunk["gate"] = gate_of(chunk)
    settings = {"null_seeds": null_seeds, "seeds": seeds}
    return build_report(chunks, settings, time.monotonic() - started)
