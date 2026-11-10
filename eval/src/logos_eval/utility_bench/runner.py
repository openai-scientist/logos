"""Run one case through both arms. It lives outside ``__main__`` so that a worker process can
import it."""

from __future__ import annotations

from typing import Any

from logos_eval.utility_bench import arms, cases, protocol, scoring, snapshot


def _arm(case: cases.Case, design: arms.Design, snap: dict[str, Any] | None) -> dict[str, Any]:
    conclusion = arms.conclude(case, design)
    return {
        "conclusion": scoring.conclusion_metrics(case, design, conclusion),
        "design": scoring.design_metrics(case, design, conclusion),
        "hypotheses": scoring.hypothesis_metrics(case, arms.flag_candidates(case, snap), design),
    }


def run_case(job: tuple[str, int]) -> dict[str, Any]:
    """Both arms on one case: the record of what each did and how it scored."""
    scenario, seed = job
    case = cases.build(scenario, seed)
    snap = snapshot.snapshot_of(case)
    chosen = arms.dataset_design(case, snap)
    return {
        "case_id": case.case_id,
        "scenario": scenario,
        "seed": seed,
        "effect": case.truth.effect,
        "answerable": case.truth.answerable,
        "reported": sorted({f["check_id"] for f in snap.get("findings") or []}),
        "actions": list(chosen.actions),
        "arms": {
            "naive": _arm(case, arms.naive_design(case), None),
            "dataset": _arm(case, chosen, snap),
        },
    }


def jobs(seeds: int | None, only: list[str] | None) -> list[tuple[str, int]]:
    design = protocol.PROTOCOL["design"]
    out = []
    for scenario in cases.SCENARIOS:
        if only and scenario not in only:
            continue
        count = seeds or (
            design["seeds_clean"] if scenario == "clean" else design["seeds_per_scenario"]
        )
        out += [(scenario, seed) for seed in range(count)]
    return out
