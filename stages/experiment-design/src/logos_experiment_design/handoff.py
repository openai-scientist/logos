"""The artifacts the stage publishes, built from the workspace.

Every builder reads the plan that ``plan.assemble`` builds, never a parsed text. The hand-off is
built even when contract items are open, and the run's gaps say what is missing. The primary
artifact is the statistical analysis plan; the Platform seals its exact bytes, and the experiment
index names them by their hash."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_contract.artifacts import ExperimentIndex, IndexedExperiment
from logos_contract.handoff import AnalysisPlan, Lock
from logos_engine.harness import Workspace

from logos_experiment_design import items, programs
from logos_experiment_design.plan import assemble
from logos_experiment_design.report.rehearsal import rehearsal
from logos_experiment_design.report.render import render_preregistration, render_sap
from logos_experiment_design.workspace import hypotheses_of


def build_exp_plan(ws: Workspace) -> str:
    return build_sap(ws)


def build_sap(ws: Workspace) -> str:
    return render_sap(assemble(ws), question=ws.get("research_question"))


def build_preregistration(ws: Workspace) -> str:
    return render_preregistration(assemble(ws), question=ws.get("research_question"))


def build_analysis_plan(ws: Workspace) -> AnalysisPlan:
    return assemble(ws)


def build_experiment_index(ws: Workspace) -> dict[str, Any] | None:
    """The programs of the plan, with the hash of ``exp_plan.md``; None while no hypothesis has a
    program."""
    experiments: list[IndexedExperiment] = [
        p for h in hypotheses_of(ws) if (p := programs.current(ws, h["id"])) is not None
    ]
    if not experiments:
        return None
    plan_bytes = build_exp_plan(ws).encode("utf-8")
    index = ExperimentIndex(
        plan_sha256=hashlib.sha256(plan_bytes).hexdigest(), experiments=experiments
    )
    return index.model_dump(mode="json", by_alias=True)


def build_lock(ws: Workspace) -> Lock | None:
    """The lock, only when the plan is locked and the lock still matches the plan."""
    stored = ws.get("lock")
    if stored is None or not items.check_lock(ws).ok:
        return None
    return Lock.model_validate(stored)


def build_rehearsal(ws: Workspace) -> dict[str, Any]:
    return rehearsal(assemble(ws))


def build_release_log(ws: Workspace) -> list[dict[str, Any]]:
    return list(assemble(ws).design_diagnosis["releases"])


def build_design_diagnosis(ws: Workspace) -> dict[str, Any]:
    return dict(assemble(ws).design_diagnosis)
