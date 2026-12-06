"""The artifacts the stage publishes, built from the workspace.

Every builder reads the plan that ``plan.assemble`` builds, never a parsed text. The hand-off is
built even when contract items are open, and the run's gaps say what is missing. The primary
artifact is the statistical analysis plan; the Platform seals its exact bytes, and the experiment
index names them by their hash."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_contract.artifacts import ExperimentIndex, IndexedExperiment
from logos_contract.erp import DESIGN, PROTOCOL, ErpSection, section_key
from logos_contract.handoff import AnalysisPlan, Lock
from logos_engine.erp import ledger_of
from logos_engine.harness import Workspace

from logos_experiment_design import items
from logos_experiment_design.plan import assemble, main_program
from logos_experiment_design.report.render import render_sap
from logos_experiment_design.workspace import hypotheses_of


def build_exp_plan(ws: Workspace) -> str:
    return render_sap(assemble(ws), ws.ctx.language)


def build_analysis_plan(ws: Workspace) -> AnalysisPlan:
    return assemble(ws)


def build_experiment_index(ws: Workspace) -> dict[str, Any] | None:
    """The programs of the plan, with the hash of ``exp_plan.md``; None while no hypothesis has a
    program."""
    experiments: list[IndexedExperiment] = [
        p for h in hypotheses_of(ws) if (p := main_program(ws, h["id"])) is not None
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
    lock = Lock.model_validate(stored)
    return lock.model_copy(update={"erp_sections": _sections(ws, lock)})


def _sections(ws: Workspace, lock: Lock) -> list[ErpSection]:
    """The sections of the result package this stage owns, as locked: the protocol (what is
    tested and how it is judged) and the design (how the study was shaped and diagnosed)."""
    plan = build_analysis_plan(ws)
    held = plan.model_dump(mode="json")
    inputs = ws.get("inputs") or {}
    sections = [
        *((ws.get("snapshot") or {}).get("erp_sections") or []),
        *((inputs.get("set") or {}).get("sections") or []),
    ]
    built_from = {
        **{section_key(s["key"]): s["sha256"] for s in sections},
        **ledger_of(plan.decisions),
    }
    protocol = {
        key: held.get(key)
        for key in (
            "row_mode", "hypotheses", "robustness", "set_aside", "not_studied", "premortem",
            "if_then", "open_gaps", "external_validation",
        )
        if held.get(key)
    }  # fmt: skip
    protocol["lock"] = lock.model_dump(mode="json", exclude={"erp_sections"})
    design = {
        key: held.get(key)
        for key in ("design", "threat_readings", "design_diagnosis", "family_structure")
        if held.get(key)
    }
    return [
        ErpSection.build(PROTOCOL, protocol, built_from),
        ErpSection.build(DESIGN, design, built_from),
    ]
