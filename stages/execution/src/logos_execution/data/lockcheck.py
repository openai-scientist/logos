"""The lock check: whether the plan in hand is the plan that was locked, on the data that was
planned for. Each problem is one plain sentence that names the two values that differ."""

from __future__ import annotations

import hashlib

import numpy as np
from logos_analysis.program import program_sha256
from logos_contract import AnalysisPlan, DatasetSnapshot, Lock
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import content_hash
from logos_tables.split import mask_digest

from logos_execution.data.tables import primary_source


def _sha(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def program_hash(plan: AnalysisPlan) -> str:
    """The digest of every program of the plan, the hypotheses' and the robustness forks'."""
    found: list[str] = []
    for hypothesis in plan.hypotheses:
        found.append(program_sha256(IndexedExperiment.model_validate(hypothesis["program"])))
        for fork in (plan.robustness.get(hypothesis["id"]) or {}).get("forks") or []:
            found.append(program_sha256(IndexedExperiment.model_validate(fork["program"])))
    return _sha(sorted(found))


def golden_hash(plan: AnalysisPlan) -> str:
    """The digest of the golden outputs of the plan, in hypothesis order."""
    diagnosed = plan.design_diagnosis.get("hypotheses") or {}
    return _sha(
        [diagnosed[h["id"]]["golden"]["sha256"] for h in plan.hypotheses if h["id"] in diagnosed]
    )


def problems(
    plan: AnalysisPlan,
    lock: Lock,
    snapshot: DatasetSnapshot,
    file_sha256: str,
    labels: np.ndarray,
) -> list[str]:
    """What differs between the lock and what the run holds; an empty list is green."""
    found: list[str] = []
    plan_hash = content_hash(plan)
    if plan_hash != lock.spec_hash:
        found.append(
            f"The plan hashes to {plan_hash} but the lock records spec hash {lock.spec_hash}."
        )
    pinned = lock.pinned.get(plan.id)
    if pinned != lock.spec_hash:
        found.append(f"The lock pins the plan at {pinned} but records spec hash {lock.spec_hash}.")
    snapshot_pinned = plan.pinned.get(snapshot.id)
    snapshot_hash = content_hash(snapshot)
    if snapshot_pinned != snapshot_hash:
        found.append(
            f"The plan was made on snapshot {snapshot_pinned} but the snapshot in hand hashes "
            f"to {snapshot_hash}."
        )
    if lock.snapshot_version != snapshot.version:
        found.append(
            f"The lock records snapshot version {lock.snapshot_version} but the snapshot in "
            f"hand is version {snapshot.version}."
        )
    programs = program_hash(plan)
    if programs != lock.program_hash:
        found.append(
            f"The programs of the plan hash to {programs} but the lock records {lock.program_hash}."
        )
    goldens = golden_hash(plan)
    if goldens != lock.golden_outputs_hash:
        found.append(
            f"The golden outputs of the plan hash to {goldens} but the lock records "
            f"{lock.golden_outputs_hash}."
        )
    recorded = primary_source(snapshot)["sha256"]
    if file_sha256 != recorded:
        found.append(
            f"The primary file has sha256 {file_sha256} but the snapshot records {recorded}."
        )
    digest = mask_digest(labels)
    if digest != lock.split_digest:
        found.append(
            f"The split of the file has digest {digest} but the lock records {lock.split_digest}."
        )
    return found
