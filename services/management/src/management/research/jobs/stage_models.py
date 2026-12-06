"""The model of each role of each stage of a run, for the replication package.

A stage cannot see the other stages' runs, so the Platform tells the execution stage run which
models the run's stages used. Only provider and model id leave a stage snapshot; a key, a gateway
address or any other setting never does."""

from collections.abc import Iterable, Mapping
from typing import Any

from logos_contract import StageModelUse
from sqlalchemy import select

from management.research.models import ResearchRun, StageRun


def models_of(stage_key: str, models: Mapping[str, Any]) -> list[StageModelUse]:
    """One entry per role that names a model; every other field of the role is dropped."""
    return [
        StageModelUse(
            stage_key=stage_key,
            role=role,
            provider=str(use.get("provider") or ""),
            model=use["model"],
        )
        for role, use in sorted(models.items())
        if isinstance(use, Mapping) and use.get("model")
    ]


def from_snapshots(snapshots: Iterable[tuple[str, Mapping[str, Any]]]) -> list[StageModelUse]:
    """The entries of (stage key, stage run config snapshot) pairs, in the order given."""
    return [
        use for key, snap in snapshots for use in models_of(key, (snap or {}).get("models") or {})
    ]


async def stage_models(db, run: ResearchRun, *, current: tuple[str, Mapping[str, Any]]):
    """The models of the newest run of each other stage, then those of the stage now starting.

    ``current`` is the stage key and its model configs (objects with ``provider`` and ``model``)."""
    rows = await db.execute(
        select(StageRun.stage_key, StageRun.config_snapshot)
        .where(StageRun.research_run_id == run.id)
        .order_by(StageRun.iteration, StageRun.created_at)
    )
    newest: dict[str, Mapping[str, Any]] = {}
    for key, snapshot in rows.all():
        newest[key] = snapshot
    key, configs = current
    newest.pop(key, None)
    found = from_snapshots(newest.items())
    found += models_of(
        key, {role: {"provider": c.provider, "model": c.model} for role, c in configs.items()}
    )
    return found
