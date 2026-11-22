"""A copy of each research run in MLflow, as a lab notebook. The Platform database stays the source.

This is the only module that imports mlflow. With `mlflow_tracking_uri` empty it does nothing.
A failure here is logged and dropped: it never fails a request or a run.

Confirmatory and robustness numbers are sealed. `record_computation` writes their parameters and
metadata only; the metrics are written by `record_unseal`, which the envelope calls where it
records a valid unseal. Only a computation with split `exploration` gets its metrics at once.
"""

import asyncio
import logging
import math
import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from logos_contract import EXPERIMENT_DESIGN_EXP_PLAN
from sqlalchemy import event, select

from management.core.config import get_settings
from management.research.models import RunArtifact

logger = logging.getLogger("management.mlflow_mirror")

EXPLORATION = "exploration"
METRIC_KEYS = ("estimate", "ci_low", "ci_high")
PARAM_KEYS = ("estimand", "family", "version", "split_digest")
SECRET_FIELDS = ("api_key", "token", "secret", "lease")
SECRET_TEXT = re.compile(
    r"sk-[A-Za-z0-9_-]{8,}"
    r"|Bearer\s+\S+"
    # A lease is token_urlsafe(32): long, with both cases. A digest or an id is lower case.
    r"|(?<![A-Za-z0-9_-])(?=[A-Za-z0-9_-]*[A-Z])(?=[A-Za-z0-9_-]*[a-z])[A-Za-z0-9_-]{32,}"
)
REDACTED = "[REDACTED]"
STAGE_STATUS = {
    "ACCEPTED": "FINISHED",
    "COMPLETED": "FINISHED",
    "FAILED": "FAILED",
    "STOPPED": "KILLED",
    "SUPERSEDED": "KILLED",
}
RUN_STATUS = {"completed": "FINISHED", "failed": "FAILED", "stopped": "KILLED"}
_PENDING = "mlflow_mirror_pending"
_tasks: set[asyncio.Task] = set()


def redact(value: Any) -> Any:
    """The value without a key-like string, and without any field named like a secret."""
    if isinstance(value, str):
        return SECRET_TEXT.sub(REDACTED, value)
    if isinstance(value, Mapping):
        return {
            key: REDACTED if any(w in str(key).lower() for w in SECRET_FIELDS) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(item) for item in value]
    return value


def enabled() -> bool:
    return bool(get_settings().mlflow_tracking_uri)


# --- the client -------------------------------------------------------------------------------


def _client(uri: str):
    from mlflow import MlflowClient

    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _experiment(client, project_id: str) -> str:
    name = f"project/{project_id}"
    found = client.get_experiment_by_name(name)
    if found is not None:
        return found.experiment_id
    try:
        return client.create_experiment(name)
    except Exception:  # another worker made it first
        found = client.get_experiment_by_name(name)
        if found is None:
            raise
        return found.experiment_id


def _find(client, experiment_id: str, key: str) -> str | None:
    runs = client.search_runs([experiment_id], f"tags.`logos.key` = '{key}'", max_results=1)
    return runs[0].info.run_id if runs else None


def _run(client, experiment_id: str, key: str, name: str, run_id: str, kind: str, parent=None):
    """The MLflow run of a Platform object, made when it is not there yet."""
    found = _find(client, experiment_id, key)
    if found is not None:
        return found
    tags = {"logos.key": key, "logos.run_id": run_id, "logos.kind": kind}
    if parent:
        tags["mlflow.parentRunId"] = parent
    return client.create_run(experiment_id, run_name=name, tags=tags).info.run_id


def _params(client, mlflow_run: str, params: Mapping[str, Any]) -> None:
    """A parameter never changes in MLflow: one that is already set is left alone."""
    held = client.get_run(mlflow_run).data.params
    for key, value in redact(dict(params)).items():
        if value is None or str(key) in held:
            continue
        try:
            client.log_param(mlflow_run, str(key)[:250], str(value)[:6000])
        except Exception:
            logger.warning("mlflow param %s was not written", key, exc_info=True)


def _tags(client, mlflow_run: str, tags: Mapping[str, Any]) -> None:
    for key, value in redact(dict(tags)).items():
        client.set_tag(mlflow_run, key, str(value)[:5000])


def _metrics_of(result: Mapping[str, Any]) -> dict[str, float]:
    found: dict[str, float] = {}
    nests = [result, *(v for v in result.values() if isinstance(v, Mapping))]
    for nest in nests:
        for key in METRIC_KEYS:
            value = nest.get(key)
            if key not in found and isinstance(value, int | float) and math.isfinite(value):
                found[key] = float(value)
    return found


def _params_of(result: Mapping[str, Any]) -> dict[str, Any]:
    return {k: result[k] for k in PARAM_KEYS if isinstance(result.get(k), str | int)}


def _write_metrics(client, mlflow_run: str, result: Mapping[str, Any]) -> None:
    for key, value in _metrics_of(result).items():
        client.log_metric(mlflow_run, key, value)


# --- what the Platform reports ----------------------------------------------------------------


def record_run(
    uri: str, *, project_id: str, run_id: str, status: str | None = None, params=None, tokens=None
) -> None:
    """The research run: made when it starts, closed when it ends."""
    client = _client(uri)
    exp = _experiment(client, project_id)
    mlflow_run = _run(client, exp, f"run:{run_id}", f"run {run_id}", run_id, "research_run")
    _params(client, mlflow_run, params or {})
    if tokens is not None:
        client.log_metric(mlflow_run, "tokens_used", float(tokens))
    if status is not None:
        _tags(client, mlflow_run, {"logos.status": status})
        if status in RUN_STATUS:
            client.set_terminated(mlflow_run, RUN_STATUS[status])


def record_stage(
    uri: str,
    *,
    project_id: str,
    run_id: str,
    stage_run_id: str,
    stage_key: str,
    engine_key: str,
    iteration: int,
    status: str,
    tokens_used: int,
) -> None:
    """A stage run, nested under its research run; closed with its status and tokens."""
    client = _client(uri)
    exp = _experiment(client, project_id)
    parent = _run(client, exp, f"run:{run_id}", f"run {run_id}", run_id, "research_run")
    mlflow_run = _run(
        client, exp, f"stage:{stage_run_id}", f"stage {stage_key}", run_id, "stage_run", parent
    )
    _params(
        client,
        mlflow_run,
        {"stage_key": stage_key, "engine_key": engine_key, "iteration": iteration},
    )
    _tags(client, mlflow_run, {"logos.status": status, "logos.stage_run_id": stage_run_id})
    if status in STAGE_STATUS:
        client.log_metric(mlflow_run, "tokens_used", float(tokens_used))
        client.set_terminated(mlflow_run, STAGE_STATUS[status])


def record_computation(
    uri: str,
    *,
    project_id: str,
    run_id: str,
    entry_id: str,
    split: str,
    params: Mapping[str, Any],
    result: Mapping[str, Any],
    stage_run_id: str | None = None,
) -> None:
    """A computation, nested under its stage run. Its metrics are written now only when the split
    is exploration; any other split is sealed until `record_unseal`."""
    client = _client(uri)
    exp = _experiment(client, project_id)
    parent = _find(client, exp, f"stage:{stage_run_id}") if stage_run_id else None
    parent = parent or _run(client, exp, f"run:{run_id}", f"run {run_id}", run_id, "research_run")
    mlflow_run = _run(
        client, exp, f"comp:{run_id}:{entry_id}", f"comp {entry_id}", run_id, "computation", parent
    )
    _params(client, mlflow_run, {**_params_of(result), **params, "split": split})
    sealed = split != EXPLORATION
    _tags(
        client, mlflow_run, {"logos.split": split, "logos.unsealed": "false" if sealed else "true"}
    )
    if not sealed:
        _write_metrics(client, mlflow_run, result)
        client.set_terminated(mlflow_run, "FINISHED")


def record_unseal(
    uri: str, *, project_id: str, run_id: str, entries: list[Mapping[str, Any]]
) -> None:
    """After a valid unseal: the metrics of the sealed computations, written late.

    Each entry is a mapping with `entry_id`, `kind` and `result`."""
    client = _client(uri)
    exp = _experiment(client, project_id)
    for entry in entries:
        key = f"comp:{run_id}:{entry['entry_id']}"
        mlflow_run = _find(client, exp, key)
        if mlflow_run is None:
            record_computation(
                uri,
                project_id=project_id,
                run_id=run_id,
                entry_id=entry["entry_id"],
                split=entry["kind"],
                params={},
                result={},
            )
            mlflow_run = _find(client, exp, key)
        if client.get_run(mlflow_run).data.tags.get("logos.unsealed") == "true":
            continue
        _write_metrics(client, mlflow_run, entry["result"])
        _tags(client, mlflow_run, {"logos.unsealed": "true"})
        client.set_terminated(mlflow_run, "FINISHED")


def record_artifact(
    uri: str, *, project_id: str, run_id: str, stage_run_id: str, name: str, body: bytes
) -> None:
    client = _client(uri)
    exp = _experiment(client, project_id)
    mlflow_run = _find(client, exp, f"stage:{stage_run_id}")
    if mlflow_run is not None:
        client.log_text(mlflow_run, redact(body.decode("utf-8", errors="replace")), name)


# --- calls from the Platform: after the commit, in the background -----------------------------


def _forget(task: asyncio.Task) -> None:
    _tasks.discard(task)


async def _guarded(job: Callable[[], Awaitable[None]]) -> None:
    try:
        await job()
    except Exception:
        logger.warning("the mlflow mirror failed", exc_info=True)


def _start(job: Callable[[], Awaitable[None]]) -> None:
    try:
        task = asyncio.get_running_loop().create_task(_guarded(job))
    except RuntimeError:
        logger.warning("the mlflow mirror had no event loop")
        return
    _tasks.add(task)
    task.add_done_callback(_forget)


def _on_commit(session) -> None:
    for job in session.info.pop(_PENDING, []):
        _start(job)


def _on_rollback(session) -> None:
    session.info.pop(_PENDING, None)


def after_commit(db, job: Callable[[], Awaitable[None]]) -> None:
    """Run the job in the background once `db` commits; a rollback drops it."""
    try:
        session = db.sync_session
        if _PENDING not in session.info:
            if not event.contains(session, "after_commit", _on_commit):
                event.listen(session, "after_commit", _on_commit)
                event.listen(session, "after_rollback", _on_rollback)
            session.info[_PENDING] = []
        session.info[_PENDING].append(job)
    except Exception:
        logger.warning("the mlflow mirror could not queue a call", exc_info=True)


def _later(db, fn: Callable[..., None], **kwargs: Any) -> None:
    uri = get_settings().mlflow_tracking_uri
    if not uri:
        return

    async def job() -> None:
        await asyncio.to_thread(fn, uri, **kwargs)

    after_commit(db, job)


def run_changed(db, run) -> None:
    _later(
        db,
        record_run,
        project_id=str(run.project_id),
        run_id=str(run.id),
        status=run.status,
        tokens=run.tokens_used,
        params={
            "pipeline": run.pipeline_key,
            "interaction_mode": str(run.interaction_mode),
            "budget": run.token_budget,
        },
    )


def stage_changed(db, run, stage) -> None:
    _later(
        db,
        record_stage,
        project_id=str(run.project_id),
        run_id=str(run.id),
        stage_run_id=str(stage.id),
        stage_key=stage.stage_key,
        engine_key=stage.engine_key,
        iteration=stage.iteration,
        status=stage.status,
        tokens_used=stage.tokens_used or 0,
    )


def computation_posted(db, run, row, *, stage_run_id=None) -> None:
    _later(
        db,
        record_computation,
        project_id=str(run.project_id),
        run_id=str(run.id),
        entry_id=row.entry_id,
        split=row.kind,
        params={"lock_id": row.lock_id, "spec_hash": row.spec_hash},
        result=row.result,
        stage_run_id=str(stage_run_id) if stage_run_id else None,
    )


def unsealed(db, run, rows) -> None:
    _later(
        db,
        record_unseal,
        project_id=str(run.project_id),
        run_id=str(run.id),
        entries=[{"entry_id": r.entry_id, "kind": r.kind, "result": r.result} for r in rows],
    )


async def _plan_of(db, stage) -> RunArtifact | None:
    return await db.scalar(
        select(RunArtifact)
        .where(
            RunArtifact.stage_run_id == stage.id,
            RunArtifact.schema_id == EXPERIMENT_DESIGN_EXP_PLAN,
        )
        .order_by(RunArtifact.version.desc())
        .limit(1)
    )


async def stage_finished(db, run, stage) -> None:
    """The plan of an experiment design stage, read from the Platform's file store."""
    uri = get_settings().mlflow_tracking_uri
    if not uri or stage.status not in {"COMPLETED", "ACCEPTED"}:
        return
    try:
        plan = await _plan_of(db, stage)
    except Exception:
        logger.warning("the mlflow mirror could not read the plan", exc_info=True)
        return
    if plan is None:
        return
    key, project_id, run_id, stage_run_id = plan.storage_key, run.project_id, run.id, stage.id

    async def job() -> None:
        from management.infra.file_store import build_file_store

        store = build_file_store(get_settings())
        body = b"".join([chunk async for chunk in store.open(key)])
        await asyncio.to_thread(
            record_artifact,
            uri,
            project_id=str(project_id),
            run_id=str(run_id),
            stage_run_id=str(stage_run_id),
            name="exp_plan.json",
            body=body,
        )

    after_commit(db, job)
