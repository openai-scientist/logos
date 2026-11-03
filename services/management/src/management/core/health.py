import asyncio
import shutil
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Request
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok

router = APIRouter(tags=["health"])


def _probe_local_store(root: Path) -> None:
    """Write a small file in the store and remove it: a read-only or full volume raises."""
    root.mkdir(parents=True, exist_ok=True)
    probe = root / f".readiness-{uuid4().hex}"
    try:
        probe.write_bytes(b"ok")
    finally:
        probe.unlink(missing_ok=True)


def _free_bytes(path: Path) -> int:
    """Free space of the disk that holds ``path``, or of its nearest existing parent."""
    while not path.exists() and path != path.parent:
        path = path.parent
    return shutil.disk_usage(path).free


class HealthStatus(BaseModel):
    status: Literal["ok", "ready"]


@router.get("/health/live", response_model=ApiResponse[HealthStatus], summary="Liveness probe")
async def liveness() -> ApiResponse[HealthStatus]:
    return ok(HealthStatus(status="ok"))


@router.get(
    "/health/ready",
    response_model=ApiResponse[HealthStatus],
    summary="Readiness probe",
    responses={
        503: {
            "model": ErrorResponse,
            "description": "The database, the local store or the disk is not ready",
        }
    },
)
async def readiness(request: Request) -> ApiResponse[HealthStatus]:
    try:
        async with request.app.state.engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise APIError(503, "DATABASE_UNAVAILABLE", "Database is not ready") from exc
    settings = request.app.state.settings
    root = Path(settings.storage_local_root)
    # The probe writes to the local store only. An R2 store is not called on every probe: that
    # call is slow and billed, so with R2 only the disk check runs.
    if settings.storage_backend == "local":
        try:
            await asyncio.to_thread(_probe_local_store, root)
        except OSError as exc:
            raise APIError(
                503,
                "STORAGE_NOT_WRITABLE",
                "File storage is not writable. Check the storage volume.",
            ) from exc
    try:
        free = await asyncio.to_thread(_free_bytes, root)
    except OSError as exc:
        raise APIError(503, "DISK_UNREADABLE", "Free disk space cannot be read.") from exc
    if free < settings.readiness_min_free_bytes:
        raise APIError(503, "DISK_LOW", "The disk is almost full. Free space on the host.")
    return ok(HealthStatus(status="ready"))
