from typing import Any

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf
from management.db.session import get_db
from management.research.models import EngineSettingsRow
from management.research.orchestrator import engine_capabilities
from management.research.platform_settings import (
    PlatformSettings,
    drop_stale_overrides,
    effective_engine_settings,
    engine_overrides,
    load_platform_settings,
    save_platform_settings,
    schema_defaults,
    validate_overrides,
)

router = APIRouter(prefix="/admin", tags=["settings"])


class EngineSettingsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    overrides: dict[str, Any] = Field(default_factory=dict)


async def _engine_view(db, engine_key: str, schema: dict[str, Any]):
    return {
        "engine_key": engine_key,
        "schema": schema,
        "defaults": schema_defaults(schema),
        "overrides": drop_stale_overrides(
            engine_key, await engine_overrides(db, engine_key), schema
        ),
        "effective": await effective_engine_settings(db, engine_key, schema),
    }


async def _schema(request: Request, engine_key: str) -> dict[str, Any]:
    if engine_key not in request.app.state.engines.clients:
        raise APIError(404, "ENGINE_NOT_FOUND", "No such engine")
    return (await engine_capabilities(request.app.state, engine_key)).settings_schema


@router.get("/engines/{engine_key}/settings")
async def get_engine_settings(
    engine_key: str,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    schema = await _schema(request, engine_key)
    return ok(await _engine_view(db, engine_key, schema))


@router.put("/engines/{engine_key}/settings", dependencies=[Depends(require_active_csrf)])
async def put_engine_settings(
    engine_key: str,
    body: EngineSettingsIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    schema = await _schema(request, engine_key)
    validate_overrides(schema, body.overrides)
    row = await db.get(EngineSettingsRow, engine_key, with_for_update=True)
    if row is None:
        row = EngineSettingsRow(engine_key=engine_key)
        db.add(row)
    row.values, row.updated_by_user_id = body.overrides, principal.user.id
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="engine_settings.updated",
        resource_type="engine_settings",
        resource_id=engine_key,
        request_id=getattr(request.state, "request_id", None),
        details={"keys": sorted(body.overrides)},
    )
    await db.flush()
    return ok(await _engine_view(db, engine_key, schema))


@router.delete("/engines/{engine_key}/settings", dependencies=[Depends(require_active_csrf)])
async def reset_engine_settings(
    engine_key: str,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    schema = await _schema(request, engine_key)
    row = await db.get(EngineSettingsRow, engine_key, with_for_update=True)
    if row is not None:
        await db.delete(row)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="engine_settings.reset",
        resource_type="engine_settings",
        resource_id=engine_key,
        request_id=getattr(request.state, "request_id", None),
    )
    await db.flush()
    return ok(await _engine_view(db, engine_key, schema))


@router.get("/settings")
async def get_platform_settings(
    principal: Principal = Depends(require_platform_admin), db=Depends(get_db)
):
    return ok((await load_platform_settings(db)).model_dump(mode="json"))


@router.get("/settings/schema")
async def get_platform_settings_schema(principal: Principal = Depends(require_platform_admin)):
    return ok(
        {
            "schema": PlatformSettings.model_json_schema(),
            "defaults": PlatformSettings().model_dump(mode="json"),
        }
    )


@router.put("/settings", dependencies=[Depends(require_active_csrf)])
async def put_platform_settings(
    body: PlatformSettings,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    await save_platform_settings(db, body, principal.user.id)
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="platform_settings.updated",
        resource_type="platform_settings",
        resource_id="platform",
        request_id=getattr(request.state, "request_id", None),
    )
    await db.flush()
    return ok(body.model_dump(mode="json"))
