from fastapi import APIRouter, Depends, Request

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf
from management.db.session import get_db
from management.research.platform_settings import (
    PlatformSettings,
    load_platform_settings,
    save_platform_settings,
)

router = APIRouter(prefix="/admin", tags=["settings"])


@router.get("/settings")
async def get_platform_settings(
    principal: Principal = Depends(require_platform_admin), db=Depends(get_db, scope="function")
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
    db=Depends(get_db, scope="function"),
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
