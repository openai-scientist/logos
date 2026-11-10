from fastapi import APIRouter, Depends, Request

from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_principal
from management.research.features import system_features
from management.research.schemas.system import SystemFeatures

router = APIRouter(prefix="/system", tags=["system"])


@router.get("/features", response_model=ApiResponse[SystemFeatures])
async def get_system_features(
    request: Request, principal: Principal = Depends(require_active_principal)
) -> ApiResponse[SystemFeatures]:
    return ok(await system_features(request.app.state))
