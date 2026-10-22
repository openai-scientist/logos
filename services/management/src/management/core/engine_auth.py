from fastapi import Request

from management.core.errors import APIError
from management.core.security import service_key_matches


def require_engine_service(engine_key: str, request: Request):
    """Engine-to-Platform calls carry that engine's own service key."""
    settings = request.app.state.settings.engines.get(engine_key)
    if not service_key_matches(
        settings.service_key.get_secret_value() if settings else None,
        request.headers.get("X-Service-Key"),
    ):
        raise APIError(401, "SERVICE_KEY_INVALID", "A valid service key is required")
