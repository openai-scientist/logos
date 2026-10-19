"""One HTTP client for the services the Platform calls with the shared service key."""

import asyncio
from uuid import uuid4

import httpx
from logos_contract import paths
from pydantic import BaseModel, ValidationError

from management.core.engine_settings import EngineSettings
from management.core.responses import request_id_context, traceparent_context


class ServiceClient:
    """Sends one signed request and returns the validated response model.

    A subclass names the service and builds its own errors from three hooks.
    """

    #: Used in error messages, e.g. "Engine" or "PI".
    label = "Service"

    def __init__(
        self, settings: EngineSettings, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        self.settings = settings
        self.transport = transport

    def _unavailable(self, message: str) -> Exception:
        raise NotImplementedError

    def _rejected(self, response: httpx.Response) -> Exception:
        raise NotImplementedError

    def _invalid(self) -> Exception:
        raise NotImplementedError

    async def _request[M: BaseModel](self, method: str, path: str, model: type[M], **kwargs) -> M:
        headers = {
            paths.SERVICE_KEY_HEADER: self.settings.service_key.get_secret_value(),
            paths.REQUEST_ID_HEADER: request_id_context.get() or str(uuid4()),
            paths.TRACEPARENT_HEADER: traceparent_context.get()
            or f"00-{uuid4().hex}-{uuid4().hex[:16]}-01",
        }
        try:
            async with (
                asyncio.timeout(self.settings.timeout_seconds),
                httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.settings.timeout_seconds,
                    headers=headers,
                ) as client,
            ):
                response = await client.request(
                    method, self.settings.base_url.rstrip("/") + path, **kwargs
                )
        except (httpx.RequestError, TimeoutError):
            raise self._unavailable(f"{self.label} could not be reached") from None
        if response.status_code >= 500:
            raise self._unavailable(f"{self.label} is unavailable")
        if response.status_code >= 400:
            raise self._rejected(response)
        try:
            return model.model_validate(response.json())
        except (ValueError, ValidationError):
            raise self._invalid() from None
