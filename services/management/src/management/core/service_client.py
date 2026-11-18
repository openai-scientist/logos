"""One HTTP client for the services the Platform calls with the shared service key."""

import asyncio
import re
import time
from uuid import uuid4

import httpx
from logos_contract import paths
from pydantic import BaseModel, ValidationError

from management.core.engine_settings import EngineSettings
from management.core.responses import request_id_context, traceparent_context
from management.core.telemetry import emit

# Path segments that carry ids are folded so the operation label stays low-cardinality.
_ID_SEGMENT = re.compile(r"^(\d+|[0-9a-fA-F-]{16,}|[A-Za-z0-9_-]{24,})$")


def operation_label(method: str, path: str) -> str:
    segments = path.split("?", 1)[0].strip("/").split("/")
    return f"{method.upper()} /" + "/".join(
        ":id" if _ID_SEGMENT.match(segment) else segment for segment in segments if segment
    )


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

    @property
    def target(self) -> str:
        """Telemetry service label, e.g. the engine key."""
        return self.label.lower()

    def _report(
        self, method: str, path: str, started: float, status: int | None, error: str | None
    ) -> None:
        emit(
            "engine.request.failed" if error else "engine.request.completed",
            request_id=request_id_context.get(),
            status_code=status,
            duration_ms=(time.perf_counter() - started) * 1000,
            attributes={
                "operation": operation_label(method, path),
                "target": self.target,
                "error_code": error,
            },
        )

    async def _request[M: BaseModel](self, method: str, path: str, model: type[M], **kwargs) -> M:
        headers = {
            paths.SERVICE_KEY_HEADER: self.settings.service_key.get_secret_value(),
            paths.REQUEST_ID_HEADER: request_id_context.get() or str(uuid4()),
            paths.TRACEPARENT_HEADER: traceparent_context.get()
            or f"00-{uuid4().hex}-{uuid4().hex[:16]}-01",
        }
        started = time.perf_counter()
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
        except (httpx.RequestError, TimeoutError) as exc:
            code = (
                "TIMEOUT"
                if isinstance(exc, (TimeoutError, httpx.TimeoutException))
                else "UNREACHABLE"
            )
            self._report(method, path, started, None, code)
            raise self._unavailable(f"{self.label} could not be reached") from None
        status = response.status_code
        if status >= 500:
            self._report(method, path, started, status, "UNAVAILABLE")
            error = self._unavailable(f"{self.label} is unavailable")
            error.status_code = status
            raise error
        if status >= 400:
            self._report(method, path, started, status, "REJECTED")
            raise self._rejected(response)
        try:
            result = model.model_validate(response.json())
        except (ValueError, ValidationError):
            self._report(method, path, started, status, "CONTRACT_MISMATCH")
            raise self._invalid() from None
        self._report(method, path, started, status, None)
        return result
