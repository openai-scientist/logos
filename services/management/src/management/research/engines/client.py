import time

import httpx
from logos_contract import (
    Capabilities,
    EventPage,
    GateAnswer,
    RunCreateRequest,
    RunCreateResponse,
    RunFinishRequest,
    RunResumeRequest,
    RunState,
    is_compatible,
    paths,
)
from pydantic import BaseModel, ConfigDict

from management.core.engine_settings import EngineSettings
from management.core.service_client import ServiceClient


class EngineError(Exception):
    pass


class EngineUnavailable(EngineError):
    pass


class EngineRejected(EngineError):
    def __init__(self, status_code: int, code: str, detail: str | None = None):
        super().__init__(f"Engine rejected request ({code})")
        self.status_code = status_code
        self.code = code
        # The engine's own reason, e.g. "token_allowance_exhausted"; bounded for the client.
        self.detail = detail


class EngineContractMismatch(EngineError):
    pass


class ToolAnswer(BaseModel):
    """What an engine's tool answers: its own JSON, kept as it came."""

    model_config = ConfigDict(extra="allow")


class EngineClient(ServiceClient):
    label = "Engine"

    def __init__(
        self,
        engine_key: str,
        settings: EngineSettings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(settings, transport=transport)
        self.engine_key = engine_key
        self._capabilities: Capabilities | None = None
        self._capabilities_at = 0.0

    @property
    def target(self) -> str:
        return self.engine_key

    def _unavailable(self, message):
        return EngineUnavailable(message)

    def _rejected(self, response):
        code, detail = "ENGINE_REJECTED", None
        try:
            body = response.json()
            if isinstance(body, dict):
                code = body.get("code", code)
                message = body.get("message")
                detail = message[:300] if isinstance(message, str) and message else None
        except ValueError:
            pass
        return EngineRejected(response.status_code, code, detail)

    def _invalid(self):
        return EngineContractMismatch("Engine returned an invalid contract response")

    async def capabilities(self) -> Capabilities:
        if self._capabilities is None or time.monotonic() - self._capabilities_at >= 60:
            caps = await self._request("GET", paths.ENGINE_CAPABILITIES, Capabilities)
            if not is_compatible(caps.contract_version) or caps.engine_key != self.engine_key:
                raise EngineContractMismatch("Engine contract major version or key does not match")
            self._capabilities = caps
            self._capabilities_at = time.monotonic()
        return self._capabilities

    async def create_run(self, req: RunCreateRequest) -> RunCreateResponse:
        return await self._request("POST", paths.ENGINE_RUNS, RunCreateResponse, json=req.to_wire())

    async def get_run(self, engine_run_id: str) -> RunState:
        return await self._request(
            "GET", paths.ENGINE_RUN.format(engine_run_id=engine_run_id), RunState
        )

    async def events(self, engine_run_id: str, after: int = 0, limit: int = 500) -> EventPage:
        return await self._request(
            "GET",
            paths.ENGINE_RUN_EVENTS.format(engine_run_id=engine_run_id),
            EventPage,
            params={"after": after, "limit": limit},
        )

    async def answer_gate(self, engine_run_id: str, gate_id: str, answer: GateAnswer) -> RunState:
        return await self._request(
            "POST",
            paths.ENGINE_RUN_GATE.format(engine_run_id=engine_run_id, gate_id=gate_id),
            RunState,
            json=answer.model_dump(mode="json", by_alias=True),
        )

    async def pause(self, engine_run_id: str) -> RunState:
        return await self._request(
            "POST", paths.ENGINE_RUN_PAUSE.format(engine_run_id=engine_run_id), RunState
        )

    async def resume(self, engine_run_id: str, req: RunResumeRequest | None = None) -> RunState:
        return await self._request(
            "POST",
            paths.ENGINE_RUN_RESUME.format(engine_run_id=engine_run_id),
            RunState,
            json=req.to_wire() if req is not None else None,
        )

    async def delete_run(self, engine_run_id: str) -> RunState:
        """Delete the run and its stored files. A live run is cancelled first."""
        return await self._request(
            "DELETE", paths.ENGINE_RUN.format(engine_run_id=engine_run_id), RunState
        )

    async def finish(self, engine_run_id: str, gap: str) -> RunState:
        """Ask the stage to end on the best output it has; the engine records `gap`. Repeating
        the call is safe."""
        return await self._request(
            "POST",
            paths.ENGINE_RUN_FINISH.format(engine_run_id=engine_run_id),
            RunState,
            json=RunFinishRequest(gap=gap).model_dump(mode="json"),
        )

    async def cancel(self, engine_run_id: str) -> RunState:
        return await self._request(
            "POST", paths.ENGINE_RUN_CANCEL.format(engine_run_id=engine_run_id), RunState
        )

    async def tool(self, engine_run_id: str, name: str, body: dict) -> dict:
        answer = await self._request(
            "POST",
            paths.ENGINE_RUN_TOOL.format(engine_run_id=engine_run_id, name=name),
            ToolAnswer,
            json=body,
        )
        return answer.model_dump()
