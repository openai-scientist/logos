"""Run an EngineSpec to its end through the real HTTP app and a FakePlatform."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

import httpx
from logos_contract import CONTRACT_VERSION
from logos_contract.paths import (
    ENGINE_RUN,
    ENGINE_RUN_CANCEL,
    ENGINE_RUN_EVENTS,
    ENGINE_RUN_GATE,
    ENGINE_RUN_PAUSE,
    ENGINE_RUN_RESUME,
    ENGINE_RUNS,
    SERVICE_KEY_HEADER,
)
from pydantic import SecretStr

from ..context import ClientFactory
from ..runtime.app import create_app
from ..runtime.manager import RunManager
from ..runtime.settings import Settings
from ..spec import EngineSpec
from .backoff import Backoff
from .fake_llm import FakeLLMFactory
from .fake_platform import FakePlatform

SERVICE_KEY = "engine-service-key"
MODEL_KEY = "sk-model-secret-123"


async def _no_sleep(_: float) -> None:
    await asyncio.sleep(0)


def keys() -> dict[str, Any]:
    """The `models` and `integrations` of a create or resume request, with keys."""
    return {
        "models": {
            "stage": {"provider": "openai_compatible", "model": "m-stage", "api_key": MODEL_KEY},
            "review": {"provider": "openai_compatible", "model": "m-review", "api_key": MODEL_KEY},
        },
        "integrations": {"typesafe": "ts-secret-456"},
    }


class EngineHarness:
    def __init__(
        self,
        spec: EngineSpec,
        runs_root: Path,
        *,
        client_factory: ClientFactory | None = None,
        token_cap: int | None = None,
        settings: dict[str, Any] | None = None,
        delivery_attempts: int = 4,
    ):
        self.spec = spec
        self.runs_root = runs_root
        self.factory = client_factory or FakeLLMFactory()
        self.delivery_attempts = delivery_attempts
        values = dict(settings or {})
        if token_cap is not None:
            values["stage_max_tokens"] = token_cap
        self.platform = FakePlatform(SERVICE_KEY, settings=values)
        self.client: httpx.AsyncClient
        self.manager: RunManager
        self._stack: AsyncExitStack | None = None

    @property
    def headers(self) -> dict[str, str]:
        return {SERVICE_KEY_HEADER: SERVICE_KEY}

    async def start(self) -> EngineHarness:
        settings = Settings(
            service_key=SecretStr(SERVICE_KEY),
            runs_root=self.runs_root,
        )
        self.manager = RunManager(
            self.spec,
            self.factory,
            settings,
            transport=self.platform.transport,
            sleep=_no_sleep,
            delivery_attempts=self.delivery_attempts,
            settle_seconds=0.05,
        )
        app = create_app(self.spec, self.factory, settings, manager=self.manager)
        self._stack = AsyncExitStack()
        await self._stack.enter_async_context(app.router.lifespan_context(app))
        self.client = await self._stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://engine.test")
        )
        return self

    async def stop(self) -> None:
        if self._stack is not None:
            await self._stack.aclose()
            self._stack = None

    async def restart(self, *, killed: bool = False) -> EngineHarness:
        """Stop the process without touching any run, then start a new one on the same disk.
        ``killed``: the process dies without a clean shutdown (for example out of memory)."""
        await self.stop()
        if killed:
            for path in self.runs_root.glob("*/run.json"):
                record = json.loads(path.read_text(encoding="utf-8"))
                record.pop("clean_stop", None)
                path.write_text(json.dumps(record), encoding="utf-8")
        return await self.start()

    async def __aenter__(self) -> EngineHarness:
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    # -- calls --------------------------------------------------------------------------

    def create_body(
        self, mode: str = "auto", stage_run_id: str = "sr-1", **overrides: Any
    ) -> dict[str, Any]:
        body = {
            "contract_version": CONTRACT_VERSION,
            "platform_run_id": "pr-1",
            "stage_run_id": stage_run_id,
            "stage_key": self.spec.engine_key,
            "interaction_mode": mode,
            "token_budget": 4_000_000,
            "callback_url": self.platform.callback_url,
            "settings": dict(self.platform.settings),
            **keys(),
        }
        return {**body, **overrides}

    async def create(self, mode: str = "auto", **kwargs: Any) -> str:
        response = await self.client.post(
            ENGINE_RUNS, json=self.create_body(mode, **kwargs), headers=self.headers
        )
        assert response.status_code in (200, 201), response.text
        return response.json()["engine_run_id"]

    async def state(self, run_id: str) -> dict[str, Any]:
        response = await self.client.get(
            ENGINE_RUN.format(engine_run_id=run_id), headers=self.headers
        )
        assert response.status_code == 200, response.text
        return response.json()

    async def events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        response = await self.client.get(
            ENGINE_RUN_EVENTS.format(engine_run_id=run_id),
            params={"after": after},
            headers=self.headers,
        )
        return response.json()["events"]

    async def post(self, template: str, run_id: str, json: Any = None, **path: str):
        return await self.client.post(
            template.format(engine_run_id=run_id, **path), json=json, headers=self.headers
        )

    async def answer(self, run_id: str, gate_id: str, **body: Any):
        body = {"actor": "user", "action": "approve", **body}
        return await self.post(ENGINE_RUN_GATE, run_id, body, gate_id=gate_id)

    async def pause(self, run_id: str):
        return await self.post(ENGINE_RUN_PAUSE, run_id)

    async def resume(self, run_id: str, json: Any = None):
        return await self.post(ENGINE_RUN_RESUME, run_id, json)

    async def cancel(self, run_id: str):
        return await self.post(ENGINE_RUN_CANCEL, run_id)

    async def wait_phase(self, run_id: str, phase: str, timeout: float = 5.0) -> dict[str, Any]:
        pause = Backoff()
        async with asyncio.timeout(timeout):
            while True:
                state = await self.state(run_id)
                if state["phase"] == phase:
                    return state
                await pause()

    async def wait_delivered(self, run_id: str) -> None:
        """Until the Platform holds every event the engine has."""
        await self.manager.outbox.wait_idle()
        pause = Backoff()
        async with asyncio.timeout(5):
            while (self.platform.events[-1].source_seq if self.platform.events else 0) < (
                await self.state(run_id)
            )["last_source_seq"]:
                await pause()
