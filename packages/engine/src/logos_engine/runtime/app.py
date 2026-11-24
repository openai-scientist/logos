"""The engine HTTP app: the engine routes of the contract, nothing else (an engine's tools are
reached through the contract's one tool route)."""

from __future__ import annotations

import hmac
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from logos_contract import (
    CONTRACT_VERSION,
    Capabilities,
    EventPage,
    GateAnswer,
    Health,
    OutputDecl,
    RunCreateRequest,
    RunCreateResponse,
    RunFinishRequest,
    RunResumeRequest,
    RunState,
    StepInfo,
)
from logos_contract.paths import (
    ENGINE_RUN,
    ENGINE_RUN_CANCEL,
    ENGINE_RUN_EVENTS,
    ENGINE_RUN_FINISH,
    ENGINE_RUN_GATE,
    ENGINE_RUN_PAUSE,
    ENGINE_RUN_RESUME,
    ENGINE_RUN_TOOL,
    ENGINE_RUNS,
    SERVICE_KEY_HEADER,
)

from ..context import ClientFactory
from ..redact import install_log_scrubbing
from ..spec import EngineSpec
from .manager import ApiError, RunManager
from .settings import Settings

logger = logging.getLogger("logos_engine.app")
SERVICE_KEY_INVALID = "SERVICE_KEY_INVALID"
VALIDATION_ERROR = "VALIDATION_ERROR"


def capabilities_of(spec: EngineSpec) -> Capabilities:
    """What the engine declares."""
    return Capabilities(
        engine_key=spec.engine_key,
        engine_version=spec.version,
        contract_version=CONTRACT_VERSION,
        stage_keys=spec.stage_keys,
        input_schemas=list(spec.input_schemas),
        required_input_schemas=list(spec.required_input_schemas),
        reads_from_previous=list(spec.reads_from_previous),
        output_schemas=[
            OutputDecl(schema=schema, primary=name == spec.primary_artifact)
            for name, schema in spec.output_schemas.items()
        ],
        steps=[
            StepInfo(step_key=s.key, label=s.label, order=i) for i, s in enumerate(spec.steps, 1)
        ],
        activity_types=list(spec.activity_types),
        integrations=list(spec.integrations),
        optional_integrations=list(spec.optional_integrations),
        auto_revision=spec.auto_revision,
        feedback_schemas=list(spec.feedback_schemas),
        reuses_prior_run=spec.reuses_prior_run,
        revises=spec.revise_entry is not None,
        profiles=list(spec.profiles),
        settings_schema=spec.settings_cls.model_json_schema(),
    )


def _error(status: int, code: str, message: str, **extra) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message, **extra})


def create_app(
    spec: EngineSpec,
    client_factory: ClientFactory,
    settings: Settings,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    manager: RunManager | None = None,
) -> FastAPI:
    """``transport`` is for tests: it carries the calls from the engine to the Platform."""
    install_log_scrubbing()
    runs = manager or RunManager(spec, client_factory, settings, transport=transport)
    expected = settings.service_key.get_secret_value().encode("utf-8")
    capabilities = capabilities_of(spec)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        await runs.startup()
        try:
            yield
        finally:
            await runs.shutdown()

    app = FastAPI(
        title=f"{spec.engine_key} engine",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    def key_valid(provided: str | None) -> bool:
        return provided is not None and hmac.compare_digest(provided.encode("utf-8"), expected)

    def require_key(x_service_key: str | None = Header(default=None, alias=SERVICE_KEY_HEADER)):
        if not key_valid(x_service_key):
            raise ApiError(401, SERVICE_KEY_INVALID, "invalid or missing service key")

    @app.exception_handler(ApiError)
    async def api_error(request: Request, exc: ApiError):
        return _error(exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        # Never echo the input: it can hold API keys. Only where and why it failed.
        details = [
            {"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()
        ]
        return _error(422, VALIDATION_ERROR, "request validation failed", details=details)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        logger.error("unhandled error on %s: %s", request.url.path, type(exc).__name__)
        return _error(500, "INTERNAL_ERROR", "internal error")

    @app.get("/health", response_model=Health, response_model_exclude_none=True)
    def health(x_service_key: str | None = Header(default=None, alias=SERVICE_KEY_HEADER)):
        return Health(
            status="ok",
            engine_version=spec.version,
            contract_version=CONTRACT_VERSION,
            active_runs=runs.active_runs(),
            checks={"config": True} if key_valid(x_service_key) else None,
        )

    @app.get("/capabilities", response_model=Capabilities)
    def get_capabilities(_: None = Depends(require_key)):
        return capabilities

    @app.post(ENGINE_RUNS, response_model=RunCreateResponse, status_code=201)
    async def create_run(request: RunCreateRequest, _: None = Depends(require_key)):
        created = await runs.create(request)
        if not created.created:
            return JSONResponse(status_code=200, content=created.model_dump(mode="json"))
        return created

    @app.get(ENGINE_RUN, response_model=RunState)
    def get_run(engine_run_id: str, _: None = Depends(require_key)):
        return runs.state(engine_run_id)

    @app.delete(ENGINE_RUN, response_model=RunState)
    async def delete_run(engine_run_id: str, _: None = Depends(require_key)):
        return await runs.delete(engine_run_id)

    @app.get(ENGINE_RUN_EVENTS, response_model=EventPage)
    def get_events(
        engine_run_id: str,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=500),
        _: None = Depends(require_key),
    ):
        return EventPage(events=runs.events(engine_run_id, after, limit))

    @app.post(ENGINE_RUN_GATE, response_model=RunState)
    async def answer_gate(
        engine_run_id: str, gate_id: str, answer: GateAnswer, _: None = Depends(require_key)
    ):
        return await runs.answer(engine_run_id, gate_id, answer)

    @app.post(ENGINE_RUN_PAUSE, response_model=RunState)
    async def pause(engine_run_id: str, _: None = Depends(require_key)):
        return await runs.pause(engine_run_id)

    @app.post(ENGINE_RUN_RESUME, response_model=RunState)
    async def resume(
        engine_run_id: str, body: RunResumeRequest | None = None, _: None = Depends(require_key)
    ):
        return await runs.resume(engine_run_id, body)

    @app.post(ENGINE_RUN_FINISH, response_model=RunState)
    async def finish(engine_run_id: str, body: RunFinishRequest, _: None = Depends(require_key)):
        return await runs.finish(engine_run_id, body.gap)

    @app.post(ENGINE_RUN_CANCEL, response_model=RunState)
    async def cancel(engine_run_id: str, _: None = Depends(require_key)):
        return await runs.cancel(engine_run_id)

    @app.post(ENGINE_RUN_TOOL)
    def run_tool(
        engine_run_id: str,
        name: str,
        body: dict[str, Any] | None = None,
        _: None = Depends(require_key),
    ):
        return runs.tool(engine_run_id, name, body or {})

    app.state.manager = runs
    return app
