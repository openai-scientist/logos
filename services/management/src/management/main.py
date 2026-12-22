import asyncio
import hashlib
import logging
import time
import traceback
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from logos_agent.runtime import LIVE_SANDBOXES
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from starlette.exceptions import HTTPException as StarletteHTTPException

import management.projects.membership_events  # noqa: F401  Records MembershipChanged.
from management.access.run_scope import reviewer_run_scope
from management.audit.chain import checkpoint_forever
from management.audit.router import router as audit_router
from management.audit.secrets import refuse_secrets
from management.audit.service import record_audit
from management.authority.router import inbox_router
from management.authority.router import router as authority_router
from management.configuration.agent_models import seed_profiles
from management.connections.connectors import build_connector_executor, build_connector_factory
from management.connections.connectors.gate import ConnectionGate
from management.connections.google_drive_oauth import build_google_drive_oauth
from management.connections.router.connections import router as connections_router
from management.connections.router.google import router as connections_google_router
from management.core.config import Settings, get_settings
from management.core.errors import APIError
from management.core.health import router as health_router
from management.core.logging import configure_logging
from management.core.middleware import RequestProtectionMiddleware
from management.core.privacy import router as privacy_router
from management.core.responses import (
    ErrorResponse,
    error_response,
    request_id_context,
    traceparent_context,
)
from management.core.sessions import clear_session_cookie
from management.core.telemetry import emit, set_sink
from management.datasets.approval import router as dataset_approval_router
from management.datasets.governance_router import router as data_governance_router
from management.datasets.personal_columns import router as personal_columns_router
from management.datasets.profiling_routes import router as dataset_profile_router
from management.datasets.progress import ProgressRegistry
from management.datasets.router import router as datasets_router
from management.db.session import get_db
from management.explore.document_classifier import classify as classify_document
from management.explore.names import router as content_names_router
from management.explore.paper_profiles import generate as generate_paper_profile
from management.explore.routes import router as explore_router
from management.identity.default_admin import ensure_default_admin
from management.identity.google_oauth import build_google_oauth
from management.identity.router.auth import router as auth_router
from management.identity.router.auth_google import router as auth_google_router
from management.identity.router.session_revocation import router as session_revocation_router
from management.identity.router.tenants import members_router as tenant_members_router
from management.identity.router.tenants import router as tenants_router
from management.identity.router.users import router as users_router
from management.inbox.router import router as platform_inbox_router
from management.infra.email_sender import build_email_sender
from management.infra.file_store import build_file_store
from management.infra.secret_box import SecretBox
from management.monitoring.alerts import MonitoringAlertEvaluator
from management.monitoring.events import MonitoringTelemetry
from management.monitoring.metrics_cache import MetricsSnapshotCache
from management.monitoring.outbox_router import router as outbox_router
from management.monitoring.router.admin_log_monitoring import router as admin_log_monitoring_router
from management.monitoring.router.admin_overview import router as admin_overview_router
from management.monitoring.router.admin_provider_metrics import (
    router as admin_provider_metrics_router,
)
from management.monitoring.router.admin_usage import router as admin_usage_router
from management.monitoring.stream import MonitoringHub
from management.monitoring.webhook import AlertWebhook
from management.notifications.email_dispatch import dispatch_forever
from management.notifications.notification_stream import NotificationHub
from management.notifications.preferences_router import router as notification_preferences_router
from management.notifications.router import router as notifications_router
from management.notifications.search import router as search_router
from management.papers.client import papers_enabled
from management.papers.internal import router as internal_papers_router
from management.papers.jobs import poll_forever as poll_papers_forever
from management.papers.router import router as papers_router
from management.papers.service import queue_file as queue_paper_file
from management.projects.classification import poll_forever as poll_document_classifications
from management.projects.invite_candidates_stream import InviteCandidatesHub
from management.projects.legal_holds import router as legal_holds_router
from management.projects.router.activity import router as project_activity_router
from management.projects.router.comments import router as comments_router
from management.projects.router.invitations import router as invitations_router
from management.projects.router.ownership import router as project_ownership_router
from management.projects.router.project_files import router as project_files_router
from management.projects.router.projects import router as projects_router
from management.projects.router.settings import router as project_settings_router
from management.projects.router.spending import router as project_spending_router
from management.research import credits
from management.research.cost_ledger import record_workspace_usage
from management.research.engines.registry import build_engine_registry
from management.research.features import config_features
from management.research.jobs.dataset_import import router as dataset_import_router
from management.research.jobs.engine_routes import callback_router as engine_callback_router
from management.research.jobs.engine_routes import router as engine_jobs_router
from management.research.jobs.runner_routes import router as runner_jobs_router
from management.research.ledger_retention import router as ledger_router
from management.research.pi.client import build_pi_client
from management.research.pi.service import sweep_forever
from management.research.project_budget import ensure_within_budget
from management.research.router.admin_models import router as admin_models_router
from management.research.router.admin_settings import router as admin_settings_router
from management.research.router.admin_writing_bank import router as admin_writing_bank_router
from management.research.router.credits import router as credits_router
from management.research.router.engine_commands import router as engine_commands_router
from management.research.router.internal_engines import router as internal_engines_router
from management.research.router.internal_pi import router as internal_pi_router
from management.research.router.model_gateway import router as model_gateway_router
from management.research.router.platform_limits import router as platform_limits_router
from management.research.router.releases import router as releases_router
from management.research.router.review_assignments import router as review_assignments_router
from management.research.router.run_artifacts import router as run_artifacts_router
from management.research.router.run_case import router as run_case_router
from management.research.router.run_document import router as run_document_router
from management.research.router.run_explorations import router as run_explorations_router
from management.research.router.run_ledger import router as run_ledger_router
from management.research.router.run_package import router as run_package_router
from management.research.router.run_pi import router as run_pi_router
from management.research.router.run_stages import router as run_stages_router
from management.research.router.runs import router as runs_router
from management.research.router.system import router as system_router
from management.research.router.writing_frames import router as writing_frames_router
from management.research.run_event_stream import RunEventHub
from management.research.withdrawals import withdrawals_forever
from management.research.writing_bank.client import build_writing_bank_client
from management.skills.router import router as skills_router
from management.skills.service import seed_on_start
from management.workspace.configuration_routes import (
    admin_router as admin_configuration_router,
)
from management.workspace.router import router as workspaces_router
from management.workspace.sandbox import reap_orphans
from management.workspace.sandbox import registry as sandbox_registry
from management.workspace.turns import Spending

logger = logging.getLogger("management.http")

# Every failure uses the same envelope; replace FastAPI's default 422 schema with it.
v1_router = APIRouter(
    responses={422: {"model": ErrorResponse, "description": "Request validation failed"}},
    dependencies=[Depends(refuse_secrets), Depends(reviewer_run_scope)],
)
v1_router.include_router(health_router)
v1_router.include_router(privacy_router)
v1_router.include_router(auth_router)
v1_router.include_router(auth_google_router)
v1_router.include_router(users_router)
v1_router.include_router(tenants_router)
v1_router.include_router(tenant_members_router)
v1_router.include_router(search_router)
v1_router.include_router(session_revocation_router)
v1_router.include_router(audit_router)
v1_router.include_router(authority_router)
v1_router.include_router(inbox_router)
v1_router.include_router(review_assignments_router)
v1_router.include_router(projects_router)
v1_router.include_router(project_settings_router)
v1_router.include_router(project_activity_router)
v1_router.include_router(project_spending_router)
v1_router.include_router(notification_preferences_router)
v1_router.include_router(project_ownership_router)
v1_router.include_router(invitations_router)
v1_router.include_router(legal_holds_router)
v1_router.include_router(connections_google_router)
v1_router.include_router(connections_router)
v1_router.include_router(datasets_router)
v1_router.include_router(dataset_profile_router)
v1_router.include_router(dataset_approval_router)
v1_router.include_router(personal_columns_router)
v1_router.include_router(platform_inbox_router)
v1_router.include_router(data_governance_router)
v1_router.include_router(project_files_router)
v1_router.include_router(papers_router)
v1_router.include_router(runs_router)
v1_router.include_router(run_artifacts_router)
v1_router.include_router(run_package_router)
v1_router.include_router(releases_router)
v1_router.include_router(credits_router)
v1_router.include_router(platform_limits_router)
v1_router.include_router(run_stages_router)
v1_router.include_router(comments_router)
v1_router.include_router(notifications_router)
v1_router.include_router(admin_usage_router)
v1_router.include_router(admin_overview_router)
v1_router.include_router(admin_provider_metrics_router)
v1_router.include_router(admin_log_monitoring_router)
v1_router.include_router(outbox_router)
v1_router.include_router(engine_commands_router)
v1_router.include_router(ledger_router)
v1_router.include_router(admin_models_router)
v1_router.include_router(admin_writing_bank_router)
v1_router.include_router(writing_frames_router)
v1_router.include_router(admin_settings_router)
v1_router.include_router(internal_engines_router)
v1_router.include_router(engine_jobs_router)
v1_router.include_router(engine_callback_router)
v1_router.include_router(dataset_import_router)
v1_router.include_router(runner_jobs_router)
v1_router.include_router(internal_pi_router)
v1_router.include_router(internal_papers_router)
v1_router.include_router(run_pi_router)
v1_router.include_router(run_case_router)
v1_router.include_router(run_document_router)
v1_router.include_router(run_explorations_router)
v1_router.include_router(run_ledger_router)
v1_router.include_router(system_router)
v1_router.include_router(model_gateway_router)
v1_router.include_router(workspaces_router)
v1_router.include_router(admin_configuration_router)
v1_router.include_router(explore_router)
v1_router.include_router(content_names_router)
v1_router.include_router(skills_router)


AUTH_EVENT_BY_CODE = {
    "CSRF_INVALID": "auth.csrf_rejected",
    "ORIGIN_NOT_ALLOWED": "auth.origin_rejected",
}


def auth_event_type(exc: APIError) -> str | None:
    if exc.code in AUTH_EVENT_BY_CODE:
        return AUTH_EVENT_BY_CODE[exc.code]
    if exc.status_code == 401:
        return "auth.session_rejected"
    if exc.status_code == 403:
        return "auth.access_denied"
    return None


def error_fingerprint(exc: BaseException) -> str:
    """Stable id for grouping: exception class plus the innermost frame, no message text."""
    frames = traceback.extract_tb(exc.__traceback__)
    top = f"{frames[-1].filename.rsplit('/', 1)[-1]}:{frames[-1].name}" if frames else ""
    return hashlib.sha256(f"{type(exc).__qualname__}|{top}".encode()).hexdigest()[:16]


def create_app(
    settings: Settings | None = None,
    *,
    engine: AsyncEngine | None = None,
    session_factory: async_sessionmaker | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging("DEBUG" if settings.debug else "INFO")
    owned_engine = engine is None
    # hide_parameters keeps bound values (emails, IDs) out of logged database errors.
    pool = (
        {"pool_size": settings.database_pool_size, "max_overflow": settings.database_max_overflow}
        if settings.database_url.startswith("postgresql")
        else {}
    )
    app_engine = engine or create_async_engine(
        settings.database_url, pool_pre_ping=True, hide_parameters=True, **pool
    )
    app_session_factory = session_factory or async_sessionmaker(
        app_engine, expire_on_commit=False, autoflush=False
    )
    notification_hub = NotificationHub(app_engine)
    invite_candidates_hub = InviteCandidatesHub(app_engine)
    run_event_hub = RunEventHub(app_engine)
    monitoring_hub = MonitoringHub(app_engine)
    alert_webhook = AlertWebhook(
        settings.alert_webhook_url.get_secret_value() if settings.alert_webhook_url else None
    )
    alert_evaluator = MonitoringAlertEvaluator(
        app_session_factory,
        environment=settings.app_env,
        threshold_percent=settings.monitoring_error_rate_alert_threshold_percent,
        recovery_percent=settings.monitoring_error_rate_alert_recovery_percent,
        minimum_samples=settings.monitoring_error_rate_alert_min_samples,
        lookback_seconds=settings.monitoring_error_rate_alert_lookback_seconds,
        stream_hub=monitoring_hub,
        alert_webhook=alert_webhook,
    )
    monitoring_telemetry = MonitoringTelemetry(
        app_session_factory,
        environment=settings.app_env,
        retention_days=settings.monitoring_event_retention_days,
        max_event_bytes=settings.monitoring_event_max_bytes,
        alert_evaluator=alert_evaluator.evaluate,
        stream_hub=monitoring_hub,
    )
    connector_executor = build_connector_executor(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        for feature in config_features(settings):
            if feature.state != "on":
                logger.warning(
                    "feature %s is %s: %s Fix: %s",
                    feature.key,
                    feature.state,
                    feature.reason,
                    feature.fix,
                )
        await ensure_default_admin(app_session_factory, settings)
        await seed_on_start(app_session_factory, app.state)
        await seed_profiles(app_session_factory, app.state.secret_box)
        from management.explore.reports import interrupt_stale
        from management.workspace.turns import interrupt_stale as interrupt_stale_turns

        await interrupt_stale(app_session_factory)
        # nor is a turn of the studios still running
        if stopped := await interrupt_stale_turns(app.state):
            logger.info("ended %s agent turns left by an earlier start", stopped)
        # the sandboxes an earlier start left are held by no turn of this one
        held = sandbox_registry()
        LIVE_SANDBOXES.on_open, LIVE_SANDBOXES.on_close = held.opened, held.closed
        reaped = await asyncio.to_thread(reap_orphans, None, held)
        if reaped:
            logger.info("removed %s data sandboxes left by an earlier start", reaped)
        await monitoring_telemetry.start()
        set_sink(monitoring_telemetry.submit_event)
        sweeper = asyncio.create_task(sweep_forever(app.state))
        withdrawals = asyncio.create_task(withdrawals_forever(app.state))
        notice_emails = asyncio.create_task(dispatch_forever(app.state))
        audit_checkpoints = asyncio.create_task(checkpoint_forever(app.state))
        paper_poller = asyncio.create_task(poll_papers_forever(app.state))
        document_classifier = asyncio.create_task(poll_document_classifications(app.state))
        from management.explore.names import poll_names_forever

        name_poller = asyncio.create_task(poll_names_forever(app.state))
        from management.datasets import fact_store
        from management.datasets.profiling import profile_forever

        # the core's table checks kept in the database, shared by upload and Survey
        fact_store.install(app.state)
        # the upload checks of every new table, in the background (datasets/profiling.py)
        table_profiler = asyncio.create_task(profile_forever(app.state))
        try:
            yield
        finally:
            table_profiler.cancel()
            fact_store.uninstall()
            name_poller.cancel()
            paper_poller.cancel()
            document_classifier.cancel()
            audit_checkpoints.cancel()
            notice_emails.cancel()
            sweeper.cancel()
            withdrawals.cancel()
            set_sink(None)
            await alert_webhook.drain()
            if provider := getattr(app.state, "model_gateway_client", None):
                await provider[1].aclose()
            try:
                await monitoring_telemetry.close()
            finally:
                try:
                    await notification_hub.close()
                finally:
                    try:
                        await invite_candidates_hub.close()
                    finally:
                        try:
                            await run_event_hub.close()
                        finally:
                            try:
                                await monitoring_hub.close()
                            finally:
                                # Do not wait on a server that may never answer.
                                connector_executor.shutdown(wait=False, cancel_futures=True)
                                if owned_engine:
                                    await app_engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Identity, projects, datasets, runs, and review APIs for the AI Research Platform."
        ),
        debug=settings.debug,
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.engine = app_engine
    app.state.session_factory = app_session_factory
    app.state.get_db = get_db
    app.state.file_store = build_file_store(settings)
    app.state.collection_progress = ProgressRegistry()
    app.state.papers_enabled = papers_enabled
    app.state.queue_paper_file = queue_paper_file
    app.state.generate_paper_profile = generate_paper_profile
    app.state.classify_document = classify_document
    app.state.engines = build_engine_registry(settings)
    app.state.pi_client = build_pi_client(settings)
    app.state.writing_bank = build_writing_bank_client(settings)
    app.state.email_sender = build_email_sender(settings)
    app.state.google_oauth = build_google_oauth(settings)
    app.state.google_drive_oauth = build_google_drive_oauth(settings)
    app.state.alert_webhook = alert_webhook
    # The httpx transport that downloads public dataset files; None means the network.
    app.state.public_download_transport = None
    app.state.notification_hub = notification_hub
    app.state.invite_candidates_hub = invite_candidates_hub
    app.state.run_event_hub = run_event_hub
    app.state.monitoring_hub = monitoring_hub
    app.state.monitoring_metrics_cache = MetricsSnapshotCache()
    app.state.monitoring_telemetry = monitoring_telemetry
    # A Workspace turn spends the project's budget; workspace may not import research.
    app.state.workspace_spending = Spending(
        ensure_within_budget=ensure_within_budget,
        frozen=credits.frozen,
        frozen_error=credits.frozen_error,
        record_usage=record_workspace_usage,
    )
    app.state.secret_box = (
        SecretBox(settings.connection_secret_key.get_secret_value())
        if settings.connection_secret_key
        else None
    )
    app.state.connector_executor = connector_executor
    app.state.connector_factory = build_connector_factory(
        settings, executor=connector_executor, google_oauth=app.state.google_drive_oauth
    )
    app.state.connection_gate = ConnectionGate(
        max_concurrent=settings.connection_max_concurrent_queries,
        max_per_project=settings.connection_max_concurrent_per_owner,
        max_per_user=settings.connection_max_concurrent_per_owner,
        rate_limit=settings.connection_probe_rate_limit,
        query_rate_limit=settings.connection_query_rate_limit,
        rate_window_seconds=settings.auth_session_rate_window_seconds,
    )
    app.add_middleware(RequestProtectionMiddleware, settings=settings)

    def engine_internal(request):
        path = request.url.path
        return path.startswith(
            (
                f"{settings.api_prefix}/internal/engines/",
                f"{settings.api_prefix}/internal/pi/",
                f"{settings.api_prefix}/internal/papers/",
                f"{settings.api_prefix}/internal/runner/",
            )
        )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = getattr(request.state, "request_id", None)
        if request_id is None:
            try:
                request_id = str(uuid.UUID(request.headers.get("X-Request-ID", "")))
            except ValueError:
                request_id = str(uuid.uuid4())
        request.state.request_id = request_id
        request_id_context.set(request_id)
        traceparent_context.set(request.headers.get("traceparent"))
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            # Answer here rather than in Starlette's outermost error middleware so the
            # 500 still carries the request ID and CORS headers the frontend needs.
            logger.error(
                "unhandled application error",
                exc_info=exc,
                extra={"request_id": request_id},
            )
            emit(
                "api.exception",
                request_id=request_id,
                status_code=500,
                attributes={
                    "error_class": type(exc).__name__,
                    "fingerprint": error_fingerprint(exc),
                },
            )
            response = (
                JSONResponse(
                    status_code=500,
                    content={"code": "INTERNAL_ERROR", "message": "An unexpected error occurred"},
                )
                if engine_internal(request)
                else error_response(
                    500, "INTERNAL_ERROR", "An unexpected error occurred", request_id
                )
            )
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        content_type = response.headers.get("content-type", "")
        is_sse = "text/event-stream" in request.headers.get(
            "accept", ""
        ).lower() or content_type.startswith("text/event-stream")
        log_monitoring = f"{settings.api_prefix}/admin/log-monitoring"
        is_monitoring_request = request.url.path == log_monitoring or request.url.path.startswith(
            f"{log_monitoring}/"
        )
        if not is_sse and not is_monitoring_request:
            route = request.scope.get("route")
            route_template = getattr(route, "path", None)
            request.app.state.monitoring_telemetry.submit_request(
                request_id=request_id,
                method=request.method,
                route_template=route_template,
                status_code=response.status_code,
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-CSRF-Token", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Retry-After"],
    )

    def request_id_of(request: Request) -> str | None:
        return getattr(request.state, "request_id", None)

    async def record_denial(request: Request, exc: APIError) -> None:
        """Audit a refusal of the policy decision point in a transaction of its own: the
        request's transaction rolls back with the error."""
        denied = exc.denied
        async with app.state.session_factory() as db:
            record_audit(
                db,
                actor_user_id=denied["user_id"],
                action="access.denied",
                resource_type=denied["resource_type"],
                resource_id=denied["resource_id"],
                project_id=denied["project_id"],
                request_id=request_id_of(request),
                outcome="denied",
                error_code=exc.code,
                policy_version=denied["policy_version"],
                details={
                    "action": denied["action"],
                    "reason": denied["reason"],
                    "method": request.method,
                    "route": getattr(request.scope.get("route"), "path", None),
                },
            )
            await db.commit()

    @app.exception_handler(APIError)
    async def api_error_handler(request: Request, exc: APIError) -> JSONResponse:
        if exc.denied is not None:
            await record_denial(request, exc)
        auth_event = auth_event_type(exc)
        if auth_event:
            emit(
                auth_event,
                request_id=request_id_of(request),
                status_code=exc.status_code,
                attributes={"error_code": exc.code},
            )
        if engine_internal(request):
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "code": exc.code,
                    "message": exc.message,
                    **({"detail": exc.detail} if exc.detail else {}),
                },
            )
        response = error_response(
            exc.status_code,
            exc.code,
            exc.message,
            request_id_of(request),
            headers={"Retry-After": str(exc.retry_after)} if exc.retry_after else None,
            reason=exc.reason,
        )
        if exc.clear_session_cookie:
            clear_session_cookie(response, settings)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        emit(
            "api.validation_failed",
            request_id=request_id_of(request),
            status_code=422,
            attributes={
                "error_count": len(errors),
                "error_type": str(errors[0].get("type", "")) if errors else None,
            },
        )
        if engine_internal(request):
            return JSONResponse(
                status_code=422,
                content={
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed",
                    "details": [
                        {key: error[key] for key in ("loc", "msg", "type")}
                        for error in exc.errors()
                    ],
                },
            )
        issues = [
            {"field": ".".join(str(part) for part in error["loc"]), "message": error["msg"]}
            for error in exc.errors()
        ]
        return error_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed",
            request_id_of(request),
            details=issues,
        )

    # Registered on the Starlette base class so router-level 404/405 use the envelope too.
    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
        message = (
            exc.detail if isinstance(exc.detail, str) else "The request could not be completed"
        )
        if engine_internal(request):
            return JSONResponse(
                status_code=exc.status_code, content={"code": code, "message": message}
            )
        return error_response(
            exc.status_code, code, message, request_id_of(request), headers=exc.headers
        )

    @app.exception_handler(IntegrityError)
    async def integrity_error_handler(request: Request, _: IntegrityError) -> JSONResponse:
        if engine_internal(request):
            return JSONResponse(
                status_code=409,
                content={"code": "CONFLICT", "message": "The request conflicts with existing data"},
            )
        return error_response(
            409, "CONFLICT", "The request conflicts with existing data", request_id_of(request)
        )

    app.include_router(v1_router, prefix=settings.api_prefix)
    return app


app = create_app()
