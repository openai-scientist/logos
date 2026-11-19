from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi.dependencies import models as fastapi_dependency_models
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from management.core.config import Settings
from management.db.base import Base
from management.identity.models import DEFAULT_TENANT_ID, Tenant
from management.main import create_app
from management.research.platform_settings import (
    PlatformSettings,
    load_platform_settings,
    save_platform_settings,
)
from tests.fakes import (
    FakeConnectorFactory,
    FakeEmailSender,
    FakeGoogleDriveOAuth,
    FakeGoogleOAuth,
    FakeWebhookSender,
)

ORIGIN = "http://localhost:3000"
APP_URL = "http://localhost:3000"
GOOGLE_CLIENT_ID = "test-client.apps.googleusercontent.com"
GOOGLE_CONNECTIONS_REDIRECT_URI = "http://localhost:8080/api/v1/connections/google/callback"


# A Fernet key for tests only.
CONNECTION_KEY = "dGVzdC1vbmx5LWNvbm5lY3Rpb24tc2VjcmV0LWtleSE="


FASTAPI_CALLABLE_CACHES = (
    "_is_gen_callable_cached",
    "_is_async_gen_callable_cached",
    "_is_coroutine_callable_cached",
)


def clear_fastapi_callable_caches() -> None:
    """Drop FastAPI's per-function caches, which keep every app a test built alive.

    Fails loudly if a FastAPI upgrade renames them, rather than letting memory grow again.
    """
    for name in FASTAPI_CALLABLE_CACHES:
        getattr(fastapi_dependency_models, name).cache_clear()


class Harness:
    def __init__(
        self,
        app: Any,
        factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self.app = app
        self.factory = factory
        self.settings = settings
        self.engines = app.state.engines
        self.emails = FakeEmailSender()
        app.state.email_sender = self.emails
        self.google = FakeGoogleOAuth()
        # Only where the settings turn the feature on; elsewhere it stays off.
        if app.state.google_oauth is not None:
            app.state.google_oauth = self.google
        self.google_drive = FakeGoogleDriveOAuth()
        if app.state.google_drive_oauth is not None:
            app.state.google_drive_oauth = self.google_drive
        self.connectors = FakeConnectorFactory()
        app.state.connector_factory = self.connectors
        self.webhooks = FakeWebhookSender()
        app.state.webhook_sender = self.webhooks
        self.transport = ASGITransport(app=app, raise_app_exceptions=False)

    async def set_platform(self, **values: Any) -> None:
        """Change the saved Platform behaviour settings, as an admin would."""
        async with self.factory() as db:
            current = (await load_platform_settings(db)).model_dump()
            await save_platform_settings(db, PlatformSettings(**(current | values)), None)
            await db.commit()

    def client(self) -> AsyncClient:
        return AsyncClient(transport=self.transport, base_url=ORIGIN)


@asynccontextmanager
async def open_harness(tmp_path, **overrides: Any) -> AsyncIterator[Harness]:
    # Behaviour settings live in the database; the rest are environment settings.
    platform_values = {
        k: overrides.pop(k) for k in list(overrides) if k in PlatformSettings.model_fields
    }
    settings = Settings(
        # Never read the developer's settings file: it may point at real services.
        _env_file=None,
        storage_backend="local",
        app_env="test",
        storage_local_root=str(tmp_path / "storage"),
        # A test machine with a nearly full disk must not fail every test through readiness.
        readiness_min_free_bytes=0,
        connection_secret_key=CONNECTION_KEY,
        database_url="sqlite+aiosqlite:///:memory:",
        cors_allowed_origins=ORIGIN,
        session_signing_secret="test-session-signing-secret-is-long-enough",
        # Every test signs several users in from one address; the throttle tests lower these.
        auth_session_rate_limit=1000,
        auth_code_rate_limit=1000,
        # Signing in means an emailed code, and tests sign the same user in again at once;
        # the tests of these limits set them back.
        otp_resend_cooldown_seconds=0,
        otp_max_sends_per_hour=20,
        **overrides,
    )
    engine = create_async_engine(
        settings.database_url,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine.sync_engine, "connect")
    def enable_foreign_keys(connection, _record) -> None:
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()
        # Run events wake their streams with Postgres NOTIFY; SQLite has nothing to wake.
        connection.create_function("pg_notify", 2, lambda _channel, _payload: None)

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        # The migration that adds tenants creates the default one; create_all does not.
        await connection.execute(
            Tenant.__table__.insert().values(id=DEFAULT_TENANT_ID, name="default", state="active")
        )
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app = create_app(settings, engine=engine, session_factory=factory)
    try:
        harness = Harness(app, factory, settings)
        if platform_values:
            await harness.set_platform(**platform_values)
        yield harness
    finally:
        await app.state.notification_hub.close()
        await app.state.invite_candidates_hub.close()
        await engine.dispose()
    # Tests share route handlers across apps (tests/conftest.py), and those see no overrides.
    assert not app.dependency_overrides, "set fakes on app.state; dependency_overrides is ignored"
