import asyncio
import atexit
import copy
import shutil
import sqlite3
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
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
)
from tests.helpers.one_connection import take_turns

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


@dataclass
class Snapshot:
    """What a setup left behind: its database, stored files, cookies and what it returned."""

    database: bytes
    files: Path
    cookies: list
    value: Any


#: the empty schema, and what each setup of this run left, by the setups that led to it
_SCHEMA: list[bytes] = []
_SNAPSHOTS: dict[tuple, Snapshot] = {}
_SNAPSHOT_FILES = Path(tempfile.mkdtemp(prefix="logos-test-snapshots-"))
atexit.register(shutil.rmtree, _SNAPSHOT_FILES, ignore_errors=True)


class Harness:
    def __init__(
        self,
        app: Any,
        factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        connection: sqlite3.Connection | None = None,
        overrides: str = "",
    ) -> None:
        self.app = app
        self._connection = connection
        self._setups: tuple = (overrides,)
        self._writes = connection.total_changes if connection else 0
        self.factory = factory
        self.settings = settings
        self.emails = FakeEmailSender()
        app.state.email_sender = self.emails
        # a scripted model holds the turns a test wrote; the tests of ``walk`` turn it on
        app.state.walks_carry_on = False
        self.google = FakeGoogleOAuth()
        # Only where the settings turn the feature on; elsewhere it stays off.
        if app.state.google_oauth is not None:
            app.state.google_oauth = self.google
        self.google_drive = FakeGoogleDriveOAuth()
        if app.state.google_drive_oauth is not None:
            app.state.google_drive_oauth = self.google_drive
        self.connectors = FakeConnectorFactory()
        app.state.connector_factory = self.connectors
        self.transport = ASGITransport(app=app, raise_app_exceptions=False)

    async def remembered(
        self, client: AsyncClient, key: tuple, build: Callable[[], Awaitable[Any]]
    ) -> Any:
        """What ``build`` returns, with everything it stored. The first test of the run builds it
        through the API; the next ones get the same database, files and cookies back.

        Only a test that wrote nothing but remembered setups before gets them: any other write
        makes the state its own, and ``build`` runs.
        """
        if self._connection is None or self._connection.total_changes != self._writes:
            return await build()
        setups = (*self._setups, key)
        files = Path(self.settings.storage_local_root)
        found = _SNAPSHOTS.get(setups)
        if found is None:
            value = await build()
            kept = _SNAPSHOT_FILES / str(len(_SNAPSHOTS))
            shutil.copytree(files, kept) if files.exists() else kept.mkdir()
            _SNAPSHOTS[setups] = Snapshot(
                self._connection.serialize(), kept, list(client.cookies.jar), copy.deepcopy(value)
            )
        else:
            self._connection.deserialize(found.database)
            # The sign-in is as fresh as in the test that built it: an action that needs a recent
            # one is not refused because the run has gone on for longer than the window.
            now = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S.%f")
            self._connection.execute("UPDATE auth_sessions SET created_at = ?", (now,))
            self._connection.commit()
            shutil.copytree(found.files, files, dirs_exist_ok=True)
            for cookie in found.cookies:
                client.cookies.jar.set_cookie(cookie)
            value = copy.deepcopy(found.value)
        self._setups, self._writes = setups, self._connection.total_changes
        return value

    async def set_platform(self, **values: Any) -> None:
        """Change the saved Platform behaviour settings, as an admin would."""
        async with self.factory() as db:
            current = (await load_platform_settings(db)).model_dump()
            await save_platform_settings(db, PlatformSettings(**(current | values)), None)
            await db.commit()

    def client(self) -> AsyncClient:
        return AsyncClient(transport=self.transport, base_url=ORIGIN)


async def _nothing_beside(seconds: float) -> None:
    """Until what the platform, or a double of it in the tests, runs beside the test has ended,
    and what that began. What still goes on then (a turn that is tried again, one a test holds
    back) is stopped, and has ended too when this returns."""
    code = tuple(str(Path(f).resolve().parent) for f in (create_app.__code__.co_filename,
                                                         Path(__file__).parent))  # fmt: skip
    now = asyncio.get_running_loop().time
    until = now() + seconds
    while (left := until + seconds - now()) > 0 and (going := [
        t for t in asyncio.all_tasks() - {asyncio.current_task()}
        if getattr(t.get_coro(), "cr_code", None)
        and t.get_coro().cr_code.co_filename.startswith(code)
    ]):  # fmt: skip
        if now() >= until:
            for task in going:
                task.cancel()
        await asyncio.wait(going, timeout=min(left, max(until - now(), 0.1)),
                           return_when=asyncio.FIRST_COMPLETED)  # fmt: skip


@asynccontextmanager
async def open_harness(tmp_path, **overrides: Any) -> AsyncIterator[Harness]:
    # Behaviour settings live in the database; the rest are environment settings.
    asked = repr(sorted(overrides.items()))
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

    @event.listens_for(engine.sync_engine, "handle_error")
    def keep_the_database(context) -> None:
        # a task cancelled during a statement would drop the one connection, and with it the
        # database in memory
        if isinstance(context.original_exception, asyncio.CancelledError):
            context.is_disconnect = False

    take_turns(engine)
    async with engine.connect() as connection:
        database = (await connection.get_raw_connection()).driver_connection._conn
    if _SCHEMA:
        database.deserialize(_SCHEMA[0])
    else:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            # The migration that adds tenants creates the default one; create_all does not.
            await connection.execute(
                Tenant.__table__.insert().values(
                    id=DEFAULT_TENANT_ID, name="default", state="active"
                )
            )
        _SCHEMA.append(database.serialize())
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app = create_app(settings, engine=engine, session_factory=factory)
    # one shared SQLite connection: a Run's results are kept before its response, not beside the
    # next request (``workspace.results.keep_later``)
    app.state.keep_inline = True
    try:
        harness = Harness(app, factory, settings, database, asked)
        if platform_values:
            await harness.set_platform(**platform_values)
        yield harness
    finally:
        from management.workspace import results as workspace_results

        await workspace_results.drain()
        await app.state.notification_hub.close()
        await app.state.invite_candidates_hub.close()
        await _nothing_beside(1.5)  # it would write to a database that is closed
        await engine.dispose()
    # Tests share route handlers across apps (tests/conftest.py), and those see no overrides.
    assert not app.dependency_overrides, "set fakes on app.state; dependency_overrides is ignored"
