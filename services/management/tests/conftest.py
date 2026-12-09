import asyncio
import dataclasses
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite.core
import fastapi.routing
import pytest
import pytest_asyncio

from tests.fakes.engines import engine_overrides, install_fake_engines
from tests.helpers.harness import (
    APP_URL,
    GOOGLE_CLIENT_ID,
    GOOGLE_CONNECTIONS_REDIRECT_URI,
    Harness,
    clear_fastapi_callable_caches,
    open_harness,
)

LANES = {"unit", "integration"}


def pytest_collection_modifyitems(items):
    """Mark each test with its lane: the first folder under tests/ it lives in."""
    for item in items:
        lane = item.path.relative_to(Path(__file__).parent).parts[0]
        if lane in LANES:
            item.add_marker(getattr(pytest.mark, lane))


# Production runs on uvloop and the rest of the suite on asyncio. TLS, timeouts and the
# hand-over between a thread and the loop depend on the loop, so a test that asks for this is
# a coroutine run once on each.
if sys.platform == "win32":
    _uvloop_runner = pytest.param(
        None, marks=pytest.mark.skip(reason="uvloop is not supported on Windows"), id="uvloop"
    )
else:
    import uvloop

    _uvloop_runner = pytest.param(uvloop.run, id="uvloop")


@pytest.fixture(autouse=True, scope="session")
def _sandboxes_of_this_run_are_removed():
    """A test that runs a real data sandbox (Docker on this machine) may end with its turn still
    holding it: when the session ends, every data sandbox this process made goes, found by the
    labels it carries (here Docker is reached directly, not through the proxy)."""
    yield
    from management.workspace.data import sandbox

    try:
        import docker

        engine = docker.from_env()
        label = f"{sandbox.BOOT_LABEL}={sandbox.BOOT}"
        for container in engine.containers.list(all=True, filters={"label": label}):
            container.remove(force=True)
    except Exception:  # noqa: BLE001 - no docker here: nothing was made
        pass


@pytest.fixture(autouse=True, scope="session")
def _sqlite_on_the_loop():
    """Run each aiosqlite call on the event loop instead of handing it to its worker thread.

    The hand-over costs about 0.9ms per statement on Windows (0.15ms inline), and a research
    flow test runs over a thousand statements. Tests use SQLite in memory, where a statement
    takes microseconds, so blocking the loop for it is cheaper than the thread. Production runs
    on Postgres (asyncpg) and never uses aiosqlite.
    """

    async def _execute(self, fn, *args, **kwargs):
        if not self._running or not self._connection:
            raise ValueError("Connection closed")
        result = fn(*args, **kwargs)
        await asyncio.sleep(0)  # still a point where other tasks run, as with a real driver
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(aiosqlite.core.Connection, "_execute", _execute)
        yield


class _NoDependencyOverrides:
    dependency_overrides: dict = {}


@pytest.fixture(autouse=True, scope="session")
def _share_route_handlers():
    """Build each route's request handler once per worker instead of once per app.

    FastAPI builds the handler of every route of an included router (its dependencies and
    response model) on the first request an app serves: about 9ms per route, and every test
    builds a new app from the same module-level routers. That was about a third of the time of
    an integration test. The shared handler sees no dependency overrides; `open_harness` fails a
    test that sets them. Production builds one app, so only tests need this.
    """
    build = fastapi.routing._EffectiveRouteContext.from_api_route.__func__
    built = {}

    def from_api_route(cls, *, original_route, include_context):
        key = (
            id(original_route),
            id(include_context.included_router),
            include_context.path_for(original_route),
            tuple(map(id, include_context.dependencies)),
            tuple(include_context.tags),
        )
        if key not in built:
            neutral = dataclasses.replace(
                include_context, dependency_overrides_provider=_NoDependencyOverrides
            )
            # The route is kept with its handler, so its id is never reused for another route.
            built[key] = (
                original_route,
                build(cls, original_route=original_route, include_context=neutral),
            )
        return built[key][1]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            fastapi.routing._EffectiveRouteContext, "from_api_route", classmethod(from_api_route)
        )
        yield


@pytest.fixture(autouse=True)
def _release_apps():
    """Let each test's apps be freed once it ends.

    FastAPI caches, per endpoint and dependency function, whether it is a coroutine or a
    generator, holding the function itself (4096 entries). Every test builds new apps with new
    closures, so the cache kept about 180 apps alive with their databases and fakes: 1.7GB per
    worker. Production builds one app, so only tests need this.
    """
    yield
    clear_fastapi_callable_caches()


# Production runs on uvloop, so the asyncio run is the second loop: the quick lanes leave it out
# with `-m "not second_loop"` and the full suite runs both.
_asyncio_runner = pytest.param(asyncio.run, marks=pytest.mark.second_loop, id="asyncio")


@pytest.fixture(params=[_asyncio_runner, _uvloop_runner])
def run(request):
    return request.param


@pytest_asyncio.fixture
async def harness(tmp_path) -> AsyncIterator[Harness]:
    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        yield harness


@pytest_asyncio.fixture
async def google_harness(tmp_path) -> AsyncIterator[Harness]:
    """A harness with sign-in with Google and Google connections turned on.

    Google itself is `harness.google` for sign-in and `harness.google_drive` for Drive access.
    """
    async with open_harness(
        tmp_path,
        app_url=APP_URL,
        google_oauth_client_id=GOOGLE_CLIENT_ID,
        google_oauth_client_secret="test-google-client-secret",
        google_oauth_redirect_uri="http://localhost:8080/api/v1/auth/google/callback",
        google_oauth_connections_redirect_uri=GOOGLE_CONNECTIONS_REDIRECT_URI,
    ) as harness:
        yield harness
