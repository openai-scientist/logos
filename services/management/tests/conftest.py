import asyncio
import sys
from collections.abc import AsyncIterator
from pathlib import Path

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

LANES = {"unit", "integration", "e2e"}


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
