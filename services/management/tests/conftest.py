import asyncio
import contextlib
import dataclasses
import inspect
import io
import json
import os
import sys
import tempfile
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite.core
import fastapi.routing
import pytest
import pytest_asyncio

# The tables of the tests are small: more threads only wait for each other. Set before any test
# imports the numeric libraries, which read it once.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
# the list of the open sandboxes is this process's own: test processes run side by side
os.environ.setdefault("STORAGE_LOCAL_ROOT", tempfile.mkdtemp(prefix="logos-test-storage-"))

import management.workspace.every_kind  # noqa: E402, F401 - a test may read the kinds without the app
from management.configuration.agent_models import seed_profiles  # noqa: E402
from tests.helpers.harness import (  # noqa: E402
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
    labels it carries (here Docker is reached directly, not through the proxy). A process that
    created none does not ask Docker, which takes up to 20 s to answer: every turn makes a client
    where Docker runs, few create a container."""
    from management.workspace import sandbox

    made, create = [], sandbox._LimitedContainers.create

    def counted(self, **kwargs):
        made.append(1)  # before the call: one that fails halfway may leave its container
        return create(self, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sandbox._LimitedContainers, "create", counted)
        yield
    if not made:
        return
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

    The hand-over costs about 0.9ms per statement on Windows (0.15ms inline), and a Workspace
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


@pytest.fixture(autouse=True, scope="session")
def _few_null_tables():
    """Judge the groups of rows of a Workspace's results against few tables with no structure:
    every Run that ends keeps its results, and the tests of `logos_dataset` judge the method."""
    from logos_dataset import analyses

    held, analyses.MINING = (
        analyses.MINING,
        analyses.MINING.model_copy(
            update={
                "nulls": 5,
                "sample": 200,
                "component_nulls": 19,
                "resamples": 5,
                "k_max": 3,
            }  # fmt: skip
        ),
    )
    yield
    analyses.MINING = held


@pytest.fixture(autouse=True, scope="session")
def _rebuild_in_this_process():
    """Build a clean version again in this process instead of a new one.

    The platform rebuilds in a fresh Python process, which spends about 2s loading its libraries
    at every verification and publication. The tests of `logos_dataset` run the real process;
    here the same entry point runs on the same inputs.
    """
    from logos_dataset import rebuild

    one_at_a_time = threading.Lock()  # standard output belongs to the process, jobs run in threads

    def here(name, data, request):
        with tempfile.TemporaryDirectory() as folder, io.StringIO() as printed:
            (Path(folder) / name).write_bytes(data)
            (Path(folder) / rebuild.REQUEST).write_text(json.dumps(request), encoding="utf-8")
            try:
                with one_at_a_time, contextlib.redirect_stdout(printed):
                    rebuild.main(["rebuild", folder])
            except Exception as error:
                raise rebuild.RebuildError(f"the rebuild process failed: {error}") from error
            return json.loads(printed.getvalue().strip().splitlines()[-1])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rebuild, "_elsewhere", here)
        yield


@pytest.fixture(autouse=True, scope="session")
def _light_outlier_models():
    """A plain covariance and a small forest where each check of a table fits the robust ones
    (about a second): the tests of `logos_dataset` fit the real models."""
    import sklearn.covariance
    import sklearn.ensemble

    forest = sklearn.ensemble.IsolationForest
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            sklearn.covariance,
            "MinCovDet",
            lambda random_state: sklearn.covariance.EmpiricalCovariance(),
        )
        patch.setattr(
            sklearn.ensemble,
            "IsolationForest",
            lambda n_estimators, random_state: forest(n_estimators=10, random_state=random_state),
        )
        yield


@pytest.fixture(autouse=True, scope="session")
def _share_tool_schemas():
    """Read the schema of each tool once: every turn builds its agent, whose fifty tools each make
    a pydantic model, about a second a turn on a busy machine. A tool is known by its code, its
    signature and its words, so one that differs in any has a schema of its own."""
    from logos_agent import runtime

    read, known = runtime.function_schema, {}

    def shared(fn, name_override=None):
        if not inspect.isfunction(fn):
            return read(fn, name_override=name_override)
        key = (fn.__code__, name_override, str(inspect.signature(fn)), fn.__doc__)
        if key not in known:
            known[key] = read(fn, name_override=name_override)
        return known[key]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime, "function_schema", shared)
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
    async with open_harness(tmp_path) as harness:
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


@pytest_asyncio.fixture
async def agent_env(harness: Harness, monkeypatch):
    monkeypatch.setenv("LOGOS_AGENT_BASE_URL", "https://agent.test/v1")
    monkeypatch.setenv("LOGOS_AGENT_API_KEY", "agent-test-secret")
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "agent-model")
    for name in ("LOGOS_AGENT_API", "LOGOS_AGENT_REASONING_EFFORT", "LOGOS_AGENT_CRITIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    # the environment of a first start fills the Platform's model profiles
    await seed_profiles(harness.factory, harness.app.state.secret_box)
