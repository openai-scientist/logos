import gc
import weakref

from tests.fakes.engines import engine_overrides, install_fake_engines
from tests.helpers.harness import clear_fastapi_callable_caches, open_harness


async def test_an_app_is_freed_once_its_harness_closes(tmp_path, request):
    """Every test builds its own app; one left alive keeps its database and fakes in memory."""
    # Every test must release its apps, not only this one.
    assert "_release_apps" in request.fixturenames
    apps = []
    for index in range(3):
        async with open_harness(tmp_path / str(index), **engine_overrides()) as harness:
            install_fake_engines(harness)
            async with harness.client() as client:
                assert (
                    await client.get(f"{harness.settings.api_prefix}/health/live")
                ).status_code == 200
            apps.append(weakref.ref(harness.app))
        del harness, client
    clear_fastapi_callable_caches()
    gc.collect()

    assert [ref for ref in apps if ref() is not None] == []
