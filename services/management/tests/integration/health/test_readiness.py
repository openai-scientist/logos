from pathlib import Path

import pytest

from tests.helpers.harness import Harness


async def _ready(harness: Harness):
    async with harness.client() as client:
        return await client.get("/api/v1/health/ready")


@pytest.mark.asyncio
async def test_ready_answers_200_and_leaves_no_probe_in_the_store(harness: Harness) -> None:
    harness.settings.readiness_min_free_bytes = 1
    response = await _ready(harness)
    assert response.status_code == 200
    assert response.json()["data"] == {"status": "ready"}
    root = Path(harness.settings.storage_local_root)
    assert root.is_dir()  # the probe reached the store
    assert list(root.iterdir()) == []  # and removed what it wrote


@pytest.mark.asyncio
async def test_a_store_that_cannot_be_written_answers_503(harness: Harness, tmp_path) -> None:
    # A regular file where the store directory should be: no file can be written under it.
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x")
    harness.settings.storage_local_root = str(blocker)
    response = await _ready(harness)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "STORAGE_NOT_WRITABLE"
