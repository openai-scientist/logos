from uuid import uuid4

import pytest

from management.core.errors import APIError
from management.datasets.progress import ProgressRegistry


def test_progress_expiry_restart_and_late_worker_updates(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("management.datasets.progress.monotonic", lambda: now[0])
    registry = ProgressRegistry()
    project, user = uuid4(), uuid4()
    ident = registry.create(project, user, ["first.csv"])
    item = registry.get(ident, project, user)
    item.claim(["first.csv"])
    item.update(0, "saving")
    item.finish("cancelled")
    item.update(0, "stored_pending_commit")
    assert item.snapshot()["files"][0]["status"] == "cancelled"
    with pytest.raises(APIError) as missing:
        ProgressRegistry().get(ident, project, user)
    assert missing.value.code == "PROGRESS_NOT_FOUND"
    now[0] += 7201
    with pytest.raises(APIError) as expired:
        registry.get(ident, project, user)
    assert expired.value.code == "PROGRESS_NOT_FOUND"
