import hashlib

import pytest

from logos_runner.environment import computation_id
from tests.helpers import SERVICE_KEY, FakePlatform
from tests.test_table import make_request


@pytest.fixture
def job(dataset):
    path, sha256, _ = dataset
    return make_request(sha256), path


def test_the_worker_claims_reads_the_stored_file_computes_and_posts(job):
    request, path = job
    platform = FakePlatform(request, path)
    runner = platform.worker()
    assert runner.run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done"
    assert posted["table"]
    assert posted["computation_id"] == computation_id(request)
    assert platform.keys == {SERVICE_KEY}
    assert runner.run_once() is False  # the next claim finds no job (204)


def test_a_changed_file_posts_snapshot_changed(job, tmp_path):
    request, path = job
    changed = tmp_path / "changed.csv"
    changed.write_bytes(path.read_bytes() + b"\n")
    platform = FakePlatform(request, changed)
    platform.worker().run_once()
    assert platform.results[0]["status"] == "snapshot_changed"


def test_an_unreadable_file_is_a_technical_failure(job, tmp_path):
    request, _ = job
    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"")
    request = request.model_copy(update={"snapshot_sha256": hashlib.sha256(b"").hexdigest()})
    platform = FakePlatform(request, broken)
    platform.worker().run_once()
    assert platform.results[0]["status"] == "failed_technical"
    assert platform.results[0]["error"] == "TableError in execute"


def test_a_file_the_platform_does_not_send_is_a_technical_failure(job):
    request, _ = job
    platform = FakePlatform(request)
    platform.worker().run_once()
    assert platform.results[0]["error"].startswith("DatasetUnavailable in claim")
