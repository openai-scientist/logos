import hashlib
import json
from pathlib import Path

import httpx
import pytest
from logos_contract import paths as wire

from logos_runner.datasets import DatasetList, LocalDataset
from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker
from tests.helpers import experiment, make_dry_run_request, make_request

JOB_ID = "11111111-2222-3333-4444-555555555555"
VERSION = "00000000-0000-0000-0000-000000000001"
TOKEN = "runner-token"


class FakePlatform:
    """The Platform's runner routes: one queued job, then none."""

    def __init__(self, request):
        self.body = {"job_id": JOB_ID, "request": request.model_dump(mode="json", by_alias=True)}
        self.queued = True
        self.results: list[dict] = []
        self.auth: set[str | None] = set()

    def handle(self, http: httpx.Request) -> httpx.Response:
        self.auth.add(http.headers.get("Authorization"))
        if http.url.path == wire.RUNNER_CLAIM:
            if not self.queued:
                return httpx.Response(204)
            self.queued = False
            return httpx.Response(200, json=self.body)
        if http.url.path == wire.RUNNER_RESULT.format(job_id=JOB_ID):
            self.results.append(json.loads(http.content))
            return httpx.Response(200, json={"job_id": JOB_ID, "state": "finished"})
        return httpx.Response(404)


def worker(platform, tmp_path, path=None, sha256=None) -> Worker:
    datasets = DatasetList(tmp_path / "home")
    if path is not None:
        datasets.add(VERSION, LocalDataset(str(path), sha256, "standard"))
    client = httpx.Client(
        base_url="http://platform",
        headers={"Authorization": f"Bearer {TOKEN}"},
        transport=httpx.MockTransport(platform.handle),
    )
    return Worker(client, datasets)


@pytest.fixture
def job(dataset):
    path, sha256, card = dataset
    return make_request(card, sha256, [experiment()]), path


def test_the_worker_claims_opens_the_registered_file_computes_and_posts(job, tmp_path):
    request, path = job
    platform = FakePlatform(request)
    runner = worker(platform, tmp_path, path, request.snapshot_sha256)
    assert runner.run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done"
    assert posted["rows"][0]["status"] == "computed"
    assert platform.auth == {f"Bearer {TOKEN}"}
    assert path.exists()  # the registered file is never removed
    assert runner.run_once() is False  # the next claim finds no job (204)


def test_a_changed_file_posts_snapshot_changed(job, tmp_path):
    request, path = job
    path.write_bytes(path.read_bytes() + b"\n")
    platform = FakePlatform(request)
    worker(platform, tmp_path, path, request.snapshot_sha256).run_once()
    assert platform.results[0]["status"] == "snapshot_changed"


def test_an_unreadable_file_is_a_technical_failure(job, tmp_path):
    request, _ = job
    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"")
    sha256 = hashlib.sha256(b"").hexdigest()
    request = request.model_copy(update={"snapshot_sha256": sha256})
    platform = FakePlatform(request)
    worker(platform, tmp_path, broken, sha256).run_once()
    assert platform.results[0]["status"] == "failed_technical"
    assert platform.results[0]["error"] == "TableError in execute"


def test_a_request_that_does_not_validate_is_reported(job, tmp_path):
    request, path = job
    platform = FakePlatform(request)
    platform.body["request"]["kind"] = "profile"
    worker(platform, tmp_path, path, request.snapshot_sha256).run_once()
    assert platform.results[0]["error"] == "ValidationError in claim"


def test_settings_need_the_platform_url_the_token_and_the_home():
    env = {"RUNNER_PLATFORM_URL": "http://p/", "RUNNER_TOKEN": "t", "RUNNER_HOME": "h"}
    settings = Settings.from_environment(env)
    assert settings.platform_url == "http://p" and settings.home == Path("h")
    for missing in env:
        with pytest.raises(SettingsError, match=missing):
            Settings.from_environment({k: v for k, v in env.items() if k != missing})


def test_a_dry_run_job_never_asks_for_a_file(dataset, tmp_path):
    _, _, card = dataset
    request = make_dry_run_request(card, [experiment(), experiment("E2", outcome=["absent"])])
    platform = FakePlatform(request)
    assert worker(platform, tmp_path).run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done"
    computed, missing = posted["rows"]
    assert computed["status"] == "computed" and computed["estimate"] is None
    assert missing["reason"] == "missing_variable"
