import hashlib
import json
from pathlib import Path

import httpx
import pytest
from logos_contract import paths as wire

from logos_runner.settings import Settings, SettingsError
from logos_runner.worker import Worker
from tests.helpers import experiment, make_dry_run_request, make_request

JOB_ID = "11111111-2222-3333-4444-555555555555"
KEY = "runner-key"


class FakePlatform:
    """The Platform's runner routes: one queued job, then none."""

    def __init__(self, request, path: Path, *, dataset_status: int = 200):
        self.body = {"job_id": JOB_ID, "request": request.model_dump(mode="json", by_alias=True)}
        self.data = path.read_bytes()
        self.dataset_status = dataset_status
        self.queued = True
        self.results: list[dict] = []
        self.keys: set[str | None] = set()

    def handle(self, http: httpx.Request) -> httpx.Response:
        self.keys.add(http.headers.get(wire.SERVICE_KEY_HEADER))
        if http.url.path == wire.RUNNER_CLAIM:
            if not self.queued:
                return httpx.Response(204)
            self.queued = False
            return httpx.Response(200, json=self.body)
        if http.url.path == wire.RUNNER_DATASET.format(job_id=JOB_ID):
            if self.dataset_status != 200:
                return httpx.Response(self.dataset_status, json={"code": "X", "message": "no"})
            return httpx.Response(200, content=self.data)
        if http.url.path == wire.RUNNER_RESULT.format(job_id=JOB_ID):
            self.results.append(json.loads(http.content))
            return httpx.Response(200, json={"job_id": JOB_ID, "state": "finished"})
        return httpx.Response(404)


def worker(platform, workdir) -> Worker:
    client = httpx.Client(
        base_url="http://platform",
        headers={wire.SERVICE_KEY_HEADER: KEY},
        transport=httpx.MockTransport(platform.handle),
    )
    return Worker(client, workdir)


@pytest.fixture
def job(dataset):
    path, sha256, card = dataset
    return make_request(card, sha256, [experiment()]), path


def test_the_worker_claims_downloads_computes_and_posts(job, tmp_path):
    request, path = job
    platform = FakePlatform(request, path)
    workdir = tmp_path / "work"
    runner = worker(platform, workdir)
    assert runner.run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done"
    assert posted["rows"][0]["status"] == "computed"
    assert platform.keys == {KEY}
    assert list(workdir.iterdir()) == []  # the data file is gone after the job
    assert runner.run_once() is False  # the next claim finds no job (204)


def test_a_failed_download_posts_a_technical_failure_and_the_loop_goes_on(job, tmp_path):
    request, path = job
    platform = FakePlatform(request, path, dataset_status=500)
    runner = worker(platform, tmp_path / "work")
    assert runner.run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "failed_technical"
    assert posted["error"] == "HTTPStatusError in download"
    assert list((tmp_path / "work").iterdir()) == []


def test_a_changed_file_posts_snapshot_changed(job, tmp_path):
    request, path = job
    other = tmp_path / "other.csv"
    other.write_bytes(path.read_bytes() + b"\n")
    platform = FakePlatform(request, other)
    worker(platform, tmp_path / "work").run_once()
    assert platform.results[0]["status"] == "snapshot_changed"


def test_an_unreadable_file_is_a_technical_failure(job, tmp_path):
    request, path = job
    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"")
    request = request.model_copy(update={"snapshot_sha256": hashlib.sha256(b"").hexdigest()})
    platform = FakePlatform(request, broken)
    worker(platform, tmp_path / "work").run_once()
    assert platform.results[0]["status"] == "failed_technical"
    assert platform.results[0]["error"] == "TableError in execute"


def test_a_request_that_does_not_validate_is_reported(job, tmp_path):
    request, path = job
    platform = FakePlatform(request, path)
    platform.body["request"]["kind"] = "profile"
    worker(platform, tmp_path / "work").run_once()
    assert platform.results[0]["error"] == "ValidationError in claim"


def test_settings_need_the_three_variables():
    env = {"RUNNER_PLATFORM_URL": "http://p/", "RUNNER_SERVICE_KEY": "k", "RUNNER_WORKDIR": "w"}
    settings = Settings.from_environment(env)
    assert settings.platform_url == "http://p" and settings.workdir == Path("w")
    with pytest.raises(SettingsError, match="RUNNER_SERVICE_KEY"):
        Settings.from_environment({k: v for k, v in env.items() if k != "RUNNER_SERVICE_KEY"})


def test_the_loop_clears_leftover_files_but_keeps_the_folder(job, tmp_path):
    request, path = job
    platform = FakePlatform(request, path)
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "old-job-survey.csv").write_text("left by a crashed run")
    runner = worker(platform, workdir)
    runner.run_forever(stop=lambda: not platform.queued)
    assert workdir.is_dir() and list(workdir.iterdir()) == []


def test_a_dry_run_job_never_calls_the_dataset_route(dataset, tmp_path):
    _, _, card = dataset
    request = make_dry_run_request(card, [experiment(), experiment("E2", outcome=["absent"])])
    path = tmp_path / "unused.csv"
    path.write_bytes(b"")
    platform = FakePlatform(request, path)
    calls: list[str] = []
    inner = platform.handle

    def handle(http):
        calls.append(http.url.path)
        if http.url.path == wire.RUNNER_DATASET.format(job_id=JOB_ID):
            raise AssertionError("a dry run asked for the dataset")
        return inner(http)

    client = httpx.Client(
        base_url="http://platform",
        headers={wire.SERVICE_KEY_HEADER: KEY},
        transport=httpx.MockTransport(handle),
    )
    assert Worker(client, tmp_path / "work").run_once() is True
    (posted,) = platform.results
    assert posted["status"] == "done"
    assert wire.RUNNER_DATASET.format(job_id=JOB_ID) not in calls
    computed, missing = posted["rows"]
    assert computed["status"] == "computed" and computed["estimate"] is None
    assert missing["reason"] == "missing_variable"
