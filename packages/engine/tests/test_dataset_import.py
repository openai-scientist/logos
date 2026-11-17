"""Dataset import and artifact download through the Platform client and a step's context."""

import json

import httpx
from logos_contract import ArtifactRef, DatasetImport, Phase

from logos_engine import EngineSpec, Step, StepResult
from logos_engine.publish import PlatformClient, PlatformError
from logos_engine.testing import EngineHarness, FakeLLMFactory, FakePlatform
from logos_engine.testing.harness import SERVICE_KEY

BASE = "http://platform.test/api/internal/engines/dataset/runs/sr-1"
BODY = DatasetImport(
    source="zenodo",
    record_id="42",
    file_url="https://zenodo.org/records/42/files/d.csv",
    filename="d.csv",
    title="Survey",
    source_url="https://zenodo.org/records/42",
)
REF = {
    "artifact_id": "a1",
    "schema": "dataset.table/v1",
    "version": 1,
    "sha256": "a" * 64,
    "download_url": "/inputs/a1",
    "primary": False,
}


def _client(handler) -> PlatformClient:
    return PlatformClient(BASE, "k", transport=httpx.MockTransport(handler), base_delay=0)


async def test_import_posts_the_body_under_the_stage_run_and_returns_the_ref():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(201, json=REF)

    ref = await _client(handler).import_dataset(BODY)
    assert isinstance(ref, ArtifactRef) and ref.artifact_id == "a1"
    method, path, body = seen[0]
    assert (method, path) == ("POST", "/api/internal/engines/dataset/runs/sr-1/dataset-import")
    assert body["file_url"] == BODY.file_url and body["source"] == "zenodo"


class ImportPlatform(FakePlatform):
    def __init__(self, content: bytes, sha256: str | None = None):
        super().__init__(SERVICE_KEY)
        self.ref = self.add_input("dataset.table/v1", content)
        if sha256:
            self.ref["sha256"] = sha256
        self.transport = httpx.MockTransport(self._route)

    def _route(self, request):
        if request.url.path.endswith("/dataset-import"):
            return httpx.Response(201, json=self.ref)
        return self._handle(request)


def _spec(step) -> EngineSpec:
    return EngineSpec(
        engine_key="im",
        version="1",
        steps=[Step("s0", "S0", Phase.drafting, step)],
        primary_artifact="out.md",
        output_schemas={"out.md": "im.out/v1"},
    )


async def _drive(tmp_path, platform, step) -> None:
    harness = EngineHarness(_spec(step), tmp_path / "runs", client_factory=FakeLLMFactory({}))
    harness.platform = platform
    async with harness as h:
        run_id = await h.create("auto")
        await h.wait_phase(run_id, "published")


async def test_download_blocking_raises_on_a_sha256_mismatch(tmp_path):
    errors = []

    def step(ctx):
        ref = ctx.import_dataset_blocking(BODY)
        try:
            ctx.download_blocking(ref)
        except PlatformError as exc:
            errors.append(str(exc))
        return StepResult(outputs={"out.md": "ok"})

    await _drive(tmp_path, ImportPlatform(b"x", sha256="b" * 64), step)
    assert errors == ["input artifact does not match its sha256"]
