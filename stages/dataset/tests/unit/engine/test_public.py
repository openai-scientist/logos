"""Public data: when a search is allowed, which candidates may be imported, and what a search
records when it fails."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.actions import Level
from logos_contract.artifacts.discovery import Candidate, CandidateFile
from logos_contract.base import InteractionMode
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.publish import PlatformError

from logos_dataset.prelude import PRELUDE
from logos_dataset.settings import DatasetSettings
from logos_dataset.tools.public import (
    ImportArgs,
    import_hint,
    is_open_licence,
    public_data,
)
from logos_dataset.workspace import put
from tests.fakes import case_params
from tests.fixtures import pair
from tests.support import StubCtx, call


@pytest.mark.parametrize(
    ("licence", "is_open"),
    [
        ("CC-BY-4.0", True),
        ("cc by 4.0", True),
        ("CC0-1.0", True),
        ("ODbL-1.0", True),
        ("Open Government Licence v3.0", True),
        ("MIT", True),
        ("OGL-UK-3.0", True),
        ("Limited use, permission by agreement", False),  # holds the letters of mit
        ("Google terms", False),  # holds the letters of ogl
        ("CC-BY-NC-4.0", False),
        ("CC BY-ND 4.0", False),
        ("Creative Commons Attribution-NonCommercial", False),
        ("proprietary", False),
        ("", False),
        (None, False),
    ],
)
def test_only_a_public_domain_or_attribution_licence_is_open(licence, is_open):
    assert is_open_licence(licence) is is_open


def empty(settings: dict[str, Any] | None = None) -> tuple[StubCtx, Workspace]:
    """A run that came without data."""
    ctx = StubCtx(
        DatasetSettings(**(settings or {})), case_params("Does remote work raise pay?"), []
    )
    ws = Workspace(ctx)  # type: ignore[arg-type]
    for step in PRELUDE:
        step(ctx, ws)  # type: ignore[arg-type]
    return ctx, ws


def candidate(cid: str, **fields: Any) -> dict[str, Any]:
    file = CandidateFile(url=f"https://zenodo.org/files/{cid}.csv", filename="s.csv", format="csv")
    found: dict[str, Any] = {
        "candidate_id": cid,
        "source": "zenodo",
        "repository": "Zenodo",
        "record_id": cid,
        "title": f"Survey {cid}",
        "source_url": f"https://zenodo.org/records/{cid}",
        "access": "open",
        "license": "CC-BY-4.0",
        "file": file,
        "fit": "strong",
        "why": "it measures the question",
    }
    return Candidate.model_validate({**found, **fields}).model_dump(mode="json")


def searched(ws, *found: dict[str, Any]) -> None:
    brief = {"concepts": [{"name": "work", "synonyms": ["job"]}], "queries": ["work survey"]}
    candidates = {"schema": "dataset.candidates/v1", "brief": brief, "candidates": list(found)}
    record = {"id": "S1", "reason": "no_dataset", "gaps": [], "candidates": candidates}
    put(ws, "public_data", {**public_data(ws), "searches": [record]})


def run_as(ws: Workspace, mode: InteractionMode) -> None:
    """The run's request: ``light`` keeps the researcher present, ``auto`` sends them away."""
    ws.ctx.request = SimpleNamespace(  # a policy reads only these three fields
        permission_policy=None, interaction_mode=mode, stage_key="dataset"
    )


def test_an_import_asks_a_present_researcher_for_every_licence():
    _, ws = empty()
    run_as(ws, InteractionMode.light)
    searched(ws, candidate("C1"), candidate("C2", license="CC-BY-NC-4.0"))
    with bound_workspace(ws):
        assert import_hint(ImportArgs(candidate_id="C1", reason="x" * 12)) is Level.must_ask
        assert import_hint(ImportArgs(candidate_id="C2", reason="x" * 12)) is Level.must_ask


def test_an_import_while_the_researcher_is_away_asks_only_when_the_licence_is_not_open():
    _, ws = empty()
    run_as(ws, InteractionMode.auto)
    searched(ws, candidate("C1"), candidate("C2", license="CC-BY-NC-4.0"))
    with bound_workspace(ws):
        assert import_hint(ImportArgs(candidate_id="C1", reason="x" * 12)) is None
        assert import_hint(ImportArgs(candidate_id="C2", reason="x" * 12)) is Level.must_ask


class Imports:
    """The Platform's import route and download, with one failure planned for the download."""

    def __init__(self, data: bytes, fail_first_download: bool = False) -> None:
        self.data = data
        self.imported: list[str] = []
        self.bodies: list[Any] = []
        self.fail = fail_first_download

    def import_dataset_blocking(self, body: Any) -> Any:
        from logos_contract import PLATFORM_DATASET
        from logos_contract.runs import ArtifactRef

        self.imported.append(body.file_url)
        self.bodies.append(body)
        return ArtifactRef(
            artifact_id="dv-public",
            schema=PLATFORM_DATASET,
            version=1,
            sha256=hashlib.sha256(self.data).hexdigest(),
            download_url="http://platform.test/dv-public",
        )

    def download_blocking(self, _ref: Any) -> bytes:
        if self.fail:
            self.fail = False
            raise PlatformError("the download broke", "DOWNLOAD_FAILED")
        return self.data


def importing(platform: Imports, filename: str = "s.csv") -> tuple[StubCtx, Workspace]:
    ctx, ws = empty()
    ctx.import_dataset_blocking = platform.import_dataset_blocking  # type: ignore[attr-defined]
    ctx.download_blocking = platform.download_blocking  # type: ignore[attr-defined]
    file = {"url": "https://zenodo.org/files/C1", "filename": filename, "format": "csv"}
    searched(ws, candidate("C1", file=file), candidate("C2"))
    run_as(ws, InteractionMode.light)
    return ctx, ws


def test_the_digest_the_record_published_is_sent_to_the_platform_with_the_import():
    """The repository said what the file is; the Platform is the one that downloads it, so the
    claim has to travel with the request or nothing can be held to it."""
    digest = "a" * 64
    platform = Imports(pair.primary_csv())
    ctx, ws = empty()
    ctx.import_dataset_blocking = platform.import_dataset_blocking  # type: ignore[attr-defined]
    ctx.download_blocking = platform.download_blocking  # type: ignore[attr-defined]
    file = {
        "url": "https://zenodo.org/files/C1",
        "filename": "s.csv",
        "format": "csv",
        "published_sha256": digest,
    }
    searched(ws, candidate("C1", file=file))
    run_as(ws, InteractionMode.light)
    call(ctx, ws, "import_public_dataset", candidate_id="C1", reason="x" * 12)
    assert [body.published_sha256 for body in platform.bodies] == [digest]


def test_a_record_publishing_no_digest_sends_none_rather_than_an_empty_string():
    """Most portals publish nothing, and an import of one must still be made."""
    platform = Imports(pair.primary_csv())
    ctx, ws = importing(platform)
    call(ctx, ws, "import_public_dataset", candidate_id="C1", reason="x" * 12)
    assert [body.published_sha256 for body in platform.bodies] == [None]
