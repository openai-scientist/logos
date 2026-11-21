"""Public data: when a search is allowed, which candidates may be imported, and what a search
records when it fails."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

import pytest
from logos_contract.actions import Level
from logos_contract.artifacts.discovery import Candidate, CandidateFile
from logos_contract.base import InteractionMode
from logos_engine.context import AskOption
from logos_engine.harness import Workspace, bound_workspace
from logos_engine.publish import PlatformError

from logos_dataset.plain import CONFIRMS_TERMS, kept_or_original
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
from tests.support import StubCtx, as_researcher, call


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


UNREAD = "Licence of the Institute of Things"  # terms the Platform does not recognise


@pytest.mark.parametrize(
    ("licence", "by_researcher", "confirmed"),
    [
        ("CC-BY-4.0", False, False),  # recognised terms need no confirmation
        (UNREAD, True, True),  # the researcher approved a question that named the terms
        (UNREAD, False, None),  # no researcher answered: nothing is sent
    ],
)
def test_only_the_researcher_confirms_terms_the_platform_does_not_recognise(
    licence, by_researcher, confirmed
):
    """What reaches the Platform's import gate: the engine sends a confirmation of unread terms
    only as the researcher's answer, never as a default, and passes on the md5 the repository
    published, which is the only digest most repositories publish."""
    ctx, ws = empty()
    md5 = "c" * 32
    file = CandidateFile(
        url="https://zenodo.org/files/C1.csv", filename="s.csv", format="csv", published_md5=md5
    )
    searched(ws, candidate("C1", license=licence, file=file))
    sent: list[Any] = []

    def import_dataset_blocking(body: Any) -> Any:
        sent.append(body)
        raise PlatformError("refused", code="IMPORT_DOWNLOAD_FAILED")

    ctx.import_dataset_blocking = import_dataset_blocking  # type: ignore[attr-defined]
    with as_researcher() if by_researcher else nullcontext():
        call(ctx, ws, "import_public_dataset", candidate_id="C1", reason="x" * 12)

    if confirmed is None:
        assert sent == []
        return
    assert [(body.licence_confirmed, body.published_md5) for body in sent] == [(confirmed, md5)]


@pytest.mark.parametrize(
    ("rewritten", "kept"),
    [
        (f"{CONFIRMS_TERMS} Use the Survey C1 file as the run's dataset?", True),
        ("Use the Survey C1 file as the run's dataset?", False),  # the statement was dropped
    ],
)
def test_a_plain_rewrite_keeps_what_approving_an_import_records(rewritten, kept):
    """The import sends the researcher's approval as their statement about the terms, so the
    question they approve has to say so: a rewrite without the sentence is not shown."""
    question = f"Import C1 from Zenodo as the run's dataset? {CONFIRMS_TERMS}"
    options = [
        AskOption(id="approve", label="Import it (recommended)", description="Use this file."),
        AskOption(id="reject", label="Do not import", description="Pick another one."),
    ]
    said = {"question": rewritten, "options": [o.model_dump() for o in options]}
    shown, _ = kept_or_original(question, options, "Import", said)
    assert shown == (rewritten if kept else question)
