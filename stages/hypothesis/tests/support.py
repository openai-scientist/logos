"""Read what an engine run left on disk: step outputs, and the stage-numbered view of them."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from logos_engine.testing import EngineHarness

from logos_hypothesis.literature.models import Author, Paper, SourceRecord
from logos_hypothesis.literature.providers.openalex import OpenAlexProvider
from logos_hypothesis.literature.providers.semantic_scholar import SemanticScholarProvider
from logos_hypothesis.literature.search import MultiSourceSearch
from logos_hypothesis.steps import ORDER
from logos_hypothesis.storage.artifacts import ArtifactStore
from logos_hypothesis.workspace import split_file_name


def step_dir(h: EngineHarness, run_id: str, step: str) -> Path:
    return h.runs_root / run_id / "steps" / f"{ORDER.index(step) + 1:02d}-{step}"


def output(h: EngineHarness, run_id: str, step: str, name: str) -> bytes:
    return (step_dir(h, run_id, step) / name).read_bytes()


def output_json(h: EngineHarness, run_id: str, step: str, name: str) -> Any:
    return json.loads(output(h, run_id, step, name))


def stage_files(h: EngineHarness, run_id: str, dest: Path) -> ArtifactStore:
    """The files of every step as ``stage-NN/<path>``, the layout the contract checks read."""
    art = ArtifactStore(dest)
    for step in ORDER:
        for path in sorted(step_dir(h, run_id, step).glob("s[0-9][0-9].*")):
            stage, relpath = split_file_name(path.name)
            art.write_text(stage, relpath, path.read_text(encoding="utf-8"))
    return art


async def published(h: EngineHarness, run_id: str) -> dict[str, Any]:
    state = await h.wait_phase(run_id, "published", timeout=60)
    await h.wait_delivered(run_id)
    return state


def primary(h: EngineHarness) -> tuple[Any, dict[str, Any]]:
    found = [(m, json.loads(c)) for m, c in h.platform.artifacts.values() if m.primary]
    assert len(found) == 1
    return found[0]


async def open_gate(h: EngineHarness, run_id: str, key: str) -> dict[str, Any]:
    """Wait until the engine waits at the gate ``key`` (its id is ``<key>-<n>``)."""
    state = await h.wait_phase(run_id, "awaiting_researcher", timeout=60)
    gate = state["open_gate"]
    assert gate["gate_id"].rsplit("-", 1)[0] == key, gate["gate_id"]
    return gate


async def choose(h: EngineHarness, run_id: str, gate: dict[str, Any], option: str, **fields: Any):
    """Answer a question gate."""
    response = await h.answer(run_id, gate["gate_id"], action="answer", option_id=option, **fields)
    assert response.status_code == 200, response.text
    return response


_MECHANISMS = {
    1: "Prefrontal synaptic plasticity during slow-wave sleep restores attention",
    2: "Circadian desynchrony weakens memory encoding after irregular schedules",
    3: "Adenosine accumulation impairs neural transmission during late study hours",
}
_GAPS = {
    1: "No within-subject design around exam weeks has been published",
    2: "Objective actigraphy has not replaced self-report in these cohorts",
    3: "The interaction of sleep debt and exam timing is untested",
}


def hypothesis(i: int, **overrides: object) -> dict:
    base = {
        "id": f"H{i}", "statement": f"claim {i}", "gap_id": "G1", "evidence_refs": ["card-p-1"],
        "outcome": "score in SD units", "prediction": "> 0",
        "falsification_criteria": "Wrong if the 95% confidence interval includes zero",
        "limitations": ["observational"], "rationale": _MECHANISMS[i],
        "novelty": _GAPS[i],
    }  # fmt: skip
    return {**base, **overrides}


Handler = Callable[[httpx.Request], httpx.Response]


async def no_sleep(_: float) -> None:
    return None


def work(n: int, *, date_: str = "2020-05-01", title: str | None = None) -> dict[str, Any]:
    return {
        "id": f"https://openalex.org/W{n}",
        "title": title or f"Sleep and exam scores of students, part {n}",
        "publication_year": int(date_[:4]),
        "publication_date": date_,
        "cited_by_count": n,
        "doi": f"https://doi.org/10.5555/oa.{n}",
        "ids": {"openalex": f"https://openalex.org/W{n}"},
        "abstract_inverted_index": {"Sleep": [0], "and": [1], "exam": [2], "students": [3]},
    }


def seed(n: int, *, openalex: bool = True, doi: str = "", arxiv: str = "") -> Paper:
    records = (SourceRecord("openalex", f"https://openalex.org/W{n}"),) if openalex else ()
    return Paper(
        paper_id=f"p-{n}",
        title=f"Seed {n}",
        authors=(Author("A B"),),
        year=2021,
        doi=doi,
        arxiv_id=arxiv,
        source_records=records,
    )


def openalex_handler(seen: list[httpx.Request] | None = None) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        path, params = request.url.path, dict(request.url.params)
        if path.startswith("/works/"):  # one work: its references
            return httpx.Response(
                200,
                json={
                    "id": "https://openalex.org/W1",
                    "referenced_works": ["https://openalex.org/W10", "https://openalex.org/W11"],
                },
            )
        flt = params.get("filter", "")
        if flt.startswith("openalex:"):
            return httpx.Response(200, json={"results": [work(10), work(11)]})
        if flt.startswith("cites:"):
            return httpx.Response(200, json={"results": [work(11), work(12, date_="2031-01-01")]})
        return httpx.Response(404)

    return handler


def search_for(
    openalex: Handler | None = None, s2_handler: Handler | None = None, **kwargs: Any
) -> MultiSourceSearch:
    providers: list[Any] = []
    if openalex:
        client = httpx.AsyncClient(transport=httpx.MockTransport(openalex))
        providers.append(OpenAlexProvider(client, sleep=no_sleep, min_interval=0, max_retries=1))
    if s2_handler:
        client = httpx.AsyncClient(transport=httpx.MockTransport(s2_handler))
        providers.append(
            SemanticScholarProvider(client, sleep=no_sleep, min_interval=0, max_retries=1)
        )
    return MultiSourceSearch(providers, inter_query_delay=0, sleep=no_sleep, **kwargs)
