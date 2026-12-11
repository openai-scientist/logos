"""Grounded answers over explicitly selected, authorized project papers."""

import re
import time
from typing import Any
from uuid import UUID

import httpx
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.explore import ask_progress
from management.papers import client, service
from management.papers.citations import normalize_citations
from management.papers.models import PaperProfile
from management.projects.models import DocumentClassification
from management.workspace.data import formulator

NOT_FOUND = "The answer cannot be found in the provided papers."
PROMPT_VERSION = "paper-answer-v1"


async def sources(db: AsyncSession, project_id: UUID, ids: list[UUID]):
    if len(ids) > 100 or len(set(ids)) != len(ids):
        raise APIError(422, "VALIDATION_ERROR", "Select at most 100 different papers")
    found = []
    for file_id in ids:
        row, file = await service.find_paper(db, project_id, file_id)
        if row.project_file_id != file_id:
            raise APIError(404, "NOT_FOUND", "Paper was not found")
        decision = await db.get(DocumentClassification, file_id)
        if decision and decision.confirmed_type == "other":
            raise APIError(409, "DOCUMENT_NOT_PAPER", "This document is not confirmed as a paper")
        found.append((row, file))
    return found


async def complete(state: Any, model: Any, system: str, prompt: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=state.settings.explorer_timeout_seconds) as http:
            response = await http.post(
                model.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {model.api_key}"},
                json={
                    "model": model.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"]).strip()
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise APIError(502, "PAPER_MODEL_ERROR", "The Explore model could not answer") from exc


async def route(state: Any, model: Any, question: str) -> str:
    decision = await complete(
        state,
        model,
        "Classify the question as data, papers, or both. Reply with exactly one word.",
        question,
    )
    choice = decision.strip().lower().strip(" .\"'")
    return choice if choice in {"data", "papers", "both"} else "both"


def support(sentence: str, chunk: str) -> str:
    words = set(re.findall(r"\b\w{3,}\b", sentence.lower()))
    evidence = set(re.findall(r"\b\w{3,}\b", chunk.lower()))
    return "strong" if words and len(words & evidence) / len(words) >= 0.25 else "weak"


def cited_sentences(text: str) -> list[str]:
    """Drop uncited sentences while retaining references following punctuation."""
    sentences = re.findall(r"(?:\d+\.\d+|[^.!?\n])+[.!?]?(?:\s*\[\d+\])*", text)
    return [sentence.strip() for sentence in sentences if re.search(r"\[\d+\]", sentence)]


def _table_separator(line: str) -> bool:
    if "|" not in line:
        return False
    cells = line.strip().strip("|").split("|")
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells)


def grounded_markdown(text: str) -> tuple[str, list[str]]:
    """Keep cited prose and table rows while preserving Markdown block structure.

    Table headers and separators are structural, and are retained only when at least one
    body row has a valid citation. The caller normalizes citations before invoking this.
    """
    lines = text.splitlines()
    output: list[str] = []
    supported: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if index + 1 < len(lines) and "|" in line and _table_separator(lines[index + 1]):
            header, separator = line, lines[index + 1]
            index += 2
            rows = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                if re.search(r"\[\d+\]", lines[index]):
                    rows.append(lines[index])
                index += 1
            if rows:
                output.extend((header, separator, *rows))
                supported.extend(rows)
            continue
        if not line.strip():
            if output and output[-1] != "":
                output.append("")
        else:
            segment = line
            if index + 1 < len(lines) and re.fullmatch(r"\s*(?:\[\d+\]\s*)+", lines[index + 1]):
                segment += "\n" + lines[index + 1]
                index += 1
            sentences = cited_sentences(segment)
            if sentences:
                indentation = line[: len(line) - len(line.lstrip())]
                output.append(indentation + " ".join(sentences))
                supported.extend(sentences)
        index += 1
    return "\n".join(output).strip(), supported


async def answer(
    state: Any,
    db: AsyncSession,
    project_id: UUID,
    ids: list[UUID],
    question: str,
    parent: Any = None,
) -> dict:
    chosen = await sources(db, project_id, ids)
    if not chosen or any(
        row.status not in ("searchable", "profiling", "ready") for row, _ in chosen
    ):
        raise APIError(409, "PAPER_NOT_SEARCHABLE", "Choose searchable papers before asking")
    snapshot = {
        str(file.id): {
            "sha256": row.sha256,
            "pipeline_version": row.pipeline_version,
            "filename": file.original_filename,
        }
        for row, file in chosen
    }
    ask_progress.emit(
        "retrieve",
        "Searching selected papers",
        [
            {"id": str(file.id), "label": file.original_filename, "kind": "paper"}
            for _, file in chosen
        ],
    )
    start = time.monotonic()
    try:
        async with client.client_for(state) as http:
            response = await http.post(
                "/retrieve",
                json={
                    "project_id": str(project_id),
                    "file_ids": [str(i) for i in ids],
                    "question": question,
                    "top_k": 6,
                },
            )
            response.raise_for_status()
            chunks = response.json()["items"]
    except httpx.HTTPError as exc:
        raise APIError(502, "PAPERS_UNAVAILABLE", "Paper service is unavailable") from exc
    for chunk in chunks:
        source = snapshot.get(str(chunk.get("file_id")))
        if (
            not source
            or chunk.get("sha256") != source["sha256"]
            or chunk.get("pipeline_version") != source["pipeline_version"]
        ):
            raise APIError(409, "PAPER_INDEX_CHANGED", "The paper index changed; ask again")
    took_ms = int((time.monotonic() - start) * 1000)
    model = await formulator.model(db, state)
    text = NOT_FOUND
    if chunks:
        ask_progress.emit("synthesize", "Generating an answer from retrieved excerpts")
        excerpts = "\n\n".join(f"[{i}] {c['content']}" for i, c in enumerate(chunks, 1))
        context = ""
        if parent is not None and parent.kind == "paper_answer" and parent.paper_answer:
            previous_snapshot = parent.paper_answer.get("snapshot", {})
            previous = previous_snapshot.get("sources", {})
            if previous and all(
                source_id in snapshot
                and source.get("sha256") == snapshot[source_id]["sha256"]
                and source.get("pipeline_version") == snapshot[source_id]["pipeline_version"]
                for source_id, source in previous.items()
            ):
                previous_answer = parent.paper_answer.get("answer", "")
                context = (
                    f"Previous question: {parent.question}\nPrevious answer: {previous_answer}\n"
                )
        text = await complete(
            state,
            model,
            "Answer only from numbered excerpts. Cite every factual sentence with [n]. "
            f"If the answer is absent, say: {NOT_FOUND} Do not invent sources.",
            f"{context}Excerpts:\n{excerpts}\n\nQuestion: {question}",
        )
    text, _ = normalize_citations(text, len(chunks))
    text, supported = grounded_markdown(text)
    if not supported:
        text = NOT_FOUND
    text, nums = normalize_citations(text, len(chunks))
    authors_by_file = {}
    for row, file in chosen:
        profile = await db.get(PaperProfile, file.id)
        if profile and profile.sha256 == row.sha256:
            authors = profile.profile.get("authors", [])
            if isinstance(authors, list) and all(isinstance(author, str) for author in authors):
                authors_by_file[str(file.id)] = authors
    citations = []
    for n in nums:
        chunk = chunks[n - 1]
        source = snapshot[str(chunk["file_id"])]
        sentence = next((s for s in supported if f"[{n}]" in s), "")
        citations.append(
            {
                "n": n,
                "project_file_id": chunk["file_id"],
                "filename": source["filename"],
                "chunk_id": chunk["chunk_id"],
                "page": chunk.get("page"),
                "bboxes": chunk.get("bboxes", []),
                "page_width": chunk.get("page_width"),
                "page_height": chunk.get("page_height"),
                "quote": chunk["content"][:500],
                "score": chunk["score"],
                "support": support(sentence, chunk["content"]),
                "section_heading": " > ".join(chunk.get("headings") or []) or None,
                **(
                    {"authors": authors_by_file[str(chunk["file_id"])]}
                    if str(chunk["file_id"]) in authors_by_file
                    else {}
                ),
            }
        )
    return {
        "answer": text,
        "citations": citations,
        "not_found": not bool(citations),
        "answered_from": "papers",
        "source_file_ids": list(snapshot),
        "sources_snapshot": [
            {
                "project_file_id": file_id,
                "sha256": source["sha256"],
                "pipeline_version": source["pipeline_version"],
            }
            for file_id, source in snapshot.items()
        ],
        "retrieval": {"top_k": 6, "took_ms": took_ms},
        "snapshot": {
            "source_file_ids": list(snapshot),
            "sources": snapshot,
            "retrieved_chunk_ids": [
                {
                    "chunk_id": c["chunk_id"],
                    "score": c["score"],
                    "vector_similarity": c.get("vector_similarity"),
                    "fts_rank": c.get("fts_rank"),
                }
                for c in chunks
            ],
            "model": model.model,
            "prompt_version": PROMPT_VERSION,
            "answered_from": "papers",
        },
    }
