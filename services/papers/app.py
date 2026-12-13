"""Internal, token-protected paper indexing and retrieval service."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import os
import tempfile
import time
import urllib.request
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

import psycopg
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

EMBEDDING_PROVIDER = os.environ.get("PAPERS_EMBEDDING_PROVIDER", "local")
if EMBEDDING_PROVIDER not in ("local", "gemini"):
    raise RuntimeError("Unsupported PAPERS_EMBEDDING_PROVIDER")
Provider = Literal["local", "gemini"]
MODELS = {"local": "bge-small-en-v1.5", "gemini": "gemini-embedding-001"}
PIPELINES = {
    provider: f"docling-2.157-ocr0-table-accurate-hybrid512-{model}-384-v1"
    for provider, model in MODELS.items()
}
PIPELINE_VERSION = PIPELINES[EMBEDDING_PROVIDER]
logger = logging.getLogger("papers")

DOCUMENT_SUFFIXES = {".pdf", ".docx", ".md", ".txt", ".rst", ".tex", ".json", ".yaml", ".yml"}
TABLE_SUFFIXES = {".csv", ".tsv", ".xlsx"}
TABLE_MAX_BYTES = 5 * 1024 * 1024
MAX_BYTES = 100 * 1024 * 1024


def connect():
    return psycopg.connect(os.environ["PAPERS_DATABASE_URL"])


def authorize(x_papers_token: str = Header(default="")) -> None:
    expected = os.environ.get("PAPERS_SERVICE_TOKEN", "")
    if not expected or not hmac.compare_digest(expected, x_papers_token):
        raise HTTPException(status_code=401, detail="Unauthorized")


def vector(values) -> str:
    return "[" + ",".join(str(float(value)) for value in values) + "]"


#: How long a Gemini key read from management is reused before it is read again.
GEMINI_KEY_TTL_SECONDS = 60
_gemini_key_cache: tuple[float, str | None] | None = None


def _admin_gemini_key() -> str | None:
    """The key the admin saved in management (PAPERS_MANAGEMENT_URL), read with this service's
    token. A failed read keeps the last key it had."""
    global _gemini_key_cache
    now = time.monotonic()
    if _gemini_key_cache and now - _gemini_key_cache[0] < GEMINI_KEY_TTL_SECONDS:
        return _gemini_key_cache[1]
    base = os.environ.get("PAPERS_MANAGEMENT_URL", "").strip().rstrip("/")
    if not base:
        return None
    request = urllib.request.Request(
        f"{base}/internal/papers/gemini-key",
        headers={"X-Papers-Token": os.environ.get("PAPERS_SERVICE_TOKEN", "")},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            key = json.loads(response.read()).get("api_key") or None
    except (OSError, ValueError):
        logger.warning("Could not read the Gemini key from management")
        return _gemini_key_cache[1] if _gemini_key_cache else None
    _gemini_key_cache = (now, key)
    return key


def gemini_key() -> tuple[str | None, str | None]:
    """The Gemini key and where it comes from: PAPERS_GEMINI_API_KEY ("env") wins over the key
    the admin saved ("admin")."""
    env = os.environ.get("PAPERS_GEMINI_API_KEY", "").strip()
    if env:
        return env, "env"
    admin = _admin_gemini_key()
    return (admin, "admin") if admin else (None, None)


@lru_cache(maxsize=4)
def _gemini(api_key: str):
    return GeminiEmbedding(api_key)


@lru_cache(maxsize=1)
def _local():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name="BAAI/" + MODELS["local"])


def embedding_model(provider: Provider, api_key: str | None = None):
    if provider == "gemini":
        key = api_key or gemini_key()[0]
        if not key:
            raise HTTPException(409, "No Gemini key is configured")
        return _gemini(key)
    return _local()


def model_for_pipeline(pipeline: str):
    for provider, version in PIPELINES.items():
        if version == pipeline:
            return embedding_model(provider)
    raise HTTPException(409, "Unknown embedding version. Reindex this document.")


class GeminiEmbedding:
    """Gemini uses the same 384 dimensions as the local store."""

    def __init__(self, api_key: str):
        from google import genai

        self.client = genai.Client(api_key=api_key)

    def embed(self, texts, batch_size=32):
        from google.genai import types

        if isinstance(texts, str):
            texts = [texts]
        for offset in range(0, len(texts), batch_size):
            response = self.client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts[offset : offset + batch_size],
                config=types.EmbedContentConfig(
                    output_dimensionality=384, task_type="RETRIEVAL_DOCUMENT"
                ),
            )
            yield from (item.values for item in response.embeddings)

    def query_embed(self, text):
        from google.genai import types

        response = self.client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(output_dimensionality=384, task_type="RETRIEVAL_QUERY"),
        )
        yield from (item.values for item in response.embeddings)


def process_one() -> bool:
    """Claim one durable job, fencing stale workers with a new generation token."""
    generation = uuid4()
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""
            SELECT j.file_id, j.project_id, j.sha256, j.pipeline_version, j.filename, j.content
            FROM papers.jobs j JOIN project_files f ON f.id=j.file_id AND f.project_id=j.project_id AND f.sha256=j.sha256
            WHERE ((j.status = 'queued' AND j.next_run_at <= now())
              OR (j.status IN ('parsing', 'embedding') AND j.updated_at < now() - interval '30 minutes'))
            ORDER BY j.next_run_at FOR UPDATE OF j SKIP LOCKED LIMIT 1
        """)
        job = cur.fetchone()
        if job is None:
            return False
        file_id, project_id, sha, pipeline, filename, content = job
        cur.execute(
            """
            UPDATE papers.jobs SET status='parsing', attempts=attempts+1, generation=%s,
              updated_at=now() WHERE file_id=%s
        """,
            (generation, file_id),
        )
    try:
        from parser import parse_paper, parse_table

        suffix = Path(filename).suffix.lower()
        if suffix in (".txt", ".rst", ".tex", ".json", ".yaml", ".yml"):
            suffix = ".md"  # Docling's Markdown reader accepts the same UTF-8 source bytes.
        if suffix not in DOCUMENT_SUFFIXES | TABLE_SUFFIXES:
            raise ValueError("Unsupported file extension")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ("source" + suffix)
            path.write_bytes(bytes(content))
            if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("File hash does not match the submitted SHA-256")
            if suffix in TABLE_SUFFIXES:
                nodes, _ = parse_table(path, project_id=str(project_id), file_id=str(file_id))
            else:
                nodes, _ = parse_paper(path, project_id=str(project_id), file_id=str(file_id))
        if not nodes:
            raise ValueError("Document has no searchable text")
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE papers.jobs SET status='embedding', updated_at=now() "
                "WHERE file_id=%s AND generation=%s",
                (file_id, generation),
            )
            if cur.rowcount != 1:
                return True
        embeddings = list(
            model_for_pipeline(pipeline).embed([node.text for node in nodes], batch_size=32)
        )
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT 1 FROM papers.jobs WHERE file_id=%s AND generation=%s FOR UPDATE",
                (file_id, generation),
            )
            if not cur.fetchone():
                return True
            cur.execute(
                "DELETE FROM papers.chunks WHERE project_id=%s AND file_id=%s",
                (project_id, file_id),
            )
            for node, embedding in zip(nodes, embeddings, strict=True):
                metadata = dict(node.metadata)
                metadata["document_name"] = filename
                cur.execute(
                    """
                    INSERT INTO papers.chunks
                    (id, project_id, file_id, sha256, pipeline_version, content, metadata, embedding)
                    VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector)
                """,
                    (
                        node.node_id,
                        project_id,
                        file_id,
                        sha,
                        pipeline,
                        node.text,
                        json.dumps(metadata),
                        vector(embedding),
                    ),
                )
            cur.execute(
                """
                UPDATE papers.jobs SET status='searchable', chunk_count=%s, content=NULL,
                  last_error=NULL, updated_at=now() WHERE file_id=%s AND generation=%s
            """,
                (len(nodes), file_id, generation),
            )
    except Exception as exc:  # noqa: BLE001 - persist a failed job without stopping the worker
        logger.warning("Paper indexing failed for %s (%s)", file_id, type(exc).__name__)
        permanent = isinstance(exc, (ValueError, UnicodeError))
        safe_errors = {
            "Unsupported file extension",
            "File hash does not match the submitted SHA-256",
            "Document has no searchable text",
            "Reference table exceeds 5 MiB",
            "Reference table exceeds 10000 rows or 100 columns",
            "Reference table cell exceeds 10000 characters",
            "Invalid or oversized delimited table",
            "Excel archive exceeds safe expansion limits",
            "Invalid Excel file",
        }
        message = (
            str(exc)
            if str(exc) in safe_errors
            else f"Document indexing failed ({type(exc).__name__})"
        )
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE papers.jobs SET status=CASE WHEN NOT %s AND attempts < 3 THEN 'queued' ELSE 'failed' END,
                  next_run_at=now() + (power(2, attempts) * interval '30 seconds'),
                  last_error=%s, updated_at=now() WHERE file_id=%s AND generation=%s
            """,
                (
                    permanent,
                    message,
                    file_id,
                    generation,
                ),
            )
    return True


async def worker() -> None:
    while True:
        try:
            found = await asyncio.to_thread(process_one)
            if not found:
                await asyncio.sleep(2)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Paper job poll failed")
            await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    task = asyncio.create_task(worker())
    yield
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


app = FastAPI(lifespan=lifespan, dependencies=[Depends(authorize)])


@app.get("/embedding")
def embedding_settings():
    _, source = gemini_key()
    return {
        "default": EMBEDDING_PROVIDER,
        "models": MODELS,
        "dimensions": 384,
        "gemini_configured": source is not None,
        "gemini_key_source": source,
    }


class EmbeddingTest(BaseModel):
    #: A Gemini key to test before it is saved; the configured one otherwise.
    api_key: str | None = None


@app.post("/embedding/{provider}/test")
def test_embedding(provider: Provider, body: EmbeddingTest | None = None):
    started = time.monotonic()
    try:
        model = embedding_model(provider, (body.api_key or "").strip() or None if body else None)
        for values in (model.embed(["Connection test"]), model.query_embed("Connection test")):
            sample = next(iter(values))
            if len(sample) != 384 or not all(map(math.isfinite, sample)) or not any(sample):
                raise ValueError("Invalid embedding")
    except Exception as exc:
        raise HTTPException(502, "Embedding test failed") from exc
    return {"latency_ms": round((time.monotonic() - started) * 1000)}


@app.post("/index", status_code=202)
async def index(
    project_id: Annotated[UUID, Form()],
    file_id: Annotated[UUID, Form()],
    sha256: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    provider: Annotated[Provider | None, Form()] = None,
):
    pipeline = PIPELINES[provider or EMBEDDING_PROVIDER]
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in DOCUMENT_SUFFIXES | TABLE_SUFFIXES:
        raise HTTPException(415, "Unsupported file extension")
    limit = TABLE_MAX_BYTES if suffix in TABLE_SUFFIXES else MAX_BYTES
    content = await file.read(limit + 1)
    if len(content) > limit:
        raise HTTPException(413, "File too large")
    if hashlib.sha256(content).hexdigest() != sha256:
        raise HTTPException(400, "SHA-256 mismatch")
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT f.original_filename FROM project_files f "
            "WHERE f.id=%s AND f.project_id=%s AND f.sha256=%s FOR SHARE OF f",
            (file_id, project_id, sha256),
        )
        source = cur.fetchone()
        if not source:
            raise HTTPException(404, "File not found")
        if Path(source[0]).suffix.lower() != suffix:
            raise HTTPException(400, "File extension does not match project file")
        cur.execute(
            "SELECT project_id, sha256, pipeline_version, status FROM papers.jobs "
            "WHERE file_id=%s FOR UPDATE",
            (file_id,),
        )
        existing = cur.fetchone()
        if existing and existing[0] != project_id:
            raise HTTPException(404, "File not found")
        if (
            existing
            and existing[1:3] == (sha256, pipeline)
            and existing[3] in ("queued", "parsing", "embedding", "searchable")
        ):
            return {"status": existing[3], "pipeline_version": pipeline}
        cur.execute(
            "DELETE FROM papers.profile_vectors WHERE file_id=%s AND project_id=%s",
            (file_id, project_id),
        )
        cur.execute(
            """
            INSERT INTO papers.jobs (file_id, project_id, sha256, pipeline_version, filename,
                content, status, generation) VALUES (%s,%s,%s,%s,%s,%s,'queued',%s)
            ON CONFLICT (file_id) DO UPDATE SET sha256=EXCLUDED.sha256,
                pipeline_version=EXCLUDED.pipeline_version, filename=EXCLUDED.filename,
                content=EXCLUDED.content, status='queued', generation=EXCLUDED.generation,
                attempts=0, next_run_at=now(), last_error=NULL, updated_at=now()
        """,
            (
                file_id,
                project_id,
                sha256,
                pipeline,
                file.filename or "source.pdf",
                content,
                uuid4(),
            ),
        )
    return {"status": "queued", "pipeline_version": pipeline}


@app.get("/index/{file_id}")
def status(file_id: UUID, project_id: UUID):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT status, chunk_count, last_error, sha256, pipeline_version "
            "FROM papers.jobs WHERE file_id=%s AND project_id=%s",
            (file_id, project_id),
        )
        row = cur.fetchone()
    if not row:
        raise HTTPException(404, "File not found")
    return dict(zip(("status", "chunk_count", "error", "sha256", "pipeline_version"), row))


@app.delete("/files/{file_id}", status_code=204)
def delete(file_id: UUID, project_id: UUID):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "DELETE FROM papers.jobs WHERE file_id=%s AND project_id=%s", (file_id, project_id)
        )
        cur.execute(
            "DELETE FROM papers.chunks WHERE file_id=%s AND project_id=%s", (file_id, project_id)
        )
        cur.execute(
            "DELETE FROM papers.profile_vectors WHERE file_id=%s AND project_id=%s",
            (file_id, project_id),
        )


class Retrieval(BaseModel):
    project_id: UUID
    file_ids: list[UUID] = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=6, ge=1, le=30)


class ProfileEmbedding(BaseModel):
    project_id: UUID
    sha256: str = Field(min_length=64, max_length=64)
    summary: str = Field(max_length=4000)


def rerank(items: list[dict]) -> list[dict]:
    """Identity hook for future retrieval experiments; retain the original fusion scores."""
    return items


@app.post("/profile-input/{file_id}")
def profile_input(file_id: UUID, project_id: UUID):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.id, c.content, c.metadata FROM papers.chunks c JOIN papers.jobs j
              ON c.file_id=j.file_id AND c.project_id=j.project_id AND c.sha256=j.sha256
                 AND c.pipeline_version=j.pipeline_version
            WHERE c.project_id=%s AND c.file_id=%s AND j.status='searchable'
            ORDER BY (c.metadata->>'chunk_index')::integer
        """,
            (project_id, file_id),
        )
        rows = cur.fetchall()
    if not rows:
        raise HTTPException(404, "Searchable paper not found")
    selected = []
    remaining = 32000
    for i, (chunk_id, content, metadata) in enumerate(rows):
        headings = " ".join(metadata.get("headings") or []).lower()
        if (
            i >= 3
            and metadata.get("chunk_type") != "table"
            and not any(
                word in headings
                for word in ("abstract", "introduction", "conclusion", "discussion")
            )
        ):
            continue
        excerpt = content[:remaining]
        selected.append(
            {
                "chunk_id": chunk_id,
                "page": metadata.get("page"),
                "text": excerpt,
                "headings": metadata.get("headings", []),
            }
        )
        remaining -= len(excerpt)
        if remaining <= 0:
            break
    return {"items": selected}


@app.post("/profile-embedding/{file_id}", status_code=204)
def profile_embedding(file_id: UUID, body: ProfileEmbedding):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT pipeline_version FROM papers.jobs WHERE file_id=%s AND project_id=%s AND sha256=%s "
            "AND status='searchable' FOR UPDATE",
            (file_id, body.project_id, body.sha256),
        )
        job = cur.fetchone()
        if not job:
            raise HTTPException(409, "Paper index changed")
        cur.execute(
            "SELECT p.profile->>'summary' FROM paper_profiles p "
            "JOIN document_classifications c USING (project_file_id) "
            "WHERE p.project_file_id=%s AND p.sha256=%s AND c.confirmed_type='paper' FOR UPDATE",
            (file_id, body.sha256),
        )
        profile = cur.fetchone()
        if not profile or profile[0] != body.summary:
            raise HTTPException(409, "Paper profile changed")
        embedding = vector(next(iter(model_for_pipeline(job[0]).embed(body.summary))))
        cur.execute(
            """INSERT INTO papers.profile_vectors (file_id, project_id, sha256, embedding)
            VALUES (%s,%s,%s,%s::vector) ON CONFLICT (file_id) DO UPDATE SET
            sha256=EXCLUDED.sha256, embedding=EXCLUDED.embedding""",
            (file_id, body.project_id, body.sha256, embedding),
        )


@app.post("/retrieve")
def retrieve(body: Retrieval):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT pipeline_version, array_agg(file_id) FROM papers.jobs "
            "WHERE project_id=%s AND file_id=ANY(%s) AND status='searchable' GROUP BY pipeline_version",
            (body.project_id, body.file_ids),
        )
        groups = cur.fetchall()
        if sum(len(ids) for _, ids in groups) != len(set(body.file_ids)):
            raise HTTPException(409, "Paper index changed or requires reindexing")
    items = []
    for pipeline, ids in groups:
        items.extend(retrieve_group(body, pipeline, ids))
    items.sort(key=lambda item: (-item["score"], item["chunk_id"]))
    return {"items": rerank(items[: body.top_k])}


def retrieve_group(body: Retrieval, pipeline: str, ids: list[UUID]):
    query_vector = vector(next(iter(model_for_pipeline(pipeline).query_embed(body.question))))
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            """
            WITH scoped AS (SELECT c.* FROM papers.chunks c JOIN papers.jobs j
                  ON c.file_id=j.file_id AND c.project_id=j.project_id AND c.sha256=j.sha256
                    AND c.pipeline_version=j.pipeline_version
                  WHERE c.project_id=%s AND c.file_id = ANY(%s) AND j.status='searchable'
                    AND j.pipeline_version=%s),
            dense AS (SELECT id, row_number() OVER (ORDER BY embedding <=> %s::vector) AS rank,
                             1 - (embedding <=> %s::vector) AS similarity
                      FROM scoped ORDER BY embedding <=> %s::vector LIMIT 90),
            sparse AS (SELECT id, row_number() OVER (ORDER BY ts_rank(search, q) DESC) AS rank,
                              ts_rank(search, q) AS text_rank
                       FROM scoped, plainto_tsquery('english', %s) q WHERE search @@ q
                       ORDER BY ts_rank(search, q) DESC LIMIT 90),
            fused AS (SELECT id, sum(score) AS score FROM (
                SELECT id, 1.0/(60+rank) AS score FROM dense UNION ALL
                SELECT id, 1.0/(60+rank) AS score FROM sparse) ranks GROUP BY id)
            SELECT c.id, c.content, c.metadata, c.sha256, c.pipeline_version, fused.score,
                   dense.similarity, sparse.text_rank
            FROM fused JOIN scoped c ON c.id=fused.id
              LEFT JOIN dense ON dense.id=c.id LEFT JOIN sparse ON sparse.id=c.id
            ORDER BY fused.score DESC, c.id LIMIT %s
        """,
            (
                body.project_id,
                ids,
                pipeline,
                query_vector,
                query_vector,
                query_vector,
                body.question,
                body.top_k,
            ),
        )
        rows = cur.fetchall()
    return [
        {
            "chunk_id": row[0],
            "content": row[1],
            **row[2],
            "sha256": row[3],
            "pipeline_version": row[4],
            "score": float(row[5]),
            "vector_similarity": float(row[6]) if row[6] is not None else None,
            "fts_rank": float(row[7]) if row[7] is not None else None,
        }
        for row in rows
    ]
