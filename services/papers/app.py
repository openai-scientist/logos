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
import re
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID, uuid4

import psycopg
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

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


#: Every document is embedded through the Hugging Face Inference API with the admin's token and
#: model, both read from management. The store keeps 384 dimensions, so only such models fit.
DIMENSIONS = 384
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
HF_URL = os.environ.get(
    "PAPERS_HF_INFERENCE_URL", "https://router.huggingface.co/hf-inference/models"
).rstrip("/")
PIPELINE_PREFIX = "docling-2.157-ocr0-table-accurate-hybrid512-hf:"
PIPELINE_SUFFIX = f"-{DIMENSIONS}-v2"
MODEL_ID = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}$")
#: How long the token and model read from management are reused before they are read again.
SETTINGS_TTL_SECONDS = 60
_settings_cache: tuple[float, dict] | None = None


def pipeline_for(model: str) -> str:
    return f"{PIPELINE_PREFIX}{model}{PIPELINE_SUFFIX}"


def embedding_config() -> dict:
    """{"api_key", "model"} as the admin saved them in management (PAPERS_MANAGEMENT_URL). A
    failed read keeps the last answer it had."""
    global _settings_cache
    now = time.monotonic()
    if _settings_cache and now - _settings_cache[0] < SETTINGS_TTL_SECONDS:
        return _settings_cache[1]
    base = os.environ.get("PAPERS_MANAGEMENT_URL", "").strip().rstrip("/")
    if not base:
        return {"api_key": None, "model": DEFAULT_MODEL}
    request = urllib.request.Request(
        f"{base}/internal/papers/embedding",
        headers={"X-Papers-Token": os.environ.get("PAPERS_SERVICE_TOKEN", "")},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:  # noqa: S310 - internal URL
            answer = json.loads(response.read())
    except (OSError, ValueError):
        logger.warning("Could not read the embedding settings from management")
        return _settings_cache[1] if _settings_cache else {"api_key": None, "model": DEFAULT_MODEL}
    config = {
        "api_key": answer.get("api_key") or None,
        "model": answer.get("model") or DEFAULT_MODEL,
    }
    _settings_cache = (now, config)
    return config


def hf_reason(status: int) -> str:
    """What a Hugging Face Inference API status means for the admin."""
    return {
        401: "the token was refused",
        403: 'the token may not call Inference Providers; give it the "Make calls to '
        'Inference Providers" permission',
        404: "the model was not found or does not serve feature extraction",
        402: "the account has no Inference Providers credits left; add billing or a PRO plan "
        "on huggingface.co, or wait for the monthly credits",
        429: "the token is over its rate limit; try again later",
    }.get(status, f"HTTP {status}")


def hf_error(exc: urllib.error.HTTPError) -> str:
    """The reason for a refused call, with Hugging Face's own message when it gives one."""
    reason = hf_reason(exc.code)
    try:
        said = json.loads(exc.read() or b"{}").get("error")
    except (ValueError, AttributeError, OSError):
        said = None
    if isinstance(said, str) and said.strip():
        reason = f"{reason} ({' '.join(said.split())[:200]})"
    return f"Hugging Face: {reason}"


class HuggingFaceEmbedding:
    """Feature extraction on the Hugging Face Inference API, pooled and normalized to unit length."""

    def __init__(self, model: str, api_key: str):
        if not MODEL_ID.match(model):
            raise HTTPException(422, "Enter a Hugging Face model id such as BAAI/bge-small-en-v1.5")
        self.model, self.api_key = model, api_key

    def _call(self, texts: list[str]) -> list[list[float]]:
        request = urllib.request.Request(
            f"{HF_URL}/{self.model}/pipeline/feature-extraction",
            data=json.dumps({"inputs": texts}).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed host
                values = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise HTTPException(502, hf_error(exc)) from exc
        if not isinstance(values, list) or len(values) != len(texts):
            raise ValueError("Unexpected feature-extraction answer")
        return [self._pool(item) for item in values]

    @staticmethod
    def _pool(item) -> list[float]:
        # A sentence model answers one vector; a token model answers one per token: mean them.
        if item and isinstance(item[0], list):
            item = [sum(column) / len(item) for column in zip(*item, strict=True)]
        norm = math.sqrt(sum(value * value for value in item)) or 1.0
        return [value / norm for value in item]

    def embed(self, texts, batch_size=32):
        if isinstance(texts, str):
            texts = [texts]
        for offset in range(0, len(texts), batch_size):
            yield from self._call(list(texts[offset : offset + batch_size]))

    def query_embed(self, text):
        yield from self._call([text])


def embedding_model(model: str | None = None, api_key: str | None = None):
    config = embedding_config()
    key = api_key or config["api_key"]
    if not key:
        raise HTTPException(409, "Save a Hugging Face token to index documents")
    return HuggingFaceEmbedding(model or config["model"], key)


def model_for_pipeline(pipeline: str):
    if pipeline.startswith(PIPELINE_PREFIX) and pipeline.endswith(PIPELINE_SUFFIX):
        return embedding_model(pipeline[len(PIPELINE_PREFIX) : -len(PIPELINE_SUFFIX)])
    raise HTTPException(409, "Unknown embedding version. Reindex this document.")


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
    config = embedding_config()
    return {
        "model": config["model"],
        "dimensions": DIMENSIONS,
        "token_configured": bool(config["api_key"]),
    }


class EmbeddingTest(BaseModel):
    #: The model and token to test before they are saved; the configured ones otherwise.
    model: str | None = None
    api_key: str | None = None


@app.post("/embedding/test")
def test_embedding(body: EmbeddingTest | None = None):
    body = body or EmbeddingTest()
    started = time.monotonic()
    model = embedding_model(
        (body.model or "").strip() or None, (body.api_key or "").strip() or None
    )
    try:
        for values in (model.embed(["Connection test"]), model.query_embed("Connection test")):
            sample = next(iter(values))
            if not all(map(math.isfinite, sample)) or not any(sample):
                raise ValueError("Invalid embedding")
            if len(sample) != DIMENSIONS:
                raise HTTPException(
                    422,
                    f"{model.model} gives {len(sample)} dimensions; choose a {DIMENSIONS}-dimension model",
                )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, "Embedding test failed") from exc
    return {"latency_ms": round((time.monotonic() - started) * 1000), "model": model.model}


@app.post("/index", status_code=202)
async def index(
    project_id: Annotated[UUID, Form()],
    file_id: Annotated[UUID, Form()],
    sha256: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    model: Annotated[str | None, Form()] = None,
):
    model = model or embedding_config()["model"]
    if not MODEL_ID.match(model):
        raise HTTPException(422, "Unsupported embedding model")
    pipeline = pipeline_for(model)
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
