"""Integration tests against an explicitly supplied, migrated scratch PostgreSQL."""

import hashlib
import json
import os
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

import app


@pytest.mark.skipif(not os.getenv("PAPERS_TEST_DATABASE_URL"), reason="needs a scratch PostgreSQL")
def test_durable_index_scope_retrieval_and_deletion(monkeypatch):
    url = os.environ["PAPERS_TEST_DATABASE_URL"]
    monkeypatch.setenv("PAPERS_DATABASE_URL", url)
    monkeypatch.setenv("PAPERS_SERVICE_TOKEN", "test-only-token")
    tenant, user, project_a, project_b, file_a, file_b, file_c = (uuid4() for _ in range(7))
    content = b"hello paper source"
    digest = hashlib.sha256(content).hexdigest()
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO tenants(id,name,data_region,state) VALUES (%s,%s,'test','active')",
            (tenant, str(tenant)),
        )
        cur.execute(
            "INSERT INTO users(id,email,email_normalized,tenant_id) VALUES (%s,%s,%s,%s)",
            (user, f"{user}@example.com", f"{user}@example.com", tenant),
        )
        for project in (project_a, project_b):
            cur.execute(
                "INSERT INTO projects(id,name,status,owner_user_id,tags,tenant_id) "
                "VALUES (%s,'test','draft',%s,'[]',%s)",
                (project, user, tenant),
            )
        for project, file_id in ((project_a, file_a), (project_b, file_b), (project_a, file_c)):
            cur.execute(
                """INSERT INTO project_files(id,project_id,kind,original_filename,content_type,
                storage_key,size_bytes,sha256,created_by_user_id) VALUES
                (%s,%s,'text','test.md','text/plain',%s,%s,%s,%s)""",
                (file_id, project, str(file_id), len(content), digest, user),
            )
            cur.execute(
                "INSERT INTO document_classifications(project_file_id,sha256,status,attempts,confirmed_type,updated_at) "
                "VALUES (%s,%s,'uncertain',0,'paper',now())",
                (file_id, digest),
            )

    class Embeddings:
        def embed(self, texts, batch_size=32):
            for _ in texts:
                yield [1.0] + [0.0] * 383

        def query_embed(self, _text):
            yield [1.0] + [0.0] * 383

    import parser

    def fake_parse(path, *, project_id, file_id):
        node = SimpleNamespace(
            node_id=f"{project_id}:{file_id}:0",
            text="hello paper source",
            metadata={
                "file_id": file_id,
                "project_id": project_id,
                "page": 1,
                "page_width": 612,
                "page_height": 792,
                "chunk_index": 0,
                "bboxes": [],
            },
        )
        return [node], {}

    monkeypatch.setattr(parser, "parse_paper", fake_parse)
    monkeypatch.setattr(app, "embedding_model", lambda *args, **kwargs: Embeddings())
    try:
        # Without entering TestClient's lifespan, calls below claim jobs explicitly.
        http = TestClient(app.app)
        assert http.post("/retrieve", json={}).status_code == 401
        headers = {"X-Papers-Token": "test-only-token"}
        for project, file_id in ((project_a, file_a), (project_b, file_b), (project_a, file_c)):
            response = http.post(
                "/index",
                headers=headers,
                data={
                    "project_id": str(project),
                    "file_id": str(file_id),
                    "sha256": digest,
                    "provider": "openai" if file_id == file_c else "huggingface",
                    "model": "text-embedding-3-small" if file_id == file_c else "org/model-a",
                },
                files={"file": ("test.md", content)},
            )
            assert response.status_code == 202, response.text
            if file_id == file_b:

                class QuotaFailure(Embeddings):
                    def embed(self, texts, batch_size=32):
                        raise RuntimeError("simulated HTTP 429")

                monkeypatch.setattr(app, "embedding_model", lambda *args, **kwargs: QuotaFailure())
                assert app.process_one()
                with psycopg.connect(url) as conn:
                    row = conn.execute(
                        "SELECT status,attempts,next_run_at > now() FROM papers.jobs "
                        "WHERE file_id=%s",
                        (file_id,),
                    ).fetchone()
                    assert row == ("queued", 1, True)
                    conn.execute(
                        "UPDATE papers.jobs SET next_run_at=now() WHERE file_id=%s", (file_id,)
                    )
                monkeypatch.setattr(app, "embedding_model", lambda *args, **kwargs: Embeddings())
            assert app.process_one()
        result = http.post(
            "/retrieve",
            headers=headers,
            json={
                "project_id": str(project_a),
                "file_ids": [str(file_a), str(file_b)],
                "question": "hello",
            },
        )
        assert result.status_code == 409  # cross-project IDs never broaden scope
        queried = []

        def track(provider=None, model=None, *args):
            queried.append((provider, model))
            return Embeddings()

        monkeypatch.setattr(app, "embedding_model", track)
        mixed = http.post(
            "/retrieve",
            headers=headers,
            json={
                "project_id": str(project_a),
                "file_ids": [str(file_a), str(file_c)],
                "question": "hello",
            },
        )
        assert sorted(queried) == [
            ("huggingface", "org/model-a"),
            ("openai", "text-embedding-3-small"),
        ]
        assert {item["file_id"]: item["pipeline_version"] for item in mixed.json()["items"]} == {
            str(file_a): app.pipeline_for("huggingface", "org/model-a"),
            str(file_c): app.pipeline_for("openai", "text-embedding-3-small"),
        }
        result = http.post(
            "/retrieve",
            headers=headers,
            json={"project_id": str(project_a), "file_ids": [str(file_a)], "question": "hello"},
        )
        assert result.status_code == 200, result.text
        assert [item["file_id"] for item in result.json()["items"]] == [str(file_a)]
        assert (
            http.delete(
                f"/files/{file_a}", headers=headers, params={"project_id": str(project_a)}
            ).status_code
            == 204
        )
        with psycopg.connect(url) as conn:
            assert (
                conn.execute(
                    "SELECT count(*) FROM papers.chunks WHERE file_id=%s", (file_a,)
                ).fetchone()[0]
                == 0
            )
    finally:
        with psycopg.connect(url) as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM project_files WHERE id IN (%s,%s,%s)", (file_a, file_b, file_c)
            )
            cur.execute("DELETE FROM projects WHERE id IN (%s,%s)", (project_a, project_b))
            cur.execute("DELETE FROM users WHERE id=%s", (user,))
            cur.execute("DELETE FROM tenants WHERE id=%s", (tenant,))


def test_index_rejects_unsupported_and_oversized_without_database(monkeypatch):
    monkeypatch.setenv("PAPERS_SERVICE_TOKEN", "test-only-token")
    http = TestClient(app.app)
    headers = {"X-Papers-Token": "test-only-token"}
    ids = {"project_id": str(uuid4()), "file_id": str(uuid4()), "sha256": "0" * 64}
    assert (
        http.post(
            "/index", headers=headers, data=ids, files={"file": ("file.xls", b"x")}
        ).status_code
        == 415
    )
    assert (
        http.post(
            "/index",
            headers=headers,
            data=ids,
            files={"file": ("file.csv", b"x" * (app.TABLE_MAX_BYTES + 1))},
        ).status_code
        == 413
    )


def test_retrieval_scopes_and_returns_locator(monkeypatch):
    project, file_id = uuid4(), uuid4()
    calls = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql, params):
            calls.append((sql, params))

        def fetchone(self):
            return (1,)

        def fetchall(self):
            if "array_agg" in calls[-1][0]:
                return [(app.pipeline_for(app.DEFAULT_PROVIDER, app.DEFAULT_MODEL), [file_id])]
            return [
                (
                    "chunk",
                    "age | Age",
                    {"file_id": str(file_id), "page": None, "locator": {"type": "row", "row": 2}},
                    "hash",
                    app.pipeline_for(app.DEFAULT_PROVIDER, app.DEFAULT_MODEL),
                    0.1,
                    0.9,
                    None,
                )
            ]

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return Cursor()

    class Embeddings:
        def query_embed(self, question):
            return iter([[1.0]])

    monkeypatch.setattr(app, "connect", Connection)
    monkeypatch.setattr(app, "embedding_model", lambda *args, **kwargs: Embeddings())
    result = app.retrieve(app.Retrieval(project_id=project, file_ids=[file_id], question="age"))
    assert result["items"][0]["locator"] == {"type": "row", "row": 2}
    assert result["items"][0]["page"] is None
    assert all(params[0] == project and params[1] == [file_id] for _, params in calls)


def test_worker_indexes_non_paper_reference_offline(monkeypatch):

    project, file_id = uuid4(), uuid4()
    content = b"name,description\nage,Age in years\n"
    sha = hashlib.sha256(content).hexdigest()
    statements = []

    class Cursor:
        rowcount = 1

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, sql, params=None):
            self.sql = sql
            statements.append((sql, params))

        def fetchone(self):
            if "SELECT j.file_id" in self.sql:
                return (
                    file_id,
                    project,
                    sha,
                    app.pipeline_for(app.DEFAULT_PROVIDER, app.DEFAULT_MODEL),
                    "dictionary.csv",
                    content,
                )
            return (1,)

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def cursor(self):
            return Cursor()

    class Embeddings:
        def embed(self, texts, batch_size=32):
            return iter([[1.0] for _ in texts])

    monkeypatch.setattr(app, "connect", Connection)
    monkeypatch.setattr(app, "embedding_model", lambda *args, **kwargs: Embeddings())
    assert app.process_one()
    inserts = [params for sql, params in statements if "INSERT INTO papers.chunks" in sql]
    assert len(inserts) == 2
    assert '"row": 2' in inserts[1][6]
    assert inserts[1][1:3] == (project, file_id)
    assert not any("confirmed_type" in sql for sql, _ in statements)


def test_embedding_contract(monkeypatch):
    config = {"provider": "openai", "model": "text-embedding-3-small", "base_url": None,
              "keys": {"openai": "sk-secret", "huggingface": "hf-token"}}  # fmt: skip
    monkeypatch.setattr(app, "_settings_cache", (1e18, config))
    settings = app.embedding_settings()
    assert "sk-secret" not in str(settings) and "hf-token" not in str(settings)
    assert settings == {
        "provider": "openai",
        "model": "text-embedding-3-small",
        "dimensions": 384,
        "keys_configured": ["huggingface", "openai"],
    }
    for provider, model in (
        ("huggingface", "BAAI/bge-small-en-v1.5"),
        ("openai", "text-embedding-3-small"),
        ("gemini", "gemini-embedding-001"),
        ("jina", "jina-embeddings-v3"),
        ("openai_compatible", "nomic-embed-text:latest"),
    ):
        assert app.parse_pipeline(app.pipeline_for(provider, model)) == (provider, model)
    monkeypatch.setattr(app, "embedding_model", lambda *args: args)
    assert app.model_for_pipeline(app.pipeline_for("gemini", "gemini-embedding-001")) == (
        "gemini",
        "gemini-embedding-001",
    )
    for old in ("old", "docling-2.157-ocr0-table-accurate-hybrid512-bge-small-en-v1.5-384-v1"):
        with pytest.raises(app.HTTPException, match="Unknown embedding"):
            app.model_for_pipeline(old)
    for size in (384, 768):

        def sample(_text, size=size):
            return iter([[1.0] * size])

        model = SimpleNamespace(embed=sample, query_embed=sample, model="m", provider="openai")
        monkeypatch.setattr(app, "embedding_model", lambda *args, model=model: model)
        if size == 384:
            assert app.test_embedding()["provider"] == "openai"
        else:
            with pytest.raises(app.HTTPException, match="768 dimensions"):
                app.test_embedding()


class Answer:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self):
        return self.body


def test_settings_come_from_management_and_each_provider_is_called_its_way(monkeypatch):
    calls = []
    answers = {
        "internal/papers/embedding": {
            "provider": "openai",
            "model": "text-embedding-3-small",
            "base_url": "http://ollama:11434/v1",
            "keys": {
                "openai": "sk-key",
                "huggingface": "hf-key",
                "gemini": "g-key",
                "jina": "j-key",
            },
        },
        "feature-extraction": [[3.0, 4.0], [[1.0, 0.0], [3.0, 0.0]]],
        "/embeddings": {
            "data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [2.0, 0.0]}]
        },
        ":batchEmbedContents": {"embeddings": [{"values": [0.0, 5.0]}, {"values": [5.0, 0.0]}]},
    }

    def urlopen(request, timeout):
        calls.append(request)
        key = next(k for k in answers if k in request.full_url)
        return Answer(json.dumps(answers[key]).encode())

    monkeypatch.setattr(app.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(app, "_settings_cache", None)
    monkeypatch.setenv("PAPERS_SERVICE_TOKEN", "service-token")
    monkeypatch.delenv("PAPERS_MANAGEMENT_URL", raising=False)
    assert app.embedding_config()["keys"] == {}
    with pytest.raises(app.HTTPException, match="Save a Hugging Face key"):
        app.embedding_model()

    monkeypatch.setenv("PAPERS_MANAGEMENT_URL", "http://management:8080/api/v1/")
    setting = answers["internal/papers/embedding"]
    answers["internal/papers/embedding"] = {**setting, "keys": {}, "unreadable": ["openai"]}
    with pytest.raises(app.HTTPException, match="Save a OpenAI key again"):
        app.embedding_model()
    answers["internal/papers/embedding"] = setting
    monkeypatch.setattr(app, "_settings_cache", None)
    calls.clear()
    assert app.embedding_config()["provider"] == "openai"
    app.embedding_config()  # read once, then reused
    (read,) = calls
    assert read.full_url == "http://management:8080/api/v1/internal/papers/embedding"
    assert read.headers["X-papers-token"] == "service-token"

    assert list(app.embedding_model().embed(["a", "b"])) == [[1.0, 0.0], [0.0, 1.0]]
    sent = calls[-1]
    assert sent.full_url == "https://api.openai.com/v1/embeddings"
    assert sent.headers["Authorization"] == "Bearer sk-key"
    assert json.loads(sent.data) == {
        "model": "text-embedding-3-small",
        "input": ["a", "b"],
        "dimensions": 384,
    }

    hf = app.embedding_model("huggingface", "org/sentence")
    assert list(hf.embed(["a", "b"])) == [[0.6, 0.8], [1.0, 0.0]]
    assert calls[-1].full_url == f"{app.HF_URL}/org/sentence/pipeline/feature-extraction"

    gemini = app.embedding_model("gemini", "gemini-embedding-001")
    assert list(gemini.embed(["a", "b"])) == [[0.0, 1.0], [1.0, 0.0]]
    body = json.loads(calls[-1].data)
    assert calls[-1].headers["X-goog-api-key"] == "g-key"
    assert calls[-1].full_url.endswith("/models/gemini-embedding-001:batchEmbedContents")
    assert body["requests"][0]["taskType"] == "RETRIEVAL_DOCUMENT"
    assert body["requests"][0]["outputDimensionality"] == 384

    custom = app.embedding_model("openai_compatible", "nomic-embed-text")
    list(custom.embed(["a", "b"]))
    assert calls[-1].full_url == "http://ollama:11434/v1/embeddings"
    assert "Authorization" not in calls[-1].headers
    assert (
        app.embedding_model("openai", "text-embedding-3-large", "candidate").api_key == "candidate"
    )
    with pytest.raises(app.HTTPException, match="Hugging Face model id"):
        app.embedding_model("huggingface", "not a model")


def test_a_refused_provider_call_names_the_reason(monkeypatch):
    import io
    import urllib.error

    bodies = {
        "huggingface": b'{"error": "You have exceeded your monthly included credits."}',
        "openai": b'{"error": {"message": "Incorrect API key provided."}}',
    }

    def urlopen(request, timeout):
        provider = "huggingface" if "huggingface" in request.full_url else "openai"
        status = 402 if provider == "huggingface" else 401
        raise urllib.error.HTTPError(
            request.full_url, status, "No", {}, io.BytesIO(bodies[provider])
        )

    monkeypatch.setattr(app.urllib.request, "urlopen", urlopen)
    with pytest.raises(app.HTTPException) as refused:
        list(app.HuggingFaceEmbedding("org/m", "hf-token").query_embed("q"))
    assert refused.value.status_code == 502
    assert "Hugging Face: the account has no Inference Providers credits" in refused.value.detail
    assert "exceeded your monthly included credits" in refused.value.detail
    with pytest.raises(app.HTTPException) as refused:
        list(app.OpenAIEmbedding("text-embedding-3-small", "sk").embed(["x"]))
    assert refused.value.detail == "OpenAI: the key was refused (Incorrect API key provided.)"
