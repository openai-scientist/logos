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
    monkeypatch.setattr(app, "embedding_model", lambda model=None, api_key=None: Embeddings())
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
                    "model": "org/model-c" if file_id == file_c else "org/model-a",
                },
                files={"file": ("test.md", content)},
            )
            assert response.status_code == 202, response.text
            if file_id == file_b:

                class QuotaFailure(Embeddings):
                    def embed(self, texts, batch_size=32):
                        raise RuntimeError("simulated HTTP 429")

                monkeypatch.setattr(
                    app, "embedding_model", lambda model=None, api_key=None: QuotaFailure()
                )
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
                monkeypatch.setattr(
                    app, "embedding_model", lambda model=None, api_key=None: Embeddings()
                )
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

        def track(model=None, api_key=None):
            queried.append(model)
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
        assert sorted(queried) == ["org/model-a", "org/model-c"]
        assert {item["file_id"]: item["pipeline_version"] for item in mixed.json()["items"]} == {
            str(file_a): app.pipeline_for("org/model-a"),
            str(file_c): app.pipeline_for("org/model-c"),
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
                return [(app.pipeline_for(app.DEFAULT_MODEL), [file_id])]
            return [
                (
                    "chunk",
                    "age | Age",
                    {"file_id": str(file_id), "page": None, "locator": {"type": "row", "row": 2}},
                    "hash",
                    app.pipeline_for(app.DEFAULT_MODEL),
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
    monkeypatch.setattr(app, "embedding_model", lambda model=None, api_key=None: Embeddings())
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
                    app.pipeline_for(app.DEFAULT_MODEL),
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
    monkeypatch.setattr(app, "embedding_model", lambda model=None, api_key=None: Embeddings())
    assert app.process_one()
    inserts = [params for sql, params in statements if "INSERT INTO papers.chunks" in sql]
    assert len(inserts) == 2
    assert '"row": 2' in inserts[1][6]
    assert inserts[1][1:3] == (project, file_id)
    assert not any("confirmed_type" in sql for sql, _ in statements)


def test_embedding_contract(monkeypatch):
    monkeypatch.setattr(app, "_settings_cache", (1e18, {"api_key": "hf-token", "model": "org/m"}))
    assert "hf-token" not in str(app.embedding_settings())
    assert app.embedding_settings() == {
        "model": "org/m",
        "dimensions": 384,
        "token_configured": True,
    }
    monkeypatch.setattr(app, "embedding_model", lambda model=None, api_key=None: model)
    assert app.model_for_pipeline(app.pipeline_for("BAAI/bge-small-en-v1.5")) == (
        "BAAI/bge-small-en-v1.5"
    )
    for old in ("old", "docling-2.157-ocr0-table-accurate-hybrid512-bge-small-en-v1.5-384-v1"):
        with pytest.raises(app.HTTPException, match="Unknown embedding"):
            app.model_for_pipeline(old)
    for size in (384, 768):

        def sample(_text, size=size):
            return iter([[1.0] * size])

        model = SimpleNamespace(embed=sample, query_embed=sample, model="org/m")
        monkeypatch.setattr(app, "embedding_model", lambda m=None, k=None, model=model: model)
        if size == 384:
            assert app.test_embedding()["latency_ms"] >= 0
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


def test_settings_come_from_management_and_vectors_from_hugging_face(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(request)
        if "internal/papers/embedding" in request.full_url:
            return Answer(b'{"api_key": "hf-token", "model": "org/sentence"}')
        texts = json.loads(request.data)["inputs"]
        # One sentence vector for the first text, token vectors (to mean) for the rest.
        return Answer(
            json.dumps([[3.0, 4.0]] + [[[1.0, 0.0], [3.0, 0.0]]] * (len(texts) - 1)).encode()
        )

    monkeypatch.setattr(app.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(app, "_settings_cache", None)
    monkeypatch.setenv("PAPERS_SERVICE_TOKEN", "service-token")
    monkeypatch.delenv("PAPERS_MANAGEMENT_URL", raising=False)
    assert app.embedding_config() == {"api_key": None, "model": app.DEFAULT_MODEL}
    with pytest.raises(app.HTTPException, match="Hugging Face token"):
        app.embedding_model()

    monkeypatch.setenv("PAPERS_MANAGEMENT_URL", "http://management:8080/api/v1/")
    assert app.embedding_config() == {"api_key": "hf-token", "model": "org/sentence"}
    assert app.embedding_config()["model"] == "org/sentence"  # read once, then reused
    (read,) = calls
    assert read.full_url == "http://management:8080/api/v1/internal/papers/embedding"
    assert read.headers["X-papers-token"] == "service-token"

    vectors = list(app.embedding_model().embed(["a", "b"]))
    assert vectors == [[0.6, 0.8], [1.0, 0.0]]
    sent = calls[-1]
    assert sent.full_url == f"{app.HF_URL}/org/sentence/pipeline/feature-extraction"
    assert sent.headers["Authorization"] == "Bearer hf-token"
    assert app.embedding_model("org/other", "candidate").api_key == "candidate"
    with pytest.raises(app.HTTPException, match="model id"):
        app.embedding_model("not a model")


def test_a_refused_hugging_face_call_names_the_reason(monkeypatch):
    import urllib.error

    def urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(app.urllib.request, "urlopen", urlopen)
    model = app.HuggingFaceEmbedding("org/m", "hf-token")
    with pytest.raises(app.HTTPException, match="Inference Providers") as refused:
        list(model.query_embed("q"))
    assert refused.value.status_code == 502
    monkeypatch.setattr(app, "embedding_model", lambda m=None, k=None: model)
    with pytest.raises(app.HTTPException, match="Inference Providers"):
        app.test_embedding()


def test_hugging_face_out_of_credits_is_explained_with_its_own_message(monkeypatch):
    import io
    import urllib.error

    body = b'{"error": "You have exceeded your monthly included credits for Inference Providers."}'

    def urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 402, "Payment Required", {}, io.BytesIO(body)
        )

    monkeypatch.setattr(app.urllib.request, "urlopen", urlopen)
    with pytest.raises(app.HTTPException) as refused:
        list(app.HuggingFaceEmbedding("org/m", "hf-token").query_embed("q"))
    assert "no Inference Providers credits" in refused.value.detail
    assert "exceeded your monthly included credits" in refused.value.detail
