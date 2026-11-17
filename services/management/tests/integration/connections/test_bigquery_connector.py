import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth.credentials import AnonymousCredentials
from google.cloud import bigquery

from management.connections.connectors.base import ConnectorError, QuerySource
from management.connections.connectors.bigquery import BigQueryConnector

PROJECT = "acme-data"
LIMIT = 1_000_000
ORDERS = [
    {"name": "id", "type": "INTEGER", "mode": "REQUIRED"},
    {"name": "customer", "type": "STRING", "mode": "NULLABLE"},
]


def cells(*values: Any) -> dict:
    """A row the way the REST API writes one."""
    return {"f": [{"v": value} for value in values]}


@dataclass
class StoredTable:
    schema: list[dict]
    rows: list[dict] = field(default_factory=list)
    kind: str = "TABLE"


class BigQueryApi:
    """Stands in for BigQuery's REST API, as far as the connector uses it.

    The connector is driven through Google's own client library, so what is checked is what
    the library really sends and what it really makes of the answers.
    """

    def __init__(self) -> None:
        # Every request received: (operation, query parameters, JSON body).
        self.calls: list[tuple[str, dict[str, str], dict | None]] = []
        self.datasets: dict[str, dict[str, StoredTable]] = {
            "sales": {"orders": StoredTable(ORDERS, [cells(str(n), f"c{n}") for n in range(5)])}
        }
        # What a dry run says of any statement.
        self.statement_type = "SELECT"
        self.estimate = 1234
        # What any query returns, and how its job ends when it does not return.
        self.result = StoredTable(ORDERS, [cells(str(n), f"c{n}") for n in range(5)])
        self.job_error: dict | None = None
        # Answers to give instead, by operation: (status, reason, message), in turn. The last
        # one is given for ever when `forever` holds the operation.
        self.failures: dict[str, list[tuple[int, str, str]]] = {}
        self.forever: set[str] = set()
        # Set to keep every request without an answer until the event is set.
        self.hold: threading.Event | None = None
        # The operations that are kept waiting; all of them when empty.
        self.held: set[str] = set()
        self.url = ""

    def fail(self, operation: str, status: int, reason: str, message: str, *, times: int = 0):
        self.failures[operation] = [(status, reason, message)] * max(times, 1)
        if not times:
            self.forever.add(operation)

    def operations(self) -> list[str]:
        return [operation for operation, _, _ in self.calls]

    def jobs(self) -> list[dict]:
        return [body for operation, _, body in self.calls if operation == "jobs.insert"]

    def answer(self, method: str, path: str, params: dict[str, str], body: dict | None):
        parts = path.removeprefix("/bigquery/v2/").split("/")
        assert parts[:2] == ["projects", PROJECT], path
        operation = {
            ("POST", ("jobs",)): "jobs.insert",
            ("GET", ("jobs", "*")): "jobs.get",
            ("GET", ("queries", "*")): "jobs.getQueryResults",
            ("GET", ("datasets",)): "datasets.list",
            ("GET", ("datasets", "*", "tables")): "tables.list",
            ("GET", ("datasets", "*", "tables", "*")): "tables.get",
            ("GET", ("datasets", "*", "tables", "*", "data")): "tabledata.list",
        }[method, tuple("*" if n % 2 else part for n, part in enumerate(parts[2:]))]
        self.calls.append((operation, params, body))
        if self.hold is not None and (not self.held or operation in self.held):
            self.hold.wait()
        if planned := self.failures.get(operation):
            status, reason, message = planned[0] if operation in self.forever else planned.pop(0)
            return status, _error(status, reason, message)
        return 200, getattr(self, "_" + operation.replace(".", "_"))(parts[2:], params, body)

    def _table(self, parts: list[str]) -> StoredTable | None:
        return self.datasets.get(parts[1], {}).get(parts[3])

    def _jobs_insert(self, parts, params, body):
        job = {"jobReference": body["jobReference"], "configuration": body["configuration"]}
        statistics = {"statementType": self.statement_type}
        if body["configuration"].get("dryRun"):
            statistics["totalBytesProcessed"] = str(self.estimate)
            return {
                **job,
                "status": {"state": "DONE"},
                "statistics": {"totalBytesProcessed": str(self.estimate), "query": statistics},
            }
        status: dict[str, Any] = {"state": "DONE"}
        if self.job_error:
            status |= {"errorResult": self.job_error, "errors": [self.job_error]}
        return {**job, "status": status, "statistics": {"query": statistics}}

    def _jobs_get(self, parts, params, body):
        return {
            "jobReference": {"projectId": PROJECT, "jobId": parts[1]},
            "configuration": {"query": {"query": "?"}},
            "status": {"state": "DONE"},
        }

    def _page(self, rows: list[dict], params: dict[str, str]) -> tuple[list[dict], str | None]:
        start = int(params.get("pageToken", 0))
        end = min(len(rows), start + int(params.get("maxResults", len(rows))))
        return rows[start:end], str(end) if end < len(rows) else None

    def _jobs_getQueryResults(self, parts, params, body):
        rows, token = self._page(self.result.rows, params)
        return {
            "jobComplete": True,
            "jobReference": {"projectId": PROJECT, "jobId": parts[1]},
            "schema": {"fields": self.result.schema},
            "totalRows": str(len(self.result.rows)),
            "rows": rows,
            **({"pageToken": token} if token else {}),
        }

    def _datasets_list(self, parts, params, body):
        return {
            "datasets": [
                {"datasetReference": {"projectId": PROJECT, "datasetId": name}}
                for name in self.datasets
            ]
        }

    def _tables_list(self, parts, params, body):
        if parts[1] not in self.datasets:
            return _error(404, "notFound", f"Not found: Dataset {PROJECT}:{parts[1]}")
        listed = [
            {
                "tableReference": {"projectId": PROJECT, "datasetId": parts[1], "tableId": name},
                "type": table.kind,
            }
            for name, table in self.datasets[parts[1]].items()
        ]
        tables, token = self._page(listed, params)
        return {"tables": tables, **({"nextPageToken": token} if token else {})}

    def _tables_get(self, parts, params, body):
        table = self._table(parts)
        return {
            "tableReference": {"projectId": PROJECT, "datasetId": parts[1], "tableId": parts[3]},
            "type": table.kind,
            "schema": {"fields": table.schema},
        }

    def _tabledata_list(self, parts, params, body):
        table = self._table(parts)
        rows, token = self._page(table.rows, params)
        return {
            "totalRows": str(len(table.rows)),
            "rows": rows,
            **({"pageToken": token} if token else {}),
        }


def _error(status: int, reason: str, message: str) -> dict:
    problem = {"reason": reason, "message": message}
    return {"error": {"code": status, "message": message, "errors": [problem]}}


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _handle(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        url = urlsplit(self.path)
        params = {key: values[0] for key, values in parse_qs(url.query).items()}
        api: BigQueryApi = self.server.api  # type: ignore[attr-defined]
        if url.path.endswith("/tables/missing") or "/tables/missing/" in url.path:
            status, answer = 404, _error(404, "notFound", "Not found: Table missing")
            api.calls.append(("tables.get", params, body))
        else:
            status, answer = api.answer(method, url.path, params, body)
            if "error" in answer:
                status = answer["error"]["code"]
        data = json.dumps(answer).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            # The client had gone by the time the answer was ready.
            pass

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")


@pytest.fixture
def api() -> Iterator[BigQueryApi]:
    stand_in = BigQueryApi()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    server.api = stand_in  # type: ignore[attr-defined]
    stand_in.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield stand_in
    if stand_in.hold is not None:
        stand_in.hold.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def pool() -> Iterator[ThreadPoolExecutor]:
    # One thread: a call that left its thread behind would make the next one wait.
    executor = ThreadPoolExecutor(max_workers=1)
    yield executor
    executor.shutdown(wait=False, cancel_futures=True)


def assert_idle(pool: ThreadPoolExecutor) -> None:
    assert pool.submit(lambda: "free").result(timeout=1) == "free"


def connector(
    pool: ThreadPoolExecutor, api: BigQueryApi, *, deadline: float = 5, limit: int = LIMIT
) -> BigQueryConnector:
    def client() -> bigquery.Client:
        return bigquery.Client(
            project=PROJECT,
            credentials=AnonymousCredentials(),
            client_options={"api_endpoint": api.url},
        )

    return BigQueryConnector(
        {"project_id": PROJECT},
        {},
        executor=pool,
        connect_timeout=deadline,
        query_timeout=deadline,
        max_bytes_billed=limit,
        client_factory=client,
    )


def query(sql: str = "SELECT id, customer FROM sales.orders") -> QuerySource:
    return QuerySource(type="query", sql=sql)


async def read(target: BigQueryConnector, source, max_rows: int | None = None):
    async with target.open_rows(source, max_rows=max_rows) as stream:
        return stream.columns, [row async for row in stream.rows]


async def failure(awaitable) -> ConnectorError:
    with pytest.raises(ConnectorError) as raised:
        await awaitable
    # Nothing of the library's own exception travels with the reason.
    assert raised.value.__cause__ is None
    return raised.value


def key_file(**changes: Any) -> str:
    data = {
        "type": "service_account",
        "project_id": PROJECT,
        "private_key_id": "abc123",
        "private_key": "-----BEGIN PRIVATE KEY-----\nnot-a-key\n-----END PRIVATE KEY-----\n",
        "client_email": f"reader@{PROJECT}.iam.gserviceaccount.com",
        "client_id": "1234567890",
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "universe_domain": "googleapis.com",
        **changes,
    }
    return json.dumps({key: value for key, value in data.items() if value is not None})


@pytest.fixture(scope="module")
def private_key() -> str:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


@pytest.mark.asyncio
async def test_requests_only_ever_go_to_google(
    pool: ThreadPoolExecutor, private_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []

    def send(self, request, **kwargs):
        sent.append(request.url)
        answer = requests.Response()
        answer.request = request
        answer.headers["Content-Type"] = "application/json"
        if request.url == "https://oauth2.googleapis.com/token":
            answer.status_code = 200
            answer._content = json.dumps(
                {"access_token": "token", "expires_in": 3600, "token_type": "Bearer"}
            ).encode()
        else:
            answer.status_code = 401
            answer._content = json.dumps(_error(401, "authError", "Invalid Credentials")).encode()
        return answer

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    secret = {
        "service_account_json": key_file(
            private_key=private_key, token_uri="http://127.0.0.1:9/token"
        )
    }
    target = BigQueryConnector(
        {"project_id": PROJECT, "location": "EU"},
        secret,
        executor=pool,
        connect_timeout=5,
        query_timeout=5,
        max_bytes_billed=LIMIT,
    )

    error = await failure(target.test())

    assert error.reason == "auth_failed"
    assert error.message == "The service account key was rejected"
    assert sent[0] == "https://oauth2.googleapis.com/token"
    jobs = f"https://bigquery.googleapis.com/bigquery/v2/projects/{PROJECT}/jobs"
    assert any(url.startswith(jobs) for url in sent)
    # The token, the API, and a look-up of where the account may be used: all Google's.
    assert {urlsplit(url).scheme for url in sent} == {"https"}
    assert {urlsplit(url).hostname for url in sent} <= {
        "oauth2.googleapis.com",
        "bigquery.googleapis.com",
        "iamcredentials.googleapis.com",
    }
    assert_idle(pool)


@pytest.mark.asyncio
async def test_a_statement_that_is_not_a_select_never_runs(
    pool: ThreadPoolExecutor, api: BigQueryApi
) -> None:
    for statement_type in ("INSERT", "CREATE_TABLE_AS_SELECT", "SCRIPT", "DROP_TABLE", None):
        api.calls.clear()
        api.statement_type = statement_type

        error = await failure(read(connector(pool, api), query("DELETE FROM sales.orders")))

        assert (error.reason, error.message) == (
            "query_failed",
            "Only SELECT statements are allowed",
        )
        # The one job sent was the dry run, which runs nothing.
        assert [job["configuration"]["dryRun"] for job in api.jobs()] == [True]
        assert api.operations() == ["jobs.insert"]


@pytest.mark.asyncio
async def test_a_query_that_would_scan_too_much_never_runs(
    pool: ThreadPoolExecutor, api: BigQueryApi
) -> None:
    api.estimate = LIMIT + 1

    error = await failure(read(connector(pool, api), query()))

    assert error.reason == "scan_limit_exceeded"
    assert f"{LIMIT + 1} bytes" in error.message
    assert f"{LIMIT} bytes" in error.message
    assert api.operations() == ["jobs.insert"]
    assert api.jobs()[0]["configuration"]["dryRun"] is True

    # Exactly at the limit is allowed.
    api.calls.clear()
    api.estimate = LIMIT
    _, rows = await read(connector(pool, api), query())
    assert len(rows) == 5
