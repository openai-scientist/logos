import asyncio
import io
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import date, datetime
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import asyncpg
import openpyxl
from httpx import AsyncClient
from openpyxl.chart import BarChart, Reference
from sqlalchemy import select

from management.connections.connectors.base import Column
from management.connections.google_drive_oauth import GoogleGrant
from management.connections.models import DataConnection
from tests.fakes import (
    FakeTable,
)
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

SECRET = "s3cret-pass-w0rd"


def connection_body(name: str = "Warehouse", **config: object) -> dict:
    return {
        "name": name,
        "kind": "postgres",
        "config": {
            "host": "db.example.com",
            "database": "analytics",
            "username": "reader",
            **config,
        },
        "secret": {"password": SECRET},
    }


async def create_connection(client: AsyncClient, session: dict, project_id: str, **kwargs):
    return await client.post(
        f"{PROJECTS}/{project_id}/connections",
        json=connection_body(**kwargs),
        headers=mutation_headers(session["csrf_token"]),
    )


# A public address: the guard refuses the ranges kept for examples. Nothing is sent to it.
PUBLIC_IP = "93.184.216.34"


async def create(client: AsyncClient, session: dict, project_id: str, body: dict):
    return await client.post(
        f"{PROJECTS}/{project_id}/connections",
        json=body,
        headers=mutation_headers(session["csrf_token"]),
    )


async def connections(harness: Harness, kind: str | None = None) -> list[DataConnection]:
    """The saved connections, or only those of one kind."""
    async with harness.factory() as db:
        rows = list(await db.scalars(select(DataConnection)))
    return [row for row in rows if kind is None or row.kind == kind]


ORDERS = FakeTable(
    columns=[Column("id", "integer"), Column("note", "text"), Column("paid", "boolean")],
    rows=[(n, f"note {n}", n % 2 == 0) for n in range(1, 151)],
)


def external_database(harness: Harness) -> None:
    harness.connectors.tables = {
        ("public", "orders"): ORDERS,
        ("public", "order_lines"): FakeTable(columns=[Column("id", "integer")]),
        ("public", "customers"): FakeTable(
            columns=[Column("id", "integer"), Column("bio", "text")],
            rows=[(1, "x" * 600), (2, None)],
        ),
        ("sales", "regions"): FakeTable(columns=[Column("code", "text")], rows=[("north",)]),
    }


async def connected_project(harness: Harness, client: AsyncClient, **who: str):
    """A signed-in owner, their project and the URL of a saved connection in it."""
    session = await login(
        harness, client, **(who or {"uid": "owner", "email": "owner@example.com"})
    )
    project = await create_project(client, session)
    created = await create_connection(client, session, project["id"])
    assert created.status_code == 201, created.text
    url = f"{PROJECTS}/{project['id']}/connections/{created.json()['data']['id']}"
    return session, project, url


async def preview(client: AsyncClient, session: dict, url: str, source: dict):
    return await client.post(
        f"{url}/preview", json={"source": source}, headers=mutation_headers(session["csrf_token"])
    )


def failure(response) -> tuple[int, str, str | None]:
    error = response.json()["error"]
    return response.status_code, error["code"], error.get("reason")


STATE_COOKIE = "platform_google_drive_state"
CALLBACK = "/api/v1/connections/google/callback"


def start_path(project_id: str) -> str:
    return f"{PROJECTS}/{project_id}/connections/google/start"


async def start(client, project_id: str) -> str:
    """Leave for Google from this browser; the state Google will hand back."""
    started = await client.get(start_path(project_id))
    assert started.status_code == 302, started.text
    return parse_qs(urlsplit(started.headers["location"]).query)["state"][0]


def workbook() -> bytes:
    """A workbook as Excel saves one: two sheets of cells and a sheet that is a chart."""
    book = openpyxl.Workbook()
    scores = book.active
    scores.title = "Scores"
    scores.append(["student", "score", "taken", "day", "passed", "double", "group"])
    scores.append(["An", 7.5, datetime(2026, 3, 1, 9, 30), date(2026, 3, 1), True, "=B2*2", "x"])
    scores.append(["Binh", 8, None, None, False, None, None])
    # Only the first cell of a merged range holds its value.
    scores.merge_cells("G2:G3")
    book.create_sheet("Second").append(["only"])
    book["Second"].append([1])
    chart = BarChart()
    chart.add_data(Reference(scores, min_col=2, min_row=1, max_row=3), titles_from_data=True)
    book.create_chartsheet("Chart").add_chart(chart)
    saved = io.BytesIO()
    book.save(saved)
    return saved.getvalue()


SUBJECT = "google-sub-1"
EMAIL = "dat@gmail.com"
REFRESH_TOKEN = "refresh-token-that-must-never-be-shown"


async def google_grant(
    harness: Harness,
    client: AsyncClient,
    project_id: str,
    *,
    refresh_token: str = REFRESH_TOKEN,
    subject: str = SUBJECT,
) -> str:
    """Give access as a Google account from this browser; the id the frontend is handed."""
    harness.google_drive.grant = GoogleGrant(refresh_token, subject, EMAIL)
    state = await start(client, project_id)
    done = await client.get(CALLBACK, params={"code": "one-use-code", "state": state})
    return parse_qs(urlsplit(done.headers["location"]).query)["google_grant"][0]


async def reauthorize(client: AsyncClient, session: dict, url: str, grant_id: str):
    return await client.post(
        f"{url}/reauthorize",
        json={"grant_id": grant_id},
        headers=mutation_headers(session["csrf_token"]),
    )


Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


@asynccontextmanager
async def tcp_server(handler: Handler) -> AsyncIterator[int]:
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()


@asynccontextmanager
async def direct(url) -> AsyncIterator[asyncpg.Connection]:
    """A connection of the test's own, to set a scene and to look at what is left of it."""
    connection = await asyncpg.connect(
        host=url.host,
        port=url.port or 5432,
        user=url.username,
        password=url.password,
        database=url.database,
    )
    try:
        yield connection
    finally:
        await connection.close()


@asynccontextmanager
async def sample_schema(url) -> AsyncIterator[str]:
    schema = f"conn_test_{uuid4().hex}"
    async with direct(url) as admin:
        await admin.execute(
            f"""
            CREATE SCHEMA {schema};
            SET search_path = {schema};
            CREATE TABLE orders (
                id integer PRIMARY KEY, note text, amount numeric(10, 2), tags text[],
                payload jsonb, placed_on date
            );
            INSERT INTO orders
            SELECT n, 'note ' || n, n * 1.5, ARRAY['a', 'b'], '{{"k": 1}}', DATE '2026-01-01' + n
            FROM generate_series(1, 250) AS n;
            CREATE VIEW big_orders AS SELECT id, amount FROM orders WHERE amount > 100;
            CREATE MATERIALIZED VIEW order_totals AS SELECT count(*) AS orders FROM orders;
            CREATE TABLE order_100_percent (id integer);
            """
        )
        await admin.execute('CREATE TABLE "we""ird name" ("the ""col""" text)')
        await admin.execute("""INSERT INTO "we""ird name" VALUES ('found')""")
        try:
            yield schema
        finally:
            await admin.execute(f"DROP SCHEMA {schema} CASCADE")
