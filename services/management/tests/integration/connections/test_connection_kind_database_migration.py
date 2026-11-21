"""The migration that makes PostgreSQL and MySQL connections one kind.

Run against a real PostgreSQL: the migration moves a value into a JSON column with `jsonb_set`
and swaps a check constraint, and SQLite can do neither. Both engines are seeded, because the
whole point of the migration is that the engine survives the move into the config.

The connection is driven through ``run_sync``, the way the migration environment itself drives an
async engine: the project ships no synchronous PostgreSQL driver.
"""

import importlib.util
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.ext.asyncio import create_async_engine

PATH = Path("alembic/versions/20261121_0098_connection_kind_database.py")

TABLE = """
CREATE TABLE data_connections (
    id TEXT PRIMARY KEY,
    kind VARCHAR(16) NOT NULL,
    config JSON NOT NULL,
    CONSTRAINT ck_data_connections_kind CHECK (
        kind IN ('postgres', 'mysql', 'bigquery', 'google', 'google_sheets',
                 'google_drive', 'prometheus', 'influxdb')
    )
)
"""
ROWS = """
INSERT INTO data_connections (id, kind, config) VALUES
    ('pg',    'postgres', '{"host": "a.example.com", "port": 5432, "database": "analytics"}'),
    ('my',    'mysql',    '{"host": "b.example.com", "port": 3306, "database": "rfam"}'),
    ('sheet', 'google_sheets', '{"spreadsheet_id": "abc"}')
"""
LATER_POSTGRES = (
    "INSERT INTO data_connections (id, kind, config) "
    "VALUES ('later', 'postgres', '{\"host\": \"c.example.com\"}')"
)


def _migration():
    spec = importlib.util.spec_from_file_location("connection_kind_database_migration", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(connection, step: str) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        getattr(_migration(), step)()


async def _rows(connection) -> dict[str, tuple[str, dict]]:
    found = (
        await connection.execute(sa.text("SELECT id, kind, config FROM data_connections"))
    ).all()
    return {
        row[0]: (row[1], row[2] if isinstance(row[2], dict) else json.loads(row[2]))
        for row in found
    }


@pytest_asyncio.fixture
async def engine():
    url = os.environ.get("PLATFORM_POSTGRES_TEST_URL")
    if not url:
        pytest.skip("PLATFORM_POSTGRES_TEST_URL is not configured")
    schema = f"migration_test_{uuid4().hex}"
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    admin = create_async_engine(url)
    async with admin.begin() as setup:
        await setup.execute(sa.text(f'CREATE SCHEMA "{schema}"'))
    try:
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as teardown:
            await teardown.execute(sa.text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.db
async def test_the_engine_that_was_the_kind_moves_into_the_config(engine):
    async with engine.begin() as connection:
        await connection.execute(sa.text(TABLE))
        await connection.execute(sa.text(ROWS))
        await connection.run_sync(_run, "upgrade")
        after = await _rows(connection)

    assert after["pg"][0] == "database"
    assert after["pg"][1]["engine"] == "postgres"
    assert after["my"][0] == "database"
    assert after["my"][1]["engine"] == "mysql"
    # The rest of the config is untouched, and a kind that is not a database is left alone.
    assert after["pg"][1]["port"] == 5432
    assert after["my"][1]["database"] == "rfam"
    assert after["sheet"] == ("google_sheets", {"spreadsheet_id": "abc"})

    # The old kinds are no longer accepted.
    with pytest.raises(sa.exc.IntegrityError):
        async with engine.begin() as connection:
            await connection.execute(sa.text(LATER_POSTGRES))


@pytest.mark.db
async def test_it_goes_back(engine):
    async with engine.begin() as connection:
        await connection.execute(sa.text(TABLE))
        await connection.execute(sa.text(ROWS))
        await connection.run_sync(_run, "upgrade")
        await connection.run_sync(_run, "downgrade")
        after = await _rows(connection)

    assert after["pg"] == (
        "postgres",
        {"host": "a.example.com", "port": 5432, "database": "analytics"},
    )
    assert after["my"] == ("mysql", {"host": "b.example.com", "port": 3306, "database": "rfam"})
    assert after["sheet"] == ("google_sheets", {"spreadsheet_id": "abc"})

    async with engine.begin() as connection:
        await connection.execute(sa.text(LATER_POSTGRES))


@pytest.mark.db
async def test_it_runs_on_an_empty_table(engine):
    async with engine.begin() as connection:
        await connection.execute(sa.text(TABLE))
        await connection.run_sync(_run, "upgrade")
        await connection.run_sync(_run, "downgrade")
