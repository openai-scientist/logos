"""The migration that ties a disclosure level to local storage.

Run against a real PostgreSQL, because the protective half of the migration is a check constraint
and SQLite cannot add one to an existing table. A migration whose protective half is never
exercised is the one that fails on deploy, so the offending row is seeded on purpose here.

The connection is driven through ``run_sync``, the way the migration environment itself drives an
async engine: the project ships no synchronous PostgreSQL driver.
"""

import importlib.util
import os
from pathlib import Path
from uuid import uuid4

import pytest
import pytest_asyncio
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.ext.asyncio import create_async_engine

PATH = (
    Path(__file__).parents[3] / "alembic/versions/20261121_0097_disclosure_needs_local_storage.py"
)

TABLE = """
CREATE TABLE dataset_versions (
    id TEXT PRIMARY KEY,
    storage VARCHAR(16) NOT NULL,
    disclosure VARCHAR(16) NOT NULL,
    runner_id TEXT
)
"""
ROWS = """
INSERT INTO dataset_versions (id, storage, disclosure, runner_id) VALUES
    ('platform_standard', 'platform', 'standard', NULL),
    ('platform_strict',   'platform', 'strict',   NULL),
    ('local_strict',      'local',    'strict',   'r1'),
    ('local_standard',    'local',    'standard', 'r1')
"""
LATER_PLATFORM_STRICT = (
    "INSERT INTO dataset_versions (id, storage, disclosure, runner_id) "
    "VALUES ('later', 'platform', 'strict', NULL)"
)


def _migration():
    spec = importlib.util.spec_from_file_location("disclosure_storage_migration", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(connection, step: str) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        getattr(_migration(), step)()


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
async def test_it_rewrites_a_platform_row_that_claims_a_protection_and_then_forbids_one(engine):
    async with engine.begin() as connection:
        await connection.execute(sa.text(TABLE))
        await connection.execute(sa.text(ROWS))
        await connection.run_sync(_run, "upgrade")
        after = dict(
            (await connection.execute(sa.text("SELECT id, disclosure FROM dataset_versions"))).all()
        )

    # The Platform applies no disclosure, so the value it held described nothing and is rewritten.
    assert after["platform_strict"] == "standard"
    # A local version keeps its level: there a runner really does limit what leaves the machine.
    assert after["local_strict"] == "strict"
    assert after["platform_standard"] == "standard"
    assert after["local_standard"] == "standard"

    with pytest.raises(sa.exc.IntegrityError):
        async with engine.begin() as connection:
            await connection.execute(sa.text(LATER_PLATFORM_STRICT))


@pytest.mark.db
async def test_it_goes_back(engine):
    async with engine.begin() as connection:
        await connection.execute(sa.text(TABLE))
        await connection.run_sync(_run, "upgrade")
        await connection.run_sync(_run, "downgrade")

    # With the constraint gone the row the migration forbade is accepted again.
    async with engine.begin() as connection:
        await connection.execute(sa.text(LATER_PLATFORM_STRICT))
