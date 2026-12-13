"""The migration that retires the local node.

Run against a real PostgreSQL: the migration drops named check and foreign key constraints, which
SQLite does not keep by name. A version still kept on a local runner must stop the upgrade, since
dropping its columns would lose the only record of where its file lives.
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

PATH = Path(__file__).parents[3] / "alembic/versions/20261213_0137_retire_local_runners.py"

SCHEMA = [
    "CREATE TABLE projects (id UUID PRIMARY KEY)",
    "CREATE TABLE users (id UUID PRIMARY KEY)",
    """CREATE TABLE runners (
        id UUID PRIMARY KEY,
        project_id UUID NOT NULL REFERENCES projects(id) ON DELETE RESTRICT,
        name VARCHAR(160) NOT NULL,
        token_digest VARCHAR(64) NOT NULL UNIQUE,
        created_by_user_id UUID NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
        created_at TIMESTAMPTZ NOT NULL,
        last_seen_at TIMESTAMPTZ,
        revoked_at TIMESTAMPTZ
    )""",
    "CREATE INDEX ix_runners_project ON runners (project_id)",
    """CREATE TABLE dataset_versions (
        id TEXT PRIMARY KEY,
        kind VARCHAR(16) NOT NULL,
        storage_key VARCHAR(400) UNIQUE,
        storage VARCHAR(16) NOT NULL DEFAULT 'platform',
        runner_id UUID,
        disclosure VARCHAR(16) NOT NULL DEFAULT 'standard',
        CONSTRAINT fk_dataset_versions_runner FOREIGN KEY (runner_id) REFERENCES runners(id)
            ON DELETE RESTRICT,
        CONSTRAINT ck_dataset_versions_storage CHECK (storage IN ('platform', 'local')),
        CONSTRAINT ck_dataset_versions_disclosure CHECK (disclosure IN ('standard', 'strict')),
        CONSTRAINT ck_dataset_versions_disclosure_storage
            CHECK (disclosure = 'standard' OR storage = 'local'),
        CONSTRAINT ck_dataset_versions_location CHECK (
            (storage = 'platform' AND (storage_key IS NOT NULL OR kind = 'intake'))
            OR (storage = 'local' AND runner_id IS NOT NULL))
    )""",
    "INSERT INTO dataset_versions (id, kind, storage_key) VALUES ('raw', 'raw', 'a/original.csv')",
    "INSERT INTO dataset_versions (id, kind) VALUES ('intake', 'intake')",
]


def _migration():
    spec = importlib.util.spec_from_file_location("retire_local_runners_migration", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(connection, step: str) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        getattr(_migration(), step)()


def _columns(connection) -> set[str]:
    return {c["name"] for c in sa.inspect(connection).get_columns("dataset_versions")}


def _tables(connection) -> set[str]:
    return set(sa.inspect(connection).get_table_names())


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
        async with engine.begin() as connection:
            for statement in SCHEMA:
                await connection.execute(sa.text(statement))
        yield engine
    finally:
        await engine.dispose()
        async with admin.begin() as teardown:
            await teardown.execute(sa.text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()


@pytest.mark.db
async def test_it_drops_the_local_node_keeps_every_stored_version_and_goes_back(engine):
    async with engine.begin() as connection:
        await connection.run_sync(_run, "upgrade")
        columns = await connection.run_sync(_columns)
        assert {"storage", "runner_id", "disclosure"}.isdisjoint(columns)
        assert "runners" not in await connection.run_sync(_tables)
        kept = (await connection.execute(sa.text("SELECT id FROM dataset_versions"))).scalars()
        assert set(kept) == {"raw", "intake"}

    # a raw version still needs its stored file; an Intake still has none
    with pytest.raises(sa.exc.IntegrityError):
        async with engine.begin() as connection:
            await connection.execute(
                sa.text("INSERT INTO dataset_versions (id, kind) VALUES ('bare', 'raw')")
            )

    async with engine.begin() as connection:
        await connection.run_sync(_run, "downgrade")
        assert {"storage", "runner_id", "disclosure"} <= await connection.run_sync(_columns)
        assert "runners" in await connection.run_sync(_tables)


@pytest.mark.db
async def test_it_refuses_while_a_version_is_kept_on_a_local_runner(engine):
    project, user, runner = uuid4(), uuid4(), uuid4()
    async with engine.begin() as connection:
        await connection.execute(sa.text("INSERT INTO projects VALUES (:id)"), {"id": project})
        await connection.execute(sa.text("INSERT INTO users VALUES (:id)"), {"id": user})
        await connection.execute(
            sa.text(
                "INSERT INTO runners (id, project_id, name, token_digest, created_by_user_id, "
                "created_at) VALUES (:id, :project, 'laptop', 'd', :user, now())"
            ),
            {"id": runner, "project": project, "user": user},
        )
        await connection.execute(
            sa.text(
                "INSERT INTO dataset_versions (id, kind, storage, runner_id, disclosure) "
                "VALUES ('local', 'raw', 'local', :runner, 'strict')"
            ),
            {"runner": runner},
        )

    with pytest.raises(RuntimeError, match="1 dataset version"):
        async with engine.begin() as connection:
            await connection.run_sync(_run, "upgrade")

    async with engine.begin() as connection:  # nothing was dropped
        assert {"storage", "runner_id", "disclosure"} <= await connection.run_sync(_columns)
