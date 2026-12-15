import importlib.util
import json
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations


def test_name_migration_preserves_sources_and_prior_human_names():
    path = Path(__file__).parents[3] / "alembic/versions/20261212_0138_content_name_suggestions.py"
    spec = importlib.util.spec_from_file_location("content_name_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    edited, original = uuid4(), uuid4()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE datasets (id CHAR(32) PRIMARY KEY, name TEXT)"))
        connection.execute(
            sa.text("CREATE TABLE dataset_versions (id TEXT, original_filename TEXT)")
        )
        connection.execute(sa.text("CREATE TABLE paper_index (id TEXT, title TEXT)"))
        connection.execute(
            sa.text(
                "CREATE TABLE audit_events "
                "(resource_id TEXT, details JSON, action TEXT, resource_type TEXT)"
            )
        )
        connection.execute(
            sa.text("INSERT INTO datasets VALUES (:edited, 'Hand edited'), (:original, '123')"),
            {"edited": edited.hex, "original": original.hex},
        )
        connection.execute(sa.text("INSERT INTO dataset_versions VALUES ('version', 'source.csv')"))
        connection.execute(sa.text("INSERT INTO paper_index VALUES ('paper', 'User paper title')"))
        connection.execute(
            sa.text(
                "INSERT INTO audit_events VALUES (:id, :details, 'dataset.updated', 'dataset')"
            ),
            {"id": str(edited), "details": json.dumps({"fields": ["name"]})},
        )
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        rows = connection.execute(
            sa.text("SELECT name, name_edited FROM datasets ORDER BY name")
        ).all()
        assert rows == [("123", 0), ("Hand edited", 1)]
        assert connection.execute(
            sa.text("SELECT original_filename, name_suggestion FROM dataset_versions")
        ).one() == ("source.csv", None)
        assert connection.execute(
            sa.text("SELECT title, name_suggestion FROM paper_index")
        ).one() == ("User paper title", None)
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert (
            connection.execute(
                sa.text("SELECT original_filename FROM dataset_versions")
            ).scalar_one()
            == "source.csv"
        )
    engine.dispose()
