import importlib.util
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

PATH = Path(__file__).parents[3] / "alembic/versions/20261215_0140_original_dataset_versions.py"


def _load():
    spec = importlib.util.spec_from_file_location("original_versions_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_a_raw_version_becomes_original_its_rules_follow_and_the_migration_goes_back():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(
            sa.text(
                "CREATE TABLE dataset_versions (id CHAR(8) PRIMARY KEY, "
                "kind VARCHAR(16) NOT NULL DEFAULT 'raw', parent_version_id CHAR(8), "
                "CONSTRAINT ck_dataset_versions_kind "
                "CHECK (kind IN ('raw', 'intake', 'published')), "
                "CONSTRAINT ck_dataset_versions_parent CHECK "
                "((kind = 'raw') = (parent_version_id IS NULL)))"
            )
        )
        connection.execute(
            sa.text(
                "INSERT INTO dataset_versions (id, kind, parent_version_id) "
                "VALUES ('f', 'raw', NULL), ('t', 'intake', 'f')"
            )
        )
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        kinds = dict(connection.execute(sa.text("SELECT id, kind FROM dataset_versions")).all())
        assert kinds == {"f": "original", "t": "intake"}
        # the rules name the new kind: a version with no parent is an original file
        with pytest.raises(sa.exc.IntegrityError), connection.begin_nested():
            connection.execute(
                sa.text("INSERT INTO dataset_versions (id, kind) VALUES ('x', 'raw')")
            )
        with pytest.raises(sa.exc.IntegrityError), connection.begin_nested():
            connection.execute(
                sa.text("INSERT INTO dataset_versions (id, kind) VALUES ('y', 'intake')")
            )
        connection.execute(sa.text("INSERT INTO dataset_versions (id) VALUES ('z')"))
        assert connection.scalar(sa.text("SELECT kind FROM dataset_versions WHERE id = 'z'")) == (
            "original"
        )
        connection.execute(sa.text("DELETE FROM dataset_versions WHERE id = 'z'"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        kinds = dict(connection.execute(sa.text("SELECT id, kind FROM dataset_versions")).all())
        assert kinds == {"f": "raw", "t": "intake"}
