import importlib.util
from pathlib import Path

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations


def test_package_migration_preserves_existing_versions_and_reverses():
    path = Path(__file__).parents[3] / "alembic/versions/20261210_0124_dataset_packages.py"
    spec = importlib.util.spec_from_file_location("dataset_package_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO dataset_versions (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert connection.execute(
            sa.text("SELECT layout, descriptor, package_sha256 FROM dataset_versions")
        ).one() == ("file", None, None)
        assert "dataset_version_resources" in sa.inspect(connection).get_table_names()
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert connection.execute(sa.text("SELECT id FROM dataset_versions")).scalar_one() == "old"
        assert "dataset_version_resources" not in sa.inspect(connection).get_table_names()
    engine.dispose()


def test_descriptor_pointer_migration_preserves_rows():
    path = Path(__file__).parents[3] / "alembic/versions/20261210_0125_package_descriptor_key.py"
    spec = importlib.util.spec_from_file_location("package_descriptor_key_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO dataset_versions (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert (
            connection.execute(sa.text("SELECT descriptor_key FROM dataset_versions")).scalar()
            is None
        )
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert connection.execute(sa.text("SELECT id FROM dataset_versions")).scalar() == "old"
    engine.dispose()


def test_package_cached_summaries_migration_preserves_rows():
    path = Path(__file__).parents[3] / "alembic/versions/20261210_0128_package_cached_summaries.py"
    spec = importlib.util.spec_from_file_location("package_cached_summaries_migration", path)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE dataset_versions (id CHAR(32) PRIMARY KEY)"))
        connection.execute(sa.text("INSERT INTO dataset_versions (id) VALUES ('old')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        assert connection.execute(
            sa.text("SELECT combine_summary, relation_suggestions FROM dataset_versions")
        ).one() == (None, None)
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        assert connection.execute(sa.text("SELECT id FROM dataset_versions")).scalar() == "old"
        columns = {c["name"] for c in sa.inspect(connection).get_columns("dataset_versions")}
        assert "combine_summary" not in columns
        assert "relation_suggestions" not in columns
    engine.dispose()
