"""The newest migration of the project record's kinds allows the kinds the model allows."""

import importlib.util
import re
from pathlib import Path

from management.research.models import ProjectRecord

PATH = Path(__file__).parents[3] / "alembic/versions/20261126_0104_project_record_object_request.py"


def _load():
    spec = importlib.util.spec_from_file_location("project_record_kind_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


class _Op:
    def __init__(self):
        self.checks: list[str] = []
        self.executed: list[str] = []

    def drop_constraint(self, *args, **kwargs):
        pass

    def create_check_constraint(self, name, table, condition):
        assert (name, table) == ("ck_project_records_kind", "project_records")
        self.checks.append(condition)

    def execute(self, sql):
        self.executed.append(sql)


def _kinds(condition: str) -> set[str]:
    return set(re.findall(r"'([a-z_]+)'", condition))


def test_the_migration_allows_the_kinds_of_the_model_and_goes_back(monkeypatch):
    migration = _load()
    model = next(
        str(c.sqltext)
        for c in ProjectRecord.__table__.constraints
        if getattr(c, "name", None) == "ck_project_records_kind"
    )
    op = _Op()
    monkeypatch.setattr(migration, "op", op)
    migration.upgrade()
    assert _kinds(op.checks[-1]) == _kinds(model)
    migration.downgrade()
    # positive control: the kinds before the migration lack these two, so the check can fail
    assert _kinds(op.checks[-1]) == _kinds(model) - {"object", "request"}
    assert any("'object', 'request'" in sql for sql in op.executed)
