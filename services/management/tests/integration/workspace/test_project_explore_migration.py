"""The project exploration migrations match their models, are reversible, and move each existing
thread into a session of its own and its steps into that session."""

import importlib.util
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

from management.explore.models import ProjectExploreSession, ProjectExploreStep

VERSIONS = Path(__file__).parents[3] / "alembic/versions"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, VERSIONS / f"{name}.py")
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _compare(conn, tables):
    inspected = sa.inspect(conn)
    for table in tables:
        columns = {column["name"]: column for column in inspected.get_columns(table.name)}
        assert set(columns) == {column.name for column in table.columns}, table.name
        for column in table.columns:
            assert columns[column.name]["nullable"] == column.nullable, (table.name, column.name)
        assert {index["name"] for index in inspected.get_indexes(table.name)} == {
            index.name for index in table.indexes
        }, table.name


def _run(conn, step):
    with Operations.context(MigrationContext.configure(conn)):
        step()


def test_project_explore_migrations_match_the_models_and_backfill():
    first = _load("20261209_0118_project_explore")
    second = _load("20261209_0119_explore_sessions")
    third = _load("20261209_0120_explore_no_threads")
    timing = _load("20261209_0122_explore_step_timing")
    reports = _load("20261209_0123_explore_reports")
    explanations = _load("20261210_0126_explore_explanations")
    titles = _load("20261210_0127_explore_title_source")
    papers = _load("20261211_0131_explore_papers")
    resources = _load("20261211_0136_explore_resource_selection")
    assert titles.down_revision == explanations.revision
    assert reports.down_revision == timing.revision
    assert timing.down_revision == "20261209_0121"
    assert second.down_revision == first.revision and third.down_revision == second.revision
    tables = (ProjectExploreSession.__table__, ProjectExploreStep.__table__)
    engine = sa.create_engine("sqlite://")
    project, user, now = uuid4(), uuid4(), datetime.now(UTC)
    versions = [str(uuid4()), str(uuid4())]
    threads = sa.table(
        "project_explore_threads",
        sa.column("id", sa.Uuid()),
        sa.column("project_id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("dataset_version_ids", sa.JSON()),
        sa.column("created_by", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    old_steps = sa.table(
        "project_explore_steps",
        sa.column("id", sa.Uuid()),
        sa.column("thread_id", sa.Uuid()),
        sa.column("parent_step_id", sa.Uuid()),
        sa.column("question", sa.String()),
        sa.column("status", sa.String()),
        sa.column("part", sa.String()),
        sa.column("rows_read", sa.Integer()),
        sa.column("with_outcome", sa.Boolean()),
        sa.column("tables", sa.JSON()),
        sa.column("created_by", sa.Uuid()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    ids = [uuid4(), uuid4()]
    step_ids = [uuid4(), uuid4(), uuid4()]
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE projects (id CHAR(32) PRIMARY KEY)"))
        _run(conn, first.upgrade)
        for thread_id, title, held in zip(
            ids, ("One", "Two"), (versions, versions[:1]), strict=True
        ):
            conn.execute(
                sa.insert(threads).values(
                    id=thread_id,
                    project_id=project,
                    title=title,
                    dataset_version_ids=held,
                    created_by=user,
                    created_at=now,
                )
            )
        _run(conn, second.upgrade)
        # a root and its follow-up in thread One, one step in thread Two
        for step_id, thread_id, parent in (
            (step_ids[0], ids[0], None),
            (step_ids[1], ids[0], step_ids[0]),
            (step_ids[2], ids[1], None),
        ):
            conn.execute(
                sa.insert(old_steps).values(
                    id=step_id,
                    thread_id=thread_id,
                    parent_step_id=parent,
                    question="q",
                    status="ok",
                    part="all",
                    rows_read=1,
                    with_outcome=False,
                    tables=[],
                    created_by=user,
                    created_at=now,
                )
            )
        _run(conn, third.upgrade)
        _run(conn, timing.upgrade)
        _run(conn, reports.upgrade)
        _run(conn, explanations.upgrade)
        assert (
            conn.execute(
                sa.text(
                    "SELECT count(*) FROM project_explore_steps "
                    "WHERE explanation_status IS NULL AND explanation_detail IS NULL"
                )
            ).scalar_one()
            == 3
        )
        assert (
            conn.execute(
                sa.text("SELECT count(*) FROM project_explore_steps WHERE kind = 'answer'")
            ).scalar_one()
            == 3
        )
        assert (
            conn.execute(
                sa.text(
                    "SELECT count(*) FROM project_explore_steps "
                    "WHERE started_at IS NULL AND duration_ms IS NULL"
                )
            ).scalar_one()
            == 3
        )
        conn.execute(
            sa.text("UPDATE project_explore_sessions SET title = 'Session 1' WHERE title = 'One'")
        )
        _run(conn, titles.upgrade)
        assert conn.execute(
            sa.text(
                "SELECT title, title_source FROM project_explore_sessions "
                "WHERE title_source = 'auto'"
            )
        ).one() == ("Q", "auto")
        assert (
            conn.execute(
                sa.text("SELECT title_source FROM project_explore_sessions WHERE title = 'Two'")
            ).scalar_one()
            == "user"
        )
        conn.execute(
            sa.text("UPDATE project_explore_sessions SET title = 'One' WHERE title_source = 'auto'")
        )
        _run(conn, papers.upgrade)
        assert (
            conn.execute(
                sa.text("SELECT count(*) FROM project_explore_sessions WHERE paper_file_ids = '[]'")
            ).scalar_one()
            == 2
        )
        _run(conn, resources.upgrade)
        assert (
            conn.execute(
                sa.text(
                    "SELECT count(*) FROM project_explore_sessions WHERE dataset_resources = '{}'"
                )
            ).scalar_one()
            == 2
        )
        _compare(conn, tables)
        assert "project_explore_threads" not in sa.inspect(conn).get_table_names()
        rows = conn.execute(
            sa.text(
                "SELECT st.id, st.parent_step_id, s.title, s.dataset_version_ids "
                "FROM project_explore_steps st JOIN project_explore_sessions s "
                "ON s.id = st.session_id ORDER BY st.question, s.title"
            )
        ).all()
        by_title = {}
        for _step, _parent, title, held in rows:
            by_title.setdefault(title, []).append(json.loads(held))
        assert {k: len(v) for k, v in by_title.items()} == {"One": 2, "Two": 1}
        assert by_title["One"][0] == versions and by_title["Two"][0] == versions[:1]
        assert len([r for r in rows if r[1] is not None]) == 1  # parent links stay
        _run(conn, resources.downgrade)
        _run(conn, papers.downgrade)
        _run(conn, titles.downgrade)
        _run(conn, explanations.downgrade)
        _run(conn, reports.downgrade)
        _run(conn, timing.downgrade)
        _run(conn, third.downgrade)
        columns = {c["name"] for c in sa.inspect(conn).get_columns("project_explore_steps")}
        assert "thread_id" in columns and "session_id" not in columns
        made = conn.execute(
            sa.text(
                "SELECT t.title, count(*) FROM project_explore_steps st "
                "JOIN project_explore_threads t ON t.id = st.thread_id GROUP BY t.id "
                "ORDER BY t.title"
            )
        ).all()
        assert [tuple(r) for r in made] == [("One", 2), ("Two", 1)]
        _run(conn, second.downgrade)
        assert "project_explore_sessions" not in sa.inspect(conn).get_table_names()
        _run(conn, first.downgrade)
        assert not {t.name for t in tables} & set(sa.inspect(conn).get_table_names())
