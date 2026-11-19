"""Settings become published versions that are never changed, and a run keeps a snapshot.

The Platform, engine and project settings rows move into `config_versions` (a project keeps its
version number, so a client's next save still matches) and their tables are dropped.

Revision ID: 20261119_0074
Revises: 20261119_0073
Create Date: 2026-11-19
"""

import hashlib
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261119_0074"
down_revision = "20261119_0073"
branch_labels = None
depends_on = None


def _digest(values) -> str:
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def _values(raw):
    return json.loads(raw) if isinstance(raw, str) else (raw or {})


def upgrade() -> None:
    versions = op.create_table(
        "config_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("scope_type", sa.String(20), nullable=False),
        sa.Column("scope_id", sa.String(100), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("values", sa.JSON(), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("published_by_user_id", sa.Uuid()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "scope_type IN ('platform', 'project', 'engine')", name="ck_config_versions_scope"
        ),
        sa.UniqueConstraint("scope_type", "scope_id", "version", name="uq_config_versions_version"),
    )
    op.create_table(
        "config_snapshots",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("run_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("project_id", sa.Uuid(), nullable=False, index=True),
        sa.Column("versions", sa.JSON(), nullable=False),
        sa.Column("values", sa.JSON(), nullable=False),
        sa.Column("capped", sa.JSON(), nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    bind = op.get_bind()
    now = datetime.now(UTC)
    rows = []

    def add(scope_type, scope_id, version, values, user_id, at):
        rows.append(
            {
                "id": uuid4(),
                "scope_type": scope_type,
                "scope_id": scope_id,
                "version": version,
                "values": values,
                "digest": _digest(values),
                "published_by_user_id": UUID(str(user_id)) if user_id else None,
                # SQLite hands a raw select's timestamps back as text.
                "created_at": datetime.fromisoformat(at) if isinstance(at, str) else at or now,
            }
        )

    for r in bind.execute(
        sa.text('SELECT "values", updated_by_user_id, updated_at FROM platform_settings')
    ):
        add("platform", "platform", 1, _values(r[0]), r[1], r[2])
    for r in bind.execute(
        sa.text('SELECT engine_key, "values", updated_by_user_id, updated_at FROM engine_settings')
    ):
        add("engine", r[0], 1, _values(r[1]), r[2], r[3])
    for r in bind.execute(
        sa.text(
            "SELECT project_id, version, sections, updated_by_user_id, updated_at "
            "FROM project_settings WHERE version > 0"
        )
    ):
        add("project", str(UUID(str(r[0]))), r[1], _values(r[2]), r[3], r[4])
    if rows:
        op.bulk_insert(versions, rows)
    op.drop_table("project_settings")
    op.drop_table("engine_settings")
    op.drop_table("platform_settings")
    if bind.dialect.name == "postgresql":
        # audit_refuse_change() comes from the audit chain migration.
        for table in ("config_versions", "config_snapshots"):
            op.execute(
                f"CREATE TRIGGER {table}_frozen BEFORE UPDATE ON {table} "
                "FOR EACH ROW EXECUTE FUNCTION audit_refuse_change()"
            )


def downgrade() -> None:
    platform = op.create_table(
        "platform_settings",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("values", sa.JSON(), nullable=False),
        sa.Column("updated_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("id = 1", name="ck_platform_settings_single_row"),
    )
    engines = op.create_table(
        "engine_settings",
        sa.Column("engine_key", sa.String(100), primary_key=True),
        sa.Column("values", sa.JSON(), nullable=False),
        sa.Column("updated_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    projects = op.create_table(
        "project_settings",
        sa.Column(
            "project_id",
            sa.Uuid(),
            sa.ForeignKey("projects.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("sections", sa.JSON(), nullable=False),
        sa.Column("updated_by_user_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    bind = op.get_bind()
    versions = sa.table(
        "config_versions",
        sa.column("scope_type", sa.String()),
        sa.column("scope_id", sa.String()),
        sa.column("version", sa.Integer()),
        sa.column("values", sa.JSON()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    project_ids = {str(UUID(str(r[0]))) for r in bind.execute(sa.text("SELECT id FROM projects"))}
    latest: dict[tuple[str, str], tuple] = {}
    for row in bind.execute(sa.select(versions)):
        key = (row.scope_type, row.scope_id)
        if key not in latest or row.version > latest[key].version:
            latest[key] = row
    # The publisher may no longer exist, so the restored rows name nobody.
    platform_rows, engine_rows, project_rows = [], [], []
    for (scope_type, scope_id), row in latest.items():
        values, at = _values(row.values), row.created_at
        if scope_type == "platform":
            platform_rows.append({"id": 1, "values": values, "updated_at": at})
        elif scope_type == "engine":
            engine_rows.append({"engine_key": scope_id, "values": values, "updated_at": at})
        elif scope_id in project_ids:
            project_rows.append(
                {
                    "project_id": UUID(scope_id),
                    "version": row.version,
                    "sections": values,
                    "created_at": at,
                    "updated_at": at,
                }
            )
    for table, rows in (
        (platform, platform_rows),
        (engines, engine_rows),
        (projects, project_rows),
    ):
        if rows:
            op.bulk_insert(table, rows)
    op.drop_table("config_snapshots")
    op.drop_table("config_versions")
