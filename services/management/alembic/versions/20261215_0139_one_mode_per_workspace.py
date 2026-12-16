"""One mode for a Workspace: `agent_sessions.mode` goes, and `agent.mode` of the configuration is
what every session works in. A Workspace whose latest assistant session worked in another mode
than its configuration gives keeps that mode as its own choice (the Workspace's next version).

Revision ID: 20261215_0139
Revises: 20261215_0138
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261215_0139"
down_revision = "20261215_0138"
branch_labels = None
depends_on = None

CHOSEN = "settings"
DEFAULT = "together"
KEY = "agent.mode"


def _digest(values) -> str:
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def kept(latest: str, chosen: list[dict | None]) -> str | None:
    """The mode a Workspace keeps as its own: its latest session's, when the nearest choice
    (Workspace, project, Platform, in that order) or the default gives another."""
    holds = next((c[KEY] for c in chosen if c and KEY in c), DEFAULT)
    return None if latest == holds else latest


def upgrade() -> None:
    bind = op.get_bind()
    versions = sa.table(
        "config_versions",
        sa.column("id", sa.Uuid()),
        sa.column("scope_type", sa.String()),
        sa.column("scope_id", sa.String()),
        sa.column("version", sa.Integer()),
        sa.column("values", sa.JSON()),
        sa.column("digest", sa.String()),
        sa.column("created_at", sa.DateTime(timezone=True)),
    )
    heads = {}
    for row in bind.execute(
        sa.select(versions.c.scope_type, versions.c.scope_id, versions.c.version,
                  versions.c["values"]).order_by(versions.c.version)
    ):  # fmt: skip
        heads[(row[0], row[1])] = row
    latest: dict = {}
    for workspace_id, mode, project_id in bind.execute(
        sa.text(
            "SELECT s.workspace_id, s.mode, w.project_id FROM agent_sessions s "
            "JOIN workspaces w ON w.id = s.workspace_id WHERE s.role = 'assistant' "
            "ORDER BY s.created_at"
        )
    ):
        latest[workspace_id] = (mode, project_id)
    for workspace_id, (mode, project_id) in latest.items():
        chosen = [
            (dict(heads[key][3] or {}).get(CHOSEN) if key in heads else None)
            for key in (("workspace", str(workspace_id)), ("project", str(project_id)),
                        ("platform", "platform"))
        ]  # fmt: skip
        if (own := kept(mode, chosen)) is None:
            continue
        head = heads.get(("workspace", str(workspace_id)))
        values = dict(head[3] or {}) if head else {}
        values[CHOSEN] = {**(values.get(CHOSEN) or {}), KEY: own}
        bind.execute(
            versions.insert().values(
                id=uuid4(), scope_type="workspace", scope_id=str(workspace_id),
                version=(head[2] if head else 0) + 1, values=values, digest=_digest(values),
                created_at=datetime.now(UTC),
            )
        )  # fmt: skip
    with op.batch_alter_table("agent_sessions") as batch:
        batch.drop_column("mode")


def downgrade() -> None:
    with op.batch_alter_table("agent_sessions") as batch:
        batch.add_column(sa.Column("mode", sa.String(20), nullable=False, server_default=DEFAULT))
