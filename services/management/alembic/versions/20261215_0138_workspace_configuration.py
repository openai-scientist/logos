"""A Workspace has its own configuration, and the settings that reach the agents are one catalogue.

`config_versions` takes the scope `workspace`. What a project had chosen in the sections
`literature` and `models`, which changed nothing, moves into its next version where the catalogue
reads it, and only the values that differ from those sections' defaults: the rest was never
chosen. The earlier versions stay as they were.

Revision ID: 20261215_0138
Revises: 20261213_0137
Create Date: 2026-12-15
"""

import hashlib
import json
from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa

from alembic import op

revision = "20261215_0138"
down_revision = "20261213_0137"
branch_labels = None
depends_on = None

BEFORE = "scope_type IN ('platform', 'project', 'engine')"
AFTER = "scope_type IN ('platform', 'project', 'workspace', 'engine')"
#: The old switches and their defaults, with the name of the source each one was.
SOURCES = {
    "openalex": ("openalex", True),
    "crossref": ("crossref", False),
    "arxiv": ("arxiv", True),
    "semantic": ("semantic_scholar", True),
}


def _scope(rule: str) -> None:
    with op.batch_alter_table("config_versions") as batch:
        batch.drop_constraint("ck_config_versions_scope", type_="check")
        batch.create_check_constraint("ck_config_versions_scope", rule)


def _digest(values) -> str:
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def moved(values: dict) -> dict:
    """What a project chose in the two sections, as the catalogue's settings."""
    chosen = {}
    literature = values.get("literature") or {}
    switches = {old: literature.get(old, default) for old, (_, default) in SOURCES.items()}
    if any(switches[old] != default for old, (_, default) in SOURCES.items()):
        if sources := [name for old, (name, _) in SOURCES.items() if switches[old]]:
            chosen["literature.sources"] = sources
    if literature.get("years") in ("3", "5"):
        chosen["literature.recent_years"] = int(literature["years"])
    if (effort := (values.get("models") or {}).get("effort")) in ("low", "high"):
        chosen["agent.effort"] = effort
    return chosen


def upgrade() -> None:
    _scope(AFTER)
    bind = op.get_bind()
    table = sa.table(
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
        sa.select(table.c.scope_id, table.c.version, table.c["values"])
        .where(table.c.scope_type == "project")
        .order_by(table.c.version)
    ):
        heads[row.scope_id] = row
    for scope_id, row in heads.items():
        values = dict(row[2] or {})
        if not (chosen := moved(values)):
            continue
        values = {k: v for k, v in values.items() if k not in ("literature", "models")}
        values["settings"] = chosen
        bind.execute(
            table.insert().values(
                id=uuid4(),
                scope_type="project",
                scope_id=scope_id,
                version=row.version + 1,
                values=values,
                digest=_digest(values),
                created_at=datetime.now(UTC),
            )
        )


def downgrade() -> None:
    op.execute("DELETE FROM config_versions WHERE scope_type = 'workspace'")
    _scope(BEFORE)
