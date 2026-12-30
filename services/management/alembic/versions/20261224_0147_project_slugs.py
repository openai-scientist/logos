"""Give every project a readable name for its address, unique in its tenant.

Revision ID: 20261224_0147
Revises: 20261223_0146
"""

import re
import unicodedata

import sqlalchemy as sa

from alembic import op

revision = "20261224_0147"
down_revision = "20261223_0146"
branch_labels = None
depends_on = None

SLUG_MAX = 60
UUID_LIKE = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}")


def _cut(slug: str, limit: int) -> str:
    if len(slug) <= limit:
        return slug
    head = slug[:limit]
    if slug[limit] != "-" and "-" in head:
        head = head.rsplit("-", 1)[0]
    return head.strip("-")


def _slugify(name: str) -> str:
    """As ``management.projects.slugs.slugify`` was when this ran; kept here on purpose."""
    text = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    slug = _cut(re.sub(r"[^a-z0-9]+", "-", text).strip("-"), SLUG_MAX) or "project"
    return _cut(f"project-{slug}", SLUG_MAX) if UUID_LIKE.fullmatch(slug) else slug


def upgrade() -> None:
    op.add_column("projects", sa.Column("slug", sa.String(SLUG_MAX), nullable=True))
    connection = op.get_bind()
    projects = sa.table(
        "projects",
        sa.column("id"),
        sa.column("tenant_id"),
        sa.column("name", sa.String),
        sa.column("slug", sa.String),
        sa.column("created_at"),
    )
    taken: set[tuple[object, str]] = set()
    rows = connection.execute(
        sa.select(projects.c.id, projects.c.tenant_id, projects.c.name).order_by(
            projects.c.created_at, projects.c.id
        )
    ).all()
    for row in rows:
        base = _slugify(row.name)
        slug, number = base, 1
        while (row.tenant_id, slug) in taken:
            number += 1
            suffix = f"-{number}"
            slug = f"{_cut(base, SLUG_MAX - len(suffix))}{suffix}"
        taken.add((row.tenant_id, slug))
        connection.execute(projects.update().where(projects.c.id == row.id).values(slug=slug))
    with op.batch_alter_table("projects") as batch:
        batch.alter_column("slug", existing_type=sa.String(SLUG_MAX), nullable=False)
        batch.create_unique_constraint("uq_projects_tenant_slug", ["tenant_id", "slug"])


def downgrade() -> None:
    with op.batch_alter_table("projects") as batch:
        batch.drop_constraint("uq_projects_tenant_slug", type_="unique")
        batch.drop_column("slug")
