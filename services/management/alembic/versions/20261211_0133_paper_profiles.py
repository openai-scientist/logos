"""Store editable research profiles and their optional summary vectors.

Revision ID: 20261211_0133
Revises: 20261211_0132
"""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "20261211_0133"
down_revision = "20261211_0132"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("paper_index", sa.Column("profile_error", sa.Text()))
    op.create_table(
        "paper_profiles",
        sa.Column(
            "project_file_id",
            sa.Uuid(),
            sa.ForeignKey("project_files.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("profile", sa.JSON().with_variant(JSONB(), "postgresql"), nullable=False),
        sa.Column("model", sa.String(200), nullable=False),
        sa.Column("prompt_version", sa.String(32), nullable=False),
        sa.Column("edited_by", sa.Uuid()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    if op.get_bind().dialect.name == "postgresql":
        op.execute("""CREATE TABLE papers.profile_vectors (
            file_id uuid PRIMARY KEY REFERENCES project_files(id) ON DELETE CASCADE,
            project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            sha256 varchar(64) NOT NULL, embedding vector(384) NOT NULL
        )""")


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("DROP TABLE papers.profile_vectors")
    op.drop_table("paper_profiles")
    op.drop_column("paper_index", "profile_error")
