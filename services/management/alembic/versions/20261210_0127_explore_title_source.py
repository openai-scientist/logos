"""Track Explore title origins.

Revision ID: 20261210_0127
Revises: 20261210_0126
"""

import re

import sqlalchemy as sa

from alembic import op

revision = "20261210_0127"
down_revision = "20261210_0126"
branch_labels = None
depends_on = None


def _fallback(question):
    text = " ".join(question.split())
    text = re.sub(
        r"^(?:show me|please show me|cho tôi xem|hãy cho tôi xem)\s+", "", text, flags=re.I
    )
    text = text.strip(" \"'.,!?;:")
    if len(text) > 60:
        text = text[:61].rsplit(" ", 1)[0] or text[:60]
    return text[:1].upper() + text[1:] if text else "New analysis"


def upgrade():
    op.add_column(
        "project_explore_sessions",
        sa.Column("title_source", sa.String(10), nullable=False, server_default="default"),
    )
    conn = op.get_bind()
    sessions = conn.execute(sa.text("SELECT id, title FROM project_explore_sessions")).fetchall()
    for session_id, title in sessions:
        default = bool(re.fullmatch(r"Session \d+", title))
        source = "default" if default else "user"
        if default:
            question = conn.execute(
                sa.text(
                    "SELECT question FROM project_explore_steps WHERE session_id = :id "
                    "ORDER BY created_at, id LIMIT 1"
                ),
                {"id": session_id},
            ).scalar()
            title = _fallback(question) if question is not None else "New analysis"
            if question is not None:
                source = "auto"
        conn.execute(
            sa.text(
                "UPDATE project_explore_sessions SET title = :title, "
                "title_source = :source WHERE id = :id"
            ),
            {"title": title, "source": source, "id": session_id},
        )


def downgrade():
    op.drop_column("project_explore_sessions", "title_source")
