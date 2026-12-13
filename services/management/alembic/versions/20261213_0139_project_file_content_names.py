"""Rename a paper's file to its content name, keeping the name it was uploaded under."""

import json
import re
from pathlib import PurePosixPath

import sqlalchemy as sa

from alembic import op

revision = "20261213_0139"
down_revision = "20261212_0138"
branch_labels = None
depends_on = None

# The naming worker's rule (management.papers.service.content_filename), fixed here.
UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')


def content_filename(name: str, original: str) -> str | None:
    stem = " ".join(UNSAFE.sub(" ", name).split()).strip(" .")[:200].rstrip(" .")
    return stem + PurePosixPath(original).suffix.lower() if stem else None


def upgrade() -> None:
    op.add_column(
        "project_files", sa.Column("uploaded_filename", sa.String(length=255), nullable=True)
    )
    # Papers already named from their content are renamed now, as the naming worker does.
    bind = op.get_bind()
    rows = bind.execute(
        sa.text(
            "SELECT f.id, f.original_filename, f.sha256, p.name_suggestion "
            "FROM project_files f JOIN paper_index p ON p.project_file_id = f.id "
            "JOIN document_classifications c ON c.project_file_id = f.id "
            "LEFT JOIN paper_profiles pp ON pp.project_file_id = f.id "
            "WHERE c.confirmed_type = 'paper' AND p.title IS NULL AND pp.edited_by IS NULL "
            "AND p.name_suggestion IS NOT NULL"
        )
    ).all()
    for file_id, original, sha, suggestion in rows:
        if isinstance(suggestion, str):
            suggestion = json.loads(suggestion)
        if suggestion.get("status") != "suggested" or suggestion.get("sha256") != sha:
            continue
        name = content_filename(str(suggestion.get("name") or ""), original)
        if name and name != original:
            bind.execute(
                sa.text(
                    "UPDATE project_files SET uploaded_filename = original_filename, "
                    "original_filename = :name WHERE id = :id"
                ),
                {"name": name, "id": file_id},
            )


def downgrade() -> None:
    op.execute(
        "UPDATE project_files SET original_filename = uploaded_filename "
        "WHERE uploaded_filename IS NOT NULL"
    )
    op.drop_column("project_files", "uploaded_filename")
