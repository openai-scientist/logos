"""A file as received is an ``original`` version, no longer ``raw``.

``raw`` named the bytes taken in, but the word says the data was never processed, which an
upload cannot tell: a file cleaned before it came is still the file received. ``original`` says
only that the bytes are the ones taken in; whether the data is raw or cleaned is the data
Workspace's conclusion.

Revision ID: 20261215_0140
Revises: 20261215_0139
"""

from __future__ import annotations

from alembic import op

revision = "20261215_0140"
down_revision = "20261215_0139"
branch_labels = None
depends_on = None


def _rename(old: str, new: str) -> None:
    with op.batch_alter_table("dataset_versions") as batch:
        batch.drop_constraint("ck_dataset_versions_kind", type_="check")
        batch.drop_constraint("ck_dataset_versions_parent", type_="check")
    op.execute(f"UPDATE dataset_versions SET kind = '{new}' WHERE kind = '{old}'")
    with op.batch_alter_table("dataset_versions") as batch:
        batch.alter_column("kind", server_default=new)
        batch.create_check_constraint(
            "ck_dataset_versions_kind", f"kind IN ('{new}', 'intake', 'published')"
        )
        batch.create_check_constraint(
            "ck_dataset_versions_parent", f"(kind = '{new}') = (parent_version_id IS NULL)"
        )


def upgrade() -> None:
    _rename("raw", "original")


def downgrade() -> None:
    _rename("original", "raw")
