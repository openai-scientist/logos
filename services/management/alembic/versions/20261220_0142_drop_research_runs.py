"""Drop the tables of the retired research run pipeline.

Nothing writes or reads them since the pipeline, its engines and its runner were removed. A
Workspace keeps its Runs in the Study Record and shares only three tables with the old pipeline,
which stay and lose the columns that pointed at an old run:

- ``model_leases``: a lease now always serves a Workspace; leases of a stage or a consultation go.
- ``notifications`` and ``notification_emails``: the notices about an old run go with it, as the
  foreign key's cascade did.

Kept on purpose: ``cost_entries`` (the ledger), ``release_manifests`` and ``share_grants`` (what
left a project and under which decision), datasets and their versions.

Not reversible: back the database up first. The upgrade refuses while a project with an old run is
under a legal hold. The files of the old runs stay in storage and nothing names them afterwards;
list their keys before the upgrade to delete them:

    SELECT storage_key FROM run_artifacts;

Revision ID: 20261220_0142
Revises: 20261215_0141
Create Date: 2026-12-20
"""

import sqlalchemy as sa

from alembic import op

revision = "20261220_0142"
down_revision = "20261215_0141"
branch_labels = None
depends_on = None

#: Child first: a table goes before the one it points at.
TABLES = (
    "comments",
    "project_records",
    "pi_notes",
    "pi_consultations",
    "stage_decisions",
    "writing_document_versions",
    "run_artifacts",
    "run_events",
    "run_gates",
    "runner_jobs",
    "budget_holds",
    "stage_runs",
    "research_seals",
    "research_envelope_entries",
    "research_envelope_unseals",
    "review_assignments",
    "conflict_declarations",
    "exploration_notes",
    "text_translations",
    "research_runs",
    "research_contexts",
    "config_snapshots",
    "engine_commands",
    "pending_purges",
    "cloud_worker_seen",
)


def upgrade() -> None:
    held = (
        op.get_bind()
        .execute(
            sa.text(
                "SELECT count(DISTINCT h.project_id) FROM legal_holds h "
                "JOIN research_runs r ON r.project_id = h.project_id "
                "LEFT JOIN approval_requests a ON a.id = h.release_request_id "
                "WHERE a.state IS NULL OR a.state <> 'approved'"
            )
        )
        .scalar_one()
    )
    if held:
        raise RuntimeError(
            f"{held} project(s) with old research runs are under a legal hold; "
            "release the hold before this migration"
        )

    op.execute("DELETE FROM model_leases WHERE workspace_id IS NULL")
    op.drop_index("ix_model_leases_stage_run", table_name="model_leases")
    op.drop_index("ix_model_leases_consultation", table_name="model_leases")
    op.drop_constraint("ck_model_leases_owner", "model_leases", type_="check")
    op.drop_constraint("ck_model_leases_run", "model_leases", type_="check")
    for column in ("stage_run_id", "consultation_id", "research_run_id"):
        op.drop_column("model_leases", column)
    op.alter_column("model_leases", "workspace_id", nullable=False)

    op.drop_index("ix_notifications_run", table_name="notifications")
    for table in ("notifications", "notification_emails"):
        op.execute(f"DELETE FROM {table} WHERE run_id IS NOT NULL")
        op.drop_column(table, "run_id")

    # Stage runs and decisions point at each other.
    op.drop_constraint("fk_stage_runs_origin_decision", "stage_runs", type_="foreignkey")
    for table in TABLES:
        op.drop_table(table)


def downgrade() -> None:
    raise RuntimeError("The old research runs are gone: restore the backup taken before 0142.")
