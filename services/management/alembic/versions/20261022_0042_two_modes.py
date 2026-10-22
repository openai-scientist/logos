"""Two interaction modes: `light` and `auto` (spec section 14).

`copilot`, `full` and the old `light` become `light`; `auto` stays. The change covers
`research_runs.interaction_mode`, `research_runs.review_mode`, the check constraint and the
`runs.mode` value of the project settings. Event history is left as it was written. The
downgrade restores the wider constraint only: the old values are not recoverable.

Revision ID: 20261022_0042
Revises: 20261022_0041
Create Date: 2026-10-22
"""

import json

import sqlalchemy as sa

from alembic import op

revision = "20261022_0042"
down_revision = "20261022_0041"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_research_runs_interaction_mode"
OLD_MODES = "interaction_mode IS NULL OR interaction_mode IN ('auto','light','copilot','full')"
NEW_MODES = "interaction_mode IS NULL OR interaction_mode IN ('auto','light')"


def _swap(check: str) -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_constraint(CONSTRAINT, type_="check")
        batch.create_check_constraint(CONSTRAINT, check)


def _settings_to_light() -> None:
    bind = op.get_bind()
    table = sa.table("project_settings", sa.column("project_id"), sa.column("sections", sa.JSON()))
    for project_id, raw in bind.execute(sa.select(table.c.project_id, table.c.sections)).all():
        sections = json.loads(raw) if isinstance(raw, str) else raw
        runs = (sections or {}).get("runs")
        if isinstance(runs, dict) and runs.get("mode") not in (None, "auto", "light"):
            changed = {**sections, "runs": {**runs, "mode": "light"}}
            bind.execute(
                sa.update(table).where(table.c.project_id == project_id).values(sections=changed)
            )


def upgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE research_runs SET interaction_mode = 'light' "
            "WHERE interaction_mode IN ('copilot','full')"
        )
    )
    op.execute(
        sa.text(
            "UPDATE research_runs SET review_mode = 'light' "
            "WHERE review_mode IS NOT NULL AND review_mode NOT IN ('auto','light')"
        )
    )
    _swap(NEW_MODES)
    _settings_to_light()


def downgrade() -> None:
    _swap(OLD_MODES)
