"""One name per engine (contract 2.0.0), two admin models, no Popper column.

Renames engine keys (`i2h` -> `hypothesis`, `exd` -> `experiment_design`), the stage key
`experiment_plan` -> `experiment_design` and the schema id prefixes (`i2h.` -> `hypothesis.`,
`exd.` -> `experiment_design.`) in columns and in the JSON columns that store them. Event
history (`run_events.type`, event payloads) is left as it was written. Deletes the `critic`
model profiles. Drops `research_runs.popper_run_id`.

Revision ID: 20261022_0040
Revises: 20261021_0039
Create Date: 2026-10-22
"""

import json

import sqlalchemy as sa

from alembic import op

revision = "20261022_0040"
down_revision = "20261021_0039"
branch_labels = None
depends_on = None

ENGINES = {"i2h": "hypothesis", "exd": "experiment_design"}
STAGES = {"experiment_plan": "experiment_design"}
# (old prefix, new prefix) of schema ids, with the length of each for SUBSTR.
SCHEMAS = (("i2h.", "hypothesis."), ("exd.", "experiment_design."))

ENGINE_KEYS = {"engine", "engine_key"}
STAGE_KEYS = {"stage_key", "source_stage_key", "target_stage_key", "current_stage_key"}
SCHEMA_KEYS = {"schema", "schema_id"}

# table -> JSON columns that hold stage keys, engine keys or schema ids.
JSON_COLUMNS = {
    "stage_runs": ("input_refs", "config_snapshot"),
    "research_runs": ("obligations",),
    "pi_consultations": ("request", "result"),
}


def _walk(value, engines, stages, schemas):
    """Rename by key name, so a text that merely mentions `exd` is left alone."""
    if isinstance(value, list):
        return [_walk(item, engines, stages, schemas) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        if isinstance(item, str) and key in ENGINE_KEYS:
            item = engines.get(item, item)
        elif isinstance(item, str) and key in STAGE_KEYS:
            item = stages.get(item, item)
        elif isinstance(item, str) and key in SCHEMA_KEYS:
            for old, new in schemas:
                if item.startswith(old):
                    item = new + item[len(old) :]
                    break
        else:
            item = _walk(item, engines, stages, schemas)
        out[key] = item
    return out


def _rename_json(engines, stages, schemas) -> None:
    bind = op.get_bind()
    for table_name, columns in JSON_COLUMNS.items():
        for name in columns:
            table = sa.table(table_name, sa.column("id"), sa.column(name, sa.JSON()))
            for row_id, raw in bind.execute(sa.select(table.c.id, table.c[name])).all():
                if raw is None:
                    continue
                value = json.loads(raw) if isinstance(raw, str) else raw
                renamed = _walk(value, engines, stages, schemas)
                if renamed != value:
                    bind.execute(
                        sa.update(table).where(table.c.id == row_id).values({name: renamed})
                    )


def _rename_columns(engines, stages, schemas) -> None:
    for old, new in engines.items():
        op.execute(
            sa.text("UPDATE stage_runs SET engine_key = :new WHERE engine_key = :old").bindparams(
                new=new, old=old
            )
        )
    for old, new in stages.items():
        for table, column in (
            ("stage_runs", "stage_key"),
            ("research_runs", "current_stage_key"),
            ("run_events", "stage_key"),
            ("pi_notes", "stage_key"),
        ):
            op.execute(
                sa.text(f"UPDATE {table} SET {column} = :new WHERE {column} = :old").bindparams(
                    new=new, old=old
                )
            )
    for old, new in schemas:
        op.execute(
            sa.text(
                'UPDATE run_artifacts SET "schema" = :new || SUBSTR("schema", :cut) '
                'WHERE "schema" LIKE :like'
            ).bindparams(new=new, cut=len(old) + 1, like=old + "%")
        )


def _swap(table, name, new):
    with op.batch_alter_table(table) as batch:
        batch.drop_constraint(name, type_="check")
        batch.create_check_constraint(name, new)


def upgrade() -> None:
    _rename_columns(ENGINES, STAGES, SCHEMAS)
    _rename_json(ENGINES, STAGES, SCHEMAS)
    op.execute("DELETE FROM model_profiles WHERE role = 'critic'")
    _swap("model_profiles", "ck_model_profiles_role", "role IN ('stage','review')")
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_column("popper_run_id")


def downgrade() -> None:
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(sa.Column("popper_run_id", sa.String(200)))
        batch.create_unique_constraint("research_runs_popper_run_id_key", ["popper_run_id"])
    _swap("model_profiles", "ck_model_profiles_role", "role IN ('stage','review','critic')")
    engines = {new: old for old, new in ENGINES.items()}
    stages = {new: old for old, new in STAGES.items()}
    schemas = tuple((new, old) for old, new in SCHEMAS)
    _rename_columns(engines, stages, schemas)
    _rename_json(engines, stages, schemas)
