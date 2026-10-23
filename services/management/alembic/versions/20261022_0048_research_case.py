"""Replace `research_runs.topic`, `objective` and `charter` with `research_case` (spec §19.4).

A run's case holds the researcher's problem and intent plus the PI's charter. Old rows get a case
built from what they had:

- problem: the objective, else the topic unless the topic is the text the Platform used to
  generate for a dataset run ("Research questions the dataset ... can answer");
- intent: `explore_dataset` when the run has a dataset and no objective, else `explain` with the
  text "Not stated (run created before research cases)";
- charter: the old charter without `question`, `motivation` and `constraints` (and without the
  `version`, `author`, `post_hoc` and `reason` the Platform added to it);
- domains: the old `domains` column, trimmed, without duplicates, at most 10; the column is
  dropped, the case is the only place a run keeps its domains;
- status: a run without a dataset is `settled` (version 1) unless it has no stage run yet and its
  charter is pending, because the charter settles it then. A run with a dataset stays `draft`:
  its problem is in the dataset stage's brief, a file this migration cannot read. Accepting the
  dataset stage settles it as for a new run; a run that accepted it before this migration is
  settled from that brief by the Platform's sweep (`orchestrator.settle_migrated_cases`), or
  when its next stage starts (`orchestrator.start_stage`).

Every built case is checked against the contract model, so a stored case always loads.

Revision ID: 20261022_0048
Revises: 20261022_0047
Create Date: 2026-10-22
"""

import json
from uuid import UUID

import sqlalchemy as sa
from logos_contract import ResearchCase

from alembic import op

revision = "20261022_0048"
down_revision = "20261022_0047"
branch_labels = None
depends_on = None

NOT_STATED = "Not stated (run created before research cases)"
EXPLORE_TEXT = "Explore the dataset to find the questions it can answer"
GENERATED_PREFIX = "Research questions the dataset "
CHARTER_KEYS = (
    "objectives",
    "scope_in",
    "scope_out",
    "success_criteria",
    "kill_criteria",
    "risk_posture",
    "assumptions",
    "profile",
)
TEXT_MIN, TEXT_MAX = 12, 2000
MAX_DOMAINS = 10

runs = sa.table(
    "research_runs",
    sa.column("id"),
    sa.column("topic", sa.Text),
    sa.column("objective", sa.Text),
    sa.column("charter", sa.JSON),
    sa.column("domains", sa.JSON),
    sa.column("charter_status", sa.Text),
    sa.column("dataset_version_id"),
    sa.column("research_case", sa.JSON),
)
stage_runs = sa.table("stage_runs", sa.column("research_run_id"))


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def _problem_text(topic, objective) -> str | None:
    objective = (objective or "").strip()
    topic = (topic or "").strip()
    text = objective or ("" if topic.startswith(GENERATED_PREFIX) else topic)
    text = text[:TEXT_MAX].strip()
    return text if len(text) >= TEXT_MIN else None


def _charter(old) -> dict | None:
    old = _json(old)
    if not isinstance(old, dict):
        return None
    charter = {key: old[key] for key in CHARTER_KEYS if key in old}
    # A charter that would not validate is dropped; the PI reading is not worth a broken case.
    if not charter.get("objectives") or not charter.get("success_criteria"):
        return None
    if charter.get("risk_posture") not in {None, "exploratory", "confirmatory"}:
        del charter["risk_posture"]
    return charter


def _domains(old) -> list[str]:
    domains: list[str] = []
    for domain in _json(old) or []:
        domain = str(domain).strip()
        if domain and domain.lower() not in {d.lower() for d in domains}:
            domains.append(domain)
    return domains[:MAX_DOMAINS]


def build_case(row, has_stage: bool) -> dict:
    has_dataset = row.dataset_version_id is not None
    problem = _problem_text(row.topic, row.objective)
    exploring = has_dataset and not (row.objective or "").strip()
    if exploring:
        problem = None  # the dataset stage's brief holds it; a placeholder would hide that
    settled = not has_dataset and (has_stage or row.charter_status != "pending")
    if problem is None and not exploring:
        problem = NOT_STATED
    return {
        "version": 1,
        "status": "settled" if settled else "draft",
        "intent": {
            "kind": "explore_dataset" if exploring else "explain",
            "text": EXPLORE_TEXT if exploring else NOT_STATED,
        },
        "problem": (
            {"text": problem, "source": "dataset_proposed" if exploring else "researcher"}
            if problem
            else None
        ),
        "context": "",
        "constraints": [],
        "references": [],
        "domains": _domains(row.domains),
        "dataset_version_id": str(UUID(str(row.dataset_version_id))) if has_dataset else None,
        "charter": _charter(row.charter),
    }


def upgrade() -> None:
    connection = op.get_bind()
    op.add_column("research_runs", sa.Column("research_case", sa.JSON(), nullable=True))
    started = set(connection.scalars(sa.select(stage_runs.c.research_run_id).distinct()))
    for row in connection.execute(sa.select(runs)).all():
        case = build_case(row, row.id in started)
        ResearchCase.model_validate(case)  # fail the upgrade, not a later page load
        connection.execute(sa.update(runs).where(runs.c.id == row.id).values(research_case=case))
    with op.batch_alter_table("research_runs") as batch:
        batch.alter_column("research_case", existing_type=sa.JSON(), nullable=False)
        batch.drop_column("topic")
        batch.drop_column("objective")
        batch.drop_column("charter")
        batch.drop_column("domains")


def downgrade() -> None:
    connection = op.get_bind()
    with op.batch_alter_table("research_runs") as batch:
        batch.add_column(sa.Column("topic", sa.Text(), nullable=True))
        batch.add_column(sa.Column("objective", sa.Text(), nullable=True))
        batch.add_column(sa.Column("charter", sa.JSON(), nullable=True))
        batch.add_column(sa.Column("domains", sa.JSON(), nullable=True))
    for row in connection.execute(sa.select(runs.c.id, runs.c.research_case)).all():
        case = _json(row.research_case)
        problem = (case.get("problem") or {}).get("text")
        topic = problem or case["intent"]["text"]
        charter = case.get("charter")
        connection.execute(
            sa.update(runs)
            .where(runs.c.id == row.id)
            .values(
                topic=topic,
                domains=case.get("domains") or [],
                objective=problem if case.get("dataset_version_id") and problem else None,
                # The old charter required a question; the problem is the closest thing.
                charter={"question": topic, **charter} if charter else sa.null(),
            )
        )
    with op.batch_alter_table("research_runs") as batch:
        batch.drop_column("research_case")
