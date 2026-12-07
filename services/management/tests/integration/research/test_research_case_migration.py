import importlib.util
import json
from pathlib import Path
from uuid import uuid4

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from logos_contract import ResearchCase

PATH = Path(__file__).parents[3] / "alembic/versions/20261022_0048_research_case.py"
DATASET = uuid4()
OLD_CHARTER = {
    "question": "Does A beat B?",
    "motivation": "Because",
    "objectives": ["Compare A and B"],
    "success_criteria": ["A beats B"],
    "constraints": ["No GPUs"],
    "risk_posture": "confirmatory",
    "profile": {"domain": "ml", "research_type": "comparison"},
    "version": 2,
    "author": "pi",
    "post_hoc": False,
    "reason": None,
}


def _load():
    spec = importlib.util.spec_from_file_location("research_case_migration", PATH)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _create(connection):
    connection.execute(
        sa.text(
            "CREATE TABLE research_runs (id TEXT PRIMARY KEY, topic TEXT, objective TEXT, "
            "charter JSON, domains JSON, dataset_version_id CHAR(32), charter_status TEXT)"
        )
    )
    connection.execute(
        sa.text("CREATE TABLE stage_runs (id TEXT PRIMARY KEY, research_run_id TEXT)")
    )
    rows = [
        # id, topic, objective, charter, domains, dataset, has a stage run, charter status
        ("plain", "Does A beat B on long documents?", None, OLD_CHARTER, ["ml"], None, True),
        ("fresh", "Does A beat B on long documents?", None, None, ["ml"], None, False, "pending"),
        (
            "many",
            "Does A beat B on long documents?",
            None,
            None,
            [" ML ", "ml", *[f"d{i}" for i in range(12)]],
            None,
            False,
        ),
        (
            "typed",
            "Typed text for the dataset run",
            "Does study time matter?",
            None,
            [],
            DATASET,
            True,
        ),
        (
            "explore",
            "Research questions the dataset Exams can answer",
            None,
            None,
            [],
            DATASET,
            False,
        ),
        (
            "explored",
            "Research questions the dataset Exams can answer",
            None,
            None,
            [],
            DATASET,
            True,
        ),
    ]
    for id_, topic, objective, charter, domains, dataset, has_stage, *status in rows:
        connection.execute(
            sa.text(
                "INSERT INTO research_runs VALUES (:id, :topic, :objective, :charter, :domains, "
                ":dataset, :status)"
            ),
            {
                "id": id_,
                "topic": topic,
                "objective": objective,
                "charter": json.dumps(charter) if charter else None,
                "domains": json.dumps(domains),
                "dataset": dataset.hex if dataset else None,
                "status": status[0] if status else "none",
            },
        )
        if has_stage:
            connection.execute(
                sa.text("INSERT INTO stage_runs VALUES (:id, :run)"),
                {"id": f"s-{id_}", "run": id_},
            )


def _cases(connection) -> dict[str, dict]:
    rows = connection.execute(sa.text("SELECT id, research_case FROM research_runs")).all()
    return {id_: json.loads(case) for id_, case in rows}


def _columns(connection):
    return {column["name"] for column in sa.inspect(connection).get_columns("research_runs")}


def test_upgrade_builds_a_valid_case_for_every_old_run():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        columns = _columns(connection)
        assert "research_case" in columns
        assert not columns & {"topic", "objective", "charter", "domains"}
        assert "charter_status" in columns
        cases = _cases(connection)
    for case in cases.values():
        ResearchCase.model_validate(case)  # every migrated case is loadable

    plain = cases["plain"]
    assert plain["status"] == "settled" and plain["version"] == 1
    assert plain["problem"] == {"text": "Does A beat B on long documents?", "source": "researcher"}
    assert plain["intent"] == {
        "kind": "explain",
        "text": "Not stated (run created before research cases)",
    }
    assert plain["domains"] == ["ml"] and plain["dataset_version_id"] is None
    # The researcher's part and the PI's bookkeeping are gone from the charter.
    assert plain["charter"] == {
        "objectives": ["Compare A and B"],
        "success_criteria": ["A beats B"],
        "risk_posture": "confirmatory",
        "profile": {"domain": "ml", "research_type": "comparison"},
    }

    # A pending charter settles the case later; without one nothing would.
    assert cases["fresh"]["status"] == "draft" and cases["fresh"]["charter"] is None
    many = cases["many"]
    assert many["status"] == "settled"
    assert many["domains"] == ["ML", *[f"d{i}" for i in range(9)]]  # trimmed, unique, at most 10

    typed = cases["typed"]  # the objective wins over the topic
    assert typed["problem"]["text"] == "Does study time matter?"
    assert typed["intent"]["kind"] == "explain"
    assert typed["dataset_version_id"] == str(DATASET)
    # The dataset stage may have refined it: the accepted brief settles the case, not this guess.
    assert typed["status"] == "draft"

    explore = cases["explore"]  # the generated topic is not a problem
    assert explore["intent"]["kind"] == "explore_dataset"
    assert explore["problem"] is None and explore["status"] == "draft"

    # The brief is out of reach: the case waits for it instead of taking a placeholder problem.
    explored = cases["explored"]
    assert explored["status"] == "draft" and explored["problem"] is None


def test_downgrade_restores_the_old_columns_from_the_case():
    migration = _load()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        _create(connection)
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
            migration.downgrade()
        assert _columns(connection) >= {"topic", "objective", "charter", "domains"}
        assert "research_case" not in _columns(connection)
        rows = {
            row.id: row
            for row in connection.execute(
                sa.text("SELECT id, topic, objective, charter, domains FROM research_runs")
            )
        }
    assert rows["plain"].topic == "Does A beat B on long documents?"
    assert rows["plain"].objective is None  # no dataset
    assert json.loads(rows["plain"].charter)["question"] == "Does A beat B on long documents?"
    assert rows["typed"].objective == "Does study time matter?"
    assert rows["fresh"].charter is None
    assert json.loads(rows["plain"].domains) == ["ml"]
