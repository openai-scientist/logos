
import pytest
from sqlalchemy import select

from management.research.models import CostEntry
from management.research.orchestrator import apply_engine_event
from tests.helpers.research import lifecycle, open_pipeline


@pytest.fixture
async def pipeline(tmp_path):
    async with open_pipeline(tmp_path) as state:
        yield state


async def entries(db, run):
    rows = await db.scalars(
        select(CostEntry).where(CostEntry.run_id == run.id).order_by(CostEntry.occurred_at)
    )
    return list(rows)


def usage(input_tokens, output_tokens):
    return {"usage": {"stage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}}


async def test_running_totals_become_increases_and_a_replay_adds_nothing(pipeline):
    _, db, run, stage, _ = pipeline
    first = lifecycle("run.cost", payload=usage(1000, 500), seq=1)
    await apply_engine_event(db, stage, first)
    await apply_engine_event(db, stage, lifecycle("run.cost", payload=usage(3000, 900), seq=2))
    # The engine sends the first report again after a retry.
    await apply_engine_event(db, stage, first)

    rows = await entries(db, run)
    assert [(r.input_tokens, r.output_tokens) for r in rows] == [(1000, 500), (2000, 400)]
    assert {r.source for r in rows} == {"stage"}
    assert rows[0].model == stage.config_snapshot["models"]["stage"]["model"]
    assert sum(r.input_tokens + r.output_tokens for r in rows) == stage.tokens_used


async def test_a_lower_total_records_nothing(pipeline):
    _, db, run, stage, _ = pipeline
    await apply_engine_event(db, stage, lifecycle("run.cost", payload=usage(300, 30), seq=1))
    await apply_engine_event(db, stage, lifecycle("run.cost", payload=usage(100, 10), seq=2))
    rows = await entries(db, run)
    assert [(r.input_tokens, r.output_tokens) for r in rows] == [(300, 30)]
