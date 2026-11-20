from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select, update

from management.projects.models import LegalHold
from management.research import credits
from management.research.models import CostEntry, ResearchRun
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import ready_project, start_run


def _entry(project_id: UUID, run_id: UUID, occurred_at: datetime) -> CostEntry:
    return CostEntry(
        project_id=project_id,
        run_id=run_id,
        source="stage",
        source_id=uuid4(),
        source_key=f"test:{uuid4()}",
        input_tokens=10,
        output_tokens=5,
        credits=7,
        occurred_at=occurred_at,
    )


async def test_spend_outlives_its_project_and_only_expired_unheld_rows_are_purged(
    harness: Harness,
) -> None:
    async with harness.client() as admin_client, harness.client() as pm_client:
        admin = await login_admin(harness, admin_client)
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        project, version = await ready_project(pm_client, pm)
        held = await create_project(pm_client, pm, name="Held study")
        run = (await start_run(pm_client, pm, project["id"], version["id"])).json()["data"]
        now = datetime.now(UTC)
        old = now - timedelta(days=harness.settings.ledger_retention_days + 1)
        pid, hid, rid = UUID(project["id"]), UUID(held["id"]), UUID(run["id"])
        async with harness.factory() as db:
            db.add_all([_entry(pid, rid, old), _entry(hid, rid, old), _entry(pid, rid, now)])
            db.add(
                LegalHold(project_id=hid, reason="audit", placed_by_user_id=uuid4(), placed_at=old)
            )
            await db.execute(update(ResearchRun).values(status="failed", pipeline_key=None))
            await db.commit()

        deleted = await pm_client.delete(
            f"{PROJECTS}/{project['id']}", headers=mutation_headers(pm["csrf_token"])
        )
        assert deleted.status_code == 200, deleted.text
        async with harness.factory() as db:
            kept = {
                (e.project_id, e.occurred_at.replace(tzinfo=UTC))
                for e in await db.scalars(select(CostEntry))
            }
        assert {(pid, old), (hid, old), (pid, now)} <= kept

        async with harness.factory() as db:
            spent = await credits.charged(db, pid)
        purged = await admin_client.post(
            "/api/v1/admin/ledger/purge", headers=mutation_headers(admin["csrf_token"])
        )
        assert purged.json()["data"]["purged"] == 1
        async with harness.factory() as db:
            left = {
                (e.project_id, e.occurred_at.replace(tzinfo=UTC))
                for e in await db.scalars(select(CostEntry))
            }
        assert (pid, old) not in left
        async with harness.factory() as db:  # a purge gives no credits back under the cap
            assert await credits.charged(db, pid) == spent == 14
        assert {(hid, old), (pid, now)} <= left
