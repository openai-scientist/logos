from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from sqlalchemy import select

from management.projects.models import LegalHold
from management.research import credits
from management.research.models import CostEntry
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS, create_project


def _entry(project_id: UUID, occurred_at: datetime) -> CostEntry:
    return CostEntry(
        project_id=project_id,
        source="workspace",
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
        project = await create_project(pm_client, pm)
        held = await create_project(pm_client, pm, name="Held study")
        now = datetime.now(UTC)
        old = now - timedelta(days=harness.settings.ledger_retention_days + 1)
        pid, hid = UUID(project["id"]), UUID(held["id"])
        async with harness.factory() as db:
            db.add_all([_entry(pid, old), _entry(hid, old), _entry(pid, now)])
            db.add(
                LegalHold(project_id=hid, reason="audit", placed_by_user_id=uuid4(), placed_at=old)
            )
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

        # An exception that ended before the cutoff keeps what was spent under it after its
        # rows are purged: the cap does not drop, so the account is not frozen by the purge.
        from management.research.models import BudgetAllocation

        sid = uuid4()
        async with harness.factory() as db:
            db.add_all([
                BudgetAllocation(project_id=sid, amount=1000, created_by_user_id=sid,
                                 created_at=old - timedelta(days=10)),
                BudgetAllocation(project_id=sid, amount=5000, created_by_user_id=sid,
                                 expires_at=old + timedelta(hours=1),
                                 created_at=old - timedelta(days=10)),
            ])  # fmt: skip
            spend = _entry(sid, old)
            spend.credits = 3000
            db.add(spend)
            await db.commit()
            before = await credits.cap(db, sid)
        await admin_client.post(
            "/api/v1/admin/ledger/purge", headers=mutation_headers(admin["csrf_token"])
        )
        async with harness.factory() as db:
            assert (before, await credits.cap(db, sid), await credits.charged(db, sid)) == (
                3000,
                3000,
                3000,
            )


async def test_only_spent_sessions_and_read_notices_are_pruned(harness: Harness) -> None:
    from management.identity.models import AuthSession
    from management.projects.models import Notification
    from management.projects.spent_rows import prune_spent_rows

    old = datetime.now(UTC) - timedelta(days=harness.settings.spent_row_retention_days + 1)
    async with harness.client() as kept_client, harness.client() as ended_client:
        pm = await login(harness, kept_client, uid="pm", email="pm@example.com")
        await login(harness, ended_client, uid="pm", email="pm@example.com")
        project = await create_project(kept_client, pm)
    me, pid = UUID(pm["user"]["id"]), UUID(project["id"])
    async with harness.factory() as db:
        sessions = list(await db.scalars(select(AuthSession).order_by(AuthSession.created_at)))
        sessions[1].revoked_at = old
        notices = {"unread": None, "recent": datetime.now(UTC), "old": old}
        ids = {name: uuid4() for name in notices}
        for name, read_at in notices.items():
            db.add(
                Notification(
                    id=ids[name], recipient_user_id=me, kind="invite_accepted", project_id=pid,
                    read_at=read_at,
                )
            )  # fmt: skip
        await db.commit()

    assert await prune_spent_rows(harness.app.state) == 2
    async with harness.factory() as db:
        assert list(await db.scalars(select(AuthSession.id))) == [sessions[0].id]
        assert set(await db.scalars(select(Notification.id))) == {ids["unread"], ids["recent"]}
