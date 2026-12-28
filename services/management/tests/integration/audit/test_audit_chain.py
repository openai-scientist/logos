from sqlalchemy import event, func, select, update

from management.audit.chain import write_checkpoint
from management.audit.models import DEFAULT_CHAIN, AuditChainHead, AuditEvent, Incident
from management.audit.service import record_audit
from management.projects.models import Project
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.monitoring import login_admin
from tests.helpers.projects import PROJECTS

INTEGRITY = "/api/v1/audit/integrity"


async def _write(harness: Harness, *actions: str) -> None:
    async with harness.factory() as db:
        for action in actions:
            record_audit(
                db,
                actor_user_id=None,
                action=action,
                resource_type="test",
                resource_id="1",
                details={"n": action},
            )
        await db.commit()


async def _states(client) -> list[tuple[str, int | None, int | None]]:
    response = await client.get(INTEGRITY)
    assert response.status_code == 200, response.text
    return [(r["state"], r["seq_from"], r["seq_to"]) for r in response.json()["data"]["ranges"]]


async def test_the_audit_chain_proves_each_range_and_reports_tampering(harness: Harness) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        await _write(harness, "a.one", "a.two")
        async with harness.factory() as db:
            record_audit(
                db, actor_user_id=None, action="a.lost", resource_type="t", resource_id="x"
            )
            await db.rollback()  # a rolled-back change leaves no audit row and no gap
        async with harness.factory() as db:
            assert await write_checkpoint(db, key="checkpoint-key") is True
        await _write(harness, "a.three")

        # Everything up to the checkpoint is proven; the row after it is chained, not sealed.
        (sealed, tail) = await _states(client)
        assert sealed[0] == "verified" and sealed[1] == 1
        assert tail == ("chained", sealed[2] + 1, sealed[2] + 1)

        async with harness.factory() as db:
            # Redaction (a deleted project) keeps the chain provable.
            await db.execute(
                update(AuditEvent).where(AuditEvent.action == "a.one").values(details={})
            )
            await db.commit()
        redacted = (await client.get(INTEGRITY)).json()["data"]
        assert redacted["intact"] is True and redacted["redacted_rows"] == 1

        async with harness.factory() as db:
            # SQLite has no trigger; this stands for someone who bypasses the database guard.
            await db.execute(
                update(AuditEvent).where(AuditEvent.action == "a.two").values(action="a.forged")
            )
            await db.commit()
        report = (await client.get(INTEGRITY)).json()["data"]
        assert report["intact"] is False
        assert [r["state"] for r in report["ranges"]].count("broken") == 1
        async with harness.factory() as db:
            incidents = (await db.scalars(select(Incident.kind))).all()
        assert incidents == ["audit_integrity"]
        # A second check keeps one open incident.
        await client.get(INTEGRITY)
        async with harness.factory() as db:
            assert len((await db.scalars(select(Incident.id))).all()) == 1


async def test_a_session_that_commits_twice_goes_on_from_what_another_wrote_between(
    harness: Harness,
) -> None:
    async def commit(db, action: str) -> None:
        record_audit(db, actor_user_id=None, action=action, resource_type="t", resource_id="1")
        await db.commit()

    async with harness.factory() as first, harness.factory() as second:
        await commit(first, "a.one")
        head = await first.get(AuditChainHead, DEFAULT_CHAIN)  # held, as a longer request may
        await commit(second, "a.two")
        await commit(first, "a.three")
        assert head.seq == 3


async def test_a_member_cannot_read_the_integrity_report(harness: Harness) -> None:
    async with harness.client() as client:
        from tests.helpers.identity import login

        await login(harness, client, uid="someone", email="someone@example.com")
        response = await client.get(INTEGRITY)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_an_action_whose_audit_row_cannot_be_written_does_not_happen(harness: Harness):
    def fails(_mapper, _connection, _row):
        raise RuntimeError("the audit row cannot be written")

    async with harness.client() as client:
        session = await login(harness, client, uid="manager", email="manager@example.com")
        event.listen(AuditEvent, "before_insert", fails)
        try:
            made = await client.post(
                PROJECTS, json={"name": "Study"}, headers=mutation_headers(session["csrf_token"])
            )
        finally:
            event.remove(AuditEvent, "before_insert", fails)
    assert made.status_code == 500
    async with harness.factory() as db:
        assert await db.scalar(select(func.count()).select_from(Project)) == 0
