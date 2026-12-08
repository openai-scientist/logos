import asyncio
import os
from collections.abc import AsyncIterator
from datetime import timedelta
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text, update
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from management.audit.chain import verify_chain, write_checkpoint
from management.audit.models import AuditCheckpoint, AuditEvent
from management.audit.service import record_audit
from management.core.config import Settings
from management.db.base import Base
from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import DEFAULT_TENANT_ID, EmailOtp, Tenant, User, UserStatus
from management.main import create_app
from management.projects.models import ProjectMembership
from tests.helpers.harness import CONNECTION_KEY, Harness
from tests.helpers.identity import (
    emailed_code,
    emailed_link_token,
    login,
    mutation_headers,
    post,
    start,
)
from tests.helpers.projects import PROJECTS, add_member, create_project


@pytest_asyncio.fixture
async def postgres_harness(tmp_path) -> AsyncIterator[Harness]:
    database_url = os.environ.get("PLATFORM_POSTGRES_TEST_URL")
    if not database_url:
        pytest.skip("PLATFORM_POSTGRES_TEST_URL is not configured")

    schema = f"platform_test_{uuid4().hex}"
    admin_engine = create_async_engine(database_url, pool_pre_ping=True)
    async with admin_engine.begin() as connection:
        await connection.execute(text(f'CREATE SCHEMA "{schema}"'))

    engine = create_async_engine(
        database_url,
        connect_args={"server_settings": {"search_path": schema}},
        pool_pre_ping=True,
    )
    app = None
    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
            # The migration that adds tenants creates the default one; create_all does not.
            await connection.execute(
                Tenant.__table__.insert().values(
                    id=DEFAULT_TENANT_ID, name="default", state="active"
                )
            )
        settings = Settings(
            # Never read the developer's settings file: it may point at real services.
            _env_file=None,
            storage_backend="local",
            app_env="test",
            storage_local_root=str(tmp_path / "storage"),
            connection_secret_key=CONNECTION_KEY,
            database_url=database_url,
            cors_allowed_origins="http://localhost:3000",
            session_signing_secret="postgres-test-session-signing-secret",
            auth_session_rate_limit=1000,
            auth_code_rate_limit=1000,
            # As in the SQLite harness: tests sign the same user in again right away.
            otp_resend_cooldown_seconds=0,
            otp_max_sends_per_hour=20,
        )
        factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
        app = create_app(settings, engine=engine, session_factory=factory)
        yield Harness(app, factory, settings)
    finally:
        if app is not None:
            await app.state.notification_hub.close()
            await app.state.invite_candidates_hub.close()
        await engine.dispose()
        async with admin_engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin_engine.dispose()


async def _shared_project_with_two_managers(harness: Harness, first_client, second_client):
    """A project with two Project Managers and one Researcher."""
    first = await login(harness, first_client, uid="manager-one", email="manager-one@example.com")
    second = await login(harness, second_client, uid="manager-two", email="manager-two@example.com")
    async with harness.client() as researcher_client:
        await login(harness, researcher_client, uid="researcher", email="researcher@example.com")
    project = await create_project(first_client, first)
    second_member = await add_member(
        first_client, first, project["id"], "manager-two@example.com", "project_manager"
    )
    await add_member(first_client, first, project["id"], "researcher@example.com", "researcher")
    members = (await first_client.get(f"{PROJECTS}/{project['id']}/members")).json()["data"]
    first_member = next(item for item in members if item["user_id"] == first["user"]["id"])
    return project, (first, first_member), (second, second_member)


async def _active_managers(harness: Harness, project_id: str) -> int:
    async with harness.factory() as db:
        rows = (
            await db.execute(
                select(ProjectMembership, User)
                .join(User, User.id == ProjectMembership.user_id)
                .where(
                    ProjectMembership.project_id == UUID(project_id),
                    ProjectMembership.status == "active",
                    ProjectMembership.role_code == "project_manager",
                    User.status == UserStatus.ACTIVE,
                )
            )
        ).all()
        return len(rows)


@pytest.mark.db
@pytest.mark.asyncio
async def test_concurrent_manager_suspensions_keep_one_active_manager(
    postgres_harness: Harness,
) -> None:
    harness = postgres_harness
    async with (
        harness.client() as admin_client,
        harness.client() as first_client,
        harness.client() as second_client,
    ):
        admin = await login(harness, admin_client, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project, (first, _), (second, _) = await _shared_project_with_two_managers(
            harness, first_client, second_client
        )
        responses = await asyncio.gather(
            *(
                admin_client.patch(
                    f"/api/v1/users/{session['user']['id']}/status",
                    json={"status": "suspended"},
                    headers=mutation_headers(admin["csrf_token"]),
                )
                for session in (first, second)
            )
        )

    assert sorted(response.status_code for response in responses) == [200, 409]
    conflict = next(response for response in responses if response.status_code == 409)
    assert conflict.json()["error"]["code"] == "LAST_PROJECT_MANAGER"
    assert await _active_managers(harness, project["id"]) == 1


async def _let_another_code_go(harness: Harness) -> None:
    """Move the last send back in time, as if the resend wait had passed."""
    async with harness.factory() as db:
        await db.execute(update(EmailOtp).values(sent_at=EmailOtp.sent_at - timedelta(minutes=5)))
        await db.commit()


@pytest.mark.db
@pytest.mark.asyncio
async def test_concurrent_code_checks_and_sends_respect_the_limits(
    postgres_harness: Harness,
) -> None:
    harness = postgres_harness
    email = "new@example.com"
    async with harness.client() as first, harness.client() as second:
        await start(first, email)
        code = emailed_code(harness, email)
        wrong = f"{(int(code) + 1) % 10**6:06d}"

        # Two wrong codes at once are two checks, not one.
        responses = await asyncio.gather(
            *(post(client, "email/verify", email=email, code=wrong) for client in (first, second))
        )
        assert [response.status_code for response in responses] == [400, 400]
        async with harness.factory() as db:
            row = await db.scalar(select(EmailOtp))
        assert (row.attempts, row.failed_attempts) == (2, 2)

        # Two requests for a new code at once send one.
        harness.settings.otp_resend_cooldown_seconds = 60
        await _let_another_code_go(harness)
        await asyncio.gather(
            *(post(client, "email/start", email=email) for client in (first, second))
        )
        assert len(harness.emails.sent) == 1
        async with harness.factory() as db:
            assert (await db.scalar(select(EmailOtp))).send_count == 2


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_code_and_the_link_together_sign_in_once(postgres_harness: Harness) -> None:
    harness = postgres_harness
    harness.settings.app_url = "http://localhost:3000"
    async with harness.client() as by_code, harness.client() as by_link:
        for attempt in range(4):
            email = f"both-{attempt}@example.com"
            await start(by_code, email)
            token = emailed_link_token(harness, email, keep=True)
            code = emailed_code(harness, email)
            answers = await asyncio.gather(
                post(by_code, "email/verify", email=email, code=code),
                post(by_link, "email/verify-link", token=token),
            )
            assert sorted(answer.status_code for answer in answers) == [200, 400]


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_database_refuses_to_change_audit_evidence(postgres_harness: Harness) -> None:
    harness = postgres_harness
    async with harness.factory() as db:
        for action in ("evidence.one", "evidence.two"):
            record_audit(
                db,
                actor_user_id=None,
                action=action,
                resource_type="test",
                resource_id="1",
                details={"kept": action},
            )
        await db.commit()

    async with harness.factory() as db:
        # Redaction leaves the chained hash intact, so it is the one allowed change.
        await db.execute(
            update(AuditEvent).where(AuditEvent.action == "evidence.one").values(details={})
        )
        await db.commit()
    for statement in (
        update(AuditEvent).where(AuditEvent.action == "evidence.two").values(action="forged"),
        update(AuditEvent).where(AuditEvent.action == "evidence.two").values(details={"x": 1}),
        delete(AuditEvent).where(AuditEvent.action == "evidence.two"),
    ):
        async with harness.factory() as db:
            with pytest.raises(DBAPIError, match="audit evidence is never"):
                await db.execute(statement)
    async with harness.factory() as db:
        assert await write_checkpoint(db, key=None) is True
        with pytest.raises(DBAPIError, match="audit evidence is never"):
            await db.execute(delete(AuditCheckpoint))
    async with harness.factory() as db:
        report = await verify_chain(db, key=None)
    assert report.intact and report.redacted_rows == 1


@pytest.mark.db
@pytest.mark.asyncio
async def test_the_study_record_is_only_added_to_and_leaves_with_its_project(
    postgres_harness: Harness,
) -> None:
    from sqlalchemy import func

    from management.projects.removal import delete_project_rows
    from management.workspace.models import StudyRecord
    from management.workspace.record import append_record, study_writes
    from tests.integration.workspace.helpers import study, workspace

    harness = postgres_harness
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
    workspace_id = UUID(ws["id"])
    async with study_writes(harness.app.state, workspace_id) as db:
        await append_record(
            db, workspace_id, kind="note", payload={"summary": "kept"}, actor_kind="user",
            actor_user_id=None,
        )  # fmt: skip
    mine = StudyRecord.workspace_id == workspace_id
    for statement in (
        update(StudyRecord).where(mine).values(kind="forged"),
        update(StudyRecord).where(mine).values(payload={}),
        delete(StudyRecord).where(mine),
    ):
        async with harness.factory() as db:
            with pytest.raises(DBAPIError, match="only added to"):
                await db.execute(statement)

    count = select(func.count()).select_from(StudyRecord).where(mine)
    async with harness.factory() as db:
        assert await db.scalar(count) > 0
        # the removal of the project takes its records with it, and only there may they go
        await delete_project_rows(db, UUID(s.project["id"]))
        await db.commit()
    async with harness.factory() as db:
        assert await db.scalar(count) == 0
