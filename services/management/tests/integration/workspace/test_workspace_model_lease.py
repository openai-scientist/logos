"""A Workspace calls its model through the model gateway with a lease, never the key: every call
checks the lease, the Workspace and the data it pins, and its tokens are counted on the lease."""

import importlib.util
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import delete, select, update

from management.configuration.agent_models import seed_profiles
from management.datasets.models import DatasetClassification
from management.identity.bootstrap_admin import bootstrap_admin
from management.research.models import ModelLease
from management.workspace import objects
from management.workspace.model_lease import (
    gateway_url,
    lease_for_workspace,
    revoke,
    workspace_usage,
)
from management.workspace.models import Workspace, WorkspaceInput
from management.workspace.record import study_writes
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.integration.workspace.helpers import study, workspace

GATEWAY = "/api/v1/model-gateway"
MIGRATION = Path(__file__).parents[3] / "alembic/versions/20261209_0131_workspace_model_leases.py"


@pytest.fixture
async def agent_env(harness: Harness, monkeypatch):
    monkeypatch.setenv("LOGOS_AGENT_BASE_URL", "https://agent.test/v1")
    monkeypatch.setenv("LOGOS_AGENT_API_KEY", "agent-test-secret")
    monkeypatch.setenv("LOGOS_AGENT_MODEL", "agent-model")
    for name in ("LOGOS_AGENT_API", "LOGOS_AGENT_REASONING_EFFORT", "LOGOS_AGENT_CRITIC_MODEL"):
        monkeypatch.delenv(name, raising=False)
    # the environment of a first start fills the Platform's model profiles
    await seed_profiles(harness.factory, harness.app.state.secret_box)


def provider_into(harness: Harness, seen: list) -> None:
    def provider(sent: httpx.Request) -> httpx.Response:
        seen.append(sent)
        usage = {"prompt_tokens": 7, "completion_tokens": 3}
        return httpx.Response(200, json={"choices": [], "usage": usage})

    harness.app.state.model_gateway_transport = httpx.MockTransport(provider)


async def call(client, token: str, role="explore"):
    return await client.post(
        f"{GATEWAY}/{role}/chat/completions",
        json={"model": "anything", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": f"Bearer {token}"},
    )


async def pinned_workspace(harness: Harness, client, s) -> tuple[dict, str]:
    """A question Workspace that pins a data handoff naming an uploaded dataset's version."""
    up = await upload_dataset(client, s.session, s.project["id"])
    assert up.status_code == 201, up.text
    dataset_id = up.json()["data"]["id"]
    version_id = up.json()["data"]["latest_version"]["id"]
    source = await workspace(client, s, name="Dữ liệu")
    async with study_writes(harness.app.state) as db:
        row = await objects.create_object(
            db,
            await db.get(Workspace, UUID(source["id"])),
            object_kind="dataset_version",
            data={"dataset_version_id": version_id},
            status="committed",
            actor_kind="user",
            actor_user_id=None,
        )
        handoff = row.object_id
    reader = await workspace(client, s, kind="question", name="Câu hỏi")
    pinned = await client.post(
        f"{s.base}/{reader['id']}/inputs",
        json={"object_id": handoff, "version": 1},
        headers=s.headers,
    )
    assert pinned.status_code == 201, pinned.text
    return reader, dataset_id


async def lease_of(harness: Harness, workspace_id) -> str:
    async with harness.factory() as db:
        ws = await db.get(Workspace, UUID(str(workspace_id)))
        token = await lease_for_workspace(db, harness.settings, ws)
        await db.commit()
    return token


async def test_a_workspace_calls_its_model_through_the_gateway_and_its_tokens_are_counted(
    harness: Harness, agent_env
):
    seen: list[httpx.Request] = []
    provider_into(harness, seen)
    async with harness.client() as client:
        s = await study(harness, client)
        reader, _ = await pinned_workspace(harness, client, s)
        token = await lease_of(harness, reader["id"])
        assert gateway_url(harness.settings).endswith("/model-gateway/explore")

        answered = await call(client, token)
        assert answered.status_code == 200, answered.text
        assert (await call(client, token)).status_code == 200

    (first, _second) = seen
    assert str(first.url) == "https://agent.test/v1/chat/completions"
    assert first.headers["authorization"] == "Bearer agent-test-secret"
    assert json.loads(first.content)["model"] == "agent-model"  # the Workspace's, not the caller's
    async with harness.factory() as db:
        row = await db.scalar(
            select(ModelLease).where(ModelLease.workspace_id == UUID(reader["id"]))
        )
        assert (row.calls, row.input_tokens, row.output_tokens) == (2, 14, 6)
        assert row.research_run_id is None and row.role == "explore"
        assert token not in row.token_sha256
        assert await workspace_usage(db, UUID(reader["id"])) == {
            "calls": 2,
            "input_tokens": 14,
            "output_tokens": 6,
        }
        assert await workspace_usage(db, uuid4()) == {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }


async def test_a_workspace_calls_the_admins_explore_model_before_the_agents(
    harness: Harness, agent_env
):
    seen: list[httpx.Request] = []
    provider_into(harness, seen)
    async with harness.client() as client:
        s = await study(harness, client)
        reader, _ = await pinned_workspace(harness, client, s)
    async with harness.client() as admin:
        session = await login(harness, admin, uid="admin", email="admin@example.com")
        await bootstrap_admin(
            "admin@example.com", settings=harness.settings, session_factory=harness.factory
        )
        saved = await admin.put(
            "/api/v1/admin/models/explore",
            json={
                "provider": "openai_compatible",
                "base_url": "https://explore.test/v1",
                "model": "explore-model",
                "api_key": "explore-test-secret",
            },
            headers=mutation_headers(session["csrf_token"]),
        )
        assert saved.status_code == 200, saved.text
    async with harness.client() as client:
        token = await lease_of(harness, reader["id"])
        assert (await call(client, token)).status_code == 200

    (sent,) = seen
    assert str(sent.url) == "https://explore.test/v1/chat/completions"
    assert sent.headers["authorization"] == "Bearer explore-test-secret"
    assert json.loads(sent.content)["model"] == "explore-model"


async def test_a_workspace_lease_is_refused_once_ended_on_another_role_or_without_its_data(
    harness: Harness, agent_env
):
    seen: list[httpx.Request] = []
    provider_into(harness, seen)
    async with harness.client() as client:
        s = await study(harness, client)
        reader, dataset_id = await pinned_workspace(harness, client, s)
        token = await lease_of(harness, reader["id"])

        assert (await call(client, token, role="stage")).status_code == 401
        assert (await call(client, "not-a-lease")).status_code == 401

        # The dataset the Workspace pins now needs a grant the project does not hold.
        async with harness.factory() as db:
            db.add(
                DatasetClassification(
                    dataset_id=UUID(dataset_id),
                    project_id=UUID(s.project["id"]),
                    level="restricted",
                    created_by_user_id=UUID(s.session["user"]["id"]),
                )
            )
            await db.commit()
        denied = await call(client, token)
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "data_use_denied"

        # Unpinned, the Workspace reads that dataset no more: its calls go on.
        async with harness.factory() as db:
            await db.execute(
                update(WorkspaceInput)
                .where(WorkspaceInput.workspace_id == UUID(reader["id"]))
                .values(unpinned_at=datetime.now(UTC))
            )
            await db.commit()
        assert (await call(client, token)).status_code == 200

        expiring = await lease_of(harness, reader["id"])
        async with harness.factory() as db:
            await db.execute(
                update(ModelLease)
                .where(ModelLease.workspace_id == UUID(reader["id"]))
                .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
            )
            await db.commit()
        assert (await call(client, expiring)).status_code == 401

        revoked = await lease_of(harness, reader["id"])
        async with harness.factory() as db:
            await revoke(db, revoked, "done")
            await db.commit()
        assert (await call(client, revoked)).status_code == 401
    assert len(seen) == 1


async def test_a_workspace_lease_goes_with_its_workspace_or_without_its_model(
    harness: Harness, monkeypatch
):
    monkeypatch.delenv("LOGOS_AGENT_BASE_URL", raising=False)
    async with harness.client() as client:
        s = await study(harness, client)
        async with harness.factory() as db:
            ws = Workspace(project_id=UUID(s.project["id"]), kind="question", name="Tạm")
            db.add(ws)
            await db.flush()
            token = await lease_for_workspace(db, harness.settings, ws)
            await db.commit()

        refused = await call(client, token)  # no model is configured for the Workspaces
        assert refused.status_code == 403
        assert refused.json()["error"]["code"] == "credential_unavailable"

        async with harness.factory() as db:
            await db.execute(delete(Workspace).where(Workspace.id == ws.id))
            await db.commit()
            assert (
                await db.scalar(select(ModelLease).where(ModelLease.workspace_id == ws.id)) is None
            )
        assert (await call(client, token)).status_code == 401


async def test_a_lease_serves_exactly_one_owner(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s)
    for owner in ({"stage_run_id": uuid4(), "workspace_id": UUID(ws["id"])}, {}):
        async with harness.factory() as db:
            db.add(
                ModelLease(
                    token_sha256=uuid4().hex,
                    research_run_id=uuid4(),
                    project_id=UUID(s.project["id"]),
                    role="explore",
                    expires_at=datetime.now(UTC) + timedelta(hours=1),
                    **owner,
                )
            )
            with pytest.raises(sa.exc.IntegrityError, match="ck_model_leases_owner"):
                await db.commit()


def _migration():
    spec = importlib.util.spec_from_file_location("workspace_model_leases_migration", MIGRATION)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def _lease(connection, id_, *, stage=None, consultation=None, workspace=None, run="r"):
    connection.execute(
        sa.text(
            "INSERT INTO model_leases (id, stage_run_id, consultation_id, workspace_id, "
            "research_run_id) VALUES (:id, :stage, :consultation, :workspace, :run)"
        ),
        {"id": id_, "stage": stage, "consultation": consultation, "workspace": workspace,
         "run": run},
    )  # fmt: skip


def test_the_migration_adds_workspace_leases_and_takes_them_away_again():
    migration = _migration()
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        connection.execute(sa.text("CREATE TABLE workspaces (id TEXT PRIMARY KEY)"))
        connection.execute(
            sa.text(
                "CREATE TABLE model_leases (id TEXT PRIMARY KEY, stage_run_id TEXT, "
                "consultation_id TEXT, research_run_id TEXT NOT NULL, CONSTRAINT "
                "ck_model_leases_owner CHECK ((stage_run_id IS NULL) <> (consultation_id IS NULL)))"
            )
        )
        connection.execute(sa.text("INSERT INTO workspaces (id) VALUES ('w')"))
        with Operations.context(MigrationContext.configure(connection)):
            migration.upgrade()
        _lease(connection, "stage", stage="s")
        _lease(connection, "workspace", workspace="w", run=None)
    for wrong in (
        {"stage": "s", "workspace": "w"},
        {},
        {"stage": "s", "run": None},
    ):
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
            _lease(connection, "wrong", **wrong)
    with engine.begin() as connection:
        with Operations.context(MigrationContext.configure(connection)):
            migration.downgrade()
        rows = connection.execute(sa.text("SELECT id FROM model_leases")).scalars().all()
        assert rows == ["stage"]
        columns = [c["name"] for c in sa.inspect(connection).get_columns("model_leases")]
        assert "workspace_id" not in columns
    for wrong in ({"stage": "s", "consultation": "c"}, {"stage": "s", "run": None}):
        with pytest.raises(sa.exc.IntegrityError), engine.begin() as connection:
            connection.execute(
                sa.text(
                    "INSERT INTO model_leases (id, stage_run_id, consultation_id, "
                    "research_run_id) VALUES ('x', :stage, :consultation, :run)"
                ),
                {"stage": wrong.get("stage"), "consultation": wrong.get("consultation"),
                 "run": wrong.get("run", "r")},
            )  # fmt: skip
    engine.dispose()
