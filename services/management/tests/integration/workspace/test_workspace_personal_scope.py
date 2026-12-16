"""A column of personal data keeps the model from the rows: a label alone keeps nothing back."""

from uuid import UUID

from management.workspace.exposure import OPEN, STRICT, scope_of
from management.workspace.models import Workspace
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS
from tests.integration.workspace.test_workspace_data import table
from tests.integration.workspace.test_workspace_prepare import _prepared


async def _scope(harness: Harness, workspace_id: str) -> str:
    async with harness.app.state.session_factory() as db:
        return await scope_of(db, await db.get(Workspace, UUID(workspace_id)))


async def test_a_personal_column_keeps_an_open_dataset_strict_until_a_person_clears_it(
    harness: Harness,
):
    content = table().replace(b"city", b"full_name", 1)
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=content)
        # the dataset's level is open, but full_name names a person: strict
        assert await _scope(harness, ws["id"]) == STRICT
        datasets = (await client.get(f"{PROJECTS}/{s.project['id']}/datasets")).json()["data"]
        cleared = await client.put(
            f"{PROJECTS}/{s.project['id']}/datasets/{datasets[0]['id']}/personal-columns",
            json={"columns": [{"column": "full_name", "personal": False}]},
            headers=s.headers,
        )
        assert cleared.status_code == 200, cleared.text
        assert await _scope(harness, ws["id"]) == OPEN


async def test_a_column_whose_values_are_emails_keeps_the_workspace_strict(harness: Harness):
    """A harmless name does not hide what the cells hold: values read at upload count too."""
    lines = table().splitlines(keepends=True)
    head, rows = lines[0].replace(b"city", b"contact", 1), lines[1:]
    content = head + b"".join(
        row.replace(row.split(b",")[1], f"user{i}@example.com".encode(), 1) if i < 5 else row
        for i, row in enumerate(rows)
    )
    async with harness.client() as client:
        s, ws, _ = await _prepared(harness, client, content=content)
        assert await _scope(harness, ws["id"]) == STRICT


async def test_a_table_made_from_a_scanned_version_keeps_its_scan(harness: Harness):
    """A published table's parent is an Intake: what its original was scanned for still counts."""
    from types import SimpleNamespace

    from sqlalchemy import select

    from management.datasets.models import DatasetVersion
    from management.workspace.exposure import holds_personal

    content = table().replace(b"city", b"contact", 1)
    async with harness.client() as client:
        s, _, _ = await _prepared(harness, client, content=content)
    async with harness.app.state.session_factory() as db:
        intake = await db.scalar(select(DatasetVersion).where(DatasetVersion.kind == "intake"))
        original = await db.get(DatasetVersion, intake.parent_version_id)
        intake.personal_values, original.personal_values = None, ["contact"]
        await db.flush()
        published = SimpleNamespace(
            dataset_id=intake.dataset_id,
            parent_version_id=intake.id,
            personal_values=None,
            column_names=intake.column_names,
        )
        assert await holds_personal(db, UUID(s.project["id"]), published)
        original.personal_values = None
        assert not await holds_personal(db, UUID(s.project["id"]), published)
