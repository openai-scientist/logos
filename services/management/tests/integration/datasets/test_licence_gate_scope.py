"""The licence gate's scope, asserted from the outside.

The gate exists to make a researcher read terms that already exist, and only a public repository
publishes terms. A researcher uploading their own file is the source, so there is no
redistribution question for them to answer; a connection reads a database they configured with
their own credentials and which carries no licence document either, and its real risk is data
sensitivity, which the system answers with local storage rather than a licence class.

Applying the gate to everything would look safer and would refuse the most-used path. These tests
exist so that widening it fails here instead of breaking the product.
"""

import pytest
from sqlalchemy import select

from management.connections.connectors.base import Column
from management.datasets.models import DatasetVersion
from tests.fakes import FakeTable
from tests.helpers.connections import connected_project, external_database
from tests.helpers.datasets import import_dataset, upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS, create_project

CSV = b"id,score\n1,10\n2,20\n"

SCORES = FakeTable(
    columns=[Column("student_id", "integer"), Column("exam_score", "numeric")],
    rows=[(1, 70), (2, 81)],
)

#: Every key the public-import path writes about terms. None of them may appear on another path.
LICENCE_KEYS = {"licence_class", "licence_confirmed_by", "licence_confirmed_at", "license"}


async def _only_version(harness: Harness) -> DatasetVersion:
    async with harness.factory() as db:
        return await db.scalar(select(DatasetVersion))


@pytest.mark.asyncio
async def test_an_uploaded_file_is_never_asked_about_a_licence(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        response = await upload_dataset(
            client, session, project["id"], name="My own survey", content=CSV
        )

    assert response.status_code == 201, response.text
    version = await _only_version(harness)
    assert version.source_type == "upload"
    assert not LICENCE_KEYS & set(version.source_details or {})


@pytest.mark.asyncio
async def test_a_connection_import_is_never_asked_about_a_licence(harness: Harness) -> None:
    external_database(harness)
    harness.connectors.tables["public", "scores"] = SCORES
    async with harness.client() as client:
        session, project, url = await connected_project(harness, client)
        connection_id = url.rsplit("/", 1)[-1]
        response = await import_dataset(
            client, session, project["id"], connection_id, name="Lab scores"
        )

    assert response.status_code == 201, response.text
    version = await _only_version(harness)
    assert version.source_type == "connection"
    assert not LICENCE_KEYS & set(version.source_details or {})


@pytest.mark.asyncio
async def test_the_upload_request_carries_no_confirmation_field_to_send(harness: Harness) -> None:
    """A field that exists is a field someone will wire into a form. The upload request has none,
    so there is nothing to tick on a path where the researcher is the source."""
    schema = harness.app.openapi()
    upload = schema["paths"][f"{PROJECTS}/{{project_id}}/datasets"]["post"]
    body = str(upload.get("requestBody", {}))
    assert "licence_confirmed" not in body
