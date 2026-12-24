import json

from sqlalchemy import select

from management.audit.models import Incident
from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


async def test_a_provider_key_in_a_text_field_is_refused_never_stored_and_opens_an_incident(
    harness: Harness,
) -> None:
    key = "sk-ant-" + "a1B2" * 8
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        leaked = await client.post(
            PROJECTS,
            json={"name": "Study", "description": f"my key is {key}"},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert leaked.status_code == 422
        assert leaked.json()["error"]["reason"] == "SECRET_DETECTED"
        assert key not in leaked.text
        assert (await client.get(PROJECTS)).json()["data"] == []
        async with harness.factory() as db:
            [incident] = await db.scalars(
                select(Incident).where(Incident.kind == "secret_exposure")
            )
        assert incident.details["field"] == "description"
        assert key not in json.dumps(incident.details)

        # The text fields of a form are scanned too.
        project = await create_project(client, session)
        named = await upload_dataset(client, session, project["id"], name=f"scores {key}")
        assert named.json()["error"]["reason"] == "SECRET_DETECTED"
        assert key not in named.text
        plain = await upload_dataset(client, session, project["id"], name="Scores")
        assert plain.status_code == 201, plain.text  # positive control
