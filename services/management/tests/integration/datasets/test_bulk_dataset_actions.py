import io
import zipfile
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from management.identity.models import User
from management.research.models import ResearchRun
from tests.helpers.datasets import CSV, stored_files, upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.helpers.research import case_dict


@pytest.mark.asyncio
async def test_bulk_delete_removes_what_it_may_and_names_what_it_may_not(
    harness: Harness, tmp_path
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])

        first = (await upload_dataset(client, session, project["id"], name="First")).json()["data"]
        second = (await upload_dataset(client, session, project["id"], name="Second")).json()[
            "data"
        ]
        used = (await upload_dataset(client, session, project["id"], name="Used")).json()["data"]
        async with harness.factory() as db:
            owner = await db.scalar(select(User).where(User.email == "owner@example.com"))
            db.add(
                ResearchRun(
                    id=uuid4(),
                    project_id=UUID(project["id"]),
                    created_by_user_id=owner.id,
                    dataset_version_id=UUID(used["latest_version"]["id"]),
                    research_case=case_dict(),
                    token_budget=1_000_000,
                    status="completed",
                )
            )
            await db.commit()
        assert len(stored_files(tmp_path)) == 3

        missing = str(uuid4())
        result = await client.post(
            f"{base}/bulk-delete",
            # A repeated id counts once.
            json={"dataset_ids": [first["id"], used["id"], second["id"], missing, first["id"]]},
            headers=headers,
        )
        assert result.status_code == 200, result.text
        data = result.json()["data"]
        assert [item["id"] for item in data["deleted"]] == [first["id"], second["id"]]
        assert {item["id"]: item["code"] for item in data["failed"]} == {
            used["id"]: "DATASET_IN_USE",
            missing: "NOT_FOUND",
        }
        assert next(item for item in data["failed"] if item["id"] == missing)["name"] is None

        # The refused dataset stays, with its file; the deleted ones are gone from both.
        assert [item["id"] for item in (await client.get(base)).json()["data"]] == [used["id"]]
        assert len(stored_files(tmp_path)) == 1
        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        deleted_events = [
            item for item in audit.json()["data"] if item["action"] == "dataset.deleted"
        ]
        assert len(deleted_events) == 2


@pytest.mark.asyncio
async def test_bulk_delete_keeps_the_owner_rule_per_dataset(harness: Harness) -> None:
    async with harness.client() as client, harness.client() as other_client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        other = await login(harness, other_client, uid="other", email="other@example.com")
        project = await create_project(client, session)
        await add_member(client, session, project["id"], "other@example.com", "researcher")
        base = f"{PROJECTS}/{project['id']}/datasets"

        mine = (await upload_dataset(client, session, project["id"], name="Mine")).json()["data"]
        theirs = (await upload_dataset(other_client, other, project["id"], name="Theirs")).json()[
            "data"
        ]

        as_researcher = await other_client.post(
            f"{base}/bulk-delete",
            json={"dataset_ids": [mine["id"], theirs["id"]]},
            headers=mutation_headers(other["csrf_token"]),
        )
        assert as_researcher.status_code == 200, as_researcher.text
        data = as_researcher.json()["data"]
        assert [item["id"] for item in data["deleted"]] == [theirs["id"]]
        assert data["failed"][0]["id"] == mine["id"]
        assert data["failed"][0]["code"] == "DATASET_OWNER_ONLY"

        # A Project Manager may delete what others uploaded.
        again = (
            await upload_dataset(other_client, other, project["id"], name="Theirs again")
        ).json()["data"]
        as_manager = await client.post(
            f"{base}/bulk-delete",
            json={"dataset_ids": [mine["id"], again["id"]]},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert {item["id"] for item in as_manager.json()["data"]["deleted"]} == {
            mine["id"],
            again["id"],
        }
        assert as_manager.json()["data"]["failed"] == []


@pytest.mark.asyncio
async def test_bulk_requests_are_bounded_and_need_a_csrf_token(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])

        for route in ("bulk-delete", "bulk-download"):
            empty = await client.post(f"{base}/{route}", json={"dataset_ids": []}, headers=headers)
            assert empty.status_code == 422, route
            many = await client.post(
                f"{base}/{route}",
                json={"dataset_ids": [str(uuid4()) for _ in range(51)]},
                headers=headers,
            )
            assert many.status_code == 422, route
            no_csrf = await client.post(f"{base}/{route}", json={"dataset_ids": [str(uuid4())]})
            assert no_csrf.status_code in (401, 403), route


@pytest.mark.asyncio
async def test_bulk_download_zips_the_latest_version_of_each_dataset(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])

        scores = (await upload_dataset(client, session, project["id"], name="Group A/B")).json()[
            "data"
        ]
        newer = CSV + b"3,A,90\n"
        await client.post(
            f"{base}/{scores['id']}/versions",
            files={"file": ("scores-v2.csv", newer, "text/csv")},
            headers=headers,
        )
        # Two names that become the same file name once made safe: the zip keeps both.
        other = (
            await upload_dataset(
                client, session, project["id"], name="Group A_B", filename="other.csv"
            )
        ).json()["data"]

        response = await client.post(
            f"{base}/bulk-download",
            json={"dataset_ids": [scores["id"], other["id"]]},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        assert response.headers["content-type"] == "application/zip"
        assert response.headers["content-disposition"].startswith("attachment;")
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "no-store" in response.headers["cache-control"]
        archive = zipfile.ZipFile(io.BytesIO(response.content))
        assert sorted(archive.namelist()) == ["Group A_B (2).csv", "Group A_B.csv"]
        assert archive.read("Group A_B.csv") == newer  # the latest version, not the first
        assert archive.read("Group A_B (2).csv") == CSV

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        delivered = [item for item in audit.json()["data"] if item["action"] == "data.delivered"]
        assert len(delivered) == 2


@pytest.mark.asyncio
async def test_bulk_download_refuses_a_dataset_that_is_not_in_the_project(
    harness: Harness,
) -> None:
    async with harness.client() as client, harness.client() as stranger_client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        stranger = await login(
            harness, stranger_client, uid="stranger", email="stranger@example.com"
        )
        project = await create_project(client, session)
        elsewhere = await create_project(stranger_client, stranger)
        mine = (await upload_dataset(client, session, project["id"])).json()["data"]
        foreign = (await upload_dataset(stranger_client, stranger, elsewhere["id"])).json()["data"]

        response = await client.post(
            f"{PROJECTS}/{project['id']}/datasets/bulk-download",
            json={"dataset_ids": [mine["id"], foreign["id"]]},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert response.status_code == 404, response.text
        assert response.json()["error"]["code"] == "NOT_FOUND"
