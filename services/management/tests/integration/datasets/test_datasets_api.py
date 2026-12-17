import hashlib
import io
from uuid import UUID, uuid4

import openpyxl
import pytest
from sqlalchemy import select

from management.identity.models import User
from management.research.models import ResearchRun
from tests.helpers.datasets import CSV, save, upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.helpers.research import case_dict


@pytest.mark.asyncio
async def test_upload_versions_and_download(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"

        created = await upload_dataset(client, session, project["id"])
        assert created.status_code == 201, created.text
        dataset = created.json()["data"]
        first = dataset["latest_version"]
        assert first["version_number"] == 1
        assert first["sha256"] == hashlib.sha256(CSV).hexdigest()
        assert first["size_bytes"] == len(CSV)
        assert first["row_count"] == 2
        assert first["column_names"] == ["student_id", "school", "exam_score"]
        assert first["original_filename"] == "scores.csv"
        assert (first["source_type"], first["source"]) == ("upload", None)

        status = (await client.get(f"{PROJECTS}/{project['id']}")).json()["data"]["status"]
        assert status == "data_ready"

        newer = CSV + b"3,A,90\n"
        second = await client.post(
            f"{base}/{dataset['id']}/versions",
            files={"file": ("scores-v2.csv", newer, "text/csv")},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert second.status_code == 201, second.text
        assert second.json()["data"]["version_number"] == 2
        assert second.json()["data"]["row_count"] == 3
        assert second.json()["data"]["source_type"] == "upload"

        versions = (await client.get(f"{base}/{dataset['id']}/versions")).json()
        assert [item["version_number"] for item in versions["data"]] == [2, 1]
        listed = (await client.get(base)).json()["data"]
        assert listed[0]["latest_version"]["version_number"] == 2

        # The first version is still exactly what was uploaded.
        download = await client.get(f"{base}/{dataset['id']}/versions/{first['id']}/download")
        assert download.status_code == 200
        assert download.content == CSV
        assert download.headers["content-disposition"].startswith("attachment;")
        assert download.headers["x-content-type-options"] == "nosniff"

        renamed = await client.patch(
            f"{base}/{dataset['id']}",
            json={"name": "Term scores"},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert renamed.json()["data"]["name"] == "Term scores"

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        actions = {item["action"] for item in audit.json()["data"]}
        assert {"dataset.created", "dataset.version_added", "dataset.updated"} <= actions


@pytest.mark.asyncio
async def test_rejected_uploads_leave_nothing_behind(harness: Harness, tmp_path) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)

        bad = await upload_dataset(client, session, project["id"], content=b"a,b\n")
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "INVALID_DATASET"

        wrong_type = await upload_dataset(client, session, project["id"], filename="scores.xls")
        assert wrong_type.status_code == 415
        assert wrong_type.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
        # Text is documentation only: as a data table it is refused.
        as_table = await upload_dataset(client, session, project["id"], filename="codebook.txt")
        assert as_table.status_code == 415
        assert as_table.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"

        assert (await client.get(f"{PROJECTS}/{project['id']}/datasets")).json()["data"] == []
        stored = [path for path in (tmp_path / "storage").rglob("*") if path.is_file()]
        assert stored == []
        assert (await client.get(f"{PROJECTS}/{project['id']}")).json()["data"]["status"] == "draft"

        assert (await upload_dataset(client, session, project["id"])).status_code == 201
        # A file type the project's `data.types` leaves out is refused before it is stored.
        settings_url = f"{PROJECTS}/{project['id']}/settings"
        saved = await client.patch(
            f"{settings_url}/data",
            json={"version": 0, "values": {"types": ["Excel"]}},
            headers=mutation_headers(session["csrf_token"]),
        )
        assert saved.status_code == 200, saved.text
        refused = await upload_dataset(client, session, project["id"], name="Other")
        assert refused.status_code == 422
        assert refused.json()["error"]["code"] == "DATASET_FILE_TYPE_NOT_ALLOWED"
        stored = [path for path in (tmp_path / "storage").rglob("*") if path.is_file()]
        assert len(stored) == 1


@pytest.mark.asyncio
async def test_dataset_access_follows_project_roles(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as reviewer_client,
        harness.client() as outsider_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        await add_member(manager_client, manager, project["id"], "reviewer@example.com", "reviewer")
        await save(manager_client, manager, project["id"], "access", reviewers_see_data=True)
        base = f"{PROJECTS}/{project['id']}/datasets"

        uploaded = await upload_dataset(researcher_client, researcher, project["id"])
        assert uploaded.status_code == 201, uploaded.text
        dataset = uploaded.json()["data"]
        download_url = f"{base}/{dataset['id']}/versions/{dataset['latest_version']['id']}/download"

        denied = await upload_dataset(reviewer_client, reviewer, project["id"], name="Other")
        assert denied.status_code == 403
        assert denied.json()["error"]["code"] == "ROLE_REQUIRED"
        assert (await reviewer_client.get(base)).status_code == 200
        assert (await reviewer_client.get(download_url)).content == CSV

        assert (await outsider_client.get(base)).status_code == 404
        assert (await outsider_client.get(download_url)).status_code == 404
        hidden = await upload_dataset(outsider_client, outsider, project["id"], name="Other")
        assert hidden.status_code == 404

        # A dataset is only reachable through its own project.
        other_project = await create_project(outsider_client, outsider, name="Elsewhere")
        crossed = await outsider_client.get(
            f"{PROJECTS}/{other_project['id']}/datasets/{dataset['id']}"
        )
        assert crossed.status_code == 404

        archived = await manager_client.post(
            f"{PROJECTS}/{project['id']}/archive",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert archived.status_code == 200
        blocked = await upload_dataset(manager_client, manager, project["id"], name="Late")
        assert blocked.status_code == 409
        assert blocked.json()["error"]["code"] == "PROJECT_ARCHIVED"
        assert (await manager_client.get(download_url)).status_code == 200


def xlsx(*sheets: list[list]) -> bytes:
    book = openpyxl.Workbook()
    book.remove(book.active)
    for number, rows in enumerate(sheets):
        sheet = book.create_sheet(f"Sheet{number}")
        for row in rows:
            sheet.append(row)
    saved = io.BytesIO()
    book.save(saved)
    return saved.getvalue()


@pytest.mark.asyncio
async def test_an_excel_workbook_is_kept_whole_as_the_original(harness: Harness) -> None:
    """The original is the workbook as uploaded, every sheet in it: never a copy of one sheet.
    Its first sheet is the table it is read as; the notes sheet stays in the file."""
    book = xlsx(
        [["id", "score"], [1, 90], [2, 75]],
        [["note"], ["score is out of 100"]],
    )
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        uploaded = await upload_dataset(
            client, session, project["id"], content=book, filename="scores.xlsx"
        )
        assert uploaded.status_code == 201, uploaded.text
        version = uploaded.json()["data"]["latest_version"]
        assert version["kind"] == "original"
        assert version["sha256"] == hashlib.sha256(book).hexdigest()
        assert (version["row_count"], version["column_names"]) == (2, ["id", "score"])
        url = f"{base}/{uploaded.json()['data']['id']}/versions/{version['id']}"
        downloaded = await client.get(f"{url}/download")
        assert downloaded.status_code == 200
        assert downloaded.content == book
        kept = openpyxl.load_workbook(io.BytesIO(downloaded.content)).sheetnames
        assert kept == ["Sheet0", "Sheet1"]
        preview = (await client.get(f"{url}/preview")).json()["data"]
        assert preview["columns"] == ["id", "score"] and len(preview["rows"]) == 2


@pytest.mark.asyncio
async def test_each_table_sheet_of_a_workbook_is_an_intake_of_its_own_and_none_is_joined(
    harness: Harness,
) -> None:
    """One original, one Intake per sheet that reads as a table, each naming its sheet and built
    again from the workbook on that sheet."""
    from management.datasets.intake import load_intake
    from management.datasets.models import DatasetVersion

    book = xlsx(
        [["id", "score"], [1, 90], [2, 75]],
        [["id", "branch"], [1, "north"], [2, "a@example.com"], [3, "east"]],
    )
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        uploaded = await upload_dataset(
            client, session, project["id"], content=book, filename="scores.xlsx"
        )
        assert uploaded.status_code == 201, uploaded.text
        original = uploaded.json()["data"]["latest_version"]
    async with harness.factory() as db:
        intakes = list(
            await db.scalars(
                select(DatasetVersion)
                .where(DatasetVersion.parent_version_id == UUID(original["id"]))
                .order_by(DatasetVersion.sheet)
            )
        )
        assert [(v.sheet, v.row_count) for v in intakes] == [("Sheet0", 2), ("Sheet1", 3)]
        assert intakes[1].column_names == ["id", "branch"]
        # each sheet's own cells are scanned, not only the first sheet's
        assert [v.personal_values for v in intakes] == [None, ["branch"]]
        raw = await db.get(DatasetVersion, intakes[1].parent_version_id)
        built = await load_intake(harness.app.state.file_store, raw, intakes[1])
        assert len(built.frame) == 3


@pytest.mark.asyncio
async def test_a_file_with_short_rows_is_taken_and_says_which(harness: Harness) -> None:
    """A row short of cells is something a cleaning answers: the original is kept, read to the
    widest row as the engine reads it, and the version names the short rows."""
    content = b"id,score\n1,90\n2\n3,70,extra\n"
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        uploaded = await upload_dataset(client, session, project["id"], content=content)
        assert uploaded.status_code == 201, uploaded.text
        version = uploaded.json()["data"]["latest_version"]
        assert version["column_names"] == ["id", "score", "c2"] and version["row_count"] == 3
        assert version["exceptions"]["short_rows"] == {"rows": 2, "first": [0, 1]}
        assert version["exceptions"]["renamed_columns"] == {"c2": ""}


@pytest.mark.asyncio
async def test_a_file_in_another_encoding_with_a_repeated_name_is_taken_and_its_exceptions_kept(
    harness: Harness,
) -> None:
    """Nothing a cleaning can answer refuses the original: a Latin-1 file whose header repeats a
    name and leaves one out is kept byte for byte, read as the engine reads it, and the version
    says what it held."""
    content = "id,ville,ville,\n1,Café,Noël,x\n2,Crème,Brûlée,y\n".encode("latin-1")
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        base = f"{PROJECTS}/{project['id']}/datasets"
        uploaded = await upload_dataset(client, session, project["id"], content=content)
        assert uploaded.status_code == 201, uploaded.text
        version = uploaded.json()["data"]["latest_version"]
        assert version["sha256"] == hashlib.sha256(content).hexdigest()
        assert version["column_names"] == ["id", "ville", "c2", "c3"]
        assert version["exceptions"]["renamed_columns"] == {"c2": "ville", "c3": ""}
        assert version["exceptions"]["encoding"] not in ("utf-8", "utf-8-sig")
        assert version["row_count"] == 2
        url = f"{base}/{uploaded.json()['data']['id']}/versions/{version['id']}/preview"
        preview = (await client.get(url)).json()["data"]
        assert preview["columns"] == version["column_names"]
        assert preview["rows"][0] == ["1", "Café", "Noël", "x"]


@pytest.mark.asyncio
async def test_delete_dataset_only_when_no_run_used_it(harness: Harness, tmp_path) -> None:
    async with harness.client() as client, harness.client() as reviewer_client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        project = await create_project(client, session)
        await add_member(client, session, project["id"], "reviewer@example.com", "reviewer")
        base = f"{PROJECTS}/{project['id']}/datasets"
        headers = mutation_headers(session["csrf_token"])

        unused = (await upload_dataset(client, session, project["id"])).json()["data"]
        await client.post(
            f"{base}/{unused['id']}/versions",
            files={"file": ("scores-v2.csv", CSV + b"3,A,90\n", "text/csv")},
            headers=headers,
        )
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

        def stored() -> int:
            return len([path for path in (tmp_path / "storage").rglob("*") if path.is_file()])

        assert stored() == 3

        denied = await reviewer_client.delete(
            f"{base}/{unused['id']}", headers=mutation_headers(reviewer["csrf_token"])
        )
        assert denied.status_code == 403

        in_use = await client.delete(f"{base}/{used['id']}", headers=headers)
        assert in_use.status_code == 409
        assert in_use.json()["error"]["code"] == "DATASET_IN_USE"

        deleted = await client.delete(f"{base}/{unused['id']}", headers=headers)
        assert deleted.status_code == 200, deleted.text
        assert [item["id"] for item in (await client.get(base)).json()["data"]] == [used["id"]]
        assert (await client.get(f"{base}/{unused['id']}")).status_code == 404
        assert stored() == 1
        assert (await client.delete(f"{base}/{unused['id']}", headers=headers)).status_code == 404

        audit = await client.get("/api/v1/audit", params={"project_id": project["id"]})
        assert "dataset.deleted" in {item["action"] for item in audit.json()["data"]}


@pytest.mark.asyncio
async def test_a_researcher_deletes_only_their_own_dataset(harness: Harness) -> None:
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

        denied = await other_client.delete(
            f"{base}/{mine['id']}", headers=mutation_headers(other["csrf_token"])
        )
        assert denied.status_code == 403, denied.text
        assert denied.json()["error"]["code"] == "DATASET_OWNER_ONLY"

        own = await other_client.delete(
            f"{base}/{theirs['id']}", headers=mutation_headers(other["csrf_token"])
        )
        assert own.status_code == 200, own.text

        again = (await upload_dataset(other_client, other, project["id"], name="Theirs")).json()
        manager = await client.delete(
            f"{base}/{again['data']['id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert manager.status_code == 200, manager.text
