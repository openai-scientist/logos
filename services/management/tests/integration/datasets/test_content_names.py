"""Names are optional, content-grounded display labels, never source mutations."""

import json
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select

from management.core.errors import APIError
from management.explore import names, service
from management.papers.models import PaperIndex, PaperProfile
from management.projects.models import ProjectFile
from tests.helpers.datasets import upload_dataset
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project


def model_output(monkeypatch, name="School attendance and exam performance", evidence=None):
    prompts = []

    async def model(*args):
        return SimpleNamespace(model="scripted-names")

    async def complete(state, model, system, prompt):
        prompts.append(json.loads(prompt))
        return json.dumps(
            {
                "name": name,
                "evidence": evidence or [{"source_id": "exam_score", "quote": "exam_score"}],
            }
        )

    monkeypatch.setattr(names.formulator, "model", model)
    monkeypatch.setattr(names.paper_answers, "complete", complete)
    return prompts


async def test_schema_names_persist_without_rows_filenames_or_lost_human_edits(
    harness, monkeypatch
):
    prompts = model_output(monkeypatch)
    async with harness.client() as http:
        owner = await login(harness, http, uid="names-owner", email="names@example.com")
        headers = mutation_headers(owner["csrf_token"])
        project = await create_project(http, owner)
        base = f"{PROJECTS}/{project['id']}/datasets"
        uploaded = await upload_dataset(
            http,
            owner,
            project["id"],
            name="upload_123",
            filename="meaningless123.csv",
            content=b"student_id,email,attendance,exam_score\nS001,private@example.com,12,70\n",
        )
        assert uploaded.status_code == 201, uploaded.text
        dataset = uploaded.json()["data"]
        version = dataset["latest_version"]
        url = f"{base}/{dataset['id']}/versions/{version['id']}/name-suggestion"
        result = await http.post(url, headers=headers)
        assert result.status_code == 200, result.text
        item = result.json()["data"]
        assert item["status"] == "suggested" and item["input_scope"] == "schema_only_no_rows"
        assert item["sha256"] == version["sha256"]
        assert item["display_name"] == "School attendance and exam performance"
        prompt = json.dumps(prompts)
        assert all(
            value not in prompt
            for value in (
                "S001",
                "private@example.com",
                "meaningless123",
                "upload_123",
                '"70"',
                "student_id",
            )
        )
        assert result.headers["cache-control"] == "no-store"
        assert (await http.post(url, headers=headers)).status_code == 200
        assert len(prompts) == 1  # repeat calls use the persisted result
        listed = (await http.get(base)).json()["data"][0]
        assert listed["name"] == "upload_123" and listed["display_name"] == item["name"]
        assert listed["latest_version"]["original_filename"] == "meaningless123.csv"
        assert listed["latest_version"]["name_suggestion"]["name"] == item["name"]
        changed = await http.patch(
            f"{base}/{dataset['id']}", headers=headers, json={"name": "My explicit label"}
        )
        assert changed.status_code == 200, changed.text
        refreshed = await http.post(url + "?refresh=true", headers=headers)
        assert refreshed.json()["data"]["display_name"] == "My explicit label"
        assert refreshed.json()["data"]["name_edited"] is True


async def test_names_obey_project_scope_seals_and_upload_label_edits(harness, monkeypatch):
    prompts = model_output(monkeypatch)
    async with harness.client() as http, harness.client() as outsider_http:
        owner = await login(harness, http, uid="owner", email="names-owner@example.com")
        outsider = await login(
            harness, outsider_http, uid="outsider", email="names-other@example.com"
        )
        headers = mutation_headers(owner["csrf_token"])
        project = await create_project(http, owner)
        base = f"{PROJECTS}/{project['id']}/datasets"
        uploaded = await http.post(
            base,
            headers=headers,
            data={"name": "Typed at upload", "name_edited": "true"},
            files={"file": ("123.csv", b"exam_score\n70\n")},
        )
        dataset = uploaded.json()["data"]
        version = dataset["latest_version"]["id"]
        url = f"{base}/{dataset['id']}/versions/{version}/name-suggestion"
        denied = await outsider_http.post(url, headers=mutation_headers(outsider["csrf_token"]))
        assert denied.status_code in (403, 404)
        assert not prompts
        result = await http.post(url, headers=headers)
        assert result.json()["data"]["display_name"] == "Typed at upload"
        for holding in (
            service.Holding(sealed={UUID(project["id"]): "held"}),
            service.Holding(outcomes={"exam_score"}),
        ):

            async def holdings(*args):
                return {version: holding}

            monkeypatch.setattr(names, "holdings", holdings)
            denied = await http.post(url, headers=headers)  # also blocks a cached suggestion
            assert denied.status_code == 409
            assert denied.json()["error"]["code"] == "NAME_SEAL_RESTRICTED"
        assert len(prompts) == 1


@pytest.mark.parametrize("output", [None, "fabricated"])
async def test_unsupported_names_keep_original_without_fake_evidence(harness, monkeypatch, output):
    async def model(*args):
        raise APIError(503, "FORMULATOR_OFF", "secret must never leave")

    if output is None:
        monkeypatch.setattr(names.formulator, "model", model)
    else:
        model_output(monkeypatch, evidence=[{"source_id": "missing", "quote": "fabricated"}])
    async with harness.client() as http:
        owner = await login(harness, http, uid="unknown", email="unknown@example.com")
        project = await create_project(http, owner)
        dataset = (await upload_dataset(http, owner, project["id"], name="Original label")).json()[
            "data"
        ]
        version_id = dataset["latest_version"]["id"]
        base = f"{PROJECTS}/{project['id']}/datasets/{dataset['id']}"
        url = f"{base}/versions/{version_id}/name-suggestion"
        result = await http.post(url, headers=mutation_headers(owner["csrf_token"]))
        assert result.status_code == 200, result.text
        data = result.json()["data"]
        assert data["name"] is None and data["display_name"] == "Original label"
        assert data["status"] == ("unavailable" if output is None else "uncertain")
        assert data["evidence"] == [] and "secret must never leave" not in result.text


@pytest.mark.parametrize("edited_title", ["User title", "", None])
async def test_paper_names_use_scoped_excerpts_and_keep_originals_and_edited_title(
    harness, monkeypatch, edited_title
):
    prompts = model_output(
        monkeypatch,
        name="Attendance and learning outcomes",
        evidence=[{"source_id": "chunk-1", "quote": "Attendance predicts exam performance"}],
    )
    harness.settings.papers_service_url = "http://papers.test"
    harness.settings.papers_service_token = SecretStr("test-token")
    async with harness.client() as http:
        owner = await login(harness, http, uid="paper-names", email="paper-names@example.com")
        headers = mutation_headers(owner["csrf_token"])
        project = await create_project(http, owner)
        base = f"{PROJECTS}/{project['id']}"
        uploaded = await http.post(
            f"{base}/files",
            headers=headers,
            files={
                "file": (
                    "x392.txt",
                    b"Attendance predicts exam performance. This paper studies learning outcomes.",
                )
            },
        )
        assert uploaded.status_code == 201, uploaded.text
        file_id = UUID(uploaded.json()["data"]["id"])
        async with harness.factory() as db:
            file = await db.get(ProjectFile, file_id)
            db.add(
                PaperIndex(
                    project_file_id=file_id,
                    project_id=file.project_id,
                    sha256=file.sha256,
                    status="searchable",
                    created_by_user_id=file.created_by_user_id,
                )
            )
            await db.commit()

        async def fake_http(request):
            assert request.url.path == f"/profile-input/{file_id}"
            assert request.url.params["project_id"] == project["id"]
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "chunk_id": "chunk-1",
                            "page": 1,
                            "text": "Attendance predicts exam performance",
                        }
                    ]
                },
            )

        harness.app.state.papers_transport = httpx.MockTransport(fake_http)
        url = f"{base}/papers/{file_id}/name-suggestion"
        result = await http.post(url, headers=headers)
        assert result.status_code == 200, result.text
        assert result.json()["data"]["display_name"] == "Attendance and learning outcomes"
        assert "x392" not in json.dumps(prompts)
        async with harness.factory() as db:
            file = await db.get(ProjectFile, file_id)
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file_id))
            row.title = "Indexed title"
            db.add(
                PaperProfile(
                    project_file_id=file_id,
                    sha256=file.sha256,
                    profile={"title": "Generated profile title"},
                    model="old",
                    prompt_version="v1",
                )
            )
            await db.commit()
        changed = await http.patch(
            f"{base}/papers/{file_id}/profile",
            headers=headers,
            json={"title": edited_title},
        )
        assert changed.status_code == 200, changed.text
        assert changed.json()["data"]["profile"]["title"] == (edited_title or "")
        expected = edited_title or "x392.txt"
        result = await http.post(url + "?refresh=true", headers=headers)
        assert result.json()["data"]["display_name"] == expected
        assert result.json()["data"]["name_edited"] is True
        assert (await http.post(url, headers=headers)).json()["data"]["display_name"] == expected
        listed = (await http.get(f"{base}/papers")).json()["data"]["items"][0]
        assert listed["display_name"] == expected and listed["filename"] == "x392.txt"
        assert listed["title"] == "Indexed title"
        async with harness.factory() as db:
            file = await db.get(ProjectFile, file_id)
            row = await db.scalar(select(PaperIndex).where(PaperIndex.project_file_id == file_id))
            assert file.original_filename == "x392.txt" and row.title == "Indexed title"
            row.status = "parsing"
            await db.commit()
        assert (await http.post(url, headers=headers)).status_code == 409
        confirmed = await http.put(
            f"{base}/files/{file_id}/classification", json={"type": "paper"}, headers=headers
        )
        assert confirmed.status_code == 200, confirmed.text
        indexed = await http.post(
            f"{base}/papers", json={"project_file_id": str(file_id)}, headers=headers
        )
        reindexed = await http.post(f"{base}/papers/{file_id}/reindex", headers=headers)
        for response in (indexed, reindexed):
            assert response.status_code == 202, response.text
            assert response.json()["data"]["display_name"] == expected
            assert response.json()["data"]["title"] == "Indexed title"
