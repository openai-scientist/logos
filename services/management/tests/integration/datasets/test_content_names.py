"""Names are optional, content-grounded display labels, never source mutations."""

import json
from types import SimpleNamespace
from uuid import UUID

from management.explore import names, service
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
