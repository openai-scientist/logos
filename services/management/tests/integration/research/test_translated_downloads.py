"""A Markdown result of a run read in Vietnamese downloads in Vietnamese, and no number changes on
the way (S1): a paragraph whose translation changes a number is served as written. The stored
bytes stay what they were and come back with ``original=true``."""

import hashlib
import json
from uuid import UUID

import httpx
import pytest
from sqlalchemy import select, update

from management.research.models import CostEntry, ModelProfile, ResearchRun
from tests.fakes.engines import engine_overrides, install_fake_engines, seed_models
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.research import seed_artifact

KEPT = "Of 346 students, 12 had no exam score."
CHANGED = "The estimate is 0.42 (95% CI 0.10 to 0.74)."
TABLE = "| n | 346 |\n|---|---|"
WRITTEN = "Số giờ tự học liên quan đến điểm thi của sinh viên."  # already in the run's language
FINDING = f"# Finding\n\n{KEPT}\n\n{CHANGED}\n\n{WRITTEN}\n\n{TABLE}\n"
VIETNAMESE = {
    KEPT: "Trong 346 sinh viên, 12 em không có điểm thi.",
    CHANGED: "Ước lượng là 0.24 (KTC 95% 0.10 đến 0.74).",  # 0.42 became 0.24
}


@pytest.mark.parametrize("language", ["vi", "en"])
async def test_a_markdown_result_reads_in_vietnamese_with_every_number_kept(tmp_path, language):
    sent: list[list[str]] = []

    def provider(request: httpx.Request) -> httpx.Response:
        paragraphs = json.loads(json.loads(request.content)["messages"][1]["content"])
        sent.append(paragraphs)
        content = json.dumps({"paragraphs": [VIETNAMESE[p] for p in paragraphs]})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 70, "completion_tokens": 30},
            },
        )

    async with open_harness(tmp_path, **engine_overrides()) as harness:
        install_fake_engines(harness)
        harness.app.state.model_gateway_transport = httpx.MockTransport(provider)
        async with harness.client() as client:
            session = await login(harness, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            headers = mutation_headers(session["csrf_token"])
            saved = await client.patch(
                f"{PROJECTS}/{project['id']}/settings/general",
                json={"version": 0, "values": {"language": language}},
                headers=headers,
            )
            assert saved.status_code == 200, saved.text
            await seed_models(harness, session["user"]["id"])
            async with harness.factory() as db:
                await db.execute(update(ModelProfile).values(base_url="https://provider.test/v1"))
                await db.commit()
            created = await client.post(
                f"{PROJECTS}/{project['id']}/runs",
                json={
                    "problem": "Số giờ tự học liên quan thế nào đến điểm thi?",
                    "intent": {"kind": "explain", "text": "Hiểu điều gì giúp điểm thi cao hơn"},
                    "domains": ["education"],
                    "interaction_mode": "light",
                },
                headers=headers,
            )
            assert created.status_code == 201, created.text
            run_id = created.json()["data"]["id"]
            body = FINDING.encode()
            artifact = await seed_artifact(harness, run_id, filename="finding.md", body=body)
            url = f"{PROJECTS}/{project['id']}/runs/{run_id}/artifacts/{artifact['id']}/download"

            first = await client.get(url)
            again = await client.get(url)
            stored = await client.get(url, params={"original": "true"})

        assert first.status_code == again.status_code == stored.status_code == 200
        assert hashlib.sha256(stored.content).hexdigest() == hashlib.sha256(body).hexdigest()
        async with harness.factory() as db:
            run = await db.get(ResearchRun, UUID(run_id))
            booked = (
                await db.scalars(select(CostEntry).where(CostEntry.source == "translation"))
            ).all()
        if language == "en":
            assert first.content == body and sent == [] and booked == []
            return
        shown = first.content.decode()
        assert VIETNAMESE[KEPT] in shown and KEPT not in shown  # kept every number: translated
        assert CHANGED in shown and "0.24" not in shown  # changed a number: served as written
        assert TABLE in shown and WRITTEN in shown
        assert again.content == first.content
        # one call: only the English paragraphs; the table, the Vietnamese paragraph and the
        # heading whose language cannot be told are never sent
        assert sent == [[KEPT, CHANGED]]
        assert [(e.input_tokens, e.output_tokens) for e in booked] == [(70, 30)]
        assert run.tokens_used >= 100
