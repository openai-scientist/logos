"""The paper of a writing run as the researcher edits it: each save is a version made from the
latest one, a stale save is refused, an earlier version is restored as a new one, and a change is
checked again by the engine's own tool."""

from contextlib import asynccontextmanager

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE

from tests.fakes.engines import seed_models
from tests.fakes.fake_engine import FakeEngine
from tests.helpers.harness import open_harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project
from tests.helpers.writing_runs import ENGINES, PIPELINES, install, start_writing

PAPER = {
    "title": "First-semester records and dropout",
    "abstract": "We compare two models.",
    "keywords": ["dropout", "recall"],
    "sections": [
        {
            "section_id": "results",
            "heading": "Results",
            "paragraphs": [
                {
                    "paragraph_id": "results-1",
                    "sentences": [
                        {"text": "Recall was {{A1.est}}.", "role": "evidence", "origin": "model"}
                    ],
                }
            ],
        }
    ],
}


def _edited(text: str) -> dict:
    paper = {**PAPER, "sections": [dict(PAPER["sections"][0])]}
    para = dict(PAPER["sections"][0]["paragraphs"][0])
    para["sentences"] = [
        {
            "text": text,
            "role": "evidence",
            "origin": "model",
            "edited": {
                "at": "2026-11-04T13:05:00Z",
                "from_text": "Recall was {{A1.est}}.",
                "from_origin": "model",
            },
        }
    ]
    paper["sections"][0]["paragraphs"] = [para]
    return paper


@asynccontextmanager
async def _env(tmp_path):
    async with open_harness(tmp_path, engines=ENGINES, pipelines=PIPELINES) as h:
        fake = FakeEngine(
            engine_key="writing",
            stage_keys=["writing"],
            input_schemas=[PLATFORM_EXPERIMENT_RESULT, HYPOTHESIS_EVIDENCE],
            output_schema="writing.manuscript_tree/v1",
            callback_transport=h.transport,
        )
        fakes = install(h, fake)
        async with h.client() as client:
            session = await login(h, client, uid="owner", email="owner@example.com")
            project = await create_project(client, session)
            await seed_models(h, session["user"]["id"])
            yield h, client, session, project, fake, fakes


async def test_saves_are_versions_from_the_latest_and_a_change_is_checked_by_the_engine(tmp_path):
    async with _env(tmp_path) as (h, client, session, project, fake, fakes):
        run = await start_writing(h, client, session, project, fakes)
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/document"
        headers = mutation_headers(session["csrf_token"])

        assert (await client.get(base)).json()["data"] is None
        first = await client.post(
            f"{base}/versions",
            json={
                "base_n": 0,
                "paper": _edited("Recall rose to {{A1.est}}."),
                "changes": [{"kind": "sentence_edited", "where": "results-1.s1"}],
            },
            headers=headers,
        )
        assert first.status_code == 201, first.text
        saved = first.json()["data"]
        assert saved["n"] == 1 and saved["base_n"] == 0
        edited = saved["paper"]["sections"][0]["paragraphs"][0]["sentences"][0]["edited"]
        assert edited["from_text"] == "Recall was {{A1.est}}." and edited["by"] == "user"

        # A second save from version 0 lost the race: it is refused and says where the paper is.
        stale = await client.post(
            f"{base}/versions", json={"base_n": 0, "paper": PAPER}, headers=headers
        )
        assert stale.status_code == 409 and stale.json()["error"]["code"] == "DOCUMENT_CHANGED"

        second = await client.post(
            f"{base}/versions", json={"base_n": 1, "paper": PAPER}, headers=headers
        )
        assert second.status_code == 201 and second.json()["data"]["n"] == 2
        restored = await client.post(f"{base}/versions/1/restore", headers=headers)
        assert restored.status_code == 201
        assert restored.json()["data"]["n"] == 3 and restored.json()["data"]["restored_from"] == 1
        listed = (await client.get(f"{base}/versions")).json()["data"]
        assert [v["n"] for v in listed] == [3, 2, 1]
        latest = (await client.get(base)).json()["data"]
        assert latest["paper"]["sections"][0]["paragraphs"][0]["sentences"][0]["text"] == (
            "Recall rose to {{A1.est}}."
        )

        # The check goes to the writing engine's tool, as sent, and comes back as it answered.
        fake.tools["check_document"] = lambda body: {
            "sections": [
                {
                    "section_id": s["section_id"],
                    "rows": [{"rule": "sentence-rules", "kind": "H", "locator": "results-1.s1"}],
                }
                for s in body["sections"]
            ]
        }
        checked = await client.post(
            f"{base}/check", json={"sections": PAPER["sections"]}, headers=headers
        )
        assert checked.status_code == 200, checked.text
        assert checked.json()["data"]["sections"][0]["rows"][0]["kind"] == "H"
        assert fake.tool_calls[-1][1] == "check_document"
        assert fake.tool_calls[-1][2]["sections"][0]["section_id"] == "results"
        # A paper moved about is sent whole, in its order, for the order to be checked; a check
        # with nothing to check is refused.
        moved = await client.post(
            f"{base}/check",
            json={"paper": PAPER["sections"], "order": ["introduction", "results"]},
            headers=headers,
        )
        assert moved.status_code == 200, moved.text
        assert fake.tool_calls[-1][2]["order"] == ["introduction", "results"]
        assert fake.tool_calls[-1][2]["sections"] == []
        empty = await client.post(f"{base}/check", json={"sections": []}, headers=headers)
        assert empty.status_code == 422

        # The page's words as the paper prints them come from the engine's own polish.
        fake.tools["print_view"] = lambda body: {
            "texts": [t.replace("enrolment", "enrollment") for t in body["texts"]],
            "banner": "Draft",
        }
        printed = await client.post(
            f"{base}/print", json={"texts": ["the enrolment data"]}, headers=headers
        )
        assert printed.status_code == 200, printed.text
        assert printed.json()["data"] == {"texts": ["the enrollment data"], "banner": "Draft"}

        # A save without the session's CSRF token is refused.
        bare = await client.post(f"{base}/versions", json={"base_n": 3, "paper": PAPER})
        assert bare.status_code == 403
