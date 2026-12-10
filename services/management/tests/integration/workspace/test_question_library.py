"""The project's own library in the question stage: a PDF uploaded to the project's files is
listed with the DOI it prints, and a card made from it is citable only when its quote is in the
text the server reads from the stored file."""

import json

from agents.testing import ScriptedModel, assistant_message
from logos_dataset.dictionary import extract_text
from logos_question.library import card_from_file
from logos_question.literature.models import Paper, SearchReport, SourceRecord

from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, create_project
from tests.integration.workspace.helpers import (
    agent_session,
    records,
    settle,
    study,
    turn,
    workspace,
)
from tests.integration.workspace.test_workspace_documents import pdf, scanned_pdf
from tests.integration.workspace.test_workspace_question_agent import BY, call

WORDS = "Working students had lower grades doi 10.1234/abc.5"


async def test_a_library_pdf_becomes_a_card_whose_quote_the_server_checks(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        files = s.base.removesuffix("/workspaces") + "/files"
        up = await client.post(
            files, files={"file": ("paper.pdf", pdf(WORDS), "application/pdf")}, headers=s.headers
        )
        assert up.status_code == 201, up.text
        file_id = up.json()["data"]["id"]

        listed = (await client.get(f"{base}/library")).json()["data"]["files"]
        assert listed[0]["id"] == file_id and listed[0]["doi"] == "10.1234/abc.5"

        protocol = await client.post(
            f"{base}/protocol", json={"include": ["students who work"]}, headers=s.headers
        )
        assert protocol.status_code == 201, protocol.text
        body = {
            "title": "Work and grades",
            "included": True,
            "reason": "on topic",
            "criterion": "students who work",
        }
        made = await client.post(
            f"{base}/library/{file_id}/card", json={**body, "quote": "had lower grades"},
            headers=s.headers,
        )  # fmt: skip
        assert made.status_code == 201, made.text
        card = made.json()["data"]
        assert card["quote_checked"] is True and card["file"] == file_id
        assert card["doi"] == "10.1234/abc.5"

        made_up = await client.post(
            f"{base}/library/{file_id}/card", json={**body, "quote": "had higher grades"},
            headers=s.headers,
        )  # fmt: skip
        assert made_up.json()["data"]["quote_checked"] is False

        unknown = await client.post(
            f"{base}/library/00000000-0000-0000-0000-000000000000/card",
            json={**body, "quote": "x"}, headers=s.headers,
        )  # fmt: skip
        assert unknown.status_code == 422, unknown.text
        unknown_exclusion = await client.post(
            f"{base}/library/00000000-0000-0000-0000-000000000000/exclude",
            json={"reason": "not readable"}, headers=s.headers,
        )
        assert unknown_exclusion.status_code == 422, unknown_exclusion.text

        other_project = await create_project(client, s.session)
        other_upload = await client.post(
            f"{PROJECTS}/{other_project['id']}/files",
            files={"file": ("foreign.pdf", pdf(WORDS), "application/pdf")},
            headers=s.headers,
        )
        assert other_upload.status_code == 201, other_upload.text
        foreign = await client.post(
            f"{base}/library/{other_upload.json()['data']['id']}/card",
            json={**body, "quote": "had lower grades"}, headers=s.headers,
        )
        assert foreign.status_code == 422, foreign.text
        foreign_exclusion = await client.post(
            f"{base}/library/{other_upload.json()['data']['id']}/exclude",
            json={"reason": "not readable"}, headers=s.headers,
        )
        assert foreign_exclusion.status_code == 422, foreign_exclusion.text

        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["prisma"]["from_library"] == 1
        listed = (await client.get(f"{base}/library")).json()["data"]["files"]
        assert len(listed[0]["cards"]) == 1
        assert listed[0]["cards"][0]["id"] == made_up.json()["data"]["id"]


class Related:
    """Literature that follows citations: the seeds it was asked about, and one paper back."""

    def __init__(self) -> None:
        self.seeds: list = []
        self.searched: list = []

    async def search(self, queries, *, limit, year_min=0, sources=None):
        self.searched.append(list(queries))
        return SearchReport()

    async def lookup(self, dois):
        return SearchReport()

    async def chase(self, seeds, directions, *, limit):
        self.seeds.append((list(seeds), list(directions)))
        return SearchReport(
            papers=[CITING],
            ranked={f"{directions[0]}:{seeds[0][0]}": {
                "fake": [Paper(paper_id="", title=CITING.title,
                               source_records=CITING.source_records)]
            }},
        )


CITING = Paper(
    paper_id="p9", title="Jobs and study time", year=2022, doi="10.9/y", abstract="a",
    source_records=(SourceRecord("fake", "p9"),),
)


async def test_the_agent_reads_the_library_screens_a_pdf_and_follows_its_citations(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        await workspace(client, s)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        files = s.base.removesuffix("/workspaces") + "/files"
        up = await client.post(
            files, files={"file": ("paper.pdf", pdf(WORDS), "application/pdf")}, headers=s.headers
        )
        file_id = up.json()["data"]["id"]
        made = card_from_file(
            file_id=file_id, text=extract_text("paper.pdf", pdf(WORDS)), title="Work and grades",
            quote="had lower grades", included=True, reason="on topic", by=BY,
            criterion="students who work",
        )  # fmt: skip
        steps = [
            [call("question_write_protocol", "c0", include=["students who work"])],
            [call("question_read_library", "c1")],
            [call("question_read_file", "c2", file_id=file_id)],
            [call("question_read_file", "c3", file_id="not-a-file")],
            [call("question_add_library_source", "c4", file_id=file_id, title="Work and grades",
                  included=True, criterion="students who work", reason="on topic",
                  quote="had lower grades")],
            [call("question_write_protocol", "p1", include=["students who work"],
                  reason="grounded in the kept library PDF",
                  library_sources_json=json.dumps({"students who work": [f"card:{made.id}"]}))],
            [assistant_message("screened")],
            [call("question_find_related", "c5", cards_ids=[made.id])],
            [call("question_add_source", "c6", paper_id="p9", included=True,
                  criterion="students who work", reason="related to library PDF", quote="a")],
            [assistant_message("read")],
        ]  # fmt: skip
        model = ScriptedModel(steps)
        harness.app.state.workspace_models = lambda role: model
        harness.app.state.workspace_toolkits = None
        literature = harness.app.state.question_literature = Related()
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])

        base = f"{s.base}/{ws['id']}/question"
        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature_phase = next(p for p in progress["phases"] if p["key"] == "literature")
        protocol_id = literature_phase["output"]["protocol"]["id"]
        approved = await client.post(
            f"{base}/decisions",
            json={"stop": "library_protocol", "subject": protocol_id, "choice": "approve",
                  "response": "choose", "sources": [f"card:{made.id}"]},
            headers=s.headers,
        )
        assert approved.status_code == 201, approved.text
        await turn(harness, client, s, ws["id"], sess["id"])

        assert literature.seeds == [([(made.id, "10.1234/abc.5")], ["references", "cited_by"])]
        rows = await records(harness, ws["id"])
        statuses = [r.payload.get("status") for r in rows if r.payload.get("status")]
        assert "withheld" not in statuses
        cards = [r.payload["data"] for r in rows if r.object_kind == "question.sourcecard"]
        assert cards[0]["id"] == made.id and cards[0]["quote_checked"] is True
        runs = [r.payload["data"] for r in rows if r.object_kind == "question.searchrun"]
        assert runs[-1]["papers"] == ["p9"]
        assert runs[-1]["queries"] == [f"references:{made.id}", f"cited_by:{made.id}"]
        assert runs[-1]["seed_cards"] == [made.id]
        assert runs[-1]["origin"] == "related"
        linked = next(c for c in cards if c.get("paper_id") == "p9")
        assert linked["related_to_library"] == [made.id]


async def test_external_search_waits_for_all_project_pdfs_and_current_approval(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        files = s.base.removesuffix("/workspaces") + "/files"
        first = await client.post(
            files, files={"file": ("one.pdf", pdf(WORDS), "application/pdf")}, headers=s.headers
        )
        assert first.status_code == 201, first.text
        file_id = first.json()["data"]["id"]
        search = harness.app.state.question_literature = Related()
        model = ScriptedModel([
            [call("question_search_literature", "s1", queries=["work and grades"])],
            [call("question_find_related", "s2", cards_ids=["unknown"])],
            [assistant_message("blocked")],
        ])
        harness.app.state.workspace_models = lambda role: model
        harness.app.state.workspace_toolkits = None
        sess = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], sess["id"])
        assert not search.seeds and not search.searched
        assert not [r for r in await records(harness, ws["id"])
                    if r.object_kind == "question.searchrun"]
        literature = next(p for p in (await client.get(f"{base}/progress")).json()["data"]["phases"]
                          if p["key"] == "literature")
        assert not literature["exit"][1]["met"]

        provisional = await client.post(
            f"{base}/protocol", json={"include": ["students who work"]}, headers=s.headers
        )
        assert provisional.status_code == 201, provisional.text
        card = await client.post(
            f"{base}/library/{file_id}/card",
            json={"title": "Work and grades", "included": True, "reason": "relevant",
                  "criterion": "students who work", "quote": "had lower grades"},
            headers=s.headers,
        )
        assert card.status_code == 201, card.text
        card_id = card.json()["data"]["id"]
        guided = await client.post(
            f"{base}/protocol",
            json={"include": ["students who work"], "reason": "based on the library",
                  "library_sources": {"students who work": [f"card:{card_id}"]}},
            headers=s.headers,
        )
        assert guided.status_code == 201, guided.text
        protocol_id = guided.json()["data"]["id"]
        model = ScriptedModel([
            [call(
                "ask_researcher", "ask-protocol", stop="library_protocol", subject=protocol_id,
                question="Approve these keywords and criteria from your PDF?", kind="value",
                context={"seen": "library screened", "refs": [f"card:{card_id}"]},
                options=[{"label": "approve", "consequence": "search outside",
                          "recommended": True},
                         {"label": "revise", "consequence": "change the protocol",
                          "recommended": False}],
                explanation="The search should follow your project PDF.",
                safe_default="revise", sources=[f"card:{card_id}"])],
            [assistant_message("will revise")],
        ])
        harness.app.state.workspace_models = lambda role: model
        harness.app.state.workspace_toolkits = None
        session = await agent_session(client, s, ws["id"])
        await turn(harness, client, s, ws["id"], session["id"])
        changed = await client.post(
            f"{s.base}/{ws['id']}/sessions/{session['id']}/approvals",
            json={"decisions": [{"call_id": "ask-protocol", "approve": True,
                                  "response": "answer", "answer": "change keywords"}]},
            headers=s.headers,
        )
        assert changed.status_code == 202, changed.text
        await settle(harness)
        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["output"]["library"]["guided"] is False
        decisions = [r.payload["data"] for r in await records(harness, ws["id"])
                     if r.object_kind == "question.decision"]
        assert any(d["stop"] == "library_protocol" and d["choice"] == "change keywords"
                   for d in decisions)
        direct_reject = await client.post(
            f"{base}/decisions",
            json={"stop": "library_protocol", "subject": protocol_id,
                  "choice": "reject", "response": "answer",
                  "own_reason": "The search is too broad."},
            headers=s.headers,
        )
        assert direct_reject.status_code == 201, direct_reject.text
        wrong = await client.post(
            f"{base}/decisions",
            json={"stop": "library_protocol", "subject": protocol_id, "choice": "delegate",
                  "response": "delegate", "known": False}, headers=s.headers,
        )
        assert wrong.status_code == 422, wrong.text
        approved = await client.post(
            f"{base}/decisions",
            json={"stop": "library_protocol", "subject": protocol_id, "choice": "approve",
                  "response": "choose"}, headers=s.headers,
        )
        assert approved.status_code == 201, approved.text
        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["output"]["library"]["guided"] is True
        shown = literature["output"]["protocol_sources_shown"]["students who work"]
        assert shown[0]["kind"] == "card"

        added = await client.post(
            files, files={"file": ("two.pdf", scanned_pdf(), "application/pdf")},
            headers=s.headers,
        )
        assert added.status_code == 201, added.text
        second_id = added.json()["data"]["id"]
        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["output"]["library"]["missing"] == [second_id]
        excluded = await client.post(
            f"{base}/library/{second_id}/exclude",
            json={"reason": "scanned PDF has no extractable text"}, headers=s.headers,
        )
        assert excluded.status_code == 201, excluded.text
        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["output"]["library"]["screened"] is True
        assert literature["output"]["library"]["excluded_unreadable"][0]["file"] == second_id
        assert literature["output"]["library"]["guided"] is False

        updated = await client.post(
            f"{base}/protocol",
            json={"include": ["students who work"], "reason": "new PDF was unreadable",
                  "library_sources": {"students who work": [f"card:{card_id}"]}},
            headers=s.headers,
        )
        assert updated.status_code == 201, updated.text
        approved = await client.post(
            f"{base}/decisions",
            json={"stop": "library_protocol", "subject": updated.json()["data"]["id"],
                  "choice": "approve", "response": "choose"}, headers=s.headers,
        )
        assert approved.status_code == 201, approved.text

        readable = await client.post(
            f"{base}/library/{file_id}/exclude", json={"reason": "skip"}, headers=s.headers
        )
        assert readable.status_code == 422, readable.text
