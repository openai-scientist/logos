"""The project's own library in the question stage: a PDF uploaded to the project's files is
listed with the DOI it prints, and a card made from it is citable only when its quote is in the
text the server reads from the stored file."""

from agents.testing import ScriptedModel, assistant_message
from logos_dataset.dictionary import extract_text
from logos_question.library import card_from_file
from logos_question.literature.models import Paper, SearchReport

from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, records, study, turn, workspace
from tests.integration.workspace.test_workspace_documents import pdf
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

        progress = (await client.get(f"{base}/progress")).json()["data"]
        literature = next(p for p in progress["phases"] if p["key"] == "literature")
        assert literature["prisma"]["from_library"] == 2
        listed = (await client.get(f"{base}/library")).json()["data"]["files"]
        assert len(listed[0]["cards"]) == 2


class Related:
    """Literature that follows citations: the seeds it was asked about, and one paper back."""

    def __init__(self) -> None:
        self.seeds: list = []

    async def search(self, queries, *, limit, year_min=0, sources=None):
        return SearchReport()

    async def lookup(self, dois):
        return SearchReport()

    async def chase(self, seeds, directions, *, limit):
        self.seeds.append((list(seeds), list(directions)))
        return SearchReport(papers=[CITING])


CITING = Paper(paper_id="p9", title="Jobs and study time", year=2022, doi="10.9/y", abstract="a")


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
            [call("question_find_related", "c5", cards_ids=[made.id])],
            [assistant_message("read")],
        ]  # fmt: skip
        model = ScriptedModel(steps)
        harness.app.state.workspace_models = lambda role: model
        harness.app.state.workspace_toolkits = None
        literature = harness.app.state.question_literature = Related()
        sess = await agent_session(client, s, ws["id"])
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
