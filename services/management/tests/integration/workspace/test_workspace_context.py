"""The context manifest of a Workspace's agent: what it may read, and why not when it cannot."""

import io
import json
from uuid import UUID

import pytest
from logos_agent import Refused
from pypdf import PdfWriter

from management.workspace import context as engine
from management.workspace.models import AgentSession, Workspace, WorkspaceInput
from management.workspace.record import append_record, study_reads
from management.workspace.turns import make_runtime
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import agent_session, records, study, workspace

STUDY_A = (
    "Study A. Median income explains most of the variation in median house value. "
    "Giá nhà tăng theo thu nhập."
)


def _blank_pdf(pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_a_page_without_text_is_named_never_skipped():
    pages = engine.pages_of("pdf", "scan.pdf", _blank_pdf(3))
    assert [p.number for p in pages] == [1, 2, 3]
    assert all(p.reason and not p.text for p in pages)
    (broken,) = engine.pages_of("pdf", "broken.pdf", b"not a pdf")
    assert "could not be opened" in broken.reason


async def _upload(client, s, name: str, data: bytes, kind: str) -> dict:
    made = await client.post(
        f"/api/v1/projects/{s.project['id']}/files",
        files={"file": (name, data, kind)},
        headers=s.headers,
    )
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def test_the_manifest_says_what_each_document_holds_and_reads_never_cut_in_silence(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        await _upload(client, s, "study_a.txt", STUDY_A.encode(), "text/plain")
        await _upload(client, s, "scan.pdf", _blank_pdf(2), "application/pdf")
        await _upload(client, s, "table.csv", b"a,b\n1,2\n", "text/csv")
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        sess = await agent_session(client, s, ws["id"])
        manifest = await engine.assemble(harness.app.state, UUID(ws["id"]))
        by_title = {i.title: i for i in manifest.items}
        assert by_title["study_a.txt"].status == "available_not_read"
        assert by_title["study_a.txt"].size["pages"] == 1
        assert (
            by_title["scan.pdf"].status == "unavailable"
            and "no text" in by_title["scan.pdf"].reason
        )
        assert by_title["table.csv"].status == "restricted"

        tools = {t.name: t for t in engine.context_toolkit(SimpleContext(harness, ws["id"]))}
        read = await tools["context_read"].fn(item_id=by_title["study_a.txt"].id)
        assert "Median income" in read.data["text"]
        assert read.data["more"].startswith("no") and read.data["next_page"] == {"n": 0}
        found = await tools["context_search"].fn(query="gia nha")  # accents folded
        assert found.data["matches"] == {"n": 1}

        async with study_reads(harness.app.state) as db:
            ws_row = await db.get(Workspace, UUID(ws["id"]))
            row = await db.get(AgentSession, UUID(sess["id"]))
        runtime = await make_runtime(harness.app.state, ws_row, row, row.created_by)
        assert "## Your context (manifest)" in runtime.instructions
        assert "context_read" in runtime.specs and "context_search" in runtime.specs
        await make_runtime(harness.app.state, ws_row, row, row.created_by)
    # what reading each document gave is on the record, once per document
    extracted = {
        r.payload["summary"].split(":")[0]: r.payload
        for r in await records(harness, ws["id"])
        if r.kind == engine.EXTRACTED
    }
    assert len([r for r in await records(harness, ws["id"]) if r.kind == engine.EXTRACTED]) == 2
    assert extracted["study_a.txt"]["unreadable"] == []
    assert [u["page"] for u in extracted["scan.pdf"]["unreadable"]] == [1, 2]
    assert "no text" in extracted["scan.pdf"]["unreadable"][0]["reason"]


async def test_a_markdown_documentation_of_the_project_is_read_with_its_file(harness: Harness):
    """The table's documentation, a Markdown file of the project: the question agent finds it in
    its manifest and reads the sentence that decodes the outcome, under the file's own id."""
    decoding = "The outcome is y: 1 when the customer renewed, else 0."
    text = f"# renew\n\nEach row is one customer, observed once.\n{decoding}\n"
    async with harness.client() as client:
        s = await study(harness, client)
        uploaded = await _upload(client, s, "documentation.md", text.encode(), "text/markdown")
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
    tools = {t.name: t for t in engine.context_toolkit(SimpleContext(harness, ws["id"]))}
    listed = (await tools["context_index"].fn()).data["items"]
    (item_id,) = [i for i, row in listed.items() if row["label"].startswith("documentation.md")]
    assert item_id == f"doc:{uploaded['sha256'][:12]}"  # the file, by its hash
    assert decoding in (await tools["context_read"].fn(item_id=item_id)).data["text"]


async def test_an_input_with_a_newer_version_is_stale_in_the_manifest(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s, kind="data", name="data")
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
    data_id, ws_id = UUID(data["id"]), UUID(ws["id"])
    async with harness.factory() as db:
        for version in (1, 2):
            await append_record(
                db, data_id, kind="object.created",
                payload={"core": json.dumps({"type": "Note", "id": f"h{version}"})},
                object_id="handoff-9", object_kind="data.handoff", version=version,
                actor_kind="agent", actor_user_id=None,
            )  # fmt: skip
        db.add(WorkspaceInput(workspace_id=ws_id, object_id="handoff-9", version=1,
                              source_workspace_id=data_id))  # fmt: skip
        await db.commit()
    manifest = await engine.assemble(harness.app.state, ws_id)
    (pinned,) = [i for i in manifest.items if i.source == "dsw_input"]
    assert pinned.status == "stale" and "version 2" in pinned.reason
    assert pinned.how == "read_input"  # the tool that reads it, and no other


async def test_a_decision_of_the_manifest_is_read_whole_with_its_answer(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
    async with harness.factory() as db:
        await append_record(
            db, UUID(ws["id"]), kind="ask.resolved",
            payload={"summary": "Answered: What is one row?", "question": "What is one row?",
                     "response": "answer", "answer": "one phone call"},
            actor_kind="user", actor_user_id=None,
        )  # fmt: skip
        await db.commit()
    manifest = await engine.assemble(harness.app.state, UUID(ws["id"]))
    (decided,) = [i for i in manifest.items if i.source == "decision"]
    assert decided.how == "context_read"
    tools = {t.name: t for t in engine.context_toolkit(SimpleContext(harness, ws["id"]))}
    listed = await tools["context_index"].fn()
    assert "read: context_read" in listed.data["items"][decided.id]["label"]
    read = await tools["context_read"].fn(item_id=decided.id)
    assert read.data["answer"] == "one phone call" and read.data["kind"] == "ask.resolved"
    for wrong in ("record:999", "record:x"):
        with pytest.raises(Refused, match="context_index lists them"):
            await tools["context_read"].fn(item_id=wrong)


class SimpleContext:
    def __init__(self, harness: Harness, workspace_id: str) -> None:
        self.app_state = harness.app.state
        self.workspace_id = UUID(workspace_id)
