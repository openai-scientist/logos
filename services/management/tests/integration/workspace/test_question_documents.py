"""The documents a researcher adds to a Question: which they chose, what became of each, and that
one file which cannot be read hides nothing of the others."""

import io
import zipfile
from uuid import UUID

from pypdf import PdfWriter

from management.workspace import context as engine
from management.workspace import intake
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_writes
from management.workspace.run_scope import requested_run
from tests.integration.workspace.helpers import study, workspace
from tests.integration.workspace.test_workspace_runs import _finish, _post, _start

LITERATURE = {"mode": "literature_only", "public_sources": "selected_only"}


async def _upload(client, s, name: str, data: bytes) -> dict:
    project = s.base.removesuffix("/workspaces")
    sent = await client.post(f"{project}/files", files={"file": (name, data)}, headers=s.headers)
    assert sent.status_code == 201, sent.text
    return sent.json()["data"]


def _p(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def test_a_word_file_is_read_with_its_tables_in_their_place():
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    row = "<w:tr>" + "".join(f"<w:tc>{_p(x)}</w:tc>" for x in ("GPA", "3.2")) + "</w:tr>"
    body = _p("Trước bảng") + f"<w:tbl>{row}</w:tbl>" + _p("Sau bảng")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("word/document.xml",
                   f"<w:document {ns}><w:body>{body}</w:body></w:document>")  # fmt: skip
    (page,) = engine.pages_of("docx", out.getvalue())
    assert page.text == "Trước bảng\nGPA | 3.2\nSau bảng" and not page.reason
    (bad,) = engine.pages_of("docx", b"not a zip")
    assert bad.reason == "the Word file could not be opened"


def test_a_locked_pdf_says_what_to_do():
    writer, locked = PdfWriter(), io.BytesIO()
    writer.add_blank_page(100, 100)
    writer.encrypt("secret")
    writer.write(locked)
    (page,) = engine.pages_of("pdf", locked.getvalue())
    assert "password" in page.reason


async def test_the_researcher_adds_documents_and_sees_what_became_of_each(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        url = f"{s.base}/{ws['id']}/question/documents"
        files = {n: await _upload(client, s, f"{n}.txt", f"Study {n}".encode())
                 for n in ("read", "later", "message")}  # fmt: skip
        early = await _post(client, url, {"file_ids": [files["read"]["id"]]}, s.headers)
        assert early.status_code == 409 and early.json()["error"]["code"] == "NO_RUN"
        chosen = {**LITERATURE, "documents": [{"file_id": files["read"]["id"]}]}
        first = await _start(client, s, ws, question_intake=chosen)
        both = {"file_ids": [files[n]["id"] for n in ("read", "later")]}
        added = await _post(client, url, both, s.headers)
        assert added.status_code == 201, added.text
        assert [d["status"] for d in added.json()["data"]] == ["not_read", "not_read"]
        # the agent and the survey read the one added on the way too, and no other of the project
        async with harness.factory() as db:
            held = await db.get(Workspace, UUID(ws["id"]))
            names = [f.original_filename async for _, f in intake.files_for_run(db, held)]
        assert names == ["read.txt", "later.txt"]
        requested_run.set((UUID(ws["id"]), first["id"]))  # a turn works in its Run
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            await append_record(
                db, UUID(ws["id"]), kind="tool.started", actor_kind="agent", actor_user_id=None,
                payload={"tool": "read_input",
                         "arguments": {"input_id": f"doc:{files['read']['sha256'][:12]}"}},
            )  # fmt: skip
        project = s.base.removesuffix("/workspaces")
        gone = await client.delete(f"{project}/files/{files['later']['id']}", headers=s.headers)
        assert gone.is_success, gone.text
        shown = (await client.get(url)).json()["data"]
        assert [d["status"] for d in shown] == ["read", "gone"]
        assert (await _finish(client, s, ws, first["id"], "stopped", "Lunch")).is_success


async def test_a_run_a_message_opened_takes_documents_and_the_next_one_keeps_them(harness):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question")
        paper = await _upload(client, s, "paper.txt", b"A study")
        await _upload(client, s, "other.txt", b"Another")
        first = await _start(client, s, ws)
        url = f"{s.base}/{ws['id']}/question/documents"
        added = await _post(client, url, {"file_ids": [paper["id"]]}, s.headers)
        assert [d["name"] for d in added.json()["data"]] == ["paper.txt"]
        assert (await _finish(client, s, ws, first["id"], "stopped", "Lunch")).is_success
        await _start(client, s, ws)
        assert [d["name"] for d in (await client.get(url)).json()["data"]] == ["paper.txt"]
