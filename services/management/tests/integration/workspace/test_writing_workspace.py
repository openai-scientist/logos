"""The Writing Workspace writes a paper from a research package: the outline waits for the
researcher, the sections are written at once, the reviewer reads once, the humanizer pass and the
checks of code run, and the paper comes as Markdown, LaTeX and (with tectonic) PDF. The models
are replaced by a function that answers by the step's name, so the order of parallel calls does
not matter."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from management.workspace import objects
from management.workspace.models import Workspace
from management.workspace.record import study_writes
from management.workspace.writing import engine
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace

FIXTURE = Path(__file__).parents[5] / "packages" / "paper" / "tests" / "fixtures" / "contents.json"
PNG = base64.b64encode(b"\x89PNG\r\n\x1a\nfake").decode()


def _answers(name: str, text: str) -> str:
    if name == "outline":
        return json.dumps({"title": "Two campaign hypotheses, read together",
                           "warrants": {"H1": "A difference of shares inside the margin is "
                                              "practically nothing for the team."},
                           "sections": {"Results": ["H1 result R2 (Figure 2)"]}})  # fmt: skip
    if name == "editor":
        return "## Abstract\n\nH1 and H2 were practically equivalent.\n\n## Results\n\n" + (
            "H1 was practically equivalent at 0.173. H2 was practically equivalent."
        )
    if name == "review":
        return json.dumps({"points": [{"section": "Discussion", "problem": "Rivals are missing.",
                                       "fix": "Name the rival the plan named."}]})  # fmt: skip
    if name.startswith("section-results") or name.startswith("fix-results"):
        return "H1 was practically equivalent at 0.173. H2 was practically equivalent."
    if name.startswith("section-abstract"):
        return "H1 and H2 were practically equivalent."
    if name.startswith("humanize-"):
        return text.split("\n\n", 1)[1]
    return "A paragraph of the section."


@pytest.fixture
def scripted(monkeypatch):
    calls: list[str] = []

    async def ask(app_state, workspace, user_id, *, critic, instructions, text, name):
        calls.append(name)
        return _answers(name, text)

    monkeypatch.setattr(engine, "_ask", ask)
    return calls


async def test_a_paper_is_written_from_the_pinned_package(harness: Harness, scripted):
    async with harness.client() as client:
        s = await study(harness, client)
        source = await workspace(client, s, kind="execution", name="Execution")
        target = await workspace(client, s, kind="writing", name="Writing")
        base = f"{s.base}/{target['id']}/writing"
        early = await client.post(f"{base}/start", headers=s.headers)
        assert early.status_code == 409 and early.json()["error"]["code"] == "NO_PACKAGE"
        user = UUID(s.session["user"]["id"])
        contents = FIXTURE.read_text("utf-8")
        async with study_writes(harness.app.state, UUID(source["id"])) as db:
            held = await db.get(Workspace, UUID(source["id"]))
            made = await objects.create_object(
                db, held, object_kind="execution.package", status="committed",
                actor_kind="user", actor_user_id=user,
                data={"title": "Campaign family", "sha256": "x" * 64,
                      "files": {"contents.json": contents,
                                "figures/H1-F2-effect.png": PNG},
                      "binary": ["figures/H1-F2-effect.png"]},
            )  # fmt: skip
        async with study_writes(harness.app.state, UUID(target["id"])) as db:
            held = await db.get(Workspace, UUID(target["id"]))
            await objects.pin_input(db, held, actor_user_id=user, object_id=made.object_id,
                                    version=made.version)  # fmt: skip

        started = await client.post(f"{base}/start", headers=s.headers)
        assert started.status_code == 202, started.text
        await engine.settle(harness.app.state)
        view = (await client.get(base)).json()["data"]
        assert view["package"]["title"] == "Campaign family" and view["package"]["figures"] == 1
        assert [x["step"] for x in view["steps"]] == ["facts", "cards", "outline"]
        outline = view["outline"]
        assert outline["status"] == "waiting" and outline["title"].startswith("Two campaign")
        h1 = next(c for c in outline["cards"] if c["id"] == "H1")
        assert h1["warrant"] and h1["claim"]["conclusion"] == "equivalent"  # code filled the claim
        assert {n["type"] for n in outline["aif"]["nodes"]} >= {"I", "RA"}
        assert not view["paper"]

        accepted = await client.post(f"{base}/outline", json={"title": "Campaign shares"},
                                     headers=s.headers)  # fmt: skip
        assert accepted.status_code == 202, accepted.text
        await engine.settle(harness.app.state)
        view = (await client.get(base)).json()["data"]
        steps = [x["step"] for x in view["steps"]]
        assert steps == ["facts", "cards", "outline", "sections", "editor", "review",
                         "humanizer", "checks", "paper"], steps  # fmt: skip
        # every section at once, the reviewer once, one revision of the section it named
        assert sum(c.startswith("section-") for c in scripted) == 7
        assert scripted.count("review") == 1 and "revise-discussion" in scripted
        checked = next(x for x in view["steps"] if x["step"] == "checks")
        assert checked["remaining"] and "0.173" in checked["remaining"][0]["why"]  # invented
        paper = view["paper"]
        assert paper["title"] == "Campaign shares" and "Results" in paper["sections"]
        assert paper["review"][0]["section"] == "Discussion"
        md = await client.get(f"{base}/paper.md")
        assert md.status_code == 200 and "## Results" in md.text
        tex = await client.get(f"{base}/paper.tex")
        assert "\\section{Results}" in tex.text and "\\begin{abstract}" in tex.text

        asked = {"section": "Discussion", "text": "Say what would settle it."}
        said = await client.post(f"{base}/feedback", json=asked, headers=s.headers)
        assert said.status_code == 202, said.text
        await engine.settle(harness.app.state)
        view = (await client.get(base)).json()["data"]
        assert view["steps"][-1]["step"] == "feedback" and view["paper"]["version"] == 2


async def test_the_writing_is_read_and_its_questions_kept_through_the_workspace(harness: Harness):
    """A Writing Workspace's writing is read through the Workspace (its run routes answer 404
    before it starts), and each question it asks and its end are written to the Workspace's
    record once, however often the writing is read."""
    from types import SimpleNamespace

    from sqlalchemy import select

    from management.composition import writing_runs as run_routes
    from management.identity.models import User
    from management.research.models import ResearchRun, StageRun
    from management.workspace.models import StudyRecord
    from management.workspace.record import append_record
    from tests.helpers.research import case_dict

    async with harness.client() as client:
        s = await study(harness, client)
        target = await workspace(client, s, kind="writing", name="Writing")
        base = f"{s.base}/{target['id']}/writing/run"
        assert (await client.get(f"{base}/stages")).status_code == 404
        accept = f"{base}/stages/{uuid4()}/accept"
        assert (await client.post(accept, json={}, headers=s.headers)).status_code == 404

        async with harness.factory() as db:
            owner = await db.scalar(select(User).where(User.id == UUID(s.session["user"]["id"])))
            run = ResearchRun(
                id=uuid4(), project_id=UUID(s.project["id"]), created_by_user_id=owner.id,
                research_case=case_dict(), token_budget=1_000_000, status="running",
            )  # fmt: skip
            db.add(run)
            await db.flush()
            stage = StageRun(
                research_run_id=run.id, stage_key="writing", engine_key="writing",
                status="RUNNING",
                open_gate={"gate_id": "ask_user-1", "kind": "question", "step_key": "evidence",
                           "prompt": "Start writing from this record?",
                           "options": [{"option_id": "go", "label": "Start"}],
                           "default_option_id": "go"},
            )  # fmt: skip
            db.add(stage)
            await db.commit()
        async with study_writes(harness.app.state, UUID(target["id"])) as db:
            await append_record(
                db, UUID(target["id"]), kind="writing.manuscript",
                payload={"summary": "started", "run_id": str(run.id)},
                actor_kind="user", actor_user_id=owner.id,
            )  # fmt: skip

        listed = await client.get(f"{base}/stages")
        assert listed.status_code == 200, listed.text
        assert [x["stage_run_id"] for x in listed.json()["data"]] == [str(stage.id)]

        request = SimpleNamespace(app=harness.app)
        async with harness.factory() as db:
            held = await db.get(Workspace, UUID(target["id"]))
            for _ in range(2):
                await run_routes.sync(request, db, held, run.id)
            stage_row = await db.get(StageRun, stage.id)
            stage_row.status, stage_row.open_gate = "COMPLETED", None
            await db.commit()
            for _ in range(2):
                await run_routes.sync(request, db, held, run.id)
        async with harness.factory() as db:
            kinds = list(
                await db.scalars(
                    select(StudyRecord.kind)
                    .where(
                        StudyRecord.workspace_id == UUID(target["id"]),
                        StudyRecord.kind.like("writing.%"),
                    )
                    .order_by(StudyRecord.seq)
                )
            )
        assert kinds == ["writing.manuscript", "writing.asked", "writing.finished"]
