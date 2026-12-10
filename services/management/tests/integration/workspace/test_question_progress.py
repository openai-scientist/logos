"""Progress remains a read-only projection of the persisted question record."""

import json
from uuid import UUID

from logos_question.objects import Decision, Gap, QuestionPhaseSummary, SourceCard

from management.workspace.data.store import CORE, Actor, object_id
from management.workspace.models import Workspace as WorkspaceRow
from management.workspace.question import store as question_store
from management.workspace.record import study_writes
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.integration.workspace.helpers import records, study, workspace


async def test_progress_keeps_legacy_core_and_resolves_unassigned_and_missing_sources(
    harness: Harness,
):
    async with harness.client() as client:
        s = await study(harness, client)
        ws = await workspace(client, s, kind="question", name="Câu hỏi")
        base = f"{s.base}/{ws['id']}/question"
        workspace_uuid = UUID(ws["id"])
        user_id = UUID(s.session["user"]["id"])
        legacy_id = "decision-legacy-progress-01"
        legacy_object = {
            "id": legacy_id,
            "version": 1,
            "based_on": [],
            "stop": "gap",
            "subject": "legacy-subject",
            "choice": "legacy choice",
            "reason": "old reason",
            "known": True,
            "sources": ["purpose", "gap:missing-gap", "card:retracted-card"],
            "by": "person:legacy",
        }
        legacy_core = json.dumps(
            {"type": "Decision", "object": legacy_object},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        retracted = SourceCard(
            id="retracted-card",
            title="Retracted study",
            quote="a checked phrase",
            quote_checked=True,
            included=False,
            reason="the source says the study is retracted",
            proposed_by=str(user_id),
        )
        async with study_writes(harness.app.state, workspace_uuid) as db:
            question_workspace = await db.get(WorkspaceRow, workspace_uuid)
            record = await question_store.load(db, question_workspace)
            record.extend([legacy_core])
            record.append(retracted)
            gap = record.append(
                Gap(
                    kind="new",
                    text="No study answers the question using this source.",
                    based_on=[retracted.id],
                    proposed_by=str(user_id),
                )
            )
            record.append(
                Decision(
                    stop="gap",
                    subject=gap.id,
                    choice="examine this gap",
                    sources=[f"gap:{gap.id}", "gap:missing-gap", f"card:{retracted.id}"],
                    by=f"person:{user_id}",
                    phase="gaps",
                )
            )
            old_snapshot = record.append(
                QuestionPhaseSummary(
                    phase="literature",
                    text="A summary stored before trail output existed.",
                    open=[],
                    carried=[],
                    counts={"cards": 1},
                    output={"protocol": {"include": ["phone campaigns"]}},
                    by="person:legacy",
                    number=1,
                )
            )
            await question_store.flush(db, question_workspace, record, Actor("user", user_id))

        before_rows = await records(harness, ws["id"])
        legacy_row = next(
            r for r in before_rows if r.object_id == object_id(legacy_id, workspace_uuid)
        )
        assert legacy_row.payload[CORE] == legacy_core

        progress = (await client.get(f"{base}/progress", headers=s.headers)).json()["data"]
        (unassigned,) = [
            action for action in progress["unassigned_user_did"] if action["id"] == legacy_id
        ]
        assert unassigned["phase"] is None
        assert unassigned["data"]["phase"] is None  # legacy stop never infers its phase
        assert unassigned["data"]["reason"] == "old reason"
        assert [source["ref"] for source in unassigned["data"]["sources_shown"]] == [
            "purpose",
            "gap:missing-gap",
            "card:retracted-card",
        ]
        assert unassigned["data"]["sources_shown"][0]["kind"] == "purpose"
        assert unassigned["data"]["sources_shown"][1]["missing"] is True
        assert unassigned["data"]["sources_shown"][2]["missing"] is True

        gap_output = next(p for p in progress["phases"] if p["key"] == "gaps")["output"]
        projected_gap = next(g for g in gap_output["gaps"] if g["id"] == gap.id)
        assert projected_gap["cards"] == [retracted.id]
        assert projected_gap["sources_shown"] == [
            {"ref": f"card:{retracted.id}", "kind": "card", "missing": True}
        ]
        current_decision = next(d for d in gap_output["decisions"] if d["subject"] == gap.id)
        assert current_decision["sources"] == [
            f"gap:{gap.id}",
            "gap:missing-gap",
            f"card:{retracted.id}",
        ]
        assert current_decision["sources_shown"][0]["kind"] == "gap"
        assert current_decision["sources_shown"][1]["missing"] is True
        assert current_decision["sources_shown"][2]["missing"] is True
        displayed_snapshot = next(
            summary for summary in progress["summaries"] if summary["id"] == old_snapshot.id
        )
        assert displayed_snapshot["output"] == {"protocol": {"include": ["phone campaigns"]}}
        assert "trail" not in displayed_snapshot["output"]

        changed = await client.post(
            f"{base}/decisions",
            json={"stop": "goal", "subject": "study", "choice": "proceed", "reason": "new write"},
            headers=s.headers,
        )
        assert changed.status_code == 201, changed.text

        after_rows = await records(harness, ws["id"])
        same_legacy = next(
            r for r in after_rows if r.object_id == object_id(legacy_id, workspace_uuid)
        )
        assert same_legacy.id == legacy_row.id
        assert same_legacy.payload[CORE] == legacy_core
        assert same_legacy.payload["data"]["id"] == legacy_id
        same_snapshot = next(
            r for r in after_rows if r.object_id == object_id(old_snapshot.id, workspace_uuid)
        )
        assert same_snapshot.payload[CORE] == next(
            r.payload[CORE] for r in before_rows if r.id == same_snapshot.id
        )

        async with harness.client() as outsider:
            await login(harness, outsider, uid="outsider", email="outsider@example.com")
            denied = await outsider.get(f"{base}/progress")
        assert denied.status_code == 404
