"""An independent report is not clearance until its blocking findings are checked."""

from agents.testing import assistant_message

from management.workspace.data import critic
from tests.integration.workspace.helpers import verify
from tests.integration.workspace.test_workspace_run_contract import _done, _fresh, _runs


async def test_review_preview_reports_publish_blockers_until_rechecked(harness, monkeypatch):
    async with harness.client() as client:
        study, workspace, _, version_id = await _fresh(harness, client)
        study.model.extend([[assistant_message("Ready for review.")]])
        started = await client.post(
            _runs(study, workspace),
            headers=study.headers,
            json={
                "title": "Review checks",
                "inputs": [{"dataset_version_id": version_id}],
                "aim": "explore",
            },
        )
        assert started.status_code == 201, started.text
        params = {"run_id": started.json()["data"]["id"]}
        await _done(harness)
        base = f"{study.base}/{workspace['id']}"
        await verify(harness, client, study, f"{base}/data")
        revision = f"{base}/data/revisions/1"
        finding = {
            "status": "open",
            "text": "Check customer grouping",
            "critic_evidence": ["check"],
            "blocking_purposes": ["explore"],
            "rule": "provenance",
            "clear_when": "Verify disjoint customer groups",
        }

        async def report(*args):
            return {
                "state": "done",
                "object_id": "review",
                "version": 1,
                "limitations": [],
                "critique": {"state": "done", "disagreements": [finding]},
            }

        monkeypatch.setattr(critic, "latest", report)
        for choice, expected in [
            (None, "REVIEW_RECHECK_REQUIRED"),
            ("critic", "REVIEW_BLOCKED"),
            ("fixed", None),
        ]:
            if choice:
                finding["resolved"] = {"choice": choice, "evidence": ["check"]}
            for path in (f"{base}/data/progress", f"{revision}/publish-preview"):
                response = await client.get(path, params=params)
                assert response.status_code == 200, response.text
                assert response.json()["data"]["publication_review"]["code"] == expected
            if expected:
                refused = await client.post(
                    f"{revision}/publish", headers=study.headers, params=params
                )
                assert refused.status_code == 409
                assert refused.json()["error"]["code"] == expected
