import hashlib
import io
import json
import zipfile
from uuid import UUID

import pytest
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.research.models import RunArtifact
from tests.helpers.harness import Harness
from tests.helpers.identity import login
from tests.helpers.projects import PROJECTS
from tests.helpers.research import ready_project, start_run
from tests.integration.research.test_run_export import add_artifact, add_stage

PLAN = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "More hours go with higher scores.",
            "program": {"experiment_id": "H1-main", "exposure": ["hours"], "outcome": ["score"]},
            "decision_rule": {"sesoi": 1.0, "direction": "> 0"},
        }
    ]
}
BUNDLE = {
    "verdicts": [
        {
            "experiment_id": "H1-main",
            "hypothesis_id": "H1",
            "verdict": "supported",
            "execution_status": {"state": "computed"},
            "assessment": {"value": "supported", "codes": [], "reason": "supported"},
        }
    ],
    "confirmatory_results": [
        {"experiment_id": "H1-main", "n_used": 10, "estimate": {"value": 2.0}}
    ],
}


def blob(value: dict) -> bytes:
    return json.dumps(value).encode()


@pytest.mark.asyncio
async def test_the_research_package_is_stable_pinned_to_its_artifacts_and_holds_no_dataset(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project, version = await ready_project(client, session)
        run = (await start_run(client, session, project["id"], version["id"])).json()["data"]
        base = f"{PROJECTS}/{project['id']}/runs/{run['id']}/research-package"
        assert (await client.get(base)).status_code == 404

        design = await add_stage(harness, run["id"], "experiment_design", "experiment_design")
        execution = await add_stage(harness, run["id"], "execution", "execution")
        await add_artifact(
            harness,
            run["id"],
            design,
            "plan.json",
            blob(PLAN),
            version=1,
            schema_id="experiment_design.plan/v1",
        )
        await add_artifact(
            harness,
            run["id"],
            execution,
            "bundle.json",
            blob(BUNDLE),
            version=1,
            schema_id="execution.bundle/v1",
        )
        await add_artifact(harness, run["id"], execution, "results.md", b"# Results\n")
        await add_artifact(harness, run["id"], execution, "planted.csv", b"hours,score\n1,2\n")

        first = (await client.get(base)).json()["data"]
        second = (await client.get(base)).json()["data"]
        archive = zipfile.ZipFile(io.BytesIO((await client.get(f"{base}/export")).content))

        assert first["package_hash"] == second["package_hash"]
        async with harness.factory() as db:
            stored = {
                a.sha256
                for a in await db.scalars(
                    select(RunArtifact).where(RunArtifact.run_id == UUID(run["id"]))
                )
            }
            dataset = await db.get(DatasetVersion, UUID(version["id"]))
            assert await harness.app.state.file_store.exists(dataset.storage_key)
            assert hashlib.sha256(b"hours,score\n1,2\n").hexdigest() in stored
        assert {f["path"] for f in first["files"]} == {
            "objects/experiment_design.plan.v1.json",
            "objects/execution.bundle.v1.json",
            "files/results.md",
        }
        assert all(f["sha256"] in stored for f in first["files"])
        assert sorted(archive.namelist()) == [
            "files/results.md",
            "objects/execution.bundle.v1.json",
            "objects/experiment_design.plan.v1.json",
            "references.bib",
            "report.html",
            "research_package.json",
            "research_report.md",
        ]
