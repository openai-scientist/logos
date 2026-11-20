from datetime import UTC, datetime, timedelta

from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code
from tests.helpers.research import ready_project, report, start_run
from tests.integration.research.test_research_package import BUNDLE, PLAN, blob
from tests.integration.research.test_run_export import add_artifact, add_stage


async def _package(harness, run_id):
    design = await add_stage(harness, run_id, "experiment_design", "experiment_design")
    execution = await add_stage(harness, run_id, "execution", "execution")
    await add_artifact(
        harness, run_id, design, "plan.json", blob(PLAN), version=1,
        schema_id="experiment_design.plan/v1",
    )  # fmt: skip
    await add_artifact(
        harness, run_id, execution, "bundle.json", blob(BUNDLE), version=1,
        schema_id="execution.bundle/v1",
    )  # fmt: skip
    await add_artifact(harness, run_id, execution, "results.md", b"# Results\n")


async def test_only_an_approved_manifest_is_shared_and_a_revoked_share_gives_nothing(
    harness: Harness,
) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as guest_client,
        harness.client() as rv_client,
    ):
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        await login(harness, rv_client, uid="rv", email="rv@example.com")
        res = await login(harness, res_client, uid="res", email="res@example.com")
        guest = await login(harness, guest_client, uid="guest", email="guest@example.com")
        project, version = await ready_project(pm_client, pm)
        await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
        await add_member(pm_client, pm, project["id"], "rv@example.com", "reviewer")
        run = (await start_run(pm_client, pm, project["id"], version["id"])).json()["data"]
        await _package(harness, run["id"])
        base = f"{PROJECTS}/{project['id']}"
        package = (await res_client.get(f"{base}/runs/{run['id']}/research-package")).json()
        res_headers = mutation_headers(res["csrf_token"])

        stale = await res_client.post(
            f"{base}/releases",
            json={"run_id": run["id"], "package_hash": "0" * 64, "paths": ["files/results.md"],
                  "purpose": "share the results"},
            headers=res_headers,
        )  # fmt: skip
        assert code(stale) == (409, "RECEIPT_STALE")
        created = await res_client.post(
            f"{base}/releases",
            json={"run_id": run["id"], "package_hash": package["data"]["package_hash"],
                  "paths": ["files/results.md"], "purpose": "share the results"},
            headers=res_headers,
        )  # fmt: skip
        assert created.status_code == 201, created.text
        manifest = created.json()["data"]
        assert manifest["state"] == "in_review"
        assert [a["path"] for a in manifest["assets"]] == ["files/results.md"]
        grants = f"{base}/releases/{manifest['id']}/grants"
        # A Reviewer not asked to review the run sees neither its manifest nor its shares.
        assert (await rv_client.get(f"{base}/releases")).json()["data"] == []
        assert code(await rv_client.get(grants)) == (404, "NOT_FOUND")
        listed = (await res_client.get(f"{base}/releases")).json()["data"]
        assert [m["id"] for m in listed] == [manifest["id"]]  # positive control
        later = (datetime.now(UTC) + timedelta(days=7)).isoformat()
        share = {"recipient_user_id": guest["user"]["id"], "expires_at": later}
        early = await res_client.post(grants, json=share, headers=res_headers)
        assert code(early) == (409, "RELEASE_BLOCKED")

        vote = await pm_client.post(
            f"{base}/approvals/{manifest['approval_request_id']}/votes",
            json={"outcome": "approve", "subject_digest": manifest["digest"], "version": 1},
            headers=mutation_headers(pm["csrf_token"]),
        )
        assert vote.status_code == 200, vote.text
        forever = share | {"expires_at": "9999-01-01T00:00:00Z"}
        assert code(await res_client.post(grants, json=forever, headers=res_headers)) == (
            422,
            "VALIDATION_FAILED",
        )
        granted = await res_client.post(grants, json=share, headers=res_headers)
        assert granted.status_code == 201, granted.text
        grant = granted.json()["data"]
        notices = (await guest_client.get("/api/v1/notifications")).json()["data"]
        assert [n["kind"] for n in notices] == ["release_shared"]  # not a member, still told

        url = f"/api/v1/shares/{grant['id']}/assets"
        got = await guest_client.get(f"{url}/files/results.md")
        assert got.status_code == 200 and got.content == b"# Results\n"
        assert code(await guest_client.get(f"{url}/objects/execution.bundle.v1.json")) == (
            404,
            "NOT_FOUND",
        )
        assert code(await pm_client.get(f"{url}/files/results.md")) == (404, "NOT_FOUND")

        revoked = await res_client.post(f"{grants}/{grant['id']}/revoke", headers=res_headers)
        assert revoked.json()["data"]["state"] == "revoked"
        refused = await guest_client.get(f"{url}/files/results.md")
        assert code(refused) == (403, "FORBIDDEN")
        assert refused.json()["error"]["reason"] == "M07.SHARE_REVOKED"

        # Deleting the project keeps the record of what left and to whom, and stops every share.
        from uuid import UUID

        from sqlalchemy import select, update

        from management.audit.models import AuditEvent
        from management.research.models import ResearchRun
        from management.research.release.models import ReleaseManifest, ShareGrant

        open_share = await res_client.post(grants, json=share, headers=res_headers)
        assert open_share.status_code == 201, open_share.text
        async with harness.factory() as db:
            await db.execute(update(ResearchRun).values(status="completed", pipeline_key=None))
            await db.commit()
        deleted = await pm_client.delete(base, headers=mutation_headers(pm["csrf_token"]))
        assert deleted.status_code == 200, deleted.text
        async with harness.factory() as db:
            assert await db.get(ReleaseManifest, UUID(manifest["id"])) is not None
            shares = list(await db.scalars(select(ShareGrant)))
            downloaded = await db.scalar(
                select(AuditEvent).where(AuditEvent.action == "release.downloaded")
            )
        assert len(shares) == 2 and all(g.revoked_at is not None for g in shares)
        assert downloaded.details.get("path") == "files/results.md"
        gone = await guest_client.get(
            f"/api/v1/shares/{open_share.json()['data']['id']}/assets/files/results.md"
        )
        assert gone.status_code in (403, 404)


async def test_a_package_of_an_exploratory_run_is_labelled_everywhere_it_leaves(
    harness: Harness,
) -> None:
    import io
    import zipfile

    from management.research.package.common import EXPLORATORY_LABEL

    async with harness.client() as pm_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        project, version = await ready_project(pm_client, pm)
        base = f"{PROJECTS}/{project['id']}"
        explain = {"kind": "explain", "text": "Understand what relates to exam scores"}
        explored = (
            await start_run(pm_client, pm, project["id"], version["id"], intent=explain)
        ).json()["data"]
        await _package(harness, explored["id"])
        await report(pm_client, explored["id"], status="completed")
        tested = (await start_run(pm_client, pm, project["id"], version["id"])).json()["data"]
        await _package(harness, tested["id"])

        package = (await pm_client.get(f"{base}/runs/{explored['id']}/research-package")).json()
        built = package["data"]
        assert (built["run_mode"], built["label"]) == ("exploratory", EXPLORATORY_LABEL)
        assert built["summary"] and all(r["label"] == EXPLORATORY_LABEL for r in built["summary"])
        export = await pm_client.get(f"{base}/runs/{explored['id']}/research-package/export")
        assert export.status_code == 200, export.text
        with zipfile.ZipFile(io.BytesIO(export.content)) as archive:
            assert EXPLORATORY_LABEL in archive.read("research_report.md").decode()
            figures = [n for n in archive.namelist() if n.startswith("figures/")]
            assert all(EXPLORATORY_LABEL in archive.read(n).decode() for n in figures)

        # A test of a stated hypothesis is confirmatory: no label (positive control).
        other = (await pm_client.get(f"{base}/runs/{tested['id']}/research-package")).json()
        assert other["data"]["run_mode"] == "confirmatory" and other["data"]["label"] is None
        assert all("label" not in r for r in other["data"]["summary"])
