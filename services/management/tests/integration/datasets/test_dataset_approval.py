from tests.helpers.datasets import CSV, save, upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project
from tests.helpers.research import start_run

NOTIFICATIONS = "/api/v1/notifications"


async def _team(harness: Harness, pm_client, res_client, rev_client, approval: str = "manager"):
    pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
    res = await login(harness, res_client, uid="res", email="res@example.com")
    rev = await login(harness, rev_client, uid="rev", email="rev@example.com")
    project = await create_project(pm_client, pm)
    if approval != "none":
        await save(pm_client, pm, project["id"], "data", approval=approval)
    await add_member(pm_client, pm, project["id"], "res@example.com", "researcher")
    await add_member(pm_client, pm, project["id"], "rev@example.com", "reviewer")
    return pm, res, rev, project["id"]


def _decide(client, session, project_id, dataset_id, decision, note=None):
    body: dict = {"decision": decision}
    if note is not None:
        body["note"] = note
    return client.post(
        f"{PROJECTS}/{project_id}/datasets/{dataset_id}/approval",
        json=body,
        headers=mutation_headers(session["csrf_token"]),
    )


async def _notices(client) -> list[dict]:
    """The dataset notices only, newest first (members' own invitation notices are left out)."""
    rows = (await client.get(NOTIFICATIONS)).json()["data"]
    return [n for n in rows if n["kind"].startswith("dataset_")]


async def _kinds(client) -> list[str]:
    return [n["kind"] for n in await _notices(client)]


async def test_a_manager_upload_is_approved_and_a_researcher_upload_waits(harness: Harness) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rev_client,
    ):
        pm, res, _, pid = await _team(harness, pm_client, res_client, rev_client)

        mine = (await upload_dataset(pm_client, pm, pid, name="Managers")).json()["data"]
        assert mine["approval"]["status"] == "approved"
        assert mine["approval"]["decided_by"]["user_id"] == pm["user"]["id"]
        assert mine["approval"]["decided_at"] is not None
        assert mine["approval"]["note"] is None

        theirs = (await upload_dataset(res_client, res, pid, name="Researchers")).json()["data"]
        assert theirs["approval"] == {
            "status": "pending",
            "decided_by": None,
            "decided_at": None,
            "note": None,
        }

        listed = (await pm_client.get(f"{PROJECTS}/{pid}/datasets")).json()["data"]
        assert {d["name"]: d["approval"]["status"] for d in listed} == {
            "Managers": "approved",
            "Researchers": "pending",
        }
        pending = await pm_client.get(f"{PROJECTS}/{pid}/datasets?approval_status=pending")
        assert [d["name"] for d in pending.json()["data"]] == ["Researchers"]
        approved = await pm_client.get(f"{PROJECTS}/{pid}/datasets?approval_status=approved")
        assert [d["name"] for d in approved.json()["data"]] == ["Managers"]
        none = await pm_client.get(f"{PROJECTS}/{pid}/datasets?approval_status=rejected")
        assert none.json()["data"] == []

        # The managers are told; the uploader is not.
        told = await _notices(pm_client)
        assert [(n["kind"], n["dataset_name"]) for n in told] == [
            ("dataset_pending_approval", "Researchers")
        ]
        assert told[0]["dataset_id"] == theirs["id"]
        assert told[0]["actor_display_name"]
        assert await _kinds(res_client) == []


async def test_only_a_manager_decides_and_the_decision_can_change(harness: Harness) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rev_client,
        harness.client() as outsider_client,
    ):
        pm, res, rev, pid = await _team(harness, pm_client, res_client, rev_client)
        outsider = await login(harness, outsider_client, uid="out", email="out@example.com")
        dataset = (await upload_dataset(res_client, res, pid)).json()["data"]
        did = dataset["id"]

        assert code(await _decide(res_client, res, pid, did, "approve")) == (403, "ROLE_REQUIRED")
        assert code(await _decide(rev_client, rev, pid, did, "approve")) == (403, "ROLE_REQUIRED")
        assert code(await _decide(outsider_client, outsider, pid, did, "approve")) == (
            404,
            "NOT_FOUND",
        )
        still = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{did}")).json()["data"]
        assert still["approval"]["status"] == "pending"

        rejected = await _decide(pm_client, pm, pid, did, "reject", "Remove the id column first")
        assert rejected.status_code == 200, rejected.text
        approval = rejected.json()["data"]["approval"]
        assert approval["status"] == "rejected"
        assert approval["note"] == "Remove the id column first"
        assert approval["decided_by"]["user_id"] == pm["user"]["id"]
        assert approval["decided_at"] is not None
        assert rejected.json()["data"]["latest_version"]["version_number"] == 1

        # The uploader is told, with the note.
        notices = await _notices(res_client)
        assert [(n["kind"], n["note"], n["dataset_id"]) for n in notices] == [
            ("dataset_rejected", "Remove the id column first", did)
        ]

        approved = await _decide(pm_client, pm, pid, did, "approve")
        assert approved.json()["data"]["approval"]["status"] == "approved"
        assert approved.json()["data"]["approval"]["note"] is None
        assert await _kinds(res_client) == ["dataset_approved", "dataset_rejected"]
        detail = (await res_client.get(f"{PROJECTS}/{pid}/datasets/{did}")).json()["data"]
        assert detail["approval"]["status"] == "approved"

        audited = (
            await pm_client.get(f"{PROJECTS}/{pid}/activity", params={"action": "dataset.rejected"})
        ).json()["data"]
        assert [row["action"] for row in audited] == ["dataset.rejected"]

        long_note = await _decide(pm_client, pm, pid, did, "reject", "x" * 1001)
        assert long_note.status_code == 422
        bad = await _decide(pm_client, pm, pid, did, "maybe")
        assert bad.status_code == 422


async def test_a_researcher_version_puts_the_dataset_back_to_pending(harness: Harness) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rev_client,
    ):
        pm, res, _, pid = await _team(harness, pm_client, res_client, rev_client)
        did = (await upload_dataset(res_client, res, pid)).json()["data"]["id"]
        await _decide(pm_client, pm, pid, did, "approve")

        def add_version(client, session):
            return client.post(
                f"{PROJECTS}/{pid}/datasets/{did}/versions",
                files={"file": ("more.csv", CSV + b"3,C,90\n", "text/csv")},
                headers=mutation_headers(session["csrf_token"]),
            )

        by_researcher = await add_version(res_client, res)
        assert by_researcher.status_code == 201, by_researcher.text
        after = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{did}")).json()["data"]
        assert after["approval"] == {
            "status": "pending",
            "decided_by": None,
            "decided_at": None,
            "note": None,
        }
        assert after["latest_version"]["version_number"] == 2
        assert (await _kinds(pm_client)).count("dataset_pending_approval") == 2

        # A manager's version leaves the status as it is, pending or approved.
        assert (await add_version(pm_client, pm)).status_code == 201
        kept = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{did}")).json()["data"]
        assert kept["approval"]["status"] == "pending"
        await _decide(pm_client, pm, pid, did, "approve")
        assert (await add_version(pm_client, pm)).status_code == 201
        kept = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{did}")).json()["data"]
        assert (kept["approval"]["status"], kept["latest_version"]["version_number"]) == (
            "approved",
            4,
        )

        # A pending dataset is still read and downloaded by the project.
        await add_version(res_client, res)
        version = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{did}/versions")).json()["data"]
        download = await res_client.get(
            f"{PROJECTS}/{pid}/datasets/{did}/versions/{version[0]['id']}/download"
        )
        assert download.status_code == 200


async def test_a_run_needs_an_approved_dataset(harness: Harness) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rev_client,
    ):
        pm, res, _, pid = await _team(harness, pm_client, res_client, rev_client)
        dataset = (await upload_dataset(res_client, res, pid)).json()["data"]
        version_id = dataset["latest_version"]["id"]

        for client, session in ((res_client, res), (pm_client, pm)):
            refused = await start_run(
                client, session, pid, version_id, dataset_version_id=version_id
            )
            assert code(refused) == (409, "DATASET_NOT_APPROVED"), refused.text
            assert refused.json()["message"] == (
                "Wait for a Project Manager to approve this dataset before using it in a run."
            )

        await _decide(pm_client, pm, pid, dataset["id"], "reject")
        rejected = await start_run(res_client, res, pid, version_id, dataset_version_id=version_id)
        assert code(rejected) == (409, "DATASET_NOT_APPROVED")

        await _decide(pm_client, pm, pid, dataset["id"], "approve")
        started = await start_run(res_client, res, pid, version_id, dataset_version_id=version_id)
        assert started.status_code == 201, started.text


async def test_approval_is_a_project_setting_and_is_off_by_default(harness: Harness) -> None:
    async with (
        harness.client() as pm_client,
        harness.client() as res_client,
        harness.client() as rev_client,
    ):
        pm, res, _, pid = await _team(harness, pm_client, res_client, rev_client, "none")
        settings = (await pm_client.get(f"{PROJECTS}/{pid}/settings")).json()["data"]
        # A project that never saved the field uses `none`, and the field is enforced.
        assert settings["sections"]["data"]["approval"] == "none"
        assert settings["capabilities"]["data.approval"]["supported"] is True

        first = (await upload_dataset(res_client, res, pid, name="Open")).json()["data"]
        assert first["approval"]["status"] == "approved"
        assert first["approval"]["decided_by"] is None
        assert await _kinds(pm_client) == []
        started = await start_run(
            res_client, res, pid, "", dataset_version_id=first["latest_version"]["id"]
        )
        assert started.status_code == 201, started.text

        # Turning approval on does not touch what is already there.
        await save(pm_client, pm, pid, "data", approval="manager")
        settings = (await pm_client.get(f"{PROJECTS}/{pid}/settings")).json()["data"]
        assert settings["sections"]["data"]["approval"] == "manager"
        listed = (await pm_client.get(f"{PROJECTS}/{pid}/datasets")).json()["data"]
        assert [d["approval"]["status"] for d in listed] == ["approved"]
        waiting = (await upload_dataset(res_client, res, pid, name="Waits")).json()["data"]
        assert waiting["approval"]["status"] == "pending"
        manager_own = (await upload_dataset(pm_client, pm, pid, name="Mine")).json()["data"]
        assert manager_own["approval"]["status"] == "approved"

        # Turning it off leaves a pending dataset pending; a manager may still decide it.
        await save(pm_client, pm, pid, "data", approval="none")
        after = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{waiting['id']}")).json()["data"]
        assert after["approval"]["status"] == "pending"
        extra = (await upload_dataset(res_client, res, pid, name="Open again")).json()["data"]
        assert extra["approval"]["status"] == "approved"
        decided = await _decide(pm_client, pm, pid, waiting["id"], "approve")
        assert decided.json()["data"]["approval"]["status"] == "approved"

        # A new version in `none` mode leaves an approved dataset approved.
        more = await res_client.post(
            f"{PROJECTS}/{pid}/datasets/{extra['id']}/versions",
            files={"file": ("more.csv", CSV + b"3,C,90\n", "text/csv")},
            headers=mutation_headers(res["csrf_token"]),
        )
        assert more.status_code == 201, more.text
        kept = (await pm_client.get(f"{PROJECTS}/{pid}/datasets/{extra['id']}")).json()["data"]
        assert kept["approval"]["status"] == "approved"


async def test_the_approval_setting_rejects_an_unknown_value(harness: Harness) -> None:
    async with harness.client() as pm_client:
        pm = await login(harness, pm_client, uid="pm", email="pm@example.com")
        project = await create_project(pm_client, pm)
        url = f"{PROJECTS}/{project['id']}/settings"
        bad = await pm_client.patch(
            f"{url}/data",
            json={"version": 0, "values": {"approval": "everyone"}},
            headers=mutation_headers(pm["csrf_token"]),
        )
        assert code(bad) == (422, "VALIDATION_ERROR")
