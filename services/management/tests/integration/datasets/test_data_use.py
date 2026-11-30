import pytest

from tests.helpers.datasets import upload_dataset
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, code, create_project


@pytest.mark.asyncio
async def test_the_steward_decides_and_a_manager_decides_for_the_steward(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as steward_client,
        harness.client() as asker_client,
        harness.client() as reviewer_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        steward = await login(harness, steward_client, uid="steward", email="steward@example.com")
        asker = await login(harness, asker_client, uid="asker", email="asker@example.com")
        reviewer = await login(
            harness, reviewer_client, uid="reviewer", email="reviewer@example.com"
        )
        project = await create_project(manager_client, manager)
        pid = project["id"]
        for email, role in (
            ("steward@example.com", "researcher"),
            ("asker@example.com", "researcher"),
            ("reviewer@example.com", "researcher"),  # a Reviewer may be refused the data itself
        ):
            await add_member(manager_client, manager, pid, email, role)
        dataset = (await upload_dataset(steward_client, steward, pid)).json()["data"]
        base = f"{PROJECTS}/{pid}/datasets/{dataset['id']}"
        members = (await manager_client.get(f"{PROJECTS}/{pid}/members")).json()["data"]
        ids = {m["email"]: m["user_id"] for m in members}

        # Nothing asked yet: the uploader is the steward.
        before = (await asker_client.get(f"{base}/use-grant")).json()["data"]
        assert (before["status"], before["is_steward"], before["request"]) == ("none", False, None)
        assert before["steward"]["user_id"] == ids["steward@example.com"]
        assert (await steward_client.get(f"{base}/use-grant")).json()["data"]["is_steward"] is True

        short = await asker_client.post(
            f"{base}/use-requests",
            json={"purpose": "x"},
            headers=mutation_headers(asker["csrf_token"]),
        )
        assert short.status_code == 422
        asked = await asker_client.post(
            f"{base}/use-requests",
            json={"purpose": "Check the school effect"},
            headers=mutation_headers(asker["csrf_token"]),
        )
        assert asked.status_code == 201, asked.text
        request = asked.json()["data"]
        assert (request["status"], request["can_decide"], request["can_cancel"]) == (
            "requested",
            False,
            True,
        )
        again = await asker_client.post(
            f"{base}/use-requests",
            json={"purpose": "Once more please"},
            headers=mutation_headers(asker["csrf_token"]),
        )
        assert code(again) == (409, "REQUEST_OPEN")

        # Only the steward decides: not the asker, not the manager, not a reviewer.
        url = f"{base}/use-requests/{request['id']}"
        for client, session in ((asker_client, asker), (manager_client, manager)):
            refused = await client.post(
                f"{url}/approve", headers=mutation_headers(session["csrf_token"])
            )
            assert refused.status_code == 403, refused.text
        assert code(
            await asker_client.post(f"{url}/approve", headers=mutation_headers(asker["csrf_token"]))
        ) == (403, "SELF_APPROVAL")
        assert code(
            await manager_client.post(
                f"{url}/approve", headers=mutation_headers(manager["csrf_token"])
            )
        ) == (403, "NOT_AN_APPROVER")
        assert len((await steward_client.get(f"{base}/use-requests")).json()["data"]) == 1
        assert (await reviewer_client.get(f"{base}/use-requests")).json()["data"] == []

        approved = await steward_client.post(
            f"{url}/approve",
            json={"note": "Fine for this analysis"},
            headers=mutation_headers(steward["csrf_token"]),
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["data"]["status"] == "approved"
        assert code(
            await steward_client.post(
                f"{url}/reject", headers=mutation_headers(steward["csrf_token"])
            )
        ) == (409, "ALREADY_DECIDED")
        mine = (await asker_client.get(f"{base}/use-grant")).json()["data"]
        assert mine["status"] == "approved"
        assert mine["request"]["decision_note"] == "Fine for this analysis"
        grants = (await manager_client.get(f"{base}/use-grants")).json()["data"]
        assert [g["user_id"] for g in grants] == [ids["asker@example.com"]]
        assert (
            await manager_client.get(
                f"{base}/use-grants", params={"user_id": ids["manager@example.com"]}
            )
        ).json()["data"] == []
        assert code(
            await asker_client.post(
                f"{base}/use-requests",
                json={"purpose": "More data please"},
                headers=mutation_headers(asker["csrf_token"]),
            )
        ) == (409, "ALREADY_GRANTED")

        # The steward asks for their own dataset: a Project Manager answers, never the steward.
        own = (
            await steward_client.post(
                f"{base}/use-requests",
                json={"purpose": "Re-run my own model"},
                headers=mutation_headers(steward["csrf_token"]),
            )
        ).json()["data"]
        own_url = f"{base}/use-requests/{own['id']}"
        assert (await steward_client.get(f"{base}/use-grant")).json()["data"][
            "status"
        ] == "requested"
        assert code(
            await steward_client.post(
                f"{own_url}/approve", headers=mutation_headers(steward["csrf_token"])
            )
        ) == (403, "SELF_APPROVAL")
        pending = (await manager_client.get(f"{base}/use-requests")).json()["data"]
        assert [r["can_decide"] for r in pending if r["id"] == own["id"]] == [True]
        rejected = await manager_client.post(
            f"{own_url}/reject",
            json={"note": "Ask again with a plan"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert rejected.status_code == 200, rejected.text
        assert rejected.json()["data"]["status"] == "rejected"
        assert (await steward_client.get(f"{base}/use-grant")).json()["data"][
            "status"
        ] == "rejected"

        # A request can be withdrawn by its author while it is open.
        reviewer_ask = (
            await reviewer_client.post(
                f"{base}/use-requests",
                json={"purpose": "Read the numbers"},
                headers=mutation_headers(reviewer["csrf_token"]),
            )
        ).json()["data"]
        withdrawn = await reviewer_client.post(
            f"{base}/use-requests/{reviewer_ask['id']}/cancel",
            headers=mutation_headers(reviewer["csrf_token"]),
        )
        assert withdrawn.json()["data"]["status"] == "cancelled"
        assert (await reviewer_client.get(f"{base}/use-grant")).json()["data"]["status"] == "none"
