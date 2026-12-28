from management.audit.service import record_audit
from tests.helpers.harness import Harness
from tests.helpers.monitoring import login_admin


async def test_audit_list_keeps_its_shape_and_hands_out_no_secret(harness: Harness) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        async with harness.factory() as db:
            record_audit(
                db,
                actor_user_id=None,
                action="shape.check",
                resource_type="test",
                resource_id="1",
                details={
                    "token": "dropped",
                    "nested": {"a": 1},
                    "note": "key sk-ant-" + "a1B2" * 8,
                },
            )
            await db.commit()

        response = await client.get("/api/v1/audit", params={"action": "shape.check"})

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["meta"]) == {"request_id", "pagination"}
    [item] = body["data"]
    assert set(item) == {
        "id",
        "actor_user_id",
        "actor_display_name",
        "action",
        "resource_type",
        "resource_id",
        "project_id",
        "request_id",
        "details",
        "created_at",
    }
    assert item["details"] == {"nested": {"a": 1}, "note": "key •••"}


async def test_audit_list_leaves_out_the_actions_named(harness: Harness) -> None:
    async with harness.client() as client:
        await login_admin(harness, client)
        async with harness.factory() as db:
            for action in ("study_record.appended", "data.delivered", "dataset.created"):
                record_audit(
                    db, actor_user_id=None, action=action, resource_type="test", resource_id="1"
                )
            await db.commit()

        response = await client.get(
            "/api/v1/audit",
            params={
                "resource_type": "test",
                "exclude_action": ["study_record.appended", "data.delivered"],
            },
        )

    assert [item["action"] for item in response.json()["data"]] == ["dataset.created"]
    assert response.json()["meta"]["pagination"]["total"] == 1
