"""Explicit selection of accepted Data to Question handoffs."""

from datetime import UTC, datetime
from uuid import UUID, uuid4

from management.workspace import intake, links, objects, products
from management.workspace.models import Workspace, WorkspaceInput
from management.workspace.record import append_record
from management.workspace.run_scope import requested_run
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import study, workspace


async def _upload(client, s, name: str, data: bytes, kind: str) -> dict:
    made = await client.post(
        f"/api/v1/projects/{s.project['id']}/files",
        files={"file": (name, data, kind)},
        headers=s.headers,
    )
    assert made.status_code == 201, made.text
    return made.json()["data"]


async def test_question_run_selects_accepted_link(harness: Harness, monkeypatch):
    async def committed(*args):
        return "committed"

    async def publication(*args):
        return object()

    async def available(*args):
        return None

    monkeypatch.setattr(objects, "status_of", committed)
    monkeypatch.setattr(links, "approved_record", publication)
    monkeypatch.setattr(products, "verified", lambda row: {})
    monkeypatch.setattr(intake, "unavailable_publication", available)
    async with harness.client() as client:
        s = await study(harness, client)
        source = await workspace(client, s, kind="data")
        target = await workspace(client, s, kind="question")
        source_id, target_id = UUID(source["id"]), UUID(target["id"])
        ids = []
        for name in ("first", "second"):
            doc = await _upload(client, s, f"{name}.txt", name.encode(), "text/plain")
            link_id, pin_id, run_id = str(uuid4()), uuid4(), str(uuid4())
            item = {"kind": "data.handoff", "object_id": name, "version": 1}
            binding = {
                **item,
                "workspace_id": str(source_id),
                "run_id": run_id,
                "input_id": str(pin_id),
                "product_sha256": name,
                "dataset_version_id": str(uuid4()),
                "dataset_sha256": name,
            }
            selection = {
                "mode": "dsw",
                "objective": name,
                "public_sources": "selected_only",
                "documents": [
                    {"file_id": doc["id"], "sha256": doc["sha256"], "name": f"{name}.txt"}
                ],
            }
            data = {
                "source": {
                    "workspace_id": str(source_id),
                    "kind": "data",
                    "run_id": run_id,
                    "run_number": 1,
                },
                "target": {"workspace_id": str(target_id)},
                "items": [{**item, "preview": {}}],
                "question_intake": selection,
                "decision": {
                    "approved_items": [item],
                    "conditions": [name],
                    "by": "manager",
                    "on_version": 1,
                },
                "response": {"pins": [str(pin_id)], "question_data": binding},
            }
            async with harness.factory() as db:
                db.add(
                    WorkspaceInput(
                        id=pin_id,
                        workspace_id=target_id,
                        object_id=name,
                        version=1,
                        source_workspace_id=source_id,
                    )
                )
                await append_record(
                    db,
                    source_id,
                    kind="link.accepted",
                    object_id=link_id,
                    object_kind=links.LINK,
                    version=2,
                    status="accepted",
                    payload={"data": data},
                    actor_kind="user",
                    actor_user_id=None,
                )
                await db.commit()
            ids.append((link_id, selection, binding, pin_id))
        url = f"{s.base}/{target['id']}/runs"
        opened = []
        for link_id, selection, binding, _ in ids:
            response = await client.post(
                url,
                json={"title": selection["objective"], "question_link_id": link_id},
                headers=s.headers,
            )
            assert response.status_code == 201, response.text
            run = response.json()["data"]
            assert run["question_intake"] == selection
            assert run["question_data"] == binding
            assert run["lineage"]["link"]["id"] == link_id
            assert run["conditions"] == [selection["objective"]]
            opened.append(run)
        for run, (_, selection, binding, _) in zip(opened, ids, strict=True):
            token = requested_run.set((target_id, run["id"]))
            try:
                async with harness.factory() as db:
                    held = await db.get(Workspace, target_id)
                    assert (await intake.inputs(db, held))[0].object_id == binding["object_id"]
                    files = [item async for item in intake.files_for_run(db, held)]
                    assert [item[0]["name"] for item in files] == [
                        selection["documents"][0]["name"]
                    ]
            finally:
                requested_run.reset(token)
        other = await workspace(client, s, kind="question", name="Other")
        foreign_url = f"{s.base}/{other['id']}/runs"
        foreign = await client.post(
            foreign_url,
            json={"title": "foreign", "question_link_id": ids[0][0]},
            headers=s.headers,
        )
        assert foreign.status_code == 409 and "HANDOFF_UNAVAILABLE" in foreign.text
        assert (await client.get(foreign_url)).json()["data"] == []
        async with harness.factory() as db:
            pin = await db.get(WorkspaceInput, ids[0][3])
            pin.unpinned_at = datetime.now(UTC)
            await db.commit()
        stale = await client.post(
            url, json={"title": "stale", "question_link_id": ids[0][0]}, headers=s.headers
        )
        assert stale.status_code == 409 and "HANDOFF_UNAVAILABLE" in stale.text
        missing = await client.post(
            url, json={"title": "missing", "question_link_id": "missing"}, headers=s.headers
        )
        assert missing.status_code == 404
        assert len((await client.get(url)).json()["data"]) == 2


async def test_real_accepted_question_handoff_requires_explicit_start(harness: Harness):
    from tests.integration.workspace.test_workspace_runs import _published_run

    async with harness.client() as client:
        s, data, question, source_run = await _published_run(harness, client)
        project = s.base[: -len("/workspaces")]
        doc = await _upload(client, s, "source.txt", b"Reference", "text/plain")
        created = await client.post(
            f"{project}/links",
            headers=s.headers,
            json={
                "source_workspace_id": data["id"],
                "target_workspace_id": question["id"],
                "run_id": source_run["id"],
                "message": "Use source",
                "question_intake": {
                    "mode": "dsw",
                    "objective": "Question",
                    "documents": [{"file_id": doc["id"]}],
                },
            },
        )
        assert created.status_code == 201, created.text
        link = created.json()["data"]
        base = f"{project}/links/{link['id']}"
        approved = await client.post(
            f"{base}/decision",
            headers=s.headers,
            json={"version": link["version"], "decision": "approve", "conditions": ["Limit use"]},
        )
        assert approved.status_code == 200, approved.text
        accepted = await client.post(f"{base}/response", headers=s.headers, json={"accept": True})
        assert accepted.status_code == 200, accepted.text
        url = f"{s.base}/{question['id']}/runs"
        assert (await client.get(url)).json()["data"] == []
        started = await client.post(
            url, headers=s.headers, json={"title": "Question", "question_link_id": link["id"]}
        )
        assert started.status_code == 201, started.text
        run = started.json()["data"]
        assert run["question_data"] == accepted.json()["data"]["response"]["question_data"]
        assert run["question_intake"] == link["question_intake"]
        assert run["conditions"] == ["Limit use"]
        assert run["lineage"]["link"]["source_run_id"] == source_run["id"]
