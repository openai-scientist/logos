import json

from logos_contract import ConsultArtifact

from logos_oversight.workspace import Workspace
from tests.helpers import KEY, FakePlatform, ref


async def test_a_records_artifact_that_is_not_a_json_object_is_counted_as_unreadable():
    good = json.dumps({"schema": "evidence.records/v1", "engine_run_id": "e1", "records": []})
    blobs = {
        "ok": good.encode(),
        "text": b"not json at all",
        "list": b"[1, 2]",
        "binary": bytes([255, 254, 0]),
        "gone": b"{}",
    }
    refs = [
        ConsultArtifact.model_validate(
            ref(name, content, schema="evidence.records/v1", role="other")
        )
        for name, content in blobs.items()
    ]
    served = {k: v for k, v in blobs.items() if k != "gone"}
    ws = Workspace(refs, KEY, transport=FakePlatform(served).transport)
    found, unreadable = await ws.all_evidence_records()
    assert [d["engine_run_id"] for d in found] == ["e1"]
    assert unreadable == 4
    assert await ws.all_evidence_records() == (found, 4)  # a second call starts from zero
