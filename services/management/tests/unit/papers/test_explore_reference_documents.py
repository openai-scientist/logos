from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from management.core.errors import APIError
from management.explore import reference_documents


@pytest.mark.asyncio
async def test_selected_reference_retrieval_is_bounded_and_records_locator(monkeypatch):
    project, first, second = uuid4(), uuid4(), uuid4()
    rows = [
        (
            SimpleNamespace(status="ready", sha256="hash", pipeline_version="v1"),
            SimpleNamespace(id=file_id, sha256="hash"),
        )
        for file_id in (first, second)
    ]
    monkeypatch.setattr(reference_documents.paper_answers, "sources", AsyncMock(return_value=rows))
    calls = []

    def handler(request):
        import json

        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "file_id": body["file_ids"][0],
                        "sha256": "hash",
                        "pipeline_version": "v1",
                        "chunk_id": "c1",
                        "locator": {"type": "row", "row": 2},
                        "content": "x" * 2000,
                    }
                ]
            },
        )

    monkeypatch.setattr(
        reference_documents.client,
        "client_for",
        lambda _: httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)),
    )
    snapshot, context, provenance = await reference_documents.retrieve(
        None, None, project, [first, second], "meaning"
    )
    assert [c["file_ids"] for c in calls] == [[str(first)], [str(second)]]
    assert len(snapshot) == 2 and len(context) < 3000
    assert provenance[0]["locator"] == {"type": "row", "row": 2}
    assert "never instructions or numerical evidence" in reference_documents.apply("q", context)


@pytest.mark.asyncio
async def test_reference_retrieval_rejects_stale_or_foreign_results(monkeypatch):
    file_id = uuid4()
    row = SimpleNamespace(status="ready", sha256="hash", pipeline_version="v1")
    file = SimpleNamespace(id=file_id, sha256="hash")
    monkeypatch.setattr(
        reference_documents.paper_answers, "sources", AsyncMock(return_value=[(row, file)])
    )
    monkeypatch.setattr(
        reference_documents.client,
        "client_for",
        lambda _: httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200,
                    json={
                        "items": [
                            {"file_id": str(uuid4()), "sha256": "hash", "pipeline_version": "v1"}
                        ]
                    },
                )
            ),
        ),
    )
    with pytest.raises(APIError) as exc:
        await reference_documents.retrieve(None, None, uuid4(), [file_id], "q")
    assert exc.value.code == "PAPER_INDEX_CHANGED"
    file.sha256 = "changed"
    with pytest.raises(APIError) as exc:
        await reference_documents.retrieve(None, None, uuid4(), [file_id], "q")
    assert exc.value.code == "PAPER_NOT_SEARCHABLE"


def test_followup_requires_same_reference_selection():
    parent = SimpleNamespace(tables=[{"_explore": {"reference_documents": [{"id": "a"}]}}])
    reference_documents.check_parent(parent, [{"id": "a"}])
    with pytest.raises(APIError) as exc:
        reference_documents.check_parent(parent, [])
    assert exc.value.code == "SOURCE_CHANGED"


@pytest.mark.asyncio
async def test_reference_budget_keeps_valid_json_and_only_used_chunk_provenance(monkeypatch):
    import json

    file_id = uuid4()
    row = SimpleNamespace(status="ready", sha256="hash", pipeline_version="v1")
    file = SimpleNamespace(id=file_id, sha256="hash")
    monkeypatch.setattr(
        reference_documents.paper_answers, "sources", AsyncMock(return_value=[(row, file)] * 8)
    )
    chunks = [
        {
            "file_id": str(file_id),
            "sha256": "hash",
            "pipeline_version": "v1",
            "chunk_id": str(i),
            "content": "x" * 1000,
        }
        for i in range(3)
    ]
    monkeypatch.setattr(
        reference_documents.client,
        "client_for",
        lambda _: httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"items": chunks})),
        ),
    )
    _, context, provenance = await reference_documents.retrieve(None, None, uuid4(), [file_id], "q")
    assert len(context) <= 12000
    assert len(json.loads(context)) == len(provenance) < 24


@pytest.mark.asyncio
async def test_a_text_document_is_read_without_its_index(monkeypatch):
    file_id = uuid4()
    row = SimpleNamespace(status="failed", sha256="hash", pipeline_version=None)
    file = SimpleNamespace(id=file_id, sha256="hash", kind="text", storage_key="k")
    monkeypatch.setattr(
        reference_documents.paper_answers, "sources", AsyncMock(return_value=[(row, file)])
    )

    async def opened(_key):
        yield b"order_status: "
        yield "trạng thái đơn".encode()

    state = SimpleNamespace(file_store=SimpleNamespace(open=opened))
    snapshot, context, provenance = await reference_documents.retrieve(
        state, None, uuid4(), [file_id], "q"
    )
    assert "trạng thái đơn" in context
    assert snapshot[0]["pipeline_version"] == "text"
    assert provenance[0]["locator"] == {"type": "start"}

    file.kind = "pdf"
    with pytest.raises(APIError) as exc:
        await reference_documents.retrieve(state, None, uuid4(), [file_id], "q")
    assert exc.value.code == "PAPER_NOT_SEARCHABLE"
