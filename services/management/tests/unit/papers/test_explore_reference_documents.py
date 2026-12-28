from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from management.core.errors import APIError
from management.explore import reference_documents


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
