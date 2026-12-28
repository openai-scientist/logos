import httpx
import pytest

from management.core.errors import APIError
from management.explore import paper_comparison as retrieval


def chunk(file, name, text, heading="Methods"):
    return {"file_id": file, "chunk_id": name, "content": text, "headings": [heading]}


@pytest.mark.asyncio
async def test_per_paper_coverage_and_targeted_retry():
    calls = []

    def respond(request):
        import json

        body = json.loads(request.content)
        file = body["file_ids"][0]
        calls.append(body)
        found = [chunk(file, file + "-method", "The architecture uses attention.")]
        if len([c for c in calls if c["file_ids"] == [file]]) > 1:
            found.append(
                chunk(file, file + "-result", "The experiment results improve accuracy.", "Results")
            )
        return httpx.Response(200, json={"items": found})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, budget = await retrieval.retrieve(
            client, "project", ["a", "b"], "Compare architecture and results", True
        )
    assert budget == 16 and len(calls) == 4
    assert all(
        any(c["file_id"] == file and "results" in c["content"] for c in items)
        for file in ("a", "b")
    )


@pytest.mark.asyncio
async def test_rejects_cross_file_and_excess_sources():
    def respond(request):
        return httpx.Response(200, json={"items": [chunk("other", "1", "text")]})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        with pytest.raises(APIError, match="index changed"):
            await retrieval.retrieve(client, "project", ["a"], "question", False)
        with pytest.raises(APIError, match="at most 24"):
            await retrieval.retrieve(
                client, "project", list(map(str, range(25))), "question", False
            )


@pytest.mark.asyncio
async def test_fair_budget_never_silently_discards_papers():
    import json

    def respond(request):
        file = json.loads(request.content)["file_ids"][0]
        return httpx.Response(
            200, json={"items": [chunk(file, file, "An abstract about this work.")]}
        )

    files = [str(i) for i in range(24)]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond), base_url="http://papers"
    ) as client:
        items, budget = await retrieval.retrieve(client, "p", files, "Give an overview", False)
    assert budget == 24
    assert {c["file_id"] for c in items} == set(files)
