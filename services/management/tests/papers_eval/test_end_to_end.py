import asyncio
import importlib.util
from pathlib import Path


def test_read_only_capture_tracks_selected_chunks_and_prior_answer(monkeypatch):
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("ALLOW_LOCAL_STORAGE", "true")
    spec = importlib.util.spec_from_file_location(
        "papers_eval_e2e", Path(__file__).with_name("end_to_end.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events = []
    chunk = {"chunk_id": "chunk-1", "content": "source text"}

    class Db:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def execute(self, statement):
            events.append(str(statement))

        async def rollback(self):
            events.append("rollback")

    class Response:
        is_success = True

        def json(self):
            return {"items": [chunk]}

    class Http:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, **kwargs):
            return Response()

    async def answer(state, db, project, ids, question, parent=None):
        assert parent.question == "previous question"
        async with module.client.client_for(state) as http:
            await http.post("/retrieve")
        return {"answer": "answer", "snapshot": {"retrieved_chunk_ids": [{"chunk_id": "chunk-1"}]}}

    monkeypatch.setattr(module.app.state, "session_factory", Db)
    monkeypatch.setattr(module.client, "client_for", lambda state: Http())
    monkeypatch.setattr(module.paper_answers, "answer", answer)
    request = {
        "project_id": "00000000-0000-0000-0000-000000000001",
        "cases": [
            {
                "id": "one",
                "file_ids": ["00000000-0000-0000-0000-000000000002"],
                "question": "follow up",
                "parent": {"question": "previous question", "paper_answer": {}},
            }
        ],
    }
    captured = asyncio.run(module.run(request))
    assert events == ["SET TRANSACTION READ ONLY", "rollback"]
    assert captured[0]["chunks"] == [chunk]
    assert captured[0]["missing_selected_ids"] == []
    assert captured[0]["error"] is None
