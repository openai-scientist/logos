"""Capture paper_answers.answer without persisting a chat step; may call a paid model."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

from sqlalchemy import text

from management.explore import paper_answers
from management.main import app
from management.papers import client


async def run(request):
    rows = []
    original = client.client_for
    candidates = []

    class CaptureClient:
        def __init__(self, inner):
            self.inner = inner

        async def __aenter__(self):
            await self.inner.__aenter__()
            return self

        async def __aexit__(self, *args):
            return await self.inner.__aexit__(*args)

        async def post(self, url, **kwargs):
            response = await self.inner.post(url, **kwargs)
            if url == "/retrieve" and response.is_success:
                candidates.extend(response.json().get("items", []))
            return response

    client.client_for = lambda state: CaptureClient(original(state))
    try:
        async with app.state.session_factory() as db:
            await db.execute(text("SET TRANSACTION READ ONLY"))
            for case in request["cases"]:
                candidates.clear()
                start = time.monotonic()
                try:
                    parent = case.get("parent")
                    if parent:
                        parent = SimpleNamespace(
                            kind="paper_answer",
                            question=parent["question"],
                            paper_answer=parent["paper_answer"],
                        )
                    result = await paper_answers.answer(
                        app.state,
                        db,
                        UUID(request["project_id"]),
                        [UUID(value) for value in case["file_ids"]],
                        case["question"],
                        parent=parent,
                    )
                    selected_ids = [
                        row["chunk_id"] for row in result["snapshot"]["retrieved_chunk_ids"]
                    ]
                    by_id = {chunk["chunk_id"]: chunk for chunk in candidates}
                    rows.append(
                        {
                            "id": case["id"],
                            "result": result,
                            "candidates": list(candidates),
                            "chunks": [by_id[key] for key in selected_ids if key in by_id],
                            "missing_selected_ids": [
                                key for key in selected_ids if key not in by_id
                            ],
                            "error": None,
                            "seconds": round(time.monotonic() - start, 3),
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "id": case["id"],
                            "error": getattr(exc, "code", type(exc).__name__),
                            "reason": getattr(exc, "reason", None),
                            "seconds": round(time.monotonic() - start, 3),
                        }
                    )
            await db.rollback()
    finally:
        client.client_for = original
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="Private output; contains answers and excerpts")
    args = parser.parse_args()
    request = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(
        json.dumps(asyncio.run(run(request)), ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
