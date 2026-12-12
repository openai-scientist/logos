"""Capture candidate retrieval with hash-matched profiles in a read-only transaction.

INPUT contains project_id and cases with id, file_ids and question. Both input and output
are private; the caller is responsible for project authorization and valid prior context.
"""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from uuid import UUID

from sqlalchemy import text

from management.explore import paper_comparison
from management.explore.paper_answers import sources
from management.main import app
from management.papers.client import client_for
from management.papers.models import PaperProfile


async def capture(request):
    project = UUID(request["project_id"])
    rows = []
    async with app.state.session_factory() as db:
        await db.execute(text("SET TRANSACTION READ ONLY"))
        async with client_for(app.state) as http:
            for case in request["cases"]:
                started = time.monotonic()
                try:
                    ids = [UUID(value) for value in case["file_ids"]]
                    chosen = await sources(db, project, ids)
                    profiles = {}
                    snapshot = {}
                    for index, file in chosen:
                        snapshot[str(file.id)] = (index.sha256, index.pipeline_version)
                        profile = await db.get(PaperProfile, file.id)
                        if (
                            profile
                            and profile.sha256 == index.sha256
                            and isinstance(profile.profile, dict)
                        ):
                            profiles[str(file.id)] = profile.profile
                    chunks, top_k = await paper_comparison.retrieve(
                        http,
                        project,
                        ids,
                        case["question"],
                        paper_comparison.is_comparison(case["question"], ids),
                        context=case.get("context", ""),
                        profiles=profiles,
                    )
                    if any(
                        snapshot.get(str(c.get("file_id")))
                        != (c.get("sha256"), c.get("pipeline_version"))
                        for c in chunks
                    ):
                        raise ValueError("index changed")
                    rows.append(
                        {
                            "id": case["id"],
                            "chunks": chunks,
                            "top_k": top_k,
                            "profile_count": len(profiles),
                            "seconds": round(time.monotonic() - started, 3),
                        }
                    )
                except Exception as exc:
                    rows.append(
                        {
                            "id": case["id"],
                            "error": type(exc).__name__,
                            "seconds": round(time.monotonic() - started, 3),
                        }
                    )
        await db.rollback()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    result = {
        "selector_sha256": hashlib.sha256(Path(paper_comparison.__file__).read_bytes()).hexdigest(),
        "cases": asyncio.run(capture(payload)),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
