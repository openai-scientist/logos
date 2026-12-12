"""Read-only retrieval capture; run inside a configured management environment."""

import argparse
import asyncio
import json
import time
from pathlib import Path
from uuid import UUID

from management.main import app
from management.papers import client


async def run(request, strategy):
    # This calls only the retrieval service and never creates a chat turn.
    async with client.client_for(app.state) as http:
        rows = []
        for case in request["cases"]:
            start = time.monotonic()
            try:
                if strategy == "baseline":
                    response = await http.post(
                        "/retrieve",
                        json={
                            "project_id": request["project_id"],
                            "file_ids": case["file_ids"],
                            "question": case["question"],
                            "top_k": 6,
                        },
                    )
                    response.raise_for_status()
                    chunks = response.json()["items"]
                    top_k = 6
                else:
                    from management.explore import paper_comparison

                    ids = [UUID(value) for value in case["file_ids"]]
                    chunks, top_k = await paper_comparison.retrieve(
                        http,
                        UUID(request["project_id"]),
                        ids,
                        case["question"],
                        paper_comparison.is_comparison(case["question"], ids),
                    )
                rows.append(
                    {
                        "id": case["id"],
                        "chunks": chunks,
                        "top_k": top_k,
                        "seconds": round(time.monotonic() - start, 3),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "id": case["id"],
                        "error": type(exc).__name__,
                        "seconds": round(time.monotonic() - start, 3),
                    }
                )
        return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="Private JSON: project_id and cases with id, file_ids, question"
    )
    parser.add_argument("output", type=Path, help="Private output path; contains paper excerpts")
    parser.add_argument("--strategy", choices=("baseline", "candidate"), required=True)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.write_text(
        json.dumps(asyncio.run(run(data, args.strategy)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
