"""Exercise the retrieval selector on controlled fixture pages using a lexical fake service.

This is a component test, not an index, PDF, semantic, or end-to-end benchmark.
"""

import asyncio
import json
import re
from pathlib import Path

from score import report

from management.explore import paper_comparison

ROOT = Path(__file__).parent


class Response:
    def __init__(self, items):
        self.items = items

    def raise_for_status(self):
        pass

    def json(self):
        return {"items": self.items}


class LexicalFixtureService:
    def __init__(self, documents):
        self.documents = {document["sha256"]: document for document in documents}

    async def post(self, path, *, json):
        assert path == "/retrieve"
        query = set(re.findall(r"\w{3,}", json["question"].casefold()))
        items = []
        for file_id in json["file_ids"]:
            for page in self.documents[file_id]["pages"]:
                content = page["text"]
                words = set(re.findall(r"\w{3,}", content.casefold()))
                items.append(
                    {
                        "file_id": file_id,
                        "sha256": file_id,
                        "chunk_id": f"{file_id}:{page['page']}",
                        "page": page["page"],
                        "content": content,
                        "headings": [],
                        "score": len(query & words),
                    }
                )
        items.sort(key=lambda item: -item["score"])
        return Response(items[: json["top_k"]])


async def run():
    corpus = json.loads((ROOT / "fixture-development.json").read_text(encoding="utf-8"))
    service = LexicalFixtureService(corpus["documents"])
    scored = []
    for case in corpus["cases"]:
        ids = case["source_hashes"]
        chunks, _ = await paper_comparison.retrieve(
            service,
            "synthetic-project",
            ids,
            case["question"],
            paper_comparison.is_comparison(case["question"], ids),
            context=case.get("prior_context") or "",
        )
        scored.append({**case, "observation": {"chunks": chunks}})
    overall = report({"cases": scored})["overall"]
    return {
        "cases": overall["cases"],
        "recall_at_6": overall["recall_at_6"],
        "recall_all": overall["metrics"].get("recall"),
        "source_coverage_all": overall["metrics"].get("source_coverage"),
    }


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run()), indent=2))
