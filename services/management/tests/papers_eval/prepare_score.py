"""Join capture to gold; leave semantic and citation judgments unscored."""

import argparse
import json
from pathlib import Path


def prepare(corpus, captures):
    by_id = {item["id"]: item for item in captures}
    if len(by_id) != len(captures):
        raise ValueError("duplicate capture id")
    corpus_ids = {case["id"] for case in corpus["cases"]}
    rows = []
    for case in corpus["cases"]:
        if case["id"] not in by_id:
            continue
        capture = by_id[case["id"]]
        result = capture.get("result", {})
        rows.append(
            {
                **{key: case[key] for key in ("id", "group", "language", "kind", "gold")},
                "observation": {
                    "chunks": capture.get("chunks", []),
                    "error": (
                        "timeout"
                        if capture.get("reason") == "request_timeout"
                        or capture["error"] in {"TimeoutError", "ReadTimeout", "ConnectTimeout"}
                        else capture["error"]
                    ),
                    "error_code": capture["error"],
                    "error_reason": capture.get("reason"),
                    "answer": result.get("answer"),
                    "citations": result.get("citations", []),
                    "claims": [],
                    "completion": [],
                    "source_access_checks": [],
                    "seconds": capture.get("seconds"),
                },
            }
        )
    return {
        "cases": rows,
        "missing_case_ids": sorted(corpus_ids - by_id.keys()),
        "unmatched_capture_ids": sorted(by_id.keys() - corpus_ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = prepare(
        json.loads(args.corpus.read_text(encoding="utf-8")),
        json.loads(args.capture.read_text(encoding="utf-8")),
    )
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
