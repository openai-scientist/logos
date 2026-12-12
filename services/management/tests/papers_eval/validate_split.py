"""Validate a public case manifest without opening held-out answer keys."""

import argparse
import json
from pathlib import Path


def errors(cases):
    problems = []
    ids, groups, families = set(), {}, {}
    counts = {"development": 0, "blind": 0}
    for case in cases:
        case_id = case["id"]
        split = case["split"]
        if case_id in ids:
            problems.append(f"duplicate case id: {case_id}")
        ids.add(case_id)
        if split not in counts:
            problems.append(f"invalid split: {case_id}")
            continue
        counts[split] += 1
        for field, seen in (("group", groups), ("family", families)):
            key = case[field]
            if key in seen and seen[key] != split:
                problems.append(f"{field} crosses splits: {key}")
            seen[key] = split
    if counts != {"development": 60, "blind": 40}:
        problems.append(f"expected 60 development and 40 blind cases, got {counts}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    problems = errors(json.loads(args.manifest.read_text(encoding="utf-8"))["cases"])
    print("\n".join(problems) if problems else "Split is structurally valid")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
