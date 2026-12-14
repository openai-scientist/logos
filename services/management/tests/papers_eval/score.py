"""Score explicitly adjudicated Explore Papers benchmark observations, offline.

Input is JSON with `cases`, each containing a `group`, `language`, `kind`,
`gold` and `observation`. Unknown judgments are null and never count as passes.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


def norm(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def supports(chunk, alternative):
    return (
        chunk.get("sha256") == alternative["sha256"]
        and chunk.get("page") == alternative["page"]
        and norm(alternative["text"]) in norm(chunk.get("content", ""))
    )


def tally(cases, limit=None, token_budget=None):
    totals = defaultdict(lambda: [0, 0])

    def add(name, passed):
        if passed is not None:
            totals[name][0] += int(passed)
            totals[name][1] += 1

    for case in cases:
        gold, obs = case["gold"], case["observation"]
        chunks = obs.get("chunks", [])
        if limit is not None:
            chunks = chunks[:limit]
        if token_budget is not None:
            selected, used = [], 0
            for chunk in chunks:
                if not isinstance(chunk.get("token_count"), int):
                    raise ValueError("token_budget requires measured token_count for every chunk")
                used += chunk["token_count"]
                if used > token_budget:
                    break
                selected.append(chunk)
            chunks = selected
        for criterion in gold.get("criteria", []):
            add("recall", any(supports(c, a) for c in chunks for a in criterion["alternatives"]))
        for source in gold.get("comparison_sources", []):
            add(
                "source_coverage",
                any(supports(c, a) for c in chunks for a in source["alternatives"]),
            )
        # These are reviewer judgments, not lexical or model-based proxies.
        for chunk in chunks:
            add("evidence_precision", chunk.get("useful"))
        for claim in obs.get("claims", []):
            add("faithfulness", claim.get("supported"))
            if claim.get("needs_citation"):
                add("citation_completeness", claim.get("citation_complete"))
            for link in claim.get("links", []):
                add("citation_correctness", link.get("supports_claim"))
        if gold.get("requires_refusal") is True and "error" in obs and obs["error"] is None:
            add("correct_refusal", obs.get("correct_refusal"))
        for criterion in obs.get("completion", []):
            add("completion", criterion.get("satisfied"))
        if gold.get("answerable") is True and "error" in obs and obs["error"] is None:
            add("answerable_omission", obs.get("omitted_answerable"))
        if "error" in obs:
            add("timeout", obs["error"] == "timeout")
        for event in obs.get("source_access_checks", []):
            add("wrong_source_or_unauthorized", event.get("violation"))
    return {
        name: {"numerator": n, "denominator": d, "rate": n / d if d else None}
        for name, (n, d) in sorted(totals.items())
    }


def report(data, token_budget=None):
    cases = data["cases"]
    groups = {"overall": cases}
    for field in ("language", "kind", "group"):
        for value in sorted({case[field] for case in cases}):
            groups[f"{field}:{value}"] = [case for case in cases if case[field] == value]
    result = {}
    for name, rows in groups.items():
        result[name] = {
            "cases": len(rows),
            "recall_at_6": tally(rows, limit=6).get("recall"),
            "metrics": tally(rows),
        }
        if token_budget is not None:
            result[name]["recall_at_token_budget"] = tally(rows, token_budget=token_budget).get(
                "recall"
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--token-budget", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            report(json.loads(args.input.read_text(encoding="utf-8")), args.token_budget),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
