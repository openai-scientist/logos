"""Build the bench cases from real, recent papers: ``python -m logos_eval.build --n 15``.

The pool comes from OpenAlex; the pick is sorted and seeded, so the same data gives the same
cases. The case files are committed: a re-run keeps them unless ``--force``.
"""

from __future__ import annotations

import argparse
import random
import re
from datetime import date
from pathlib import Path
from typing import Any

from logos_hypothesis.literature.providers.openalex import reconstruct_abstract

from logos_eval.cases import Case, build_case, short_id, split_sentences, work_date
from logos_eval.openalex import OpenAlex, OpenAlexError

CASES_DIR = Path(__file__).resolve().parents[2] / "cases"
MIN_REFERENCES = 15
POOL = 200
#: OpenAlex subfields (Scopus ASJC codes): Artificial Intelligence, Computer Vision and Pattern
#: Recognition; Software.
SUBFIELDS = {"ml": "1702|1707", "se": "1712"}
#: The abstract must also say what the area is about, so a subfield label alone does not decide.
AREA_WORDS = {
    "ml": re.compile(r"\b(learn\w*|neural|transformer\w*|language models?|deep|training)\b", re.I),
    "se": re.compile(
        r"\b(software|code|program\w*|developers?|bugs?|repositor\w+|testing|vulnerabilit\w+)\b",
        re.I,
    ),
}
_SELECT = (
    "id,doi,title,publication_date,type,abstract_inverted_index,referenced_works,primary_topic"
)


def fetch_pool(api: OpenAlex, area: str, after: date, seed: int) -> list[dict[str, Any]]:
    """A seeded sample of recent works of one area (OpenAlex ``sample`` + ``seed``)."""
    filters = [
        f"primary_topic.subfield.id:{SUBFIELDS[area]}",
        f"from_publication_date:{after.isoformat()}",
        "type:article|preprint",
        "has_abstract:true",
        f"referenced_works_count:>{MIN_REFERENCES - 1}",
    ]
    return api.works(
        {
            "filter": ",".join(filters),
            "sample": str(POOL),
            "seed": str(seed),
            "per_page": str(POOL),
            "select": _SELECT,
        }
    )


def eligible(work: dict[str, Any], area: str, after: date) -> bool:
    """A work that can make a case of this area."""
    published = work_date(work)
    if published is None or published <= after or not str(work.get("title") or "").strip():
        return False
    if len(work.get("referenced_works") or []) < MIN_REFERENCES:
        return False
    abstract = " ".join(split_sentences(reconstruct_abstract(work.get("abstract_inverted_index"))))
    return len(split_sentences(abstract)) >= 2 and bool(AREA_WORDS[area].search(abstract))


def pick(works: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """``count`` works, chosen by a seeded shuffle of the id-sorted list."""
    ordered = sorted(works, key=lambda w: short_id(str(w["id"])))
    random.Random(seed).shuffle(ordered)
    return sorted(ordered[:count], key=lambda w: short_id(str(w["id"])))


def split_counts(n: int) -> dict[str, int]:
    """A balanced mix: ML gets the extra case when ``n`` is odd."""
    return {"ml": n - n // 2, "se": n // 2}


def build_cases(api: OpenAlex, n: int, after: date, seed: int) -> list[Case]:
    cases: list[Case] = []
    for area, count in split_counts(n).items():
        pool = [w for w in fetch_pool(api, area, after, seed) if eligible(w, area, after)]
        if len(pool) < count:
            raise OpenAlexError(f"only {len(pool)} eligible {area} works for {count} cases")
        for work in pick(pool, count, seed):
            ref_ids = [short_id(r) for r in work["referenced_works"]]
            cases.append(build_case(work, api.works_by_ids(ref_ids), area))
    return cases


def write_cases(cases: list[Case], directory: Path, *, force: bool) -> list[Path]:
    """Write one JSON file per case; an existing file stays unless ``force``."""
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for case in cases:
        path = directory / f"{case.id}.json"
        if path.exists() and not force:
            continue
        path.write_text(case.model_dump_json(indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=15, help="cases to build (ML and SE balanced)")
    parser.add_argument("--after", type=date.fromisoformat, required=True, help="YYYY-MM-DD")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=CASES_DIR)
    parser.add_argument("--email", default="", help="contact address for the OpenAlex polite pool")
    parser.add_argument("--force", action="store_true", help="overwrite existing case files")
    args = parser.parse_args(argv)
    try:
        cases = build_cases(OpenAlex(email=args.email), args.n, args.after, args.seed)
    except OpenAlexError as exc:
        raise SystemExit(f"error: {exc}") from exc
    written = write_cases(cases, args.out, force=args.force)
    mix = {a: sum(c.area == a for c in cases) for a in SUBFIELDS}
    print(f"{len(cases)} cases {mix}, {len(written)} files written to {args.out}")


if __name__ == "__main__":
    main()
