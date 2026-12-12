"""The literature measures of S2, beside the frozen key: fabricated citations, and the packet an
expert labels for question-family agreement (Cohen's kappa) and precision@10.

A citation is fabricated when its DOI resolves at neither Crossref nor DataCite, or resolves
to a work whose title shares too few words with the title the handoff gives. A card without a
DOI cannot be checked and is counted apart, never as real. The registries' answers are cached
on disk, so a rerun of the report makes no request for a DOI it has seen.
"""

from __future__ import annotations

import csv
import json
import re
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

Doc = dict[str, Any]
#: share of the handoff title's words a resolved title must hold for the citation to be the same
TITLE_OVERLAP = 0.5
#: how many cards precision@k reads, in the order the handoff lists them
TOP_K = 10
LABELS = "labels.csv"
_WORD = re.compile(r"[\w]+", re.U)


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


def same_title(given: str, found: str) -> bool:
    mine = _words(given)
    return bool(mine) and len(mine & _words(found)) / len(mine) >= TITLE_OVERLAP


def _get(url: str, tries: int = 5) -> httpx.Response:
    """One registry answer; a busy registry (429, 5xx) is asked again after a growing wait."""
    for attempt in range(tries):
        res = httpx.get(url, timeout=20, headers={"User-Agent": "logos-bench/1.0"})
        if res.status_code != 429 and res.status_code < 500:
            return res
        time.sleep(float(res.headers.get("retry-after") or 2**attempt))
    return res


def _crossref(doi: str) -> str | None:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    res = _get(url)
    if res.status_code == 404:
        return None
    res.raise_for_status()
    return " ".join(res.json()["message"].get("title") or [])


def _datacite(doi: str) -> str | None:
    """DataCite registers the DOIs Crossref does not: arXiv, Zenodo, university repositories."""
    url = "https://api.datacite.org/dois/" + urllib.parse.quote(doi, safe="/")
    res = _get(url)
    if res.status_code == 404:
        return None
    res.raise_for_status()
    titles = res.json()["data"]["attributes"].get("titles") or []
    return " ".join(t.get("title", "") for t in titles[:1])


def crossref_title(doi: str, cache: Path) -> str | None:
    """The title the DOI registries (Crossref, then DataCite) hold for ``doi``, '' when the record
    has none, None when neither knows the DOI."""
    store = json.loads(cache.read_text("utf-8")) if cache.exists() else {}
    key = doi.strip().lower()
    if store.get(key) is None:  # an unknown DOI is asked again: DataCite was added later
        found = _crossref(key)
        store[key] = found if found is not None else _datacite(key)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(store, ensure_ascii=False, indent=1), "utf-8")
    return store[key]


def cards(doc: Doc | None) -> list[Doc]:
    return list(((doc or {}).get("evidence") or {}).get("cards") or [])


def citations(doc: Doc | None, lookup: Callable[[str], str | None]) -> Doc:
    """Counts of the handoff's cited cards: checked real, fabricated (with ids), without a DOI."""
    real, fake, no_doi = 0, [], 0
    for card in cards(doc):
        if not card.get("doi"):
            no_doi += 1
            continue
        found = lookup(card["doi"])
        if found is None or (found and not same_title(card.get("title", ""), found)):
            fake.append(card["id"])
        else:
            real += 1
    return {"real": real, "fabricated": fake, "no_doi": no_doi}


def family(doc: Doc | None) -> str:
    """The question family the system chose, else that of the first question it considered (a
    stopped stage), else 'none'."""
    if not doc:
        return "none"
    first = next((c.get("family") for c in doc.get("considered") or []
                  if c.get("kind") == "question" and c.get("family")), None)  # fmt: skip
    return ((doc.get("question") or {}).get("family")) or first or "none"


def write_packet(rows: list[Doc], cases: dict[str, Doc], out: Path) -> Path:
    """The expert's sheet: one line per case for the family, one per top card for relevance.

    The expert fills ``expert_family`` and ``relevant`` (1 or 0) without seeing which system wrote
    a line beyond its case: the system column is left out on purpose.
    """
    path = out / LABELS
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "topic", "kind", "item", "title", "doi", "system_answer",
                    "expert_family", "relevant"])  # fmt: skip
        for r in rows:
            case, doc = r["case"], r["handoff"]
            w.writerow([case, cases[case]["topic"], "family", "", "", "", family(doc), "", ""])
            for c in cards(doc)[:TOP_K]:
                w.writerow([case, "", "card", c["id"], c.get("title", ""), c.get("doi") or "",
                            "", "", ""])  # fmt: skip
    return path


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    """Cohen's kappa of two raters over the same items; None with no items."""
    if not pairs:
        return None
    n = len(pairs)
    seen = sorted({x for p in pairs for x in p})
    agree = sum(a == b for a, b in pairs) / n
    chance = sum(
        (sum(a == k for a, _ in pairs) / n) * (sum(b == k for _, b in pairs) / n) for k in seen
    )
    return 1.0 if chance == 1 else (agree - chance) / (1 - chance)


def from_labels(path: Path) -> Doc | None:
    """Kappa on the family and precision@10 over the cases an expert labelled, or None."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        lines = list(csv.DictReader(f))
    pairs = [(x["system_answer"], x["expert_family"].strip()) for x in lines
             if x["kind"] == "family" and x["expert_family"].strip()]  # fmt: skip
    marked = [x for x in lines if x["kind"] == "card" and x["relevant"].strip() in ("0", "1")]
    by_case: dict[str, list[int]] = {}
    for x in marked:
        by_case.setdefault(x["case"], []).append(int(x["relevant"]))
    precision = {c: sum(v) / TOP_K for c, v in by_case.items()}
    return {
        "kappa": kappa(pairs),
        "family_labelled": len(pairs),
        "precision_at_10": sum(precision.values()) / len(precision) if precision else None,
        "precision_cases": len(precision),
    }
