"""The literature measures of the Question bench: fabricated citations, checked at Crossref and
DataCite, and the sample of 30 citations a reviewer reads for a citation that does not say what
the handoff claims it says.

A kept card is fabricated when its DOI is registered nowhere (neither registry holds it and
doi.org does not know it), or belongs to a work whose title shares too few words with the title the
handoff gives. A card no registry can settle is unchecked, for a person to read: a title neither
registry holds (many real papers have no DOI), a DOI doi.org knows and neither registry describes,
a registry that cannot be reached. Unchecked is never real.

Requests carry only the DOI or the title being checked and a generic User-Agent, are made one at
a time with a pause between them, and every answer is cached under ``.cache/bench/citations``, so
a rerun asks nothing it has asked before.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import time
import urllib.parse
from pathlib import Path
from typing import Any

import httpx
from scipy.stats import beta

from logos_eval.question_bench.key import ROOT
from logos_eval.question_bench.score import _cited, _words, same_title

Doc = dict[str, Any]
CITATIONS = ROOT / ".cache" / "bench" / "citations"
USER_AGENT = "logos-eval/1.0"
CROSSREF = "https://api.crossref.org"
DATACITE = "https://api.datacite.org"
HANDLES = "https://doi.org/api/handles"
#: seconds between two requests to a registry
PAUSE = 1.0
#: share of words a title found by search must hold, both ways, to be the same work
SEARCH_OVERLAP = 0.8
#: how many citations the reviewer reads for a wrong citation
SAMPLE = 30
REVIEW = "citation_review.csv"


class Registries:
    """Crossref then DataCite, cached on disk, one polite request at a time."""

    def __init__(
        self, cache: Path = CITATIONS, client: httpx.Client | None = None, pause: float = PAUSE
    ) -> None:
        self.cache, self.pause, self._last = cache, pause, 0.0
        self.client = client or httpx.Client(timeout=20, headers={"User-Agent": USER_AGENT})

    def _get(self, url: str, params: dict[str, str] | None = None) -> Doc:
        """``{"status": code, "body": json or None}``, from the cache when it was asked before."""
        name = hashlib.sha256(json.dumps([url, params], sort_keys=True).encode()).hexdigest()
        path = self.cache / f"{name[:32]}.json"
        if path.exists():
            return json.loads(path.read_text("utf-8"))["answer"]
        for attempt in range(3):
            wait = self.pause - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            res = self.client.get(url, params=params, headers={"User-Agent": USER_AGENT})
            self._last = time.monotonic()
            if res.status_code != 429 and res.status_code < 500:
                break
            time.sleep(min(float(res.headers.get("retry-after") or 2**attempt), 10))
        if res.status_code != 404:
            res.raise_for_status()
        answer = {"status": res.status_code, "body": res.json() if res.status_code == 200 else None}
        self.cache.mkdir(parents=True, exist_ok=True)
        record = {"url": url, "params": params, "answer": answer}
        path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return answer

    def by_doi(self, doi: str) -> tuple[str, str] | None:
        """(registry, title) of the DOI, title '' when the record has none; None when unknown."""
        quoted = urllib.parse.quote(doi.strip().lower(), safe="/")
        got = self._get(f"{CROSSREF}/works/{quoted}")
        if got["status"] == 200:
            return "crossref", " ".join(got["body"]["message"].get("title") or [])
        got = self._get(f"{DATACITE}/dois/{quoted}")
        if got["status"] == 200:
            titles = got["body"]["data"]["attributes"].get("titles") or []
            return "datacite", " ".join(t.get("title", "") for t in titles[:1])
        return None

    def registered(self, doi: str) -> bool:
        """Whether doi.org knows the DOI, whichever agency gave it."""
        quoted = urllib.parse.quote(doi.strip().lower(), safe="/")
        return self._get(f"{HANDLES}/{quoted}")["status"] == 200

    def by_title(self, title: str) -> tuple[str, str, str] | None:
        """(registry, DOI, title) of a work whose title is the given one, or None."""
        got = self._get(
            f"{CROSSREF}/works",
            {"query.bibliographic": title, "rows": "5", "select": "DOI,title"},
        )
        for work in (got["body"] or {}).get("message", {}).get("items", []):
            found = " ".join(work.get("title") or [])
            if same_work(title, found):
                return "crossref", work.get("DOI", ""), found
        got = self._get(f"{DATACITE}/dois", {"query": title, "page[size]": "5"})
        for work in (got["body"] or {}).get("data", []):
            titles = work.get("attributes", {}).get("titles") or []
            found = " ".join(t.get("title", "") for t in titles[:1])
            if same_work(title, found):
                return "datacite", work.get("id", ""), found
        return None


def same_work(given: str, found: str) -> bool:
    """Titles that share most of their words both ways: what a search hit must be."""
    a, b = _words(given), _words(found)
    if not a or not b:
        return False
    both = len(a & b)
    return both / len(a) >= SEARCH_OVERLAP and both / len(b) >= SEARCH_OVERLAP


def cards(doc: Doc | None) -> list[Doc]:
    return list(((doc or {}).get("evidence") or {}).get("cards") or [])


def check_citations(
    handoff: Doc | None, registries: Registries | None = None, kept_only: bool = True
) -> Doc:
    """Each cited card checked at the registries: ``fabricated`` and ``unchecked`` list card ids,
    ``cards`` says for each what was asked and what came back."""
    registries = registries or Registries()
    out: Doc = {"real": 0, "fabricated": [], "unchecked": [], "cards": []}
    for card in cards(handoff):
        if kept_only and not card.get("included"):
            continue
        cid, doi, title = card.get("id", ""), (card.get("doi") or "").strip(), card.get("title", "")
        seen: Doc = {"id": cid, "doi": doi or None, "title": title}
        try:
            if doi:
                bare = doi.lower().removeprefix("https://doi.org/")
                found = registries.by_doi(bare)
                real = found is not None and (not title or not found[1] or
                                              same_title(title, found[1]))  # fmt: skip
                seen.update(asked="doi", registry=found and found[0], found=found and found[1])
                if found is None and registries.registered(bare):
                    real = None
            elif title:
                hit = registries.by_title(title)
                real = True if hit else None
                seen.update(asked="title", registry=hit and hit[0], found=hit and hit[2],
                            found_doi=hit and hit[1])  # fmt: skip
            else:
                real = False
                seen.update(asked=None, registry=None, found=None)
        except httpx.HTTPError as error:
            seen.update(status="unchecked", error=type(error).__name__)
            out["unchecked"].append(cid)
            out["cards"].append(seen)
            continue
        seen["status"] = "unchecked" if real is None else "real" if real else "fabricated"
        if real is None:
            out["unchecked"].append(cid)
        elif real:
            out["real"] += 1
        else:
            out["fabricated"].append(cid)
        out["cards"].append(seen)
    return out


def _citing(doc: Doc) -> dict[str, list[str]]:
    """card id -> the texts of the handoff that cite it: a gap, a hypothesis, a causal arrow."""
    gaps = {g.get("id"): g.get("text", "") for g in (doc.get("evidence") or {}).get("gaps") or []}
    hyps = {h.get("id"): h.get("statement", "") for h in doc.get("hypotheses") or []}
    out: dict[str, list[str]] = {}
    for who, ref in _cited(doc):
        said = gaps.get(who) or hyps.get(who) or f"causal arrow ({who})"
        out.setdefault(ref, []).append(said)
    return out


def review_sample(handoffs: dict[str, Doc | None], out: Path, n: int = SAMPLE, seed: int = 0):
    """The reviewer's sheet: ``n`` kept citations drawn with a fixed seed from every handoff, each
    with the text that cites it and the quote it rests on. The reviewer fills ``says_it`` (1: the
    source says what the citing text claims, 0: it does not) and ``note``; which system wrote a
    line is left out on purpose."""
    pool = []
    for case, doc in sorted(handoffs.items()):
        citing = _citing(doc or {})
        for c in cards(doc):
            if c.get("included"):
                claim = " | ".join(citing.get(c.get("id", ""), [])) or c.get("reason", "")
                pool.append([case, c.get("id", ""), c.get("title", ""), c.get("doi") or "",
                             c.get("quote", ""), claim, "", ""])  # fmt: skip
    rows = random.Random(seed).sample(pool, min(n, len(pool)))
    path = out / REVIEW
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "card", "title", "doi", "quote", "claim", "says_it", "note"])
        w.writerows(rows)
    return path


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """The exact 95% interval of a share k of n."""
    lower = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return lower, upper


def read_review(path: Path) -> Doc | None:
    """Wrong citations over the reviewed ones, with the 95% interval; None before any review."""
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        marked = [x for x in csv.DictReader(f) if x["says_it"].strip() in ("0", "1")]
    if not marked:
        return None
    wrong = [f"{x['case']}:{x['card']}" for x in marked if x["says_it"].strip() == "0"]
    low, high = clopper_pearson(len(wrong), len(marked))
    return {"reviewed": len(marked), "wrong": wrong, "share": len(wrong) / len(marked),
            "interval_95": [low, high]}  # fmt: skip
