"""Scores of one case, by code. A paper is matched by DOI, OpenAlex id or normalised title."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from logos_hypothesis.literature.models import normalise_doi, normalise_title

from logos_eval.cases import Reference, Target

_OPENALEX_ID = re.compile(r"(W\d+)$")
_MIN_TITLE_CHARS = 10  # shorter normalised titles are too generic to identify a paper


def identity_keys(*, doi: str = "", openalex_id: str = "", title: str = "") -> set[str]:
    keys: set[str] = set()
    if doi.strip():
        keys.add("doi:" + normalise_doi(doi))
    match = _OPENALEX_ID.search(openalex_id.strip())
    if match:
        keys.add("oa:" + match.group(1))
    normal = normalise_title(title)
    if len(normal) >= _MIN_TITLE_CHARS:
        keys.add("title:" + normal)
    return keys


def reference_keys(ref: Reference | Target) -> set[str]:
    return identity_keys(doi=ref.doi, openalex_id=ref.openalex_id, title=ref.title)


def paper_keys(row: Mapping[str, Any]) -> set[str]:
    """Keys of a stored paper row (``Paper.to_dict``): DOI, title, and every OpenAlex record."""
    keys = identity_keys(doi=str(row.get("doi") or ""), title=str(row.get("title") or ""))
    for record in row.get("source_records") or []:
        if isinstance(record, Mapping) and record.get("provider") == "openalex":
            keys |= identity_keys(openalex_id=str(record.get("source_id") or ""))
    return keys


def _union(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for row in rows:
        keys |= paper_keys(row)
    return keys


@dataclass(frozen=True)
class CaseScores:
    n_gold: int
    n_corpus: int
    n_shortlist: int
    #: Share of gold references found in the corpus / the shortlist.
    recall_corpus: float | None
    recall_shortlist: float | None
    #: Share of shortlisted papers that are gold references (None: no shortlist).
    precision_shortlist: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_search(
    gold: Sequence[Reference],
    corpus: Sequence[Mapping[str, Any]],
    shortlist: Sequence[Mapping[str, Any]] | None,
) -> CaseScores:
    """``shortlist`` is None when the run did not get as far as screening."""
    gold_keys = [reference_keys(g) for g in gold]

    def recall(keys: set[str]) -> float | None:
        if not gold_keys:
            return None
        return sum(1 for g in gold_keys if g & keys) / len(gold_keys)

    all_gold = set().union(*gold_keys) if gold_keys else set()
    precision = None
    if shortlist:
        precision = sum(1 for row in shortlist if paper_keys(row) & all_gold) / len(shortlist)
    return CaseScores(
        n_gold=len(gold),
        n_corpus=len(corpus),
        n_shortlist=len(shortlist or []),
        recall_corpus=recall(_union(corpus)),
        recall_shortlist=None if shortlist is None else recall(_union(shortlist)),
        precision_shortlist=precision,
    )


def score_novelty(
    target: Target,
    retrieved: Sequence[Mapping[str, Any]],
    verdict: str | None,
    verdict_paper_ids: Sequence[str],
) -> dict[str, Any]:
    """The target counts as having tested the claim when it was retrieved, the verdict is
    ``tested`` and the papers the verdict names include the target."""
    wanted = reference_keys(target)
    target_ids = {str(r.get("paper_id")) for r in retrieved if paper_keys(r) & wanted}
    named = target_ids & {str(p) for p in verdict_paper_ids}
    tested = verdict == "tested" and bool(named)
    return {
        "target_found": bool(target_ids),
        "verdict": verdict,
        "tested_by_target": tested,
        "score": 1.0 if tested else 0.0,
    }
