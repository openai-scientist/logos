"""What code decides about the final set after the model wrote it.

The model proposes hypotheses; code merges the ones that make the same claim, orders the rest by
computed facts and writes the novelty log from the stored searches. The model writes no rank and
no search record.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from logos_hypothesis.dataset_inputs import DatasetContext
from logos_hypothesis.pipeline.contracts import MIN_HYPOTHESES
from logos_hypothesis.science.claims import claim_of, verdicts_by_claim

#: Fields only code writes; a model's value is discarded.
CODE_FIELDS = ("rank", "rank_keys", "novelty_log")
#: Construct fits from best to worst; a hypothesis ranks by its worst construct.
_FIT_ORDER = {"direct": 0, "proxy": 1, "unmeasured": 2}
#: Closest papers (with a knowledge card) a novelty log names.
MAX_CLOSEST = 3


def merge_duplicates(
    hypotheses: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Drop each hypothesis whose exposure, outcome and predicted direction match an earlier one.

    The first of a claim stays. Merging stops before the set falls below ``MIN_HYPOTHESES``.
    Returns the kept hypotheses and one ``{"kept", "merged"}`` record per hypothesis dropped."""
    kept: list[dict[str, Any]] = []
    first: dict[Any, str] = {}
    merges: list[dict[str, str]] = []
    for h in hypotheses:
        claim = claim_of(h)
        keeper = first.get(claim) if claim is not None else None
        if keeper is not None and len(hypotheses) - len(merges) > MIN_HYPOTHESES:
            merges.append({"kept": keeper, "merged": str(h["id"])})
            continue
        kept.append(h)
        if claim is not None:
            first.setdefault(claim, str(h["id"]))
    return kept, merges


def merge_findings(merges: Iterable[dict[str, str]]) -> list[dict[str, Any]]:
    """One minor review finding per merge, on the hypothesis that stayed."""
    return [
        {
            "hypothesis_id": m["kept"], "field": "statement", "severity": "minor",
            "category": "other", "kind": "fix",
            "issue": f"Hypothesis {m['merged']} was merged into {m['kept']}: both have the same "
            "exposure, outcome and predicted direction.",
            "suggestion": None,
        }
        for m in merges
    ]  # fmt: skip


def _variables(h: dict[str, Any]) -> set[str]:
    variables = h.get("variables")
    if not isinstance(variables, dict):
        return set()
    return {
        n
        for role in ("outcome", "exposure", "covariates")
        for n in variables.get(role) or []
        if isinstance(n, str)
    }


def _n_complete(h: dict[str, Any], dataset: DatasetContext | None) -> int | None:
    """The rows complete on the chosen question's variables, when the hypothesis uses only
    variables of that question (a lower bound for one that uses fewer)."""
    question = dataset.brief.question if dataset is not None and dataset.brief else None
    if question is None or question.n_complete is None:
        return None
    used = _variables(h)
    return question.n_complete if used and used <= set(question.variables) else None


def _worst_fit(h: dict[str, Any]) -> str | None:
    fits = [
        c["fit"]
        for c in h.get("constructs") or []
        if isinstance(c, dict) and c.get("fit") in _FIT_ORDER
    ]
    return max(fits, key=_FIT_ORDER.__getitem__) if fits else None


def rank(hypotheses: Sequence[dict[str, Any]], dataset: DatasetContext | None) -> None:
    """Set ``rank`` (1 is first) and ``rank_keys`` on each hypothesis, in place.

    Order: not tested before an earlier round tested it, then more rows complete on its
    variables, then a better construct fit, then the model's order. A key a hypothesis lacks is
    left out of its ``rank_keys`` and ranks it after the ones that have it."""
    tested = verdicts_by_claim(dataset.records) if dataset is not None else {}
    has_records = dataset is not None and bool(dataset.records)
    entries: list[tuple[tuple[float, ...], dict[str, Any]]] = []
    for position, h in enumerate(hypotheses, 1):
        keys: dict[str, Any] = {}
        if has_records:
            keys["tested"] = claim_of(h) in tested
        if (n := _n_complete(h, dataset)) is not None:
            keys["n_complete"] = n
        if (fit := _worst_fit(h)) is not None:
            keys["construct_fit"] = fit
        keys["model_order"] = position
        order = (
            float(keys.get("tested", False)),
            -keys["n_complete"] if "n_complete" in keys else float("inf"),
            _FIT_ORDER[keys["construct_fit"]] if "construct_fit" in keys else len(_FIT_ORDER),
            position,
        )
        h["rank_keys"] = keys
        entries.append((order, h))
    for number, (_, h) in enumerate(sorted(entries, key=lambda e: e[0]), 1):
        h["rank"] = number


def novelty_log(
    meta: dict[str, Any], row: dict[str, Any], card_ids: dict[str, str]
) -> dict[str, Any]:
    """What the search for prior work looked at, for one hypothesis.

    ``meta`` is the stored literature search, ``row`` the novelty check's row of the hypothesis
    and ``card_ids`` the knowledge card of each paper id."""
    read = [str(p) for p in row.get("papers_read") or []]
    log: dict[str, Any] = {
        "papers_checked": len(read),
        "queries": [
            q["text"] for q in meta.get("queries_used") or [] if isinstance(q, dict) and "text" in q
        ],
        "sources": sorted(meta.get("per_source") or {}),
        "closest": [card_ids[p] for p in read if p in card_ids][:MAX_CLOSEST],
    }
    searched_at = meta.get("searched_at") or meta.get("ts")
    if searched_at:
        log["searched_at"] = searched_at
    return log
