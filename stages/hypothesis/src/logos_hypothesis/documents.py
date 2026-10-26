"""The documents the engine publishes, checked against the shared contract models."""

from __future__ import annotations

from typing import Any

from logos_contract import Anchor, Finding, RevisionItem
from logos_contract.artifacts import EvidenceArtifact, HypothesesArtifact
from logos_engine import StepError
from pydantic import BaseModel, ValidationError

from logos_hypothesis import names
from logos_hypothesis.dataset_inputs import DatasetContext
from logos_hypothesis.pipeline.contracts import hypothesis_quantities, settle_claim

#: Where each prediction is wrong; a negligible effect ("≈ 0") is wrong outside its margin.
_ZONES: dict[str, list[int | None]] = {
    "> 0": [None, 0],
    "< 0": [0, None],
    "≠ 0": [0, 0],
    "!= 0": [0, 0],
    "≈ 0": [None, None],
}

EVIDENCE_CARD_FIELDS = (
    "card_id", "paper_id", "title", "year", "venue", "doi", "url",
    "data", "metrics", "findings", "limitations", "abstract", "quotes",
)  # fmt: skip


def _margin(h: dict[str, Any]) -> int | float | None:
    margin = h.get("equivalence_margin")
    return margin if isinstance(margin, int | float) and not isinstance(margin, bool) else None


def falsifier(h: dict[str, Any]) -> dict[str, Any]:
    """Where the hypothesis is wrong: its criterion, the zone of the effect by prediction, the
    outcome as unit and, for a negligible effect with a numeric margin, the band ± margin."""
    falsify: dict[str, Any] = {
        "text": h["falsification_criteria"],
        "zone": _ZONES.get(h["prediction"], [None, None]),
        "unit": h["outcome"],
    }
    margin = _margin(h)
    if h["prediction"] == "≈ 0" and margin is not None:
        falsify["within"] = [-margin, margin]  # a negligible effect is wrong outside ± margin
    return falsify


def _published(h: dict[str, Any], cards: list[dict[str, Any]]) -> dict[str, Any]:
    prediction = "!= 0" if h["prediction"] == "≠ 0" else h["prediction"]
    # A hypothesis a reviewer kept at a gate never passed the generator's settling.
    h = dict(h)
    settle_claim(h)
    return {
        **h,
        "prediction": prediction,
        "outcome": h.get("outcome") or "",
        "exposure": h.get("exposure") or "",
        "estimand": h.get("estimand") or "",
        "equivalence_margin": _margin(h),
        "falsify": {"within": None, **falsifier(h)},
        "quantities": hypothesis_quantities(h, cards),
    }


def _direction(d: dict[str, Any], dataset: DatasetContext | None) -> dict[str, Any] | None:
    """A next-run direction with the record of its public dataset, taken from the candidate.

    The direction is bound by identity: the current suggestions must hold the same id with the
    same ``source_url``. When the dataset stage was rerun with other ranks, or suggests nothing
    now, the direction is dropped (``None``), never paired with another dataset.
    """
    candidate = (dataset.suggestions if dataset is not None else {}).get(str(d["candidate_id"]))
    if candidate is None or candidate.source_url != d.get("source_url"):
        return None
    return {
        "origin": "data_suggestion",
        "statement": d["statement"],
        "candidate_id": candidate.candidate_id,
        "title": candidate.title,
        "doi": candidate.doi,
        "source_url": candidate.source_url,
    }


def hypotheses_document(
    doc: dict[str, Any],
    review: dict[str, Any] | None,
    cards: list[dict[str, Any]],
    dataset: DatasetContext | None = None,
    gaps: list[str] | None = None,
) -> dict[str, Any]:
    """The set as published: its own fields, the numbers each hypothesis relies on (with
    provenance, from its ``chosen_values`` and the cards), the next-run directions with the
    record of each public dataset, and the independent review of it. A direction whose dataset
    is no longer suggested is dropped and a gap is added to ``gaps``."""
    published = {
        "schema": names.HYPOTHESES,
        **doc,
        "hypotheses": [_published(h, cards) for h in doc["hypotheses"]],
    }
    published.pop("next_run_directions", None)
    directions = [_direction(d, dataset) for d in doc.get("next_run_directions") or []]
    kept = [d for d in directions if d is not None]
    if kept:
        published["next_run_directions"] = kept
    if len(kept) < len(directions) and gaps is not None:
        gaps.append(
            "a next-run direction was dropped: its suggested dataset is no longer in the input"
        )
    if review is not None:
        published["review"] = review
    return published


def evidence_document(
    hypotheses: list[dict[str, Any]], cards: list[dict[str, Any]]
) -> dict[str, Any]:
    """The knowledge cards the published hypotheses cite, each with the hypotheses citing it."""
    by_id = {str(c["card_id"]): c for c in cards if c.get("card_id")}
    cited: dict[str, list[str]] = {}
    for h in hypotheses:
        for ref in h.get("evidence_refs") or []:
            ids = cited.setdefault(str(ref), [])
            if str(h["id"]) not in ids:
                ids.append(str(h["id"]))
    return {
        "schema_version": names.EVIDENCE,
        "cards": [
            {
                **{k: by_id[ref].get(k) for k in EVIDENCE_CARD_FIELDS},
                # A card from an attempt before quotes were kept has none.
                "quotes": by_id[ref].get("quotes") or {},
                "hypothesis_ids": ids,
            }
            for ref, ids in cited.items()
            if ref in by_id
        ],
    }


def _validated(model: type[BaseModel], schema: str, doc: dict[str, Any]) -> None:
    try:
        model.model_validate(doc)
    except ValidationError as exc:
        raise StepError(
            "ARTIFACT_INVALID", f"the {schema} document breaks the contract (producer bug): {exc}"
        ) from exc


def validate_hypotheses(doc: dict[str, Any]) -> None:
    _validated(HypothesesArtifact, names.HYPOTHESES, doc)


def validate_evidence(doc: dict[str, Any]) -> None:
    _validated(EvidenceArtifact, names.EVIDENCE, doc)


def review_findings(review_doc: dict[str, Any]) -> list[Finding]:
    """Findings of the independent review; ids are ``F<round>-<n>`` (engine-assigned)."""
    round_ = int(review_doc["round"])
    findings = [
        Finding(
            finding_id=f"F{round_}-{n}",
            anchor=Anchor(
                locator=f"item:{item['hypothesis_id']}/{item['field']}"
                if item["hypothesis_id"]
                else "document:hypotheses"  # a finding on the whole set
            ),
            severity=item["severity"],
            issue=item["issue"],
            author="reviewer",
            category=item["category"],
            kind=item["kind"],
            suggestion=item.get("suggestion"),
        )
        for n, item in enumerate(review_doc["findings"], 1)
    ]
    if review_doc.get("error") and not any(f.severity == "blocking" for f in findings):
        # The review itself failed: say so as a blocking finding on the whole set, so
        # `passed: false` is valid for the Platform and the gap travels as a known risk.
        findings.append(
            Finding(
                finding_id=f"F{round_}-{len(findings) + 1}",
                anchor=Anchor(locator="document:hypotheses"),
                severity="blocking",
                issue="Review incomplete: the reviewer returned no valid output "
                f"({review_doc['error']}). The hypotheses were not fully inspected.",
                author="reviewer",
                kind="needs_evidence",
                suggestion="Treat this review as partial; repeat it if the set is still in doubt.",
            )
        )
    return findings


def revision_response(responses_doc: dict[str, Any]) -> list[RevisionItem]:
    """The generator's answer to each finding of the round that was revised."""

    def note(item: dict[str, Any]) -> str | None:
        text = item.get("note")
        if isinstance(text, str) and text.strip():
            return text
        # The Platform requires a note unless the item is fixed; the reviser may leave it out.
        return None if item["outcome"] == "fixed" else "No reason given by the reviser."

    return [
        RevisionItem(finding_id=str(item["finding_id"]), outcome=item["outcome"], note=note(item))
        for item in responses_doc["items"]
    ]
