"""What the researcher decides at a gate, and the quality advisories.

The engine opens and closes the gates (``engine.py``); this module holds the content: the
prompt shown at a gate, what a screening drop or a hypothesis review does to the files, and the
advisory checks every run reports.
"""

from __future__ import annotations

import re
from typing import Any

from logos_engine import StepError

from logos_hypothesis.dataset_inputs import DatasetContext
from logos_hypothesis.pipeline.contracts import (
    check_hypotheses,
    hypothesis_reference_sets,
    tension_ids,
)
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science.hypothesis_gen import (
    normalise_hypotheses,
    render_hypotheses_markdown,
)
from logos_hypothesis.storage.artifacts import ArtifactStore

# Option ids of the question gates.
APPROVE = "approve"
DROP = "drop"
REJECT = "reject"

SCREEN_PROMPT = (
    "Review the shortlisted papers. Approve to continue or reject to search again."
    " Drop selected papers (params.dropped) to continue without them."
)
HYPOTHESES_PROMPT = (
    "Review the hypotheses and the independent review in the document. Approve to publish them"
    " (params.dropped lists hypothesis ids to leave out, params.kept lists held-back or unused"
    " candidates to add), or comment with findings to have them revised."
)


# -- gate prompts ------------------------------------------------------------------------


def screen_prompt(shortlist: list[dict[str, Any]]) -> str:
    lines = [SCREEN_PROMPT]
    for r in shortlist:
        named = " [named by you]" if r.get("given_by_researcher") else ""
        lines.append(
            f"{r['paper_id']}: {r.get('title') or 'Untitled'}{named} ({r.get('year')}); "
            f"relevance={r.get('relevance_score')}, quality={r.get('quality_score')}. "
            f"{r.get('keep_reason') or ''}"
        )
    return "\n".join(lines)


# -- sending a step back ---------------------------------------------------------------


def rejection_feedback(note: str) -> str:
    """What the rerun of a step is told when the researcher rejected its result."""
    lines = ["Reviewer feedback on the previous attempt (address it in this attempt):"]
    if note.strip():
        lines.append(f"- {note.strip()}")
    return "\n".join(lines)


def screen_feedback(note: str, summary: dict[str, Any], queries: list[dict[str, Any]]) -> str:
    """The same for a rejected shortlist: what the search found and which queries it used."""
    lines = [
        rejection_feedback(note),
        f"- Previous screening: {summary.get('candidates')} candidates, "
        f"{summary.get('kept')} kept, {summary.get('rejected')} rejected.",
        "- Previous queries: " + "; ".join(q["text"] for q in queries[:12]),
    ]
    return "\n".join(lines)


# -- screening drops ---------------------------------------------------------------------


def apply_screen_drops(art: ArtifactStore, *, dropped: tuple[str, ...], note: str) -> int:
    """Remove reviewer-dropped papers from the stage 5 files; returns the shortlist size left.

    An empty shortlist ends the run (``EMPTY_SHORTLIST``). Ids not in the shortlist are ignored.
    """
    shortlist = art.read_jsonl(5, "shortlist.jsonl")
    gone = {d for d in dropped if d in {str(r["paper_id"]) for r in shortlist}}
    remaining = [r for r in shortlist if str(r["paper_id"]) not in gone]
    if not remaining:
        raise StepError("EMPTY_SHORTLIST", "the reviewer dropped every shortlisted paper")
    review = art.read_json(5, "review.json")
    for decision in review["decisions"]:
        if str(decision["paper_id"]) in gone:
            decision["decision"] = "dropped_by_reviewer"
            decision["reason"] = f"{decision['reason']} | dropped by reviewer"
    review["summary"]["kept"] = len(remaining)
    review["summary"]["dropped_by_reviewer"] = len(gone)
    review["human_review"] = {"decision": APPROVE, "dropped": sorted(gone), "note": note}
    art.write_jsonl(5, "shortlist.jsonl", remaining)
    art.write_json(5, "review.json", review)
    meta = art.read_json(5, "screen_meta.json")
    meta["kept"] = len(remaining)
    meta["dropped_by_reviewer"] = len(gone)
    art.write_json(5, "screen_meta.json", meta)
    return len(remaining)


# -- hypothesis review -------------------------------------------------------------------


def review_hypotheses(
    doc: dict[str, Any],
    synthesis: dict[str, Any],
    cards: list[dict[str, Any]],
    *,
    dropped: tuple[str, ...],
    kept: tuple[str, ...],
    note: str,
    dataset: DatasetContext | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Apply the reviewer's changes to the final set; returns ``(doc, problems)``.

    Dropped hypotheses leave the set. A kept candidate (held back or not used) joins it under a
    new id, a held-back one still marked contested with its objection, and must pass the
    hypothesis contract on its own. A request the set cannot take (an unknown id, a candidate
    that fails the contract, a drop that would empty the set) is left out and named in
    ``problems``; the engine cannot refuse a gate answer, so the run goes on without it.
    """
    problems: list[str] = []
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    unknown = sorted(set(dropped) - ids)
    if unknown:
        problems.append(f"dropped hypotheses are not in the set: {unknown}")
    dropped = tuple(d for d in dropped if d in ids)
    held = {str(b["candidate"]): b for b in doc.get("held_back") or []}
    unused = {str(u["candidate"]): u for u in doc.get("not_used") or []}
    unknown = sorted(set(kept) - set(held) - set(unused))
    if unknown:
        problems.append(f"kept candidates are not held back or set aside: {unknown}")
    kept = tuple(k for k in kept if k in held or k in unused)
    remaining = [h for h in doc["hypotheses"] if str(h["id"]) not in set(dropped)]
    gaps, refs = hypothesis_reference_sets(synthesis, cards)
    tensions = tension_ids(synthesis)
    numbers = [int(str(h["id"])[1:]) for h in doc["hypotheses"] if str(h["id"])[1:].isdigit()]
    next_number = max(numbers, default=0) + 1
    restored = []
    for cid in kept:
        entry = held[cid] if cid in held else unused[cid]
        h = {**entry["hypothesis"], "id": f"H{next_number}"}
        h["from"] = [cid]
        h["contested"] = entry.get("objections") or []
        h["caveats"] = entry.get("caveats") or []
        limits = h.get("limitations")
        limits = list(limits) if isinstance(limits, list) else [limits] if limits else []
        h["limitations"] = limits + [
            f"Debate caveat from the {c['from']} perspective: {c['text']}" for c in h["caveats"]
        ]
        h["tension_ids"] = [t for t in h.get("tension_ids") or [] if t in tensions]
        normalise_hypotheses({"hypotheses": [h]})
        h["kept_by_reviewer"] = note.strip() or (
            "Kept by the reviewer despite the objection."
            if h["contested"]
            else "Kept by the reviewer although the set had left it out."
        )
        found = check_hypotheses(
            {"hypotheses": [h, *remaining]}, gaps, refs, tensions, dataset
        ).errors
        # Only what is wrong with the kept hypothesis itself (or that it repeats another).
        mine = [p for p in found if re.search(rf"\b{h['id']}\b", p)]
        if mine:
            problems.append(f"{cid} cannot join the set as written: {'; '.join(mine[:3])}")
            continue
        next_number += 1
        restored.append((cid, h))
    remaining += [h for _, h in restored]
    if not remaining:
        problems.append("a set needs at least one hypothesis; the drops were ignored")
        return doc, problems
    joined = {cid for cid, _ in restored}
    settled = {t for h in remaining for t in h.get("tension_ids") or []}
    final = {**doc, "hypotheses": remaining}
    final["held_back"] = [b for c, b in held.items() if c not in joined]
    final["not_used"] = [u for c, u in unused.items() if c not in joined]
    final["open_tensions"] = sorted(tensions - settled)
    final["human_review"] = {
        "decision": APPROVE, "dropped": list(dropped), "kept": sorted(joined), "note": note,
    }  # fmt: skip
    return final, problems


def write_hypotheses(art: ArtifactStore, doc: dict[str, Any]) -> None:
    art.write_json(8, "hypotheses.json", doc)
    art.write_text(8, "hypotheses.md", render_hypotheses_markdown(doc))


# -- advisories --------------------------------------------------------------------------


def quality_advisories(stage: Step, artifacts: ArtifactStore) -> list[str]:
    """Advisory quality checks run after a stage."""
    notes: list[str] = []
    n = int(stage)
    if stage == Step.LITERATURE_COLLECT:
        meta = artifacts.read_json(n, "search_meta.json")
        if meta.get("unique", 0) < 20:
            notes.append(f"only {meta.get('unique', 0)} unique papers were retrieved")
        failed = [s for s, v in meta.get("per_source", {}).items() if v.get("errors")]
        if failed:
            notes.append(f"sources with errors: {', '.join(sorted(failed))}")
    elif stage == Step.LITERATURE_SCREEN:
        shortlist = artifacts.read_jsonl(n, "shortlist.jsonl")
        if len(shortlist) < 5:
            notes.append(f"the shortlist has only {len(shortlist)} papers")
        if shortlist:
            mean = sum(r["relevance_score"] for r in shortlist) / len(shortlist)
            if mean < 0.75:
                notes.append(f"mean relevance of the shortlist is {mean:.2f}")
    elif stage == Step.KNOWLEDGE_EXTRACT:
        meta = artifacts.read_json(n, "knowledge_meta.json")
        if meta.get("skipped"):
            notes.append(f"{len(meta['skipped'])} shortlisted papers had no abstract")
    elif stage == Step.SYNTHESIS:
        synthesis = artifacts.read_json(n, "synthesis.json")
        thin = [g["id"] for g in synthesis["gaps"] if len(g.get("card_ids", [])) < 2]
        if thin:
            notes.append(f"gaps supported by a single card: {', '.join(thin)}")
    elif stage == Step.HYPOTHESIS_GEN and artifacts.exists(n, "novelty_report.json"):
        report = artifacts.read_json(n, "novelty_report.json")
        if report.get("assessment") in ("low", "critical"):
            notes.append(f"novelty assessment is {report['assessment']} (heuristic)")
        tested = [
            str(r["hypothesis_id"])
            for r in report.get("per_hypothesis", [])
            if r.get("verdict") == "tested"
        ]
        if tested:
            notes.append(f"a paper found may already test {', '.join(tested)}")
        if report.get("search_coverage") == "run_corpus_only":
            notes.append("novelty was compared only with the run's own papers (search found none)")
    return notes
