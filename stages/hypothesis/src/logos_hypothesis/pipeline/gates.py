"""What the researcher decides at a gate, and the quality advisories.

The engine opens and closes the gates (``engine.py``); this module holds the content: the
prompt shown at a gate, what a screening drop or a hypothesis review does to the files, and the
advisory checks every run reports.
"""

from __future__ import annotations

from typing import Any

from logos_engine import StepError

from logos_hypothesis.pipeline.contracts import tension_ids
from logos_hypothesis.pipeline.models import Step
from logos_hypothesis.science.hypothesis_gen import render_hypotheses_markdown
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
    " (params.dropped lists hypothesis ids to leave out), or comment with findings to have them"
    " revised."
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
    *,
    dropped: tuple[str, ...],
    kept: tuple[str, ...],
    note: str,
) -> tuple[dict[str, Any], list[str]]:
    """Apply the reviewer's changes to the final set; returns ``(doc, problems)``.

    Dropped hypotheses leave the set. The set holds no candidate outside it, so a kept id is
    named in ``problems``. A request the set cannot take (an unknown id, a drop that would empty
    the set) is left out and named in ``problems``; the engine cannot refuse a gate answer, so
    the run goes on without it.
    """
    problems: list[str] = []
    ids = {str(h["id"]) for h in doc["hypotheses"]}
    unknown = sorted(set(dropped) - ids)
    if unknown:
        problems.append(f"dropped hypotheses are not in the set: {unknown}")
    dropped = tuple(d for d in dropped if d in ids)
    if kept:
        problems.append(f"kept candidates are not held back or set aside: {sorted(kept)}")
    remaining = [h for h in doc["hypotheses"] if str(h["id"]) not in set(dropped)]
    if not remaining:
        problems.append("a set needs at least one hypothesis; the drops were ignored")
        return doc, problems
    settled = {t for h in remaining for t in h.get("tension_ids") or []}
    final = {**doc, "hypotheses": remaining}
    final["open_tensions"] = sorted(tension_ids(synthesis) - settled)
    final["human_review"] = {
        "decision": APPROVE, "dropped": list(dropped), "kept": [], "note": note,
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
