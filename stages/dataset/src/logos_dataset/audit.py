"""The audit section of the data card: who decided what (code, a model or the researcher), the
hashes that pin the file, the cleaned table and the split, the software that ran and what was read
before the plan. A reader can check the run against it."""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata
from typing import Any

from logos_contract import CONTRACT_VERSION
from logos_contract.artifacts import DataCard
from logos_contract.handoff import DatasetSnapshot

_SOURCE_WORDS = {
    "file": "the file",
    "codebook": "the codebook",
    "code": "code",
    "model": "a model",
    "llm": "a model",
    "researcher": "the researcher",
}


def _software() -> str:
    try:
        stage = metadata.version("logos-dataset")
    except metadata.PackageNotFoundError:
        stage = "unknown"
    return f"logos-dataset {stage}; contract {CONTRACT_VERSION}"


def _tally(counts: Mapping[str, int]) -> str:
    """``code 12, a model 20``: the sources of one kind of decision, the most frequent first."""
    merged: dict[str, int] = {}
    for source, n in counts.items():
        word = _SOURCE_WORDS.get(source, source)
        merged[word] = merged.get(word, 0) + n
    ordered = sorted(merged.items(), key=lambda item: (-item[1], item[0]))
    return ", ".join(f"{word} {n}" for word, n in ordered) or "not recorded"


def _sample_decider(attributes: Mapping[str, Any] | None) -> str:
    if not attributes:
        return "not stated yet"
    if attributes.get("confirmed"):
        return "the researcher (confirmed)"
    return "the agent's reading, not confirmed by the researcher"


def _map_deciders(snapshot: DatasetSnapshot) -> str:
    who = {r.get("coverage_by") or "agent" for r in snapshot.question_map}
    return " and ".join(sorted(who)) if who else "not mapped yet"


def lines(
    card: DataCard,
    snapshot: DatasetSnapshot,
    accepted_by: str | None,
    attributes: Mapping[str, Any] | None,
    meaning_sources: Mapping[str, int],
) -> list[str]:
    """The decisions table, the hashes, the software and the reads."""
    recipe = snapshot.cleaning_recipe
    steps = len(recipe.get("steps") or [])
    decisions = [
        ("Meaning of each column", _tally(meaning_sources)),
        ("How the sample was drawn", _sample_decider(attributes)),
        ("Survey design", "the researcher" if card.design else "none given"),
        ("Link of the question to columns", _map_deciders(snapshot)),
        (
            "Cleaning steps",
            f"{steps} step{'s' if steps != 1 else ''}, each answering a finding of code",
        ),
        ("Split of the rows", "code"),
        ("Pair verdicts and claim ceiling", "code"),
        ("Verdict", f"accepted by the {accepted_by}" if accepted_by else "not accepted by anyone"),
    ]
    out = ["| Decision | Decided by |", "| --- | --- |"]
    out += [f"| {what} | {who} |" for what, who in decisions]
    out += ["", f"- File SHA-256: {card.source.sha256}"]
    if recipe.get("hash"):
        out.append(f"- Cleaned table hash: {recipe['hash']}")
    if mask := (snapshot.split or {}).get("mask_digest"):
        out.append(f"- Split mask hash: {mask}")
    out.append(f"- Software: {_software()}")
    return [*out, *reads(card)]


def reads(card: DataCard) -> list[str]:
    """Who looked at which rows before the analysis plan was locked."""
    return [
        f"- {a.actor} saw {'no' if a.rows == 'none' else a.rows} rows: {a.what}"
        + (f" ({a.detail})" if a.detail else "")
        for a in card.access
    ]
