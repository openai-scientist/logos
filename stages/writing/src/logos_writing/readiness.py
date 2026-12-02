"""Whether the paper is ready to submit, from the shared gates: ``ready`` only when every gate
passed, nothing blocks and the researcher signed. Anything less is a ``draft`` that says why,
item by item, and who has to act. An auto run is never ready: no one signed it."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from logos_writing.gates import GateResult
from logos_writing.paper import Paper
from logos_writing.sources import Source, short_authors
from logos_writing.style import split_sentences

Status = Literal["ready", "draft"]


@dataclass
class Reason:
    gate: str
    locator: str
    message: str
    owner: str

    def as_json(self) -> dict:
        return {
            "gate": self.gate,
            "locator": self.locator,
            "message": self.message,
            "owner": self.owner,
        }


@dataclass
class Readiness:
    status: Status
    reasons: list[Reason]
    counts: dict[str, int]
    #: Share of model sentences replaced or dropped by the verifier; None until it is built.
    fallback_rate: float | None
    gates: list[GateResult]

    @property
    def banner(self) -> str | None:
        if self.status == "ready":
            return None
        n = len(self.reasons)
        return f"Draft — not ready for submission: {n} open item{'s' if n != 1 else ''}"

    def as_json(self) -> dict:
        return {
            "status": self.status,
            "reasons": [r.as_json() for r in self.reasons],
            "counts": self.counts,
            "fallback_rate": self.fallback_rate,
            "gates": [g.as_json() for g in self.gates],
        }


LOCATOR = re.compile(r"^((?:fig|tab):[\w-]+|[a-z_]+-\d+(?:\.s\d+)?|title|abstract)\b")


def _locator(problem: str) -> str:
    """The paragraph, sentence, figure or table a problem starts with; "paper" when none."""
    head = LOCATOR.match(problem)
    return head[1] if head else "paper"


def reasons_of(gates: list[GateResult]) -> list[Reason]:
    out: list[Reason] = []
    for g in gates:
        if g.status == "failed":
            out += [Reason(g.gate, _locator(p), f"{g.title}: {p}", g.owner) for p in g.problems]
        elif g.status == "partial":
            out.append(
                Reason(g.gate, "paper", f"{g.title}: only partly checked ({g.note})", "system")
            )
        elif g.status == "not_built":
            out.append(Reason(g.gate, "paper", f"{g.title}: not checked yet ({g.note})", "system"))
    return out


def sheet(paper: Paper, checks: dict[str, dict] | None = None) -> list[dict]:
    """One row per sentence a reader sees, with what the verifier found (``checks``, by sentence
    id, for the title and abstract; a body sentence carries its own). A model sentence always
    needs a human look at sign-off; a code sentence only when it holds a placeholder."""
    checks = checks or {}
    rows: list[dict] = [
        {
            "sid": "title",
            "section": "front",
            "origin": "model",
            "text": paper.title,
            "statements": [],
            "check": checks.get("title", {}).get("check", "pending"),
            "needs_human": True,
        }
    ]
    rows += [
        {
            "sid": f"abstract.s{n}",
            "section": "front",
            "origin": "model",
            "text": text,
            "statements": [],
            "check": checks.get(f"abstract.s{n}", {}).get("check", "pending"),
            "needs_human": True,
        }
        for n, text in enumerate(split_sentences(paper.abstract), start=1)
    ]
    for section in paper.sections:
        for p in section.paragraphs:
            rows += [
                {
                    "sid": f"{p.paragraph_id}.s{n}",
                    "section": section.section_id,
                    "origin": s.origin,
                    "text": s.text,
                    "statements": s.statements,
                    "check": "code" if s.origin == "code" else s.check,
                    "needs_human": s.origin != "code" or "[[" in s.text,
                }
                for n, s in enumerate(p.sentences, start=1)
            ]
    for section in paper.back_matter:
        for p in section.paragraphs:
            rows += [
                {
                    "sid": f"{p.paragraph_id}.s{n}",
                    "section": section.section_id,
                    "origin": "code",
                    "text": s.text,
                    "statements": [],
                    "check": "code",
                    "needs_human": "[[" in s.text,
                }
                for n, s in enumerate(p.sentences, start=1)
            ]
    return rows


def assess(
    gates: list[GateResult], rows: list[dict], fallback_rate: float | None = None
) -> Readiness:
    reasons = reasons_of(gates)
    counts = dict(Counter(r["check"] for r in rows))
    counts["sentences"] = len(rows)
    status: Status = "ready" if all(g.passed for g in gates) and not reasons else "draft"
    return Readiness(status, reasons, counts, fallback_rate, gates)


def open_issues(
    readiness: Readiness,
    candidates: list[Source] = (),
    conflicts: list[str] = (),
    concerns: list[str] = (),
    record: list[str] = (),
    sources: list[str] = (),
    threats: list[str] = (),
) -> str:
    """The list a draft ships with: each open item, where it is, and who has to act.
    ``candidates``: verified sources the run had no card for, which the paper does not cite;
    ``conflicts``: where two rules, or a request and a rule, disagreed, and which won;
    ``concerns``: what the editor raised that no quote or record bore out, for the researcher to
    confirm or dismiss; ``record``: facts the editor found the record lacks, for its owner;
    ``sources``: what the authors should check of the cited sources (a correction, a venue that
    is a repository, metadata the lookup did not return); ``threats``: the threats to validity
    the record cannot say apply, and those the reader found that the bank lacks, as suggestions
    of what to check."""
    settled = (
        [
            "",
            f"## Rule conflicts settled ({len(conflicts)})",
            "",
            "Correctness wins over every other rule, then the hard writing rules, then the "
            "journal's requirements, then the rest. The researcher's requests win over every "
            "rule except correctness.",
            "",
            *[f"- {c}" for c in conflicts],
        ]
        if conflicts
        else []
    )
    editor = []
    if concerns:
        editor += [
            "",
            f"## Editor's concerns to confirm or dismiss ({len(concerns)})",
            "",
            "Not verified: no quote or record value bears these out. They are not faults found.",
            "",
            *[f"- {c}" for c in concerns],
        ]
    if record:
        editor += [
            "",
            f"## For the owner of the experiment record ({len(record)})",
            "",
            *[f"- {r}" for r in record],
        ]
    if sources:
        editor += [
            "",
            f"## Sources to check ({len(sources)})",
            "",
            *[f"- {x}" for x in sources],
        ]
    if threats:
        editor += [
            "",
            f"## Threats to validity to check ({len(threats)})",
            "",
            "Suggestions: the record does not settle these, so the paper does not state them.",
            "",
            *[f"- {t}" for t in threats],
        ]
    settled = editor + settled
    if readiness.status == "ready":
        return (
            "\n".join(
                [
                    "# Open issues",
                    "",
                    "None: every check passed and the researcher signed.",
                    *settled,
                ]
            )
            + "\n"
        )
    owners = {
        "author": "the authors",
        "researcher": "the researcher",
        "system": "the system",
        "experiment": "the experiment side",
    }
    by_gate = {g.gate: g for g in readiness.gates}
    found = [r for r in readiness.reasons if by_gate[r.gate].status == "failed"]
    unchecked = [r for r in readiness.reasons if by_gate[r.gate].status != "failed"]
    lines = [
        "# Open issues",
        "",
        f"{readiness.banner}. The paper is a draft until every item below is closed.",
        "",
        f"## Problems found ({len(found)})",
        "",
        "| # | Check | Where | Who acts | Item |",
        "|---|---|---|---|---|",
    ]
    for n, r in enumerate(found, start=1):
        item = r.message.replace("|", "\\|")
        lines.append(f"| {n} | {r.gate} | {r.locator} | {owners[r.owner]} | {item} |")
    if unchecked:
        lines += [
            "",
            f"## Checks not run yet ({len(unchecked)})",
            "",
            "Nothing wrong was found here, but these checks are not built or not complete, so "
            "the paper cannot be called ready on them.",
            "",
            *[f"- {r.message}" for r in unchecked],
        ]
    if candidates:
        lines += [
            "",
            f"## Candidate sources (verified to exist, content not checked) ({len(candidates)})",
            "",
            "These sources exist, but the run read no card of them, so the paper does not cite "
            "them. The authors decide whether each one belongs in what prior studies report.",
            "",
            *[f"- {_reference(s)}" for s in candidates],
        ]
    return "\n".join(lines + settled) + "\n"


def _reference(s: Source) -> str:
    who = short_authors(s) if s.authors else ""
    link = f"https://doi.org/{s.doi}" if s.doi else s.url or s.citation
    return f"{who} ({s.year}). {s.title or s.citation}. {link}".strip()
