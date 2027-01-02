"""Each locked claim read against the Writing Bank's matrix, at the lock (logos spec 11, §5 to §7).

Runs only when the run has a bank snapshot. Code reads what the record fixes; one model call
proposes the claim types and modifiers left open, each checked by code before it is taken, and a
second reader who did not write them reads each "yes" that lowers a claim's evidence; the
researcher's choices at the lock come first. What is still open is listed at the lock, never given
a level (WB-401).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, ClassVar

from logos_contract.artifacts import ExperimentResultPackage
from logos_engine import RunContext
from pydantic import BaseModel

from logos_writing.bank.claims import (
    CODE_MODIFIERS,
    NEVER_FROM_LOCK,
    BankClaims,
    ClaimProposal,
    PersonChoice,
    bank_claims,
)
from logos_writing.bank.data import Bank
from logos_writing.bank.strength import matrix_for
from logos_writing.parallel import side_by_side
from logos_writing.prompts import BANK_CLAIMS, BANK_CLAIMS_CHECK
from logos_writing.steps.common import (
    ask,
    bank_frame_of,
    beside_table_one,
    case_of,
    checks_brief,
    reading_lines,
    said_once,
    without_empties,
)

#: The output of the lock that holds the claims as the bank reads them.
BANK_CLAIMS_FILE = "BankClaims.json"


class Proposals(BaseModel):
    claims: list[ClaimProposal]


class ModifierCheck(BaseModel):
    """A second reader's reading of one "yes" that lowers a claim's evidence."""

    statement_id: str
    modifier: str
    holds: bool
    reason: str


class ModifierChecks(BaseModel):
    ENTRIES: ClassVar = ("checks", ("statement_id", "modifier"))

    checks: list[ModifierCheck]


#: The path of an answer that rests on the claim's own words ("claims[IMP1]").
CLAIM_WORDS = "claims"
#: Risk of bias: a feature of how the study was run that would push the result one way.
RISK_OF_BIAS = "mod.risk-of-bias"
_DEVIATION = re.compile(r"protocol\.deviations\[([^\]]+)\]")


def remedied(pkg: ExperimentResultPackage) -> set[str]:
    """The deviations the record shows were repeated as planned with every verdict unchanged: they
    push no reported result one way."""
    return {
        d.deviation_id
        for d in pkg.protocol.deviations
        if d.remediation and d.check is not None and d.check.verdicts_unchanged
    }


def applies_to(description: str) -> str:
    """The claims a modifier changes, in the bank's own words: the sentence of its description
    that says what it lowers or raises, and what follows it."""
    found = re.search(r"\b(?:Lowers|Raises)\b.*$", description, re.S)
    return found[0].strip() if found else ""


def record_heads(pkg: ExperimentResultPackage) -> set[str]:
    """The top fields of the record, which every path an answer rests on starts with."""
    fields = type(pkg).model_fields
    return set(fields) | {f.alias for f in fields.values() if f.alias}


def claim_problems(
    p: ClaimProposal, asked: dict[str, Any], heads: set[str], fixed: set[str] = frozenset()
) -> list[str]:
    """What breaks the asked shape in one claim's answer, or what the record contradicts:
    ``fixed``, the deviations repeated as planned with their verdicts unchanged."""
    out = []
    options = asked.get("options") or []
    if p.claim_type is not None and p.claim_type not in options:
        out.append(
            f"{p.statement_id}: claim_type {p.claim_type} is not one of its options "
            f"{options or '(none: leave it null)'}"
        )
    if p.claim_type and not p.claim_type_reason.strip():
        out.append(f"{p.statement_id}: say why it is {p.claim_type}")
    listed = {m["id"] for m in asked.get("modifiers") or []}
    for m in p.modifiers:
        if m.modifier not in listed:
            out.append(f"{p.statement_id}: {m.modifier} was not asked for this claim")
            continue
        if not m.reason.strip():
            out.append(f"{p.statement_id}: {m.modifier}: say what the record shows")
        head = m.where.strip().split(".", 1)[0].split("[", 1)[0]
        # A "no" because the claim is not of the kind the modifier changes rests on the claim's
        # own words: asked for a field of the record, the reader named one that says nothing of
        # it (COIL run 52a0fa62: "protocol.specification.treatments" for a recommendation).
        named_in = heads | {CLAIM_WORDS} if m.answer == "no" else heads
        if m.answer != "unknown" and head not in named_in:
            out.append(
                f"{p.statement_id}: {m.modifier}: name the field of the record the answer rests "
                f"on, as a path that starts with one of {sorted(heads)}"
            )
        named = set(_DEVIATION.findall(m.where))
        if m.modifier == RISK_OF_BIAS and m.answer == "yes" and named and named <= fixed:
            out.append(
                f"{p.statement_id}: {m.modifier}: the record shows {', '.join(sorted(named))} "
                "repeated as planned with every verdict unchanged (check.verdicts_unchanged), so "
                "it pushes no reported result one way: answer from another feature of how the "
                "study was run, else no"
            )
    return out


def proposal_problems(
    proposals: Proposals,
    asked: dict[str, dict[str, Any]],
    heads: set[str],
    fixed: set[str] = frozenset(),
) -> list[str]:
    out = []
    given = set()
    for p in proposals.claims:
        given.add(p.statement_id)
        if p.statement_id not in asked:
            out.append(f"{p.statement_id}: no such claim was asked")
            continue
        out += claim_problems(p, asked[p.statement_id], heads, fixed)
    out += [f"{sid}: answer this claim" for sid in asked if sid not in given]
    return out


def person_choices(decisions: dict[str, Any], by: dict[str, str]) -> dict[str, PersonChoice]:
    """The researcher's bank choices at the lock, by statement id, from the plan decisions."""
    out = {}
    for item_id, d in decisions.items():
        if not (d.claim_type or d.modifiers):
            continue
        sid = item_id.split(":", 1)[1] if ":" in item_id else item_id
        out[sid] = PersonChoice(
            claim_type=d.claim_type, modifiers=dict(d.modifiers), by=by.get(item_id, "researcher")
        )
    return out


def questions(
    bank: Bank, first: BankClaims, statements: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """What the model is asked for each claim: its type when code left it open, and each modifier
    the record did not answer and the researcher did not decide. A modifier that raises the
    level is asked too, so the researcher sees what the record shows before confirming it."""
    types = {c["id"] for c in bank.entries("claim-types")}
    modifiers = {m["id"]: m for m in bank.entries("evidence-modifiers")}
    order = list((matrix_for(bank, first.discipline) or {}).get("modifiers") or [])
    asked: dict[str, dict[str, Any]] = {}
    for claim in first.claims:
        settled = {
            m.modifier
            for m in claim.modifiers
            if m.source == "person" or (m.source == "code" and m.modifier in CODE_MODIFIERS)
        }
        open_ = [m for m in order if m not in settled and m != NEVER_FROM_LOCK and m in modifiers]
        options = (
            (claim.claim_type.options or sorted(types)) if claim.claim_type.value is None else []
        )
        if not open_ and not options:
            continue
        st = statements[claim.statement_id]
        asked[claim.statement_id] = {
            "statement_id": claim.statement_id,
            "type": claim.type,
            "role": claim.role,
            "claim": st.approved_text or st.text,
            "claim_type": claim.claim_type.value,
            "options": options,
            "modifiers": [
                {
                    "id": m,
                    "name": modifiers[m]["name"],
                    "direction": modifiers[m]["direction"],
                    "question": modifiers[m]["question"],
                    "description": modifiers[m]["description"],
                    "applies_to": applies_to(modifiers[m]["description"]),
                }
                for m in open_
            ],
        }
    return asked


def _runs(ids: list[str], of: dict[str, str]) -> dict[str, int]:
    """The runs a result was computed from, counted by treatment: which run is which changes no
    reading of a claim, how many there are of each may."""
    return dict(Counter(of.get(r, r) for r in ids))


def _plan_of_runs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The run plan by treatment: how many jobs, at which levels, over which seeds and splits."""
    by: dict[str, list[dict[str, Any]]] = {}
    for job in jobs:
        by.setdefault(job["treatment_id"], []).append(job)
    return [
        {
            "treatment_id": tid,
            "jobs": len(mine),
            "levels": {
                k: sorted({str((j.get("levels") or {}).get(k)) for j in mine}, key=natural)
                for k in dict.fromkeys(k for j in mine for k in j.get("levels") or {})
            },
            "seeds": sorted({j["seed"] for j in mine if j.get("seed") is not None}),
            "splits": sorted({j["split_id"] for j in mine if j.get("split_id")}, key=natural),
        }
        for tid, mine in by.items()
    ]


def natural(text: str) -> list[Any]:
    """The order a person lists names in: "2" before "10"."""
    return [(int(x), "") if x.isdigit() else (0, x) for x in re.split(r"(\d+)", text)]


def rounded(value: Any) -> Any:
    """A record with its numbers at five significant digits, more than any table prints."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


def claims_record(pkg: ExperimentResultPackage) -> dict[str, Any]:
    """The record a reader of the claims' evidence reads: the plan, the design, the results
    without their observations and without the cells of Table 1 (its group counts stay), the
    provenance and the quality of the run. The runs are counted, not listed, and what the record
    repeats or leaves empty is not said: with every run id beside every result it was the longest
    part of the longest prompts of the stage (COIL run b3be2513: 165,676 characters, half of them
    run ids and empty fields)."""
    record = pkg.model_dump(
        mode="json",
        include={"protocol", "design", "results", "provenance", "quality"},
        exclude={"results": {"observations", "checks"}},
    )
    of_job = {j.job_id: j.treatment_id for j in pkg.design.jobs}
    treatment = {r.run_id: of_job.get(r.job_id, r.job_id) for r in pkg.execution.runs}
    results = record.get("results") or {}
    results["descriptives"] = [
        d for d in results.get("descriptives") or [] if beside_table_one(d["descriptive_id"])
    ]
    results["checks"] = checks_brief(pkg.results.checks)
    for item in [*results["descriptives"], *(results.get("comparisons") or [])]:
        item["runs"] = _runs(item.pop("run_ids", None) or [], treatment)
    record["design"]["jobs"] = _plan_of_runs(record["design"].get("jobs") or [])
    return said_once(rounded(without_empties(record)))


def read_claims(
    ctx: RunContext,
    evidence: Any,
    statements: dict[str, Any],
    main: str | None,
    supports: dict[str, list[str]],
    strength: dict[str, str],
    person: dict[str, PersonChoice],
    accepted_by: str,
    only: set[str],
) -> BankClaims | None:
    """The claims as the bank reads them, or None for a run without a bank snapshot."""
    frame = bank_frame_of(ctx)
    if frame is None:
        return None
    bank = Bank.from_frame(frame)
    pkg = evidence.pkg

    def compute(proposals: dict[str, ClaimProposal]) -> BankClaims:
        return bank_claims(
            bank,
            frame.blueprint,
            pkg,
            statements,
            main,
            supports,
            strength,
            chosen_designs={k: v.model_dump() for k, v in frame.designs.items()},
            proposals=proposals,
            person=person,
            accepted_by=accepted_by,
            only=only,
        )

    first = compute({})
    asked = questions(bank, first, statements)
    if not asked:
        return first
    heads = record_heads(pkg)
    fixed = remedied(pkg)
    types = [t for t in bank.entries("claim-types")]
    record = claims_record(pkg)
    shared = {
        "kind": "bank_claims",
        "designs": [d.model_dump(mode="json") for d in first.designs],
        "record": record,
        "ledger": reading_lines(evidence),
        "case": case_of(ctx).intent.text,
    }

    def one(sid: str):
        """One claim read: its writer, then a second reader who never wrote it on each "yes" that
        lowers its evidence; what that reader does not find borne out is put to the writer again
        once. A claim is read against the record, never against another claim."""
        mine = {sid: asked[sid]}
        task = {
            **shared,
            "claims": [asked[sid]],
            "claim_types": [
                {"id": t["id"], "name": t["name"], "definition": t.get("definition", "")}
                for t in types
                if t["id"] in asked[sid]["options"]
            ],
        }
        down = {m["id"] for m in asked[sid]["modifiers"] if m["direction"] != "up"}

        def propose(name: str, extra: dict[str, Any]) -> Proposals:
            result, _ = ask(
                ctx,
                name,
                role="stage",
                system=BANK_CLAIMS,
                task={**task, **extra},
                schema=Proposals,
                check=lambda p, _final: proposal_problems(p, mine, heads, fixed),
            )
            return result

        def job() -> tuple[Proposals, list[ModifierCheck]]:
            result = propose(f"bank-claims-{sid}", {})
            refused = modifier_checks(ctx, f"bank-claims-check-{sid}", mine, result, down, record)
            if refused:
                told = [f"{c.statement_id}: {c.modifier}: {c.reason}" for c in refused]
                result = propose(f"bank-claims-again-{sid}", {"reader_findings": told})
                refused = modifier_checks(
                    ctx, f"bank-claims-check-again-{sid}", mine, result, down, record
                )
            return result, refused

        return job

    answers = side_by_side(ctx, [one(sid) for sid in asked])
    result = Proposals(
        claims=[
            p
            for sid, (got, _) in zip(asked, answers, strict=True)
            for p in got.claims
            if p.statement_id == sid
        ]
    )
    refused = [c for _, off in answers for c in off]
    # What the reader still does not find borne out is left open, never taken.
    off = {(c.statement_id, c.modifier) for c in refused}
    # A claim whose answer still breaks the shape after the last try keeps everything open.
    good = {
        p.statement_id: p.model_copy(
            update={
                "modifiers": [
                    m.model_copy(update={"answer": "unknown"})
                    if (p.statement_id, m.modifier) in off
                    else m
                    for m in p.modifiers
                ]
            }
        )
        for p in result.claims
        if p.statement_id in asked and not claim_problems(p, asked[p.statement_id], heads, fixed)
    }
    read = compute(good)
    return read.model_copy(
        update={
            "reader": [
                f"{c.statement_id}: {c.modifier} left open: a second reader found {c.reason}"
                for c in refused
            ]
        }
    )


def modifier_checks(
    ctx: RunContext,
    name: str,
    asked: dict[str, dict[str, Any]],
    proposals: Proposals,
    down: set[str],
    record: dict[str, Any],
) -> list[ModifierCheck]:
    """Each "yes" that lowers a claim's evidence, as a reader who never wrote it reads it against
    the claim's wording and the record: the ones it does not find borne out."""
    items = []
    for p in proposals.claims:
        if p.statement_id not in asked:
            continue
        given = {m["id"]: m for m in asked[p.statement_id]["modifiers"]}
        for m in p.modifiers:
            if m.answer == "yes" and m.modifier in down and m.modifier in given:
                items.append(
                    {
                        "statement_id": p.statement_id,
                        "claim": asked[p.statement_id]["claim"],
                        "type": asked[p.statement_id]["type"],
                        "modifier": m.modifier,
                        "question": given[m.modifier]["question"],
                        "description": given[m.modifier]["description"],
                        "applies_to": given[m.modifier]["applies_to"],
                        "answer": "yes",
                        "reason": m.reason,
                        "where": m.where,
                    }
                )
    if not items:
        return []
    want = {(i["statement_id"], i["modifier"]) for i in items}

    def check(out: ModifierChecks, _final: bool) -> list[str]:
        # a reading of what nobody gave is read by no one (below)
        got = {(c.statement_id, c.modifier): c for c in out.checks}
        problems = [f"read {sid}: {mod}" for sid, mod in sorted(want - set(got))]
        problems += [
            f"{sid}: {mod}: say what you read"
            for (sid, mod), c in got.items()
            if (sid, mod) in want and not c.reason
        ]
        return problems

    out, _ = ask(
        ctx,
        name,
        role="review",
        system=BANK_CLAIMS_CHECK,
        task={"kind": "bank_claims_check", "items": items, "record": record},
        schema=ModifierChecks,
        check=check,
    )
    return [c for c in out.checks if (c.statement_id, c.modifier) in want and not c.holds]


def _source(source: str | None, where: str) -> str:
    if source is None:
        return "open"
    return f"{source}, {where}" if where else source


def bank_view(read: BankClaims) -> list[str]:
    """The claims as the bank reads them, for the researcher at the lock: each part with where it
    came from, the level and why, and what is still open (WB-401 to WB-406, WB-503, WB-504)."""
    out = [
        "",
        f"## Writing Bank: claim strength (release {read.release}, matrix read for "
        f"{read.discipline})",
        "",
        "Advice: the evidence types and modifiers of the bank are drafts, so the bank's level "
        "only suggests; the ceiling above still decides how strongly a claim is worded.",
        "",
        "### Designs",
        "",
    ]
    for d in read.designs:
        picked = f"{d.design} / {d.evidence_type or 'evidence type open'}" if d.design else "open"
        out.append(f"- {d.method}: {picked} ({_source(d.source, d.where)}): {d.reason}")
        if d.options and not (d.design and d.evidence_type):
            out.append(f"  - choose one of: {', '.join(d.options)}")
    out += ["", "### Claims", ""]
    for c in read.claims:
        level = (
            f"bank {c.bank_strength}, logos {c.logos_strength}, so at most {c.final_strength}"
            if c.bank_strength
            else f"no bank level; logos {c.logos_strength}"
        )
        out.append(f"- **{c.statement_id}** ({c.role} claim, {c.type}): {level}")
        out.append(
            f"  - claim type: {c.claim_type.value or 'open'} "
            f"({_source(c.claim_type.source, c.claim_type.where)})"
            + (f": {c.claim_type.reason}" if c.claim_type.reason else "")
        )
        if c.claim_type.value is None and c.claim_type.options:
            out.append(f"    - choose one of: {', '.join(c.claim_type.options)}")
        out.append(
            f"  - evidence: {c.evidence.value or 'open'} "
            f"({_source(c.evidence.source, c.evidence.where)}): {c.evidence.reason}"
        )
        if c.allowed:
            e = c.allowed["evidence"]
            out.append(
                f"  - evidence level: {e['start']} from the evidence type, {e['effective']} after "
                f"the modifiers (net {e['net']})"
            )
        quiet: dict[str, list[str]] = {}
        for m in c.modifiers:
            if m.applies or m.source == "person" or m.modifier in CODE_MODIFIERS:
                mark = "applies" if m.applies else "does not apply"
                out.append(f"  - {m.modifier}: {mark} ({_source(m.source, m.where)}): {m.reason}")
            else:
                quiet.setdefault(m.reason if m.source == "code" else "", []).append(m.modifier)
        for why, ids in quiet.items():
            out.append(
                f"  - not applied: {', '.join(ids)}"
                + (
                    f" ({why})"
                    if why
                    else f" (proposed, with the field each answer rests on in {BANK_CLAIMS_FILE})"
                )
            )
        for r in c.reasons:
            params = ", ".join(f"{k} {v}" for k, v in (r.get("params") or {}).items())
            out.append(f"  - reason {r['code']} ({r.get('ref', '')}): {params}")
        for q in c.requires:
            state = (
                ("met" if q.met else "not met") if q.checked_by == "code" else "for the reviewer"
            )
            out.append(f"  - the cell requires: {q.text} ({state})")
        if c.missing:
            out.append(f"  - **still open:** {'; '.join(c.missing)}")
    return out
