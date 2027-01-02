"""The Writing Bank in the writing of each section, and the trace of each sentence (logos spec 11,
WB-303, WB-601, WB-611 to WB-617, WB-701 to WB-704).

Runs only when the run has a bank snapshot. A writer is given the bank's guidance next to logos's
own: logos's contracts, statements, rules and checks come first and are never relaxed (WB-614).
"""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext

from logos_writing.bank.claims import BankClaim, BankClaims, lower
from logos_writing.bank.data import Bank
from logos_writing.bank.guidance import conflicts, paper_rules, section_guidance, step_techniques
from logos_writing.bank.mapping import steps_of
from logos_writing.bank.threats import record_design
from logos_writing.bank.wording import declaration_purposes
from logos_writing.paper import Paper, ParagraphContract
from logos_writing.steps.bank_claims import BANK_CLAIMS_FILE
from logos_writing.steps.common import bank_frame_of

#: Each sentence's trace, beside the paper it traces.
TRACE_FILE = "BankTrace.json"
#: The section writer's instructions for the bank's guidance, added only when a run has one.
BANK_GUIDE = """
The task's "bank" gives the Writing Bank's guidance for this section (release "release"), and
"bank_paper" its rules for the whole paper. "section_rules" hold for the whole section; each move
lists the bank steps it draws on, each with its frames, rules and overclaims.
- A rule whose "use" is "rule" is followed; a "suggestion" is advice, taken where it fits the
  contracts. A rule "enforced_by_logos" is checked by code, as the rules above word it.
- Where two rules pull apart ("conflicts"), follow the one that "wins"; with no winner, follow the
  paragraph's contract.
- A frame is the shape of a sentence, never a sentence to copy: fill it from the statements and
  the ledger. A step's "frames" serve a paragraph that carries no rated claim; under
  "paragraphs", a paragraph that carries one has its own, at no more than its "strength". An
  overclaim's "problem" is a sentence to avoid, and its "rewrite" the safer shape.
- The contracts, the statements, the ledger and every rule above come first: where the bank
  differs from them, they win.
- "words" are approved words of the field with their sense and a use: hints, never words to
  force into a sentence.
- step: for each sentence, the id of the one bank step it does, from the steps of its paragraph's
  moves; empty when its moves list none.
"""


def bank_claims_of(ctx: RunContext) -> BankClaims | None:
    if not ctx.exists("evaluate", BANK_CLAIMS_FILE):
        return None
    return BankClaims.model_validate(ctx.read_json("evaluate", BANK_CLAIMS_FILE))


def _bank(ctx: RunContext) -> tuple[Bank, Any] | None:
    frame = bank_frame_of(ctx)
    if frame is None:
        return None
    return Bank.from_frame(frame), frame


def declarations_asked(ctx: RunContext) -> dict[str, str]:
    """What the bank says each declaration states, by declaration type; empty without a bank."""
    got = _bank(ctx)
    return declaration_purposes(got[0]) if got else {}


def paper_brief(ctx: RunContext) -> dict[str, Any] | None:
    """The rules of the whole paper, once, for every writer (WB-611a)."""
    got = _bank(ctx)
    if got is None:
        return None
    bank, frame = got
    rules = paper_rules(bank, frame.journal_id, frame.blueprint)
    return {
        "release": bank.release,
        "rules": rules,
        "conflicts": conflicts(bank, rules),
    }


def claims_by_paragraph(
    contracts: list[ParagraphContract], read: BankClaims | None, strength: dict[str, str]
) -> dict[str, tuple[list[str], list[BankClaim]]]:
    """Each paragraph's moves and the rated claims it carries, each at no more than the strength
    the section is written at now (a Discussion written one step weaker lowers it)."""
    if read is None:
        return {}
    by_id = {c.statement_id: c for c in read.claims}
    out: dict[str, tuple[list[str], list[BankClaim]]] = {}
    for c in contracts:
        claims = []
        for sid in c.statements:
            claim = by_id.get(sid)
            if claim is None:
                continue
            now = strength.get(sid, claim.final_strength)
            claims.append(
                claim.model_copy(update={"final_strength": lower(claim.final_strength, now)})
            )
        if claims:
            out[c.paragraph_id] = (list(c.moves), claims)
    return out


def section_brief(
    ctx: RunContext,
    section_id: str,
    contracts: list[ParagraphContract],
    strength: dict[str, str],
) -> dict[str, Any] | None:
    """What the bank tells this section's writer, or None for a run without a snapshot."""
    got = _bank(ctx)
    if got is None:
        return None
    bank, frame = got
    moves = [m for c in contracts for m in c.moves]
    guide = section_guidance(
        bank,
        frame.journal_id,
        frame.blueprint,
        section_id,
        moves,
        claims_by_paragraph(contracts, bank_claims_of(ctx), strength),
        paper=[r["id"] for r in paper_rules(bank, frame.journal_id, frame.blueprint)],
    )
    # The steps the section's plan chose not to take are not written: each sentence names one
    # its plan took, or one the genre always expects.
    skipped = skipped_steps(ctx, section_id)
    if skipped:
        guide = {
            **guide,
            "moves": [
                {**m, "steps": [s for s in m["steps"] if s["step"] not in skipped]}
                for m in guide["moves"]
            ],
        }
    table = technique_table(ctx)
    if table is not None:
        guide = _read_techniques(guide, section_id, table)
    return {
        "release": bank.release,
        **{k: v for k, v in guide.items() if k != "all_rules"},
        "words": words_for(bank, section_id),
        **({"steps_not_taken": sorted(skipped)} if skipped else {}),
    }


def technique_items(
    ctx: RunContext,
    planned: list[dict[str, Any]],
    choices: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """The bank's techniques of every step the plan's sections take, each with its section and
    step, for a reader to say which apply. ``planned``: the paragraphs of the plan with their
    section and moves; ``choices``: each section's choice of the steps that are not obligatory.
    Empty for a run without a snapshot."""
    got = _bank(ctx)
    if got is None:
        return []
    bank, frame = got
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for p in planned:
        section = p["section_id"]
        skipped = {c["step"] for c in choices.get(section, []) if not c.get("take")}
        for move in p.get("moves") or []:
            for step_id in steps_of(section, move, frame.blueprint):
                if step_id in skipped:
                    continue
                for t in step_techniques(bank, step_id):
                    if (section, step_id, t["id"]) in seen:
                        continue
                    seen.add((section, step_id, t["id"]))
                    entry = bank.get("techniques", t["id"]) or {}
                    out.append(
                        {
                            **{k: t[k] for k in ("id", "name", "principle", "how")},
                            "status": entry.get("status"),
                            "section": section,
                            "step": step_id,
                        }
                    )
    return out


def technique_table(ctx: RunContext) -> list[dict[str, Any]] | None:
    """The reading of the techniques, or None for a run planned before it was read."""
    from logos_writing.technique_reading import TECHNIQUE_TABLE

    if not ctx.exists("contracts", TECHNIQUE_TABLE):
        return None
    return list(ctx.read_json("contracts", TECHNIQUE_TABLE).get("techniques") or [])


def _read_techniques(guide: dict[str, Any], section_id: str, table: list[dict]) -> dict:
    """The guide with only the techniques the reading found to apply at each step, each with
    its ground: one that does not apply, or whose reading is unclear, is not given."""
    from logos_writing.technique_reading import applying

    moves = []
    for m in guide["moves"]:
        steps = []
        for s in m["steps"]:
            kept = applying(table, section_id, s["step"])
            steps.append(
                {
                    **s,
                    "techniques": [
                        {**t, "ground": kept[t["id"]]["ground"]}
                        for t in s.get("techniques") or []
                        if t["id"] in kept
                    ],
                }
            )
        moves.append({**m, "steps": steps})
    return {**guide, "moves": moves}


def step_plan(ctx: RunContext) -> dict[str, list[dict[str, Any]]]:
    """Each section's choice of the venue's steps that are not obligatory, as its plan made it;
    empty for a run planned before the plan chose them."""
    from logos_writing.steps.contracts import STEP_PLAN

    if not ctx.exists("contracts", STEP_PLAN):
        return {}
    return (ctx.read_json("contracts", STEP_PLAN) or {}).get("sections") or {}


def skipped_steps(ctx: RunContext, section_id: str) -> set[str]:
    return {c["step"] for c in step_plan(ctx).get(section_id, []) if not c.get("take")}


#: The bank's section a logos section reads as (Q-B1): Limitations is part of the Discussion.
BANK_SECTION = {"limitations": "discussion", "data": "methods"}


def words_for(bank: Bank, section_id: str) -> list[dict[str, Any]]:
    """The approved vocabulary the bank exemplifies in this section, as word hints (WB-621):
    each word with its sense and one use."""
    section = BANK_SECTION.get(section_id, section_id)
    out = []
    for v in bank.entries("vocabulary"):
        if v.get("status") != "approved":
            continue
        uses = [e for e in v.get("examples") or [] if e.get("section") == section]
        if not uses:
            continue
        out.append(
            {
                "word": v["lemma"],
                "pos": v.get("pos"),
                "sense": v.get("gloss"),
                "use": uses[0].get("text") or uses[0].get("example") or "",
            }
        )
    return sorted(out, key=lambda w: w["word"])


def frames_for(step: dict[str, Any] | None, paragraph_id: str) -> list[dict[str, Any]]:
    """The frames a paragraph was given at a step: its own at its claims' cap, else the step's."""
    if not step:
        return []
    own = next((p for p in step.get("paragraphs", []) if p["paragraph_id"] == paragraph_id), None)
    return (own or step)["frames"]


def paragraph_steps(brief: dict[str, Any] | None, contract: ParagraphContract) -> list[str]:
    if not brief:
        return []
    moves = {m["move"]: [s["step"] for s in m["steps"]] for m in brief["moves"]}
    return list(dict.fromkeys(s for m in contract.moves for s in moves.get(m, [])))


def settle_steps(brief: dict[str, Any] | None, draft: Any, contracts: list[ParagraphContract]):
    """Name the step of each sentence whose paragraph leaves no choice: the one step its moves
    draw on, or none where they draw on none. A writer is asked only where there is a step to
    choose; what code knows it fills in, and the trace holds the same step either way."""
    if not brief:
        return
    of = {c.paragraph_id: c for c in contracts}
    for p in draft.paragraphs:
        contract = of.get(p.paragraph_id)
        if contract is None:
            continue
        steps = paragraph_steps(brief, contract)
        if len(steps) > 1:
            continue
        for s in p.sentences:
            s.step = steps[0] if steps else ""


def step_problems(brief: dict[str, Any] | None, draft: Any, contracts: list[ParagraphContract]):
    """Each sentence that names no step of its paragraph's moves, for the writer to name (the
    trace needs it, WB-702). Asked again, never held against the section on the last try."""
    if not brief:
        return []
    of = {c.paragraph_id: c for c in contracts}
    out = []
    for p in draft.paragraphs:
        contract = of.get(p.paragraph_id)
        if contract is None:
            continue
        steps = paragraph_steps(brief, contract)
        for i, s in enumerate(p.sentences, start=1):
            if steps and s.step not in steps:
                out.append(
                    f"{p.paragraph_id} sentence {i}: name the bank step it does, one of {steps}"
                )
            elif not steps and s.step:
                out.append(
                    f"{p.paragraph_id} sentence {i}: its moves list no bank step; leave step empty"
                )
    return out


def trace(
    ctx: RunContext,
    paper: Paper,
    contracts: list[ParagraphContract],
    strength: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Each sentence's trace (WB-702): the release, its section, move and step, the rules and
    overclaims given at that step with the status of each, and the claims it carries with their
    type, evidence, modifiers and level. A sentence code wrote rests on the record, not the bank
    (WB-704)."""
    got = _bank(ctx)
    if got is None:
        return None
    bank, frame = got
    read = bank_claims_of(ctx)
    by_claim = {c.statement_id: c for c in read.claims} if read else {}
    of = {c.paragraph_id: c for c in contracts}
    status = {}

    def state(collection: str, entry_id: str) -> dict[str, Any]:
        key = (collection, entry_id)
        if key not in status:
            e = bank.get(collection, entry_id) or {}
            status[key] = {
                "id": entry_id,
                "status": e.get("status"),
                "verification": e.get("verification"),
            }
        return status[key]

    briefs: dict[str, dict[str, Any] | None] = {}
    out = []
    for section in paper.sections:
        mine = [c for c in contracts if c.paragraph_id.startswith(f"{section.section_id}-")]
        if section.section_id not in briefs:
            briefs[section.section_id] = (
                section_brief(ctx, section.section_id, mine, strength or {}) if mine else None
            )
        brief = briefs[section.section_id]
        steps = {
            s["step"]: (m["move"], s) for m in (brief or {}).get("moves", []) for s in m["steps"]
        }
        for p in section.paragraphs:
            contract = of.get(p.paragraph_id)
            for i, s in enumerate(p.sentences, start=1):
                sid = f"{p.paragraph_id}.s{i}"
                if s.origin == "code":
                    # Code's sentence rests on the record; it still does the steps of its move.
                    done = (
                        {
                            "move": p.move,
                            "steps": steps_of(section.section_id, p.move, frame.blueprint),
                        }
                        if p.move
                        else {"steps": paragraph_steps(brief, contract)}
                        if contract
                        else {}
                    )
                    out.append(
                        {"sentence": sid, "source": "record", "section": section.section_id, **done}
                    )
                    continue
                candidates = paragraph_steps(brief, contract) if contract else []
                step = s.step if s.step in steps else None
                move, info = steps.get(step, (None, None)) if step else (None, None)
                out.append(
                    {
                        "sentence": sid,
                        "source": "model",
                        "release": bank.release,
                        "section": section.section_id,
                        "moves": list(contract.moves) if contract else [],
                        "move": move,
                        "step": step,
                        **({"step_candidates": candidates} if step is None else {}),
                        "frames": [f["id"] for f in frames_for(info, p.paragraph_id)],
                        # The level the paragraph's claims may take at this step, after the step's
                        # rule caps (WB-501 step 5).
                        "step_strength": next(
                            (
                                x["strength"]
                                for x in (info or {}).get("paragraphs", [])
                                if x["paragraph_id"] == p.paragraph_id
                            ),
                            None,
                        ),
                        "rules": [
                            {**state("rules", r["id"]), "use": r["use"]}
                            for r in (info or {}).get("rules", [])
                        ],
                        "overclaims": [
                            state("overclaims", o["id"]) for o in (info or {}).get("overclaims", [])
                        ],
                        "claims": [
                            {
                                "statement": x,
                                "claim_type": by_claim[x].claim_type.model_dump(mode="json"),
                                "evidence": by_claim[x].evidence.model_dump(mode="json"),
                                "modifiers": [
                                    m.model_dump(mode="json")
                                    for m in by_claim[x].modifiers
                                    if m.applies
                                ],
                                "cell": (by_claim[x].allowed or {}).get("evidence"),
                                "matrix": (by_claim[x].allowed or {}).get("matrix"),
                                "bank_strength": by_claim[x].bank_strength,
                                "final_strength": by_claim[x].final_strength,
                            }
                            for x in s.statements
                            if x in by_claim
                        ],
                    }
                )
    paper_level = paper_rules(bank, frame.journal_id, frame.blueprint)
    abstract = [
        {"sentence": f"abstract.s{i}", "section": "abstract", "step": step}
        for i, step in enumerate(paper.abstract_steps, start=1)
    ]
    return {
        "release": bank.release,
        # What each section's plan took of the venue's steps that are not obligatory, and why.
        "step_plan": step_plan(ctx),
        **({"abstract": abstract} if abstract else {}),
        "content_hash": bank.content_hash,
        "bank_commit": frame.release.bank_commit,
        # Given to every sentence of the paper, and of each section, once here.
        "paper_rules": [{**state("rules", r["id"]), "use": r["use"]} for r in paper_level],
        "section_rules": {
            k: [{**state("rules", r["id"]), "use": r["use"]} for r in b["section_rules"]]
            for k, b in briefs.items()
            if b
        },
        "sentences": out,
        "untraced": [t["sentence"] for t in out if t["source"] == "model" and not t.get("step")],
    }


#: The front's writer instructions for the bank's guidance, added only when a run has one.
FRONT_GUIDE = """
"bank_front" gives the Writing Bank's rules for the title and the abstract (release "release"),
and "bank_paper" its rules for the whole paper: a "rule" is followed, a "suggestion" taken where
it fits; a rule "enforced_by_logos" is checked by code. The instructions above come first.
"""


def front_brief(ctx: RunContext) -> dict[str, Any] | None:
    """The rules of the venue's title and abstract steps, and of those sections, once."""
    got = _bank(ctx)
    if got is None:
        return None
    from logos_writing.bank.guidance import ordered, reach_of
    from logos_writing.bank.wording import compute_wording, step_of

    bank, frame = got
    found: dict[str, list[dict[str, Any]]] = {"title": [], "abstract": []}
    for section in frame.blueprint.get("sections") or []:
        for st in section.get("steps") or []:
            bank_move, _ = step_of(bank, st["id"])
            if bank_move["section"] not in found:
                continue
            wording = compute_wording(bank, {"step": st["id"], "journal": frame.journal_id})
            found[bank_move["section"]] += [
                r
                for r in wording["rules"]
                if reach_of(bank, r, st["id"], bank_move["section"]) != "paper"
            ]
    return {"release": bank.release, **{k: ordered(bank, v) for k, v in found.items()}}


#: The run's checklist of what the bank's rules found, beside the paper.
CHECKS_FILE = "BankChecks.json"


def _sentences_of(section: Any, contracts: list[ParagraphContract], brief: dict | None):
    """The model's sentences of a section, each with its locator, text and steps: the step it
    names, else the steps its paragraph's moves draw on."""
    of = {c.paragraph_id: c for c in contracts}
    out = []
    for p in section.paragraphs:
        contract = of.get(p.paragraph_id)
        candidates = set(paragraph_steps(brief, contract)) if contract else set()
        for i, s in enumerate(p.sentences, start=1):
            if s.origin == "code":
                continue
            out.append((f"{p.paragraph_id}.s{i}", s, {s.step} if s.step else candidates))
    return out


def block_problems(
    ctx: RunContext, section_id: str, draft: Any, contracts: list[ParagraphContract], brief
) -> list[str]:
    """What an approved mechanical rule of the bank blocks in a section's writing: code alone
    checks it, so the writer fixes it (WB-613, WB-624)."""
    if not brief:
        return []
    got = _bank(ctx)
    if got is None:
        return []
    from logos_writing.bank.checks import phrase_findings

    sentences = [(loc, s.text, steps) for loc, s, steps in _sentences_of(draft, contracts, brief)]
    return [
        f"{f['locator']}: the Writing Bank's approved rule {f['rule']} says to avoid "
        f"“{f['phrase']}”: {f['statement']}"
        for f in phrase_findings(got[0], section_id, sentences)
        if f["verdict"] == "block"
    ]


def paper_checks(
    ctx: RunContext, paper: Paper, contracts: list[ParagraphContract]
) -> dict[str, Any] | None:
    """The bank's checks on the written paper, for the run's checklist: every phrase a rule says
    to avoid (blocked, for the reviewer, or a warning) and every word stronger than its claim
    may take (a warning)."""
    got = _bank(ctx)
    if got is None:
        return None
    from logos_writing.bank.checks import lexical_findings, phrase_findings

    bank, _ = got
    read = bank_claims_of(ctx)
    level = {c.statement_id: c.final_strength for c in read.claims} if read else {}
    order = ("none", "suggest", "indicate", "show")
    phrases: list[dict[str, Any]] = []
    words: list[dict[str, Any]] = []
    for section in paper.sections:
        mine = [c for c in contracts if c.paragraph_id.startswith(f"{section.section_id}-")]
        brief = section_brief(ctx, section.section_id, mine, {}) if mine else None
        sentences = _sentences_of(section, mine, brief)
        phrases += phrase_findings(
            bank, section.section_id, [(loc, s.text, steps) for loc, s, steps in sentences]
        )
        rows = []
        for loc, s, _ in sentences:
            levels = [level[x] for x in s.statements if x in level]
            rows.append((loc, s.text, min(levels, key=order.index) if levels else None))
        words += lexical_findings(bank, rows)
    return {
        "release": bank.release,
        "phrases": phrases,
        "words": words,
        "claims_open": read.open if read else [],
        "untraced": [],
    }


#: The bank entries each kind of check rests on (logos spec 11, WB-608): a check of severity
#: error blocks only when every one of these is approved, and a venue's requirements count as
#: approved when none is unverified.
RESTS_ON: dict[str, tuple[str, ...]] = {
    "obligatory-moves": ("moves", "section-types", "paper-templates"),
    "claim-placement": ("moves",),
    "questions-answered": ("framing-types", "claim-types"),
    "limitations-discussed": ("moves",),
    "reporting-standards": ("standards", "venue requirements"),
    "declarations": ("declaration-types", "venue requirements"),
    "qualifier-within-cap": (
        "matrix",
        "evidence-levels",
        "evidence-types",
        "evidence-modifiers",
        "styles",
    ),
}
#: The inputs logos does not hold (WB-607): each check that needs one reports it missing, never
#: passed. Standards met and declarations answered are the researcher's, at the run's checklist.
MISSING_INPUT = {
    "objectives-covered": "logos does not link a claim to the objective it covers",
    "gap-contribution-fit": "logos does not type the gap or the expected contribution",
    "reporting-standards": "the standards met are confirmed by the researcher at the checklist",
    "declarations": "the declarations are answered by the researcher at the checklist",
}


def _approved(bank: Bank, frame: Any, kinds: tuple[str, ...]) -> list[str]:
    """The kinds among ``kinds`` that are not all approved."""
    out = []
    for kind in kinds:
        if kind == "venue requirements":
            reqs = (bank.get("journals", frame.journal_id) or {}).get("requirements") or []
            if any(r.get("verification") in (None, "unverified") for r in reqs):
                out.append(kind)
        elif any(e.get("status") != "approved" for e in bank.entries(kind)):
            out.append(kind)
    return out


def convergence(ctx: RunContext, contracts: list[ParagraphContract]) -> dict[str, Any] | None:
    """The bank's convergence checks on the paper's plan (WB-606 to WB-608), for a run with a
    snapshot and claims read against the matrix."""
    got = _bank(ctx)
    read = bank_claims_of(ctx)
    if got is None or read is None:
        return None
    from logos_writing.steps.common import frame_of

    paper_frame = frame_of(ctx)
    return convergence_of(
        got[0],
        got[1],
        read,
        paper_frame.statements,
        paper_frame.evidence.pkg,
        paper_frame.profile,
        contracts,
    )


def convergence_of(
    bank: Bank,
    frame: Any,
    read: BankClaims,
    statements: dict[str, Any],
    pkg: Any,
    profile: Any,
    contracts: list[ParagraphContract],
) -> dict[str, Any]:
    """The checks from what logos holds (WB-607): the claims as the bank reads them, the record's
    question, objective and hypotheses, the plan's limitations, and where the planned paragraphs
    put each of them."""
    from logos_writing.bank.converge import CHECKS, RUN_CHECKS, Placement, check_convergence
    from logos_writing.bank.mapping import FRONT_STEPS, steps_of

    spec = pkg.protocol.specification
    blueprint = frame.blueprint
    key_of = {st["id"]: f"{s['id']}/{st['id']}" for s in blueprint["sections"] for st in s["steps"]}
    placed: dict[str, list[str]] = {}
    filled: set[str] = set()
    # The title and abstract are always written, by the front writer; Data and Methods by code,
    # one paragraph for each of their moves.
    filled |= {key_of[s] for steps in FRONT_STEPS.values() for s in steps if s in key_of}
    for section in profile.sections:
        if section.section_id in ("data", "methods"):
            filled |= {
                key_of[s]
                for m in section.moves
                for s in steps_of(section.section_id, m, blueprint)
                if s in key_of
            }
    carried: set[str] = set()
    unplaced_moves: set[tuple[str, str]] = set()
    for c in contracts:
        section_id = c.paragraph_id.rsplit("-", 1)[0]
        carried |= set(c.statements)
        unplaced_moves |= {
            (section_id, m)
            for m in c.moves
            if not [x for x in steps_of(section_id, m, blueprint) if x in key_of]
        }
        keys = [
            key_of[s] for m in c.moves for s in steps_of(section_id, m, blueprint) if s in key_of
        ]
        filled |= set(keys)
        for sid in c.statements:
            placed.setdefault(sid, []).extend(keys)
    rated = {c.statement_id: c for c in read.claims}
    main = next((c for c in read.claims if c.role == "main"), None)
    order = [main] + [c for c in read.claims if c is not main] if main else list(read.claims)
    claims = [
        {
            "id": c.statement_id,
            "role": c.role,
            "text": (statements.get(c.statement_id).text or c.statement_id)
            if statements.get(c.statement_id)
            else c.statement_id,
            "claimType": c.claim_type.value,
            "evidenceType": c.evidence.value,
            "modifiers": [m.modifier for m in c.modifiers if m.applies],
        }
        for c in order
        if c is not None
    ]
    planned = [h for h in spec.hypotheses if h.status == "planned"]
    confirmatory = {
        h for a in spec.analyses if a.analysis_class == "confirmatory" for h in a.hypothesis_ids
    }
    causal = spec.claim_kind == "causal"
    meta = []
    for c in order:
        if c is None:
            continue
        st = statements.get(c.statement_id)
        stance = []
        if st is not None and st.hypothesis_id and st.status in ("supported", "contradicted"):
            stance.append(
                {
                    "id": st.hypothesis_id,
                    "stance": "supports" if st.status == "supported" else "refutes",
                }
            )
        tests = bool(st is not None and st.hypothesis_id in {h.hypothesis_id for h in planned})
        meta.append(
            {
                "claim": c.statement_id,
                **({"answers": "RQ1"} if c.role == "main" or tests else {}),
                "hypotheses": stance,
                "qualifier": BANK_OF_LOGOS[c.logos_strength],
            }
        )
    limitations = [
        s for s in statements.values() if s.type == "limitation" and s.statement_id in placed
    ]
    inputs = {
        "claims": claims,
        "framing": {
            "researchQuestions": [
                {
                    "id": "RQ1",
                    "text": spec.question,
                    **({"type": "fr.question-causal"} if causal else {}),
                }
            ],
            "objectives": [{"id": "OBJ1", "text": spec.objective}],
            "hypotheses": [
                {
                    "id": h.hypothesis_id,
                    "text": h.statement,
                    "rq": "RQ1",
                    **(
                        {"form": "fr.hypothesis-directional"}
                        if h.hypothesis_id in confirmatory
                        else {}
                    ),
                }
                for h in planned
            ],
        },
        "argument": {"claims": meta, "limitations": [{"text": s.text} for s in limitations]},
        "method": {
            # the design chosen at the frame, else the one the plan chose before the lock
            "design": next(
                (d.design for d in read.designs if d.method != "objective:ablation"), None
            )
            or record_design(pkg),
            "secondaryDesigns": [d.design for d in read.designs[1:] if d.design],
        },
    }

    def where(sid: str, prefer: str | None = None) -> str | None:
        """Where the plan puts a statement: the first of its places, or the first at the steps
        that should hold it (a limitation in the move that bounds the claims)."""
        keys = placed.get(sid) or []
        own = [k for k in keys if prefer and k.split("/", 1)[1].startswith(prefer)]
        return (own or keys or [None])[0]

    placement = Placement(
        filled=filled,
        claims={sid: where(sid) for sid in rated},
        limitations=[where(s.statement_id, "discussion.m4.") for s in limitations],
    )
    found = check_convergence(bank, blueprint, inputs, placement)
    # What logos's approved decisions already settle is told, never blocked (WB-614):
    # Related work is written only from literature cards, and reported, not required, where a
    # venue has it (Q-B16); a limitation logos's plan rules read beside the claim it bounds, in
    # the Discussion, is discussed there, outside the move the bank keeps for it (Q-B18).
    lims = {f"limitation/{i}": s.statement_id for i, s in enumerate(limitations)}
    has_related = any(c.paragraph_id.startswith("related_work-") for c in contracts)
    settled: dict[str, str] = {}
    for f in found:
        kind, _, rest = f["id"].partition("/")
        if (
            kind == "obligatory-moves"
            and rest.split("/")[-1].startswith("related_work.")
            and not (has_related)
        ):
            settled[f["id"]] = (
                "the paper joins several studies, so its Introduction holds the review of prior "
                "work, with what this move says of it (the setting review_in_introduction)"
                if profile.review_in_introduction
                else "the plan has no Related work (logos writes one from literature cards, where "
                "the frame has it); the venue's Related work is reported, not required (Q-B16)"
            )
        if kind == "limitations-discussed" and any(
            k.split("/", 1)[1].startswith("discussion.") for k in placed.get(lims.get(rest, ""), [])
        ):
            settled[f["id"]] = (
                f"{lims[rest]} is discussed in the Discussion beside the claim it bounds, where "
                "logos's approved plan rules read it (Q-B18)"
            )
    kinds = []
    for kind in RUN_CHECKS:
        severity, step = CHECKS[kind]
        mine = [f for f in found if f["id"].split("/", 1)[0] == kind]
        unapproved = _approved(bank, frame, RESTS_ON.get(kind, ()))
        missing = MISSING_INPUT.get(kind)
        open_ = [f for f in mine if f["id"] not in settled]
        blocks = severity == "error" and not unapproved and not missing and bool(open_)
        kinds.append(
            {
                "check": kind,
                "severity": severity,
                "step": step,
                "state": "missing input" if missing else ("found" if mine else "passed"),
                **({"missing": missing} if missing else {}),
                "verdict": "block" if blocks else "warn",
                **(
                    {"why_not_blocking": f"rests on entries not yet approved: {unapproved}"}
                    if severity == "error" and unapproved
                    else {}
                ),
                "findings": [] if missing else [f["id"] for f in mine],
                **(
                    {"settled": {f["id"]: settled[f["id"]] for f in mine if f["id"] in settled}}
                    if any(f["id"] in settled for f in mine)
                    else {}
                ),
            }
        )
    return {
        "checks": kinds,
        "not_run": {"journal-strength": "the bank has no measured journal profile (WB-625)"},
        # What no step of the venue's outline takes: told here, never dropped (WB-304).
        "unplaced_moves": [f"{s}/{m}" for s, m in sorted(unplaced_moves)],
        "unplaced_statements": sorted(x for x in carried if not placed.get(x)),
        "inputs": inputs,
    }


BANK_OF_LOGOS = {"none": "str.s0", "suggest": "str.s1", "indicate": "str.s2", "show": "str.s3"}


def plan_rows(ctx: RunContext, contracts: list[ParagraphContract]) -> list[Any]:
    """The bank's convergence checks as rows of the paragraph plan's scorecard: a check that
    blocks is a hard rule; one that only warns, or lacks an input, is a row to look at."""
    from logos_writing.checkpoints import Row

    found = convergence(ctx, contracts)
    if found is None:
        return []
    rows = []
    for c in found["checks"]:
        if c["state"] == "passed":
            continue
        if c["state"] == "missing input":
            note = f"not checked: {c['missing']}"
        else:
            settled = c.get("settled") or {}
            note = "; ".join(
                f + (f" (told, not blocking: {settled[f]})" if f in settled else "")
                for f in c["findings"]
            )
            if c.get("why_not_blocking"):
                note += f"; warns only, it {c['why_not_blocking']}"
        rows.append(
            Row(
                rule=f"bank-{c['check']}",
                kind="H" if c["verdict"] == "block" else "M",
                passed=False,
                note=note,
            )
        )
    got = _bank(ctx)
    if got is not None:
        rows += [
            Row(rule="move-weight", kind="M", passed=False, locator=where, note=note)
            for where, note in move_weight(got[1].blueprint, contracts)
        ]
    return rows


#: How many times the paragraphs of one of a section's moves may outnumber those of a move the
#: genre makes obligatory before a reviewer is asked to look at the balance (never a fault).
WEIGHT_RATIO = 3


def move_weight(blueprint: dict[str, Any], contracts: list[ParagraphContract]):
    """Each section whose plan gives one of the venue's moves several times the paragraphs of a
    move the genre makes obligatory there (a Discussion that bounds its claims at six times the
    length it explains them): where, and what to look at."""
    moves = {m["id"]: m for s in blueprint.get("sections") or [] for m in s.get("moves") or []}
    count: dict[str, dict[str, int]] = {}
    for c in contracts:
        section_id = c.paragraph_id.rsplit("-", 1)[0]
        done = {
            step.rsplit(".", 1)[0] for m in c.moves for step in steps_of(section_id, m, blueprint)
        }
        for move in done:
            count.setdefault(section_id, {}).setdefault(move, 0)
            count[section_id][move] += 1
    out = []
    for section_id, by_move in count.items():
        heavy = max(by_move, key=by_move.get)
        for move, n in by_move.items():
            if (
                move != heavy
                and moves.get(move, {}).get("expectation") == "obligatory"
                and by_move[heavy] >= WEIGHT_RATIO * n
            ):
                out.append(
                    (
                        section_id,
                        f"{heavy} ({moves.get(heavy, {}).get('name')}) has {by_move[heavy]} "
                        f"paragraphs and {move} ({moves[move].get('name')}), which the genre "
                        f"expects, has {n}: look at whether the paper does enough of {move}",
                    )
                )
    return out


#: The reviewer's instructions for the bank's rules, added only when a run has a snapshot.
BANK_REVIEW = """
"bank" gives the Writing Bank's rules for the part you read (release "release"), the rules of
the whole paper ("paper_rules": judge only what this part shows of them), and the signals code
found for its approved rules ("signals": a phrase an approved rule says to avoid, at a
sentence). A rule whose "use"
is "rule" is approved: when the text breaks it, raise an issue with category "bank:<rule id>"
(a signal code found is checked by you: raise it only when the sentence does break the rule). A
"suggestion" is advice: raise it as minor, with the same category, only where it would help.
Never raise a rule against what the paper's contracts, statements or record require.
"""


def review_signals(checks: dict[str, Any] | None, sections: tuple[str, ...]) -> list[dict]:
    """The signals a reviewer confirms: those of an approved heuristic or model rule only. A draft
    rule that is not met is a warning on the run's checklist, never a fix a reviewer asks for
    (WB-613)."""
    return [
        f
        for f in (checks or {}).get("phrases", [])
        if f["verdict"] == "review" and f["locator"].split("-", 1)[0] in sections
    ]


def review_brief(
    ctx: RunContext, paper: Paper, sections: tuple[str, ...], checks: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The bank's rules for the sections a reviewer reads (WB-611: the section's list at review;
    WB-612: a heuristic or model rule is read by a reviewer, with the rule's id), and the signals
    code found in them for the reviewer to confirm."""
    got = _bank(ctx)
    if got is None:
        return None
    from logos_writing.steps.common import planned_paragraphs

    contracts = [ParagraphContract.model_validate(p) for p in planned_paragraphs(ctx)]
    rules: dict[str, dict[str, Any]] = {}
    for section_id in sections:
        mine = [c for c in contracts if c.paragraph_id.startswith(f"{section_id}-")]
        if not mine:
            continue
        brief = section_brief(ctx, section_id, mine, {}) or {}
        for r in [
            *brief.get("section_rules", []),
            *(r for m in brief.get("moves", []) for s in m["steps"] for r in s["rules"]),
        ]:
            rules.setdefault(r["id"], r)
    paper_level = [
        r
        for r in paper_rules(got[0], got[1].journal_id, got[1].blueprint)
        if r.get("level") in PAPER_LEVELS
    ]
    if not rules and not paper_level:
        return None
    signals = review_signals(checks, sections)
    return {
        "release": got[0].release,
        "rules": list(rules.values()),
        # The whole paper's rules: judged only on what this part shows of them.
        "paper_rules": paper_level,
        "signals": signals,
    }


#: How a section's planner chooses among the venue's steps, added only when a run has a bank.
VENUE_STEPS = """\
"venue_steps" gives the steps of the venue's genre this section can do, each with what it is
for and how much the genre expects it ("expectation"). A step the genre makes obligatory is
always done. For each of the others, decide whether this paper does it, as an author who knows
the genre would: take a step where the record gives it something to carry (a result the reader
did not expect is a reason to address it; a decision the study serves, to draw its practical
implication), and leave out one the paper has nothing for. Give each choice in "steps" with its
reason from this paper's record, never from the genre alone.
"""
#: The paragraph planner's instructions for the bank's rules, added only when a run has one.
BANK_PLAN = (
    """
"bank_plan" gives the Writing Bank's rules for planning this section's paragraphs (release
"release"): its paragraph and section rules, the rules of the whole paper's plan, and the
venue's paragraph plan ("paragraphs": each type, what it does, the width its opening and closing
sentences take, and the bank steps its slots take). A "rule" is followed in the plan; a
"suggestion", and the venue's paragraph plan, where they fit the skeleton and its patterns.
The skeleton, its patterns, the statements and the rules above come first: where the bank
differs from them, they win.
"""
    + VENUE_STEPS
)
FRONT_MOVES = """
"abstract_moves" gives the moves of the venue's abstract, in order, each with its steps and how
much the genre expects them. Write the abstract along them: every step the genre makes
obligatory, the others where the paper has something for them. Name in "abstract_steps" the step
each sentence does, one per sentence, in order.
"""
#: The levels each planning or reading takes (WB-611): a paragraph's plan, a section's, the
#: paper's.
PLAN_LEVELS = ("paragraph", "section")
PAPER_LEVELS = ("paper",)


def plan_brief(ctx: RunContext, section_id: str, moves: list[str]) -> dict[str, Any] | None:
    """The rules a section's paragraph planner takes (WB-611: paragraph rules in the paragraph
    plan; paper rules where the whole paper is planned), each once."""
    got = _bank(ctx)
    if got is None:
        return None
    bank, frame = got
    guide = section_guidance(bank, frame.journal_id, frame.blueprint, section_id, moves, {})
    rules = [
        *guide["section_rules"],
        *(r for m in guide["moves"] for s in m["steps"] for r in s["rules"]),
    ]
    mine = list({r["id"]: r for r in rules if r.get("level") in PLAN_LEVELS}.values())
    paper = [
        r
        for r in paper_rules(bank, frame.journal_id, frame.blueprint)
        if r.get("level") in PAPER_LEVELS
    ]
    return {
        "release": bank.release,
        "section": mine,
        "paper": paper,
        "paragraphs": venue_paragraphs(frame.blueprint, section_id),
    }


def abstract_moves_brief(ctx: RunContext) -> list[dict[str, Any]] | None:
    """The venue's moves of the abstract, with their steps; None without a bank snapshot."""
    got = _bank(ctx)
    if got is None:
        return None
    from logos_writing.bank.mapping import abstract_moves

    return abstract_moves(got[1].blueprint) or None


def venue_steps_brief(ctx: RunContext, section_id: str, moves: list[str]) -> list[dict] | None:
    """The venue's steps a section's planner chooses among, with how much the genre expects
    each; None without a bank snapshot."""
    got = _bank(ctx)
    if got is None:
        return None
    from logos_writing.bank.mapping import section_steps

    return section_steps(section_id, moves, got[1].blueprint) or None


def venue_paragraphs(blueprint: dict[str, Any], section_id: str) -> list[dict[str, Any]]:
    """The venue's paragraph plan for the section (WB-305), as guidance beside logos's own
    patterns, which stay as approved (Q-B19): each paragraph type, what it does, its pattern,
    the width of its opening and closing sentences, and the steps its slots take. Limitations
    takes the Discussion's limitations paragraph only."""
    section = BANK_SECTION.get(section_id, section_id)
    out = []
    for s in blueprint.get("sections") or []:
        if s.get("section") != section:
            continue
        for p in s.get("paragraphs") or []:
            if section_id == "limitations" and p["type"] != "pg.discussion.limitations":
                continue
            if section_id == "discussion" and p["type"] == "pg.discussion.limitations":
                continue
            out.append(
                {
                    "type": p["type"],
                    "name": p.get("name"),
                    "purpose": p.get("purpose"),
                    "optional": p.get("optional"),
                    "repeats": p.get("repeats"),
                    "pattern": (p.get("pattern") or {}).get("name"),
                    "breadth": p.get("breadth"),
                    "steps": [x for slot in p.get("slots") or [] for x in slot.get("steps") or []],
                }
            )
    return out
