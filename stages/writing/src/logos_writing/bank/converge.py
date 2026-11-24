"""The convergence checks the bank holds a paper plan to (``src/core/query/blueprintChecks.ts``
``checkConvergence``, ``CONVERGENCE_CHECKS``). Logos spec 11, WB-606 to WB-608.

Logos places a paper's content with its own table (WB-304), so the placement is given, never
guessed: which steps hold content, where each claim and each limitation sits. ``journal-strength``
needs a measured journal profile, which the bank does not have, so it never runs, and paragraphs
are sized at the bank's typical 150 words (WB-625).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from logos_writing.bank.data import Bank, meets_status, strength_rank
from logos_writing.bank.strength import allowed_from_matrix

#: Every kind of check, in the bank's order: severity and the pipeline step that raises it.
CHECKS: dict[str, tuple[str, str]] = {
    "obligatory-moves": ("error", "J1"),
    "claim-placement": ("error", "J1"),
    "reporting-standards": ("error", "M3"),
    "declarations": ("error", "M4"),
    "qualifier-within-cap": ("error", "R3"),
    "journal-strength": ("warning", "W4"),
    "word-budget": ("warning", "O3"),
    "questions-answered": ("error", "R1"),
    "objectives-covered": ("warning", "R1"),
    "limitations-discussed": ("error", "R4"),
    "hypothesis-alignment": ("warning", "R1"),
    "causal-licence": ("warning", "M1"),
    "gap-contribution-fit": ("warning", "T0b"),
}
#: The kinds logos runs: every one but ``journal-strength`` (WB-625).
RUN_CHECKS = [c for c in CHECKS if c != "journal-strength"]
MAX_SUB_CLAIMS = 4
TYPICAL_PARAGRAPH_WORDS = 150
BODY_EXCLUSIONS = {"title", "abstract", "back_matter"}
DIRECTIONAL_HYPOTHESES = {"fr.hypothesis-directional", "fr.hypothesis-cs-performance"}
QUESTION_CLAIM_TYPES = {
    "fr.question-descriptive": ["ct.descriptive"],
    "fr.question-comparative": ["ct.comparative"],
    "fr.question-relational": ["ct.correlational", "ct.predictive"],
    "fr.question-causal": ["ct.causal"],
    "fr.question-design": ["ct.methodological", "ct.comparative"],
}
DIRECTIONAL_TYPES = [
    "ct.comparative",
    "ct.correlational",
    "ct.causal",
    "ct.predictive",
    "ct.mechanistic",
]
CAUSAL_QUESTION = "fr.question-causal"


@dataclass(slots=True)
class Placement:
    """Where logos put the paper's content: ``filled`` holds ``section/step`` keys with content;
    ``claims`` maps a claim id to its key (None: in no step); ``limitations`` gives each
    limitation's key in order."""

    filled: set[str] = field(default_factory=set)
    claims: dict[str, str | None] = field(default_factory=dict)
    limitations: list[str | None] = field(default_factory=list)


def _move_of_step(bank: Bank) -> dict[str, dict[str, Any]]:
    return {s["id"]: m for m in bank.entries("moves") for s in m.get("steps") or []}


def claim_style(bank: Bank, blueprint: dict[str, Any]) -> str | None:
    """The context's style that caps claims: the first chosen style with a claim-type cap."""
    for item in blueprint.get("styles") or []:
        entry = bank.get("styles", item["style"])
        if entry and any(c.get("max") for c in entry.get("claimTypes") or []):
            return item["style"]
    return None


def matrix_discipline(bank: Bank, template_id: str, journal_id: str) -> str:
    """The discipline the matrix is read at: the template's, else the journal's, else general."""
    template = bank.get("paper-templates", template_id) or {}
    journal = bank.get("journals", journal_id) or {}
    return template.get("discipline") or journal.get("discipline") or "general"


def journal_styles_of(bank: Bank, blueprint: dict[str, Any]) -> list[str]:
    """The styles the venue applies to every claim: each it names, but the ones it rules out."""
    journal = bank.get("journals", blueprint["inputs"]["journal"]) or {}
    ruled_out = [s["style"] for s in journal.get("styles") or [] if s.get("force") == "excluded"]
    return [
        s["style"]
        for s in journal.get("styles") or []
        if s.get("force") != "excluded" and s["style"] not in ruled_out
    ]


def plan_claims(
    bank: Bank,
    blueprint: dict[str, Any],
    claims: list[dict[str, Any]],
    *,
    discipline: str,
) -> list[dict[str, Any]]:
    """The plan's claims as the bank keeps them, each with its own allowed strength: the main claim
    first, at most four sub-claims, a claim with no text or type left out."""
    style = claim_style(bank, blueprint)
    journal_styles = journal_styles_of(bank, blueprint)
    main = next((c for c in claims if c.get("role") == "main"), None)

    def complete(c: dict[str, Any]) -> bool:
        return bool(c.get("claimType") and (c.get("evidenceLevel") or c.get("evidenceType")))

    def allowed_of(c: dict[str, Any]) -> dict[str, Any] | None:
        query = {
            "claimType": c.get("claimType"),
            "evidenceLevel": c.get("evidenceLevel"),
            "evidenceType": c.get("evidenceType"),
            "modifiers": c.get("modifiers") or None,
            "style": style,
        }
        return allowed_from_matrix(
            bank, query, discipline=discipline, journal_styles=journal_styles, reasons=[]
        )

    kept = [
        c
        for c in claims
        if c.get("role") == "main" or (c.get("text") or "").strip() or c.get("claimType")
    ]
    kept.sort(key=lambda c: c is not main)
    out = []
    for c in kept[: 1 + MAX_SUB_CLAIMS]:
        own = allowed_of(c) if complete(c) else None
        out.append(
            {
                **({"id": c["id"]} if c.get("id") else {}),
                "role": "main" if c is main else "sub",
                "text": (c.get("text") or "").strip(),
                "claimType": (own or {}).get("claimType") or c.get("claimType") or None,
                "evidenceLevel": c.get("evidenceLevel") if complete(c) else None,
                "allowed": own,
            }
        )
    return out


def _calibrate(
    bank: Bank, claim: dict[str, Any], qualifier: str | None, method: dict, discipline_slug: str
):
    """R3: the claim's cap from its achievable evidence, and whether the qualifier is above it."""
    allowed = claim.get("allowed") or {}
    levels = [e["id"] for e in bank.entries("evidence-levels")]
    own = (allowed.get("evidence") or {}).get("effective") or claim.get("evidenceLevel")
    own = own if own in levels else None
    row = next(
        (
            r
            for r in method.get("evidenceByClaimType") or []
            if r.get("claimType") == claim["claimType"] and r.get("supported")
        ),
        None,
    )
    from_method = row.get("level") if row and row.get("level") in levels else None
    evidence = (
        from_method
        if not own
        else own
        if not from_method
        else (from_method if levels.index(from_method) < levels.index(own) else own)
    )
    if not claim["claimType"] or not evidence:
        return {"cap": None, "overclaim": False, "qualifier": qualifier}
    matrices = bank.entries("matrix")
    matrix = (
        next((m for m in matrices if m["id"] == allowed.get("matrix")), None)
        or next((m for m in matrices if m.get("discipline") == discipline_slug), None)
        or next((m for m in matrices if m.get("discipline") == "general"), None)
        or (matrices[0] if matrices else None)
    )
    cell = next(
        (
            c
            for c in (matrix or {}).get("cells") or []
            if c["claimType"] == claim["claimType"] and c["evidence"] == evidence
        ),
        None,
    )
    top = (cell or {}).get("max")
    others = [c["strength"] for c in allowed.get("caps") or [] if c["kind"] != "matrix"]
    cap = None if top is None else min([top, *others], key=strength_rank)
    licensed = top is not None
    overclaim = not licensed or (
        qualifier is not None and cap is not None and strength_rank(qualifier) > strength_rank(cap)
    )
    return {"cap": cap, "overclaim": overclaim, "qualifier": qualifier}


def _designs(bank: Bank, method: dict[str, Any]) -> list[dict[str, Any]]:
    ids = list(
        dict.fromkeys(
            i for i in [method.get("design"), *(method.get("secondaryDesigns") or [])] if i
        )
    )
    return [d for i in ids if (d := bank.get("designs", i))]


def _required(blueprint: dict[str, Any], kind: str) -> set[str]:
    return {
        r["ref"]
        for r in blueprint.get("journalRequirements") or []
        if r.get("kind") == kind and r.get("force") == "required" and r.get("ref")
    }


def check_convergence(
    bank: Bank,
    blueprint: dict[str, Any],
    inputs: dict[str, Any],
    placement: Placement,
) -> list[dict[str, str]]:
    """The findings of the plan, each ``{id, severity, step}``. ``blueprint``: the context's own,
    from the snapshot; ``inputs``: the plan logos built (``claims``, ``framing``, ``argument``,
    ``method``)."""
    out: list[dict[str, str]] = []

    def add(category: str, subject: str | None) -> None:
        severity, step = CHECKS[category]
        out.append(
            {
                "id": f"{category}/{subject}" if subject else category,
                "severity": severity,
                "step": step,
            }
        )

    context = blueprint["inputs"]
    framing = inputs.get("framing") or {}
    argument = inputs.get("argument") or {}
    method = inputs.get("method") or {}
    slug = context.get("discipline")
    moves = _move_of_step(bank)
    discipline = matrix_discipline(bank, context["template"], context["journal"])
    claims = [
        c
        for c in plan_claims(bank, blueprint, inputs.get("claims") or [], discipline=discipline)
        if c["text"].strip()
    ]
    meta = {m.get("claim"): m for m in argument.get("claims") or []}

    sections = {s["id"]: s for s in blueprint["sections"]}
    for section in blueprint["sections"]:
        if not section.get("section"):
            continue
        slots = [(f"{section['id']}/{st['id']}", moves.get(st["id"])) for st in section["steps"]]
        parent = sections.get(section.get("parent")) if section.get("parent") else None
        while parent and parent.get("sectionType") != section.get("sectionType"):
            parent = sections.get(parent.get("parent")) if parent.get("parent") else None
        if not slots and parent:
            continue
        roles = {section["section"], *(m["section"] for _, m in slots if m)}
        for move in bank.entries("moves"):
            if move["section"] not in roles or not meets_status(move["status"]):
                continue
            if ((move.get("expectationBy") or {}).get(slug) or move["expectation"]) != "obligatory":
                continue
            if not any(m is move and key in placement.filled for key, m in slots):
                add("obligatory-moves", f"{section['id']}/{move['id']}")

    keys = {f"{s['id']}/{st['id']}" for s in blueprint["sections"] for st in s["steps"]}
    for index, claim in enumerate(claims):
        claim_id = claim.get("id") or f"legacy-claim-{index + 1}"
        key = placement.claims.get(claim_id)
        if key not in keys:
            add("claim-placement", claim_id)
        calibration = _calibrate(
            bank, claim, (meta.get(claim.get("id")) or {}).get("qualifier"), method, slug
        )
        if calibration["qualifier"] and calibration["overclaim"]:
            add("qualifier-within-cap", claim_id)

    questions = framing.get("researchQuestions") or []
    links = [(c, meta.get(c.get("id")) if c.get("id") else None) for c in claims]
    answered = {
        q["id"]
        for _, m in links
        if m and m.get("answers")
        for q in questions
        if q["id"] == m["answers"]
    }
    for question in questions:
        if question["text"].strip() and question["id"] not in answered:
            add("questions-answered", question["id"])
    covered = {o for _, m in links for o in (m or {}).get("objectives") or []}
    objectives = [
        o if isinstance(o, dict) else {"id": f"legacy-obj{i + 1}", "text": o}
        for i, o in enumerate(framing.get("objectives") or [])
    ]
    for objective in objectives:
        if objective["text"].strip() and objective["id"] not in covered:
            add("objectives-covered", objective["id"])
    for hypothesis in framing.get("hypotheses") or []:
        if not hypothesis["text"].strip() or hypothesis.get("form") not in DIRECTIONAL_HYPOTHESES:
            continue
        question = next(
            (q for q in questions if q["id"] == hypothesis.get("rq") and q["text"].strip()), None
        )
        types = QUESTION_CLAIM_TYPES.get((question or {}).get("type") or "", DIRECTIONAL_TYPES)
        if not question or not any(
            m
            and m.get("answers") == question["id"]
            and (c.get("claimType") or "") in types
            and any(
                h["id"] == hypothesis["id"] and h.get("stance") == "supports"
                for h in m.get("hypotheses") or []
            )
            for c, m in links
        ):
            add("hypothesis-alignment", hypothesis["id"])
    design = bank.get("designs", method.get("design")) if method.get("design") else None
    if design and design.get("causalLicence") != "causal":
        for question in questions:
            if question.get("type") == CAUSAL_QUESTION and question["text"].strip():
                add("causal-licence", question["id"])
    contribution = (
        framing.get("expectedContribution")
        or context.get("primaryContribution")
        or (context.get("contributions") or [None])[0]
    )
    gap_type = (framing.get("gap") or {}).get("type")
    gap = next(
        (
            g
            for g in bank.entries("framing-types")
            if g["id"] == gap_type and g.get("element") == "gap"
        ),
        None,
    )
    if (
        gap
        and gap.get("contributions")
        and contribution
        and contribution not in gap["contributions"]
    ):
        add("gap-contribution-fit", None)
    limitations = [x for x in argument.get("limitations") or [] if (x.get("text") or "").strip()]
    for index, _ in enumerate(limitations):
        key = placement.limitations[index] if index < len(placement.limitations) else None
        move = moves.get(key.split("/", 1)[1]) if key in keys else None
        if (move or {}).get("id") != "discussion.m4":
            add("limitations-discussed", f"limitation/{index}")

    designs = _designs(bank, method)
    from_design = list(dict.fromkeys(s for d in designs for s in d.get("standards") or []))
    required = _required(blueprint, "standard")
    for standard_id in list(dict.fromkeys([*from_design, *sorted(required)])):
        if bank.get("standards", standard_id) is None:
            continue
        if standard_id in required and standard_id not in (method.get("standardsMet") or []):
            add("reporting-standards", standard_id)
    answers = method.get("declarations") or {}
    notes = method.get("declarationNotes") or {}

    def answered_declaration(dec_id: str) -> bool:
        return bool(answers.get(dec_id) or (notes.get(dec_id) or "").strip())

    required_declarations = _required(blueprint, "declaration")
    types = {d["id"] for d in bank.entries("declaration-types")}
    for dec_id in [d["id"] for d in bank.entries("declaration-types")]:
        if dec_id in required_declarations and not answered_declaration(dec_id):
            add("declarations", dec_id)
    for item in blueprint.get("journalDeclarations") or []:
        if item["id"] not in types and not answered_declaration(item["id"]):
            add("declarations", item["id"])

    limits = blueprint.get("wordLimits") or {}

    def total(chosen: list[dict[str, Any]]) -> int:
        return round(sum(len(s.get("paragraphs") or []) * TYPICAL_PARAGRAPH_WORDS for s in chosen))

    def report(name: str, estimated: int, limit: int | None) -> None:
        if limit is not None and estimated > limit:
            add("word-budget", name)

    report(
        "main",
        total(
            [
                s
                for s in blueprint["sections"]
                if s.get("section") and s["section"] not in BODY_EXCLUSIONS
            ]
        ),
        limits.get("mainText"),
    )
    report(
        "abstract",
        total([s for s in blueprint["sections"] if s.get("section") == "abstract"]),
        limits.get("abstract"),
    )
    for role, limit in (limits.get("sections") or {}).items():
        report(role, total([s for s in blueprint["sections"] if s.get("section") == role]), limit)
    return out
