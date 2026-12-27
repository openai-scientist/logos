"""Each claim of the paper as the bank's matrix reads it: its claim type, where its evidence starts
and what moves it, each with where it came from (logos spec 11, §5, §6, §7; WB-401 to WB-406,
WB-451 to WB-454, WB-501 to WB-506).

The ERP holds none of the three as such. Code reads what a named field of the record fixes; a
model proposes the rest with its reason, and a person decides what neither can (WB-402). A claim
that still lacks one of the three gets no level: it is listed, never given one (WB-401).

The level the bank allows is advice. The evidence types and the modifiers are drafts in the bank,
so the level only suggests (WB-506), and the ceiling logos computes from the record still blocks
as before (WB-505). The final level is the lower of the two (WB-502).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from logos_contract.artifacts import ExperimentResultPackage
from logos_contract.artifacts.experiment_result import Comparison
from logos_contract.artifacts.writing_bank import FIXED_DESIGN
from logos_contract.artifacts.writing_bank import design_options as options_of
from pydantic import BaseModel, Field

from logos_writing.bank.converge import claim_style, journal_styles_of, matrix_discipline
from logos_writing.bank.data import Bank, BankQueryError
from logos_writing.bank.strength import allowed_from_matrix, matrix_for
from logos_writing.studies import grid_of, study_of

Source = Literal["code", "proposed", "person"]

#: The claim type the protocol's claim kind fixes for the paper's main claim (WB-403, Q-B8). An
#: explanatory claim is correlational or mechanistic, which only a reader of the claim can tell.
CLAIM_KIND_TYPE = {
    "predictive": "ct.predictive",
    "descriptive": "ct.descriptive",
    "causal": "ct.causal",
}
EXPLANATORY_TYPES = ("ct.correlational", "ct.mechanistic")
ABLATION_DESIGN = "rd.ablation-study"
#: The modifiers code reads from named fields of the record (WB-405, Q-B9), and indirectness
#: for a finding: a finding states its own analysis's estimate on the data evaluated, and the bank
#: lowers only a claim about a target that measure stands in for.
CODE_MODIFIERS = (
    "mod.single-run",
    "mod.exploratory-as-confirmatory",
    "mod.weak-baselines",
    "mod.inconsistency",
    "mod.indirectness",
)
INDIRECTNESS = "mod.indirectness"
#: Never raised from the run's own plan lock: that lock is not public (WB-405).
NEVER_FROM_LOCK = "mod.preregistration"
#: Bank strength -> the logos scale (Q-B2). S4 is never written: it caps at "show".
LOGOS_OF = {
    "str.s0": "none",
    "str.s1": "suggest",
    "str.s2": "indicate",
    "str.s3": "show",
    "str.s4": "show",
}
ORDER = ("none", "suggest", "indicate", "show")
#: Statement types the matrix rates: what this study's evidence supports. A gap states what prior
#: work left open; it is framing, not a claim on this study's evidence.
RATED = ("finding", "comparison", "conclusion", "implication")


class Part(BaseModel):
    """One of the three things a claim needs, with where it came from (WB-402)."""

    value: str | None = None
    source: Source | None = None
    #: The field of the record code read it from, or who decided it.
    where: str = ""
    reason: str = ""
    #: What a person picks from when neither code nor a proposal fixes it.
    options: list[str] = Field(default_factory=list)


class ModifierRead(BaseModel):
    modifier: str
    applies: bool
    source: Source
    where: str
    reason: str
    decided_by: str | None = None


class DesignMatch(BaseModel):
    """One ERP method (or the ablation objective) matched to a bank design (WB-451)."""

    method: str
    design: str | None
    evidence_type: str | None
    source: Source | None
    where: str
    reason: str
    options: list[str] = Field(default_factory=list)


class Requirement(BaseModel):
    """A condition of the matrix cell (WB-504): checked by code where the record answers it."""

    text: str
    checked_by: Literal["code", "reviewer"]
    met: bool | None = None
    where: str = ""


class BankClaim(BaseModel):
    statement_id: str
    type: str
    role: Literal["main", "sub"]
    design: str | None
    claim_type: Part
    evidence: Part
    modifiers: list[ModifierRead]
    #: What the claim still lacks of the three (WB-401); a claim with any gets no bank level.
    missing: list[str]
    #: ``allowed_from_matrix`` as the bank computes it, and its reasons (WB-503).
    allowed: dict[str, Any] | None
    reasons: list[dict[str, Any]]
    requires: list[Requirement]
    #: The bank's level on the logos scale, after a code-checked requirement that fails sends
    #: the claim to the cell's fallback.
    bank_strength: str | None
    logos_strength: str
    final_strength: str
    #: The bank's level only suggests while the entries it rests on are drafts (WB-506).
    advisory: bool


class ProposedModifier(BaseModel):
    modifier: str
    answer: Literal["yes", "no", "unknown"]
    reason: str
    #: The field of the record the answer rests on ("results.comparisons[A1].ci_low").
    where: str = ""


class ClaimProposal(BaseModel):
    """What the model proposes for one claim, with its reasons (WB-402 ``proposed``)."""

    statement_id: str
    claim_type: str | None = None
    claim_type_reason: str = ""
    modifiers: list[ProposedModifier] = Field(default_factory=list)


class PersonChoice(BaseModel):
    """What the researcher decided for one claim at the lock (WB-402 ``person``)."""

    claim_type: str = ""
    modifiers: dict[str, bool] = Field(default_factory=dict)
    by: str = "researcher"


class BankClaims(BaseModel):
    release: str
    discipline: str
    designs: list[DesignMatch]
    claims: list[BankClaim]
    #: The claims whose three parts are not all known, each with what is missing (WB-401).
    open: list[str]
    #: What a second reader found against a modifier the model said lowers a claim's evidence,
    #: which the run therefore left open, one line each.
    reader: list[str] = Field(default_factory=list)


# ---------- designs (§6) ----------
def evidence_types_of(bank: Bank, design_id: str) -> list[str]:
    """The bank's evidence types that name the design, narrowed by its assignment when several
    do (a design assigned "either" way stays ambiguous)."""
    design = bank.get("designs", design_id) or {}
    named = [e for e in bank.entries("evidence-types") if design_id in (e.get("designs") or [])]
    if len(named) > 1:
        named = [e for e in named if e.get("assignment") == design.get("assignment")] or named
    return [e["id"] for e in named]


def _option(design_id: str, evidence_type: str | None) -> str:
    return f"{design_id}|{evidence_type}" if evidence_type else design_id


def design_options(bank: Bank, method: str) -> list[str]:
    """Every (design, evidence type) pair a person may choose for a method, from the bank."""
    return [
        _option(o["design"], o["evidence_type"])
        for o in options_of(bank.entries("evidence-types"), method)
    ]


def match_designs(
    bank: Bank, pkg: ExperimentResultPackage, chosen: dict[str, dict[str, str]] | None = None
) -> list[DesignMatch]:
    """Each method of the record matched to a bank design and evidence type. ``chosen``: the
    researcher's choice per method the table leaves open (``design``, ``evidence_type``, ``by``)."""
    chosen = chosen or {}
    classification = pkg.protocol.specification.classification
    out: list[DesignMatch] = []

    def fixed(method: str, design_id: str, where: str, why: str) -> DesignMatch:
        types = evidence_types_of(bank, design_id)
        if len(types) == 1:
            return DesignMatch(
                method=method,
                design=design_id,
                evidence_type=types[0],
                source="code",
                where=where,
                reason=f"{why}; the bank's {types[0]} is the evidence type of {design_id}",
            )
        return DesignMatch(
            method=method,
            design=design_id,
            evidence_type=None,
            source="code",
            where=where,
            reason=f"{why}; the bank names "
            + (f"several evidence types ({', '.join(types)})" if types else "no evidence type")
            + f" for {design_id}, so a person picks one",
            options=types,
        )

    for i, method in enumerate(dict.fromkeys(classification.methods)):
        where = f"protocol.specification.classification.methods[{i}]"
        if method in FIXED_DESIGN:
            out.append(fixed(method, FIXED_DESIGN[method], where, f"the record's method {method}"))
            continue
        options = design_options(bank, method)
        pick = chosen.get(method) or {}
        option = _option(pick.get("design", ""), pick.get("evidence_type"))
        if pick and option in options:
            out.append(
                DesignMatch(
                    method=method,
                    design=pick["design"],
                    evidence_type=pick.get("evidence_type"),
                    source="person",
                    where=pick.get("by") or "researcher",
                    reason=f"chosen for the record's method {method}",
                    options=options,
                )
            )
            continue
        out.append(
            DesignMatch(
                method=method,
                design=None,
                evidence_type=None,
                source=None,
                where=where,
                reason=(
                    f"the record's method {method} matches several bank designs, and the record "
                    "does not say which: a person chooses one"
                    + (f" (the choice {option} is not one of them)" if pick else "")
                ),
                options=options,
            )
        )
    if "ablation" in classification.objectives:
        where = (
            "protocol.specification.classification.objectives"
            f"[{classification.objectives.index('ablation')}]"
        )
        out.append(fixed("objective:ablation", ABLATION_DESIGN, where, "the record's objective"))
    return out


# ---------- the record behind a claim ----------
def _analyses_of(sid: str, statements: dict[str, Any], supports: dict[str, list[str]]) -> list[str]:
    """The analyses a claim rests on: its own, else those of the statements that support it."""
    seen: set[str] = set()
    out: list[str] = []

    def walk(x: str) -> None:
        if x in seen or x not in statements:
            return
        seen.add(x)
        own = list(statements[x].analysis_ids)
        if own:
            out.extend(a for a in own if a not in out)
            return
        for y in supports.get(x, []):
            walk(y)

    walk(sid)
    return out


def _primary(pkg: ExperimentResultPackage, analyses: Iterable[str]) -> list[Comparison]:
    wanted = set(analyses)
    return [c for c in pkg.results.comparisons if c.analysis_id in wanted and c.role == "primary"]


def _treatment(pkg: ExperimentResultPackage, tid: str):
    return next((t for t in pkg.protocol.specification.treatments if t.treatment_id == tid), None)


def _design_of_claim(
    pkg: ExperimentResultPackage, matches: list[DesignMatch], comparisons: list[Comparison]
) -> tuple[DesignMatch | None, str]:
    """The design whose evidence the claim rests on, and why: an ablation where the claim's
    comparisons take a treatment out, else the study's one other design."""
    ablation = next((m for m in matches if m.method == "objective:ablation"), None)
    ablated = [
        c.comparison_id
        for c in comparisons
        if any(
            (t := _treatment(pkg, tid)) is not None and t.role == "ablation"
            for tid in (c.target_treatment_id, c.control_treatment_id)
        )
    ]
    if ablation and ablated:
        return ablation, f"comparisons {', '.join(ablated)} take out a treatment of role ablation"
    others = [m for m in matches if m.method != "objective:ablation"]
    if len(others) == 1:
        return others[0], "the study's only design"
    if not others:
        return None, "the record names no method"
    return None, (
        "the record has several methods and does not say which one produced this claim's evidence"
    )


# ---------- claim type (WB-403) ----------
def _code_claim_type(
    pkg: ExperimentResultPackage, st: Any, main: bool, comparisons: list[Comparison]
) -> Part:
    spec = pkg.protocol.specification
    if main:
        kind = spec.claim_kind
        if kind in CLAIM_KIND_TYPE:
            return Part(
                value=CLAIM_KIND_TYPE[kind],
                source="code",
                where="protocol.specification.claim_kind",
                reason=f"the protocol's claim kind is {kind}",
            )
        return Part(
            where="protocol.specification.claim_kind",
            reason="an explanatory claim is correlational or mechanistic; the record does not "
            "say which",
            options=list(EXPLANATORY_TYPES),
        )
    if st.type in ("finding", "comparison") and comparisons:
        pairs = [
            f"results.comparisons[{c.comparison_id}] ({c.target_treatment_id} against "
            f"{c.control_treatment_id})"
            for c in comparisons
        ]
        return Part(
            value="ct.comparative",
            source="code",
            where="; ".join(pairs),
            reason="the finding is the estimate of one treatment against another",
        )
    return Part(reason="no field of the record fixes it")


# ---------- modifiers (WB-405) ----------
def _code_modifiers(
    pkg: ExperimentResultPackage, analyses: list[str], comparisons: list[Comparison]
) -> list[ModifierRead]:
    """The modifiers the record answers. A modifier the record cannot answer for this claim is
    left out here; it is one for a proposal or a person."""
    out: list[ModifierRead] = []
    spec = pkg.protocol.specification
    if comparisons:
        seeds = pkg.design.randomization.seeds
        single = [
            c.comparison_id for c in comparisons if c.per_seed is not None and len(c.per_seed) <= 1
        ]
        if len(seeds) <= 1 or single:
            out.append(
                ModifierRead(
                    modifier="mod.single-run",
                    applies=True,
                    source="code",
                    where="design.randomization.seeds"
                    + "".join(f"; results.comparisons[{c}].per_seed" for c in single),
                    reason=f"{len(seeds)} seed(s)"
                    + (f"; {', '.join(single)} rest on one run" if single else ""),
                )
            )
        else:
            out.append(
                ModifierRead(
                    modifier="mod.single-run",
                    applies=False,
                    source="code",
                    where="design.randomization.seeds",
                    reason=f"each configuration ran on {len(seeds)} seeds",
                )
            )
    plans = {a.analysis_id: a for a in spec.analyses}
    added = {a.analysis_id for a in pkg.results.added_analyses}
    used = [a for a in analyses if a in plans or a in added]
    if used:
        lock = pkg.protocol.lock
        after = lock is None or lock.frozen_at > pkg.execution.started_at
        confirmatory = [a for a in used if a in plans and plans[a].analysis_class == "confirmatory"]
        if confirmatory and after:
            out.append(
                ModifierRead(
                    modifier="mod.exploratory-as-confirmatory",
                    applies=True,
                    source="code",
                    where="protocol.lock.frozen_at; execution.started_at; "
                    + "; ".join(
                        f"protocol.specification.analyses[{a}].analysis_class" for a in confirmatory
                    ),
                    reason="the analyses are planned as confirmatory, but "
                    + ("nothing was locked" if lock is None else "the lock follows the first run"),
                )
            )
        else:
            out.append(
                ModifierRead(
                    modifier="mod.exploratory-as-confirmatory",
                    applies=False,
                    source="code",
                    where="protocol.lock.frozen_at; execution.started_at; "
                    + "; ".join(
                        f"protocol.specification.analyses[{a}].analysis_class"
                        if a in plans
                        else f"results.added_analyses[{a}]"
                        for a in used
                    ),
                    reason="the confirmatory analyses were locked before the first run"
                    if confirmatory
                    else "the analyses are exploratory and labelled so",
                )
            )
    if comparisons:
        weak = []
        for c in comparisons:
            target = _treatment(pkg, c.target_treatment_id)
            control = _treatment(pkg, c.control_treatment_id)
            letter = study_of(c)
            if (
                target
                and control
                and grid_of(pkg, target.treatment_id, letter)
                and not grid_of(pkg, control.treatment_id, letter)
            ):
                weak.append(c)
        if weak:
            out.append(
                ModifierRead(
                    modifier="mod.weak-baselines",
                    applies=True,
                    source="code",
                    where="; ".join(
                        f"protocol.specification.treatments[{c.control_treatment_id}].grid"
                        for c in weak
                    ),
                    reason="the compared-against treatment has no tuning grid while "
                    + ", ".join(sorted({c.target_treatment_id for c in weak}))
                    + " is tuned",
                )
            )
        else:
            out.append(
                ModifierRead(
                    modifier="mod.weak-baselines",
                    applies=False,
                    source="code",
                    where="; ".join(
                        f"protocol.specification.treatments[{t}].grid"
                        for t in dict.fromkeys(
                            x
                            for c in comparisons
                            for x in (c.target_treatment_id, c.control_treatment_id)
                        )
                    ),
                    reason="both sides of each comparison are tuned over a grid fixed before "
                    "the lock",
                )
            )
        with_seeds = [c for c in comparisons if c.per_seed and len(c.per_seed) > 1]
        if with_seeds:
            mixed = []
            for c in with_seeds:
                plan = plans.get(c.analysis_id)
                null = plan.decision.null_value if plan and plan.decision else 0.0
                signs = {v > null for v in c.per_seed if v != null}
                if len(signs) > 1:
                    mixed.append(c.comparison_id)
            out.append(
                ModifierRead(
                    modifier="mod.inconsistency",
                    applies=bool(mixed),
                    source="code",
                    where="; ".join(
                        f"results.comparisons[{c.comparison_id}].per_seed" for c in with_seeds
                    ),
                    reason=(
                        f"the estimate changes direction across seeds in {', '.join(mixed)}"
                        if mixed
                        else "the estimate keeps its direction on every seed"
                    ),
                )
            )
    return out


# ---------- requirements of the cell (WB-504) ----------
def _runs_by_side(pkg: ExperimentResultPackage, c: Comparison) -> tuple[set[str], set[str]]:
    jobs = {j.job_id: j for j in pkg.design.jobs}
    runs = {r.run_id: jobs.get(r.job_id) for r in pkg.execution.runs}
    target, control = set(), set()
    for rid in c.run_ids:
        job = runs.get(rid)
        if job is None or job.split_id is None:
            continue
        if job.treatment_id == c.target_treatment_id:
            target.add(job.split_id)
        elif job.treatment_id == c.control_treatment_id:
            control.add(job.split_id)
    return target, control


def _interval(c: Comparison) -> bool:
    return (c.ci_low is not None and c.ci_high is not None) or "p_value" in (c.model_extra or {})


def _check_interval(pkg, comparisons):
    return all(_interval(c) for c in comparisons), "; ".join(
        f"results.comparisons[{c.comparison_id}].ci_low/ci_high" for c in comparisons
    )


def _check_out_of_sample(pkg, comparisons):
    splits = pkg.design.randomization.splits
    held_out = bool(splits) and all(s.n_test > 0 for s in splits)
    varied = all(_interval(c) or (c.per_seed and len(c.per_seed) > 1) for c in comparisons)
    return held_out and varied, "design.randomization.splits[].n_test; " + "; ".join(
        f"results.comparisons[{c.comparison_id}]" for c in comparisons
    )


def _check_same_conditions(pkg, comparisons):
    same = True
    for c in comparisons:
        target, control = _runs_by_side(pkg, c)
        same = same and bool(target) and target == control
    return same, "; ".join(
        f"results.comparisons[{c.comparison_id}].run_ids -> design.jobs[].split_id"
        for c in comparisons
    )


#: The cell conditions the record answers, by the bank's exact words. A condition worded
#: otherwise, or about the paper's own text, goes to the reviewer.
REQUIREMENT_CHECKS = {
    "Variation is reported, with an interval or a named test.": _check_interval,
    "Evaluation is out of sample, with an interval or variance across runs.": _check_out_of_sample,
    "Both sides were measured under the same conditions.": _check_same_conditions,
}


def _requirements(
    pkg: ExperimentResultPackage, texts: list[str], comparisons: list[Comparison]
) -> list[Requirement]:
    out = []
    for text in texts:
        check = REQUIREMENT_CHECKS.get(text)
        if check is None or not comparisons:
            out.append(Requirement(text=text, checked_by="reviewer"))
            continue
        met, where = check(pkg, comparisons)
        out.append(Requirement(text=text, checked_by="code", met=met, where=where))
    return out


def lower(a: str, b: str) -> str:
    return a if ORDER.index(a) <= ORDER.index(b) else b


# ---------- the claims ----------
def _advisory(bank: Bank, parts: Iterable[str | None]) -> bool:
    """Whether the level rests on any entry not yet approved (WB-506)."""
    for entry_id in parts:
        if not entry_id:
            continue
        for collection in ("claim-types", "evidence-types", "evidence-modifiers", "matrix"):
            entry = bank.get(collection, entry_id)
            if entry is not None and entry.get("status") != "approved":
                return True
    return False


def _modifiers(
    order: list[str],
    up: set[str],
    code: list[ModifierRead],
    mine: PersonChoice | None,
    proposal: ClaimProposal | None,
    accepted_by: str,
) -> tuple[list[ModifierRead], list[str]]:
    """Every modifier of the matrix for one claim, and the ones still open. Code reads first:
    the record is never overruled. A person decides the rest; then the model's proposal, taken
    by ``accepted_by``. A modifier that would raise the level applies only on a person's word,
    since a raise needs the case for it shown; the run's own plan lock is never a
    preregistration, since it is not public (WB-405)."""
    by_id = {m.modifier: m for m in code}
    proposed = {p.modifier: p for p in (proposal.modifiers if proposal else [])}
    out: list[ModifierRead] = []
    left: list[str] = []
    for m_id in order:
        if m_id in by_id:
            out.append(by_id[m_id])
            continue
        if mine and m_id in mine.modifiers:
            out.append(
                ModifierRead(
                    modifier=m_id,
                    applies=mine.modifiers[m_id],
                    source="person",
                    where=mine.by,
                    reason="decided at the lock",
                    decided_by=mine.by,
                )
            )
            continue
        p = proposed.get(m_id)
        if m_id == NEVER_FROM_LOCK or m_id in up:
            said = f"; proposed {p.answer}: {p.reason}" if p and p.answer != "unknown" else ""
            out.append(
                ModifierRead(
                    modifier=m_id,
                    applies=False,
                    source="proposed" if p else "code",
                    where=(p.where if p else "") or "protocol.lock",
                    reason=(
                        "the run's plan lock is internal, not a public preregistration"
                        if m_id == NEVER_FROM_LOCK
                        else "a modifier that raises the level applies only when a person "
                        "confirms it"
                    )
                    + said,
                    decided_by=accepted_by if p else None,
                )
            )
            continue
        if p and p.answer != "unknown":
            out.append(
                ModifierRead(
                    modifier=m_id,
                    applies=p.answer == "yes",
                    source="proposed",
                    where=p.where,
                    reason=p.reason,
                    decided_by=accepted_by,
                )
            )
            continue
        left.append(m_id)
    return out, left


def bank_claims(
    bank: Bank,
    blueprint: dict[str, Any],
    pkg: ExperimentResultPackage,
    statements: dict[str, Any],
    main: str | None,
    supports: dict[str, list[str]],
    logos_strength: dict[str, str],
    *,
    chosen_designs: dict[str, dict[str, str]] | None = None,
    proposals: dict[str, ClaimProposal] | None = None,
    person: dict[str, PersonChoice] | None = None,
    accepted_by: str = "researcher at the lock",
    only: Iterable[str] | None = None,
) -> BankClaims:
    """Every rated claim of the plan with its three parts and its level. ``statements``: the
    claims to lock, by id; ``main``: the main claim's id; ``supports``: for each claim, the
    statements the plan rests it on; ``logos_strength``: the level logos allows each claim.
    ``accepted_by``: who takes the model's proposals: the agent in a run without a researcher,
    as it takes the rest of the plan, else the researcher when they lock the claims. ``only``:
    the claims to rate; the other statements are there for the analyses they lend."""
    proposals = proposals or {}
    person = person or {}
    context = blueprint["inputs"]
    discipline = matrix_discipline(bank, context["template"], context["journal"])
    style = claim_style(bank, blueprint)
    journal_styles = journal_styles_of(bank, blueprint)
    matrix = matrix_for(bank, discipline) or {}
    order = list(matrix.get("modifiers") or [])
    up = {m["id"] for m in bank.entries("evidence-modifiers") if m.get("direction") == "up"}
    matches = match_designs(bank, pkg, chosen_designs)
    claim_types = sorted(c["id"] for c in bank.entries("claim-types"))

    out: list[BankClaim] = []
    rated = set(statements) if only is None else set(only)
    for sid, st in statements.items():
        if st.type not in RATED or sid not in rated:
            continue
        is_main = sid == main
        analyses = _analyses_of(sid, statements, supports)
        comparisons = _primary(pkg, analyses)
        mine = person.get(sid)
        proposal = proposals.get(sid)

        claim_type = _code_claim_type(pkg, st, is_main, comparisons)
        choices = claim_type.options or claim_types
        if claim_type.value is None and mine and mine.claim_type in choices:
            claim_type = Part(
                value=mine.claim_type, source="person", where=mine.by, reason="chosen at the lock"
            )
        elif claim_type.value is None and proposal and proposal.claim_type in choices:
            claim_type = Part(
                value=proposal.claim_type,
                source="proposed",
                where=accepted_by,
                reason=proposal.claim_type_reason,
                options=claim_type.options,
            )

        match, why = _design_of_claim(pkg, matches, comparisons)
        if match and match.evidence_type:
            evidence = Part(
                value=match.evidence_type,
                source=match.source,
                where=match.where,
                reason=f"{why}; {match.reason}",
            )
        else:
            evidence = Part(
                reason=f"{why}; {match.reason}" if match else why,
                options=match.options if match else [],
            )

        code = [m for m in _code_modifiers(pkg, analyses, comparisons) if m.modifier in order]
        if st.type == "finding" and INDIRECTNESS in order:
            code.append(
                ModifierRead(
                    modifier=INDIRECTNESS,
                    applies=False,
                    source="code",
                    where="; ".join(f"results.comparisons[{c.comparison_id}]" for c in comparisons)
                    or "results",
                    reason="a finding states its own analysis's estimate on the data evaluated; "
                    "the bank lowers only a claim about a target that measure stands in for",
                )
            )
        modifiers, left = _modifiers(order, up, code, mine, proposal, accepted_by)

        missing = []
        if claim_type.value is None:
            missing.append("claim type")
        if evidence.value is None:
            missing.append("evidence")
        if left:
            missing.append(f"modifiers not answered: {', '.join(left)}")
        applied = [m.modifier for m in modifiers if m.applies]

        allowed = None
        reasons: list[dict[str, Any]] = []
        requires: list[Requirement] = []
        bank_strength = None
        if not missing:
            try:
                allowed = allowed_from_matrix(
                    bank,
                    {
                        "claimType": claim_type.value,
                        "evidenceType": evidence.value,
                        "modifiers": applied or None,
                        "style": style,
                    },
                    discipline=discipline,
                    journal_styles=journal_styles,
                    reasons=reasons,
                )
            except BankQueryError as exc:
                missing.append(f"a query the bank refuses: {exc}")
        if allowed is not None:
            requires = _requirements(pkg, allowed.get("requires") or [], comparisons)
            unmet = [r for r in requires if r.checked_by == "code" and r.met is False]
            fallback = allowed.get("fallback")
            if allowed["licensed"] and not unmet:
                bank_strength = LOGOS_OF[allowed["allowedStrength"]]
            elif fallback:
                bank_strength = LOGOS_OF[fallback["max"]]
                if unmet:
                    reasons.append(
                        {
                            "code": "requirement_unmet",
                            "ref": allowed["matrix"],
                            "params": {
                                "requires": [r.text for r in unmet],
                                "fallbackClaimType": fallback["claimType"],
                                "fallbackMax": fallback["max"],
                            },
                        }
                    )
            else:
                bank_strength = "none"
        own = logos_strength.get(sid, "none")
        out.append(
            BankClaim(
                statement_id=sid,
                type=st.type,
                role="main" if is_main else "sub",
                design=match.design if match else None,
                claim_type=claim_type,
                evidence=evidence,
                modifiers=modifiers,
                missing=missing,
                allowed=allowed,
                reasons=reasons,
                requires=requires,
                bank_strength=bank_strength,
                logos_strength=own,
                final_strength=lower(bank_strength, own) if bank_strength else own,
                advisory=_advisory(
                    bank,
                    [claim_type.value, evidence.value, *applied, (allowed or {}).get("matrix")],
                ),
            )
        )
    return BankClaims(
        release=bank.release,
        discipline=discipline,
        designs=matches,
        claims=out,
        open=[f"{c.statement_id}: {'; '.join(c.missing)}" for c in out if c.missing],
    )
