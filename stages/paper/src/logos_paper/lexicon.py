"""The claims a manuscript may state, and the words each claim allows.

Code decides every verdict (the bundle); this module decides which words fit it. A sentence that
states a result carries ``{{claim:ID}}``. Its words are then checked against the verdict of that
claim: a trivial effect is never "strong", an inconclusive one never "supports", a hypothesis whose
gate was closed is never "significant", a candidate below the reserve tier is never "confirmed",
and on observational data no result "causes" or "raises" anything. A negated word ("does not
support") is not a claim of that word. A sentence that prints an effect number, or uses a strength
or causal word about the study's own results, without a claim token is refused."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from logos_contract.handoff import AnalysisPlan, DatasetSnapshot, EvidenceBundle

from logos_paper.facts import Fact
from logos_paper.tokens import Sentence, plan_ids

#: Source designs whose exposure the researcher assigned; any other design is observational.
ASSIGNED_DESIGNS = frozenset({"experiment", "randomised_trial", "randomized_trial"})
#: Tiers that confirm a candidate on rows the exploration never touched.
CONFIRMING_TIERS = frozenset({"reserve", "replicated"})

_NEGATORS = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|fail(?:s|ed)?\s+to|lack(?:s|ed)?|"
    r"insufficient|too\s+(?:small|imprecise|weak)\s+to)\b"
)

_GROUPS: dict[str, str] = {
    "overclaim": r"prov(?:e|es|ed|en|ing)|definitive(?:ly)?|conclusive(?:ly)?|"
    r"establish(?:es|ed)?|undeniabl[ey]|(?:beyond|without|no)\s+(?:a\s+)?doubt|"
    r"without\s+question|certainly|with\s+certainty",
    "strength": r"strong(?:ly|er|est)?|large(?:r|st)?(?!\s+than)|substantial(?:ly)?|"
    r"considerabl[ey]|"
    r"marked(?:ly)?|dramatic(?:ally)?|major|important(?:ly)?|meaningful(?:ly)?|powerful|"
    r"pronounced|notabl[ey]|sizeable|practically\s+relevant",
    "support": r"support(?:s|ed|ing)?|confirm(?:s|ed|ing|ation(?!\s+part))?|"
    r"demonstrat(?:e|es|ed|ing)|"
    r"show(?:s|ed|n)?\s+that|evidence\s+(?:that|of|for)",
    "significant": r"(?:statistically\s+)?significan(?:t|tly|ce)",
    # "no difference larger than the margin" bounds a difference; it does not deny one
    "absence": r"no\s+(?:effect|association|relationship|difference|link)"
    r"(?![^.;]{0,60}?\b(?:larger|greater|bigger|beyond|above|that\s+matters|of\s+practical)\b)|"
    r"unrelated|did\s+not\s+differ",
    "causal": r"caus(?:e|es|ed|ing)|lead(?:s)?\s+to|led\s+to|result(?:s|ed)?\s+in|"
    r"rais(?:e|es|ed|ing)|boost(?:s|ed|ing)?|driv(?:e|es|en|ing)|improv(?:e|es|ed|ing)|"
    r"increas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|effect\s+of(?!\s+interest)|"
    r"impact(?:s|ed)?\s+on|effects?\s+(?:is|are|was|were)\s+real|real\s+effects?",
    "confirmed": r"confirm(?:s|ed|ing|ation(?!\s+part))?|replicat(?:e|es|ed|ion)",
    # the narrower groups that mark an untagged sentence as a claim about the study's results
    "support_core": r"support(?:s|ed|ing)?|confirm(?:s|ed|ing)?|demonstrat(?:e|es|ed|ing)",
    "causal_verbs": r"caus(?:e|es|ed|ing)|lead(?:s)?\s+to|led\s+to|result(?:s|ed)?\s+in|"
    r"rais(?:e|es|ed|ing)|boost(?:s|ed|ing)?|improv(?:e|es|ed|ing)|increas(?:es|ed)|"
    r"reduc(?:es|ed)",
}
_PATTERNS = {name: re.compile(rf"\b(?:{body})\b") for name, body in _GROUPS.items()}
#: Phrases that hold a negator but deny nothing ("no doubt", "not only ... but").
_NOT_DENIALS = re.compile(
    r"\b(?:no|without|beyond)\s+(?:a\s+)?(?:doubt|question)\b|\bnot\s+only\b|\bnone\s+the\s+less\b"
)
#: A sentence about this study's own results even without a plan id.
_ABOUT_STUDY = re.compile(
    r"\b(?:this|our|the\s+present)\s+(?:study|analysis|paper|survey|work|data|results?|findings?)\b"
)
#: The group "absence" is itself a negation; the others are not claims when negated.
_NEGATABLE = frozenset(_GROUPS) - {"absence"}

#: Words a verdict refuses, by group.
_FORBIDDEN: dict[str, tuple[str, ...]] = {
    "supported": ("overclaim",),
    "trivial": ("overclaim", "strength"),
    "contradicted": ("overclaim", "support"),
    "equivalent": ("overclaim", "strength", "support", "absence"),
    "inconclusive": ("overclaim", "strength", "support", "absence", "significant"),
    "not_computed": ("overclaim", "strength", "support", "absence", "significant"),
    "associated": ("overclaim",),
    "not_associated": ("overclaim", "absence"),
    "candidate": ("overclaim", "strength", "support", "significant", "confirmed"),
    "confirmed_candidate": ("overclaim",),
    "post_hoc": ("overclaim", "strength", "support", "significant", "confirmed"),
}
#: Words that fit a verdict, shown to the writer when a word is refused.
FITTING: dict[str, str] = {
    "supported": "supports the hypothesis; larger than the margin; consistent with the prediction",
    "trivial": "small; too small to matter; inside the margin; negligible in size",
    "contradicted": "contradicts the prediction; opposite in sign to the prediction",
    "equivalent": "no difference larger than the margin; equivalent within the margin",
    "inconclusive": "inconclusive; does not settle the question; imprecise; uncertain",
    "not_computed": "not estimated; no result",
    "associated": "associated; the negative control outcome is associated with the exposure",
    "not_associated": "not associated at the tested level",
    "candidate": "exploratory; a candidate for a later test; not confirmed",
    "confirmed_candidate": "confirmed on held-back rows",
    "post_hoc": "post hoc; descriptive; not judged",
}
#: A candidate or post hoc sentence must say what it is.
_REQUIRED: dict[str, tuple[str, ...]] = {
    "candidate": ("exploratory", "candidate", "hypothesis-generating", "not confirmed"),
    "post_hoc": ("post hoc",),
}


@dataclass(frozen=True)
class Claim:
    id: str
    verdict: str  # a key of _FORBIDDEN
    hypothesis_id: str | None
    observational: bool
    gate_closed: bool = False
    exploratory: bool = False
    label: str = ""  # the plain words of the claim, for the writer


@dataclass
class ClaimCheck:
    problems: list[str] = field(default_factory=list)


def _observational(snapshot: DatasetSnapshot) -> bool:
    for source in snapshot.sources:
        if source.get("role") == "primary":
            design = ((source.get("attributes") or {}).get("design") or "").lower()
            return design not in ASSIGNED_DESIGNS
    return True


def build_claims(
    bundle: EvidenceBundle, plan: AnalysisPlan, snapshot: DatasetSnapshot
) -> dict[str, Claim]:
    """Every claim of the bundle: one per hypothesis (its main program), one per other judged
    experiment, one per negative control, per post hoc analysis and per candidate."""
    observational = _observational(snapshot)
    hypotheses = {h["id"]: h for h in plan.hypotheses}
    main_of = {h["program"]["experiment_id"]: h["id"] for h in plan.hypotheses}
    claims: dict[str, Claim] = {}
    for verdict in bundle.verdicts:
        experiment_id, hid = verdict["experiment_id"], verdict.get("hypothesis_id")
        hypothesis = hypotheses.get(hid or "") or {}
        claim_id = main_of.get(experiment_id, experiment_id)
        claims[claim_id] = Claim(
            id=claim_id,
            verdict=verdict["verdict"],
            hypothesis_id=hid,
            observational=observational,
            gate_closed=verdict.get("gate") == "closed" or verdict.get("p_adjusted") is None,
            exploratory=hypothesis.get("role") == "exploratory"
            or hypothesis.get("label") == "exploratory",
            label=hypothesis.get("statement", ""),
        )
    for entry in bundle.robustness:
        if entry.get("kind") == "negative_control" and entry.get("experiment_id"):
            claims[entry["experiment_id"]] = Claim(
                id=entry["experiment_id"],
                verdict="associated" if entry.get("associated") else "not_associated",
                hypothesis_id=entry.get("hypothesis_id"),
                observational=observational,
                label="negative control outcome",
            )
        if entry.get("kind") == "post_hoc" and entry.get("experiment_id"):
            claims[entry["experiment_id"]] = Claim(
                id=entry["experiment_id"],
                verdict="post_hoc",
                hypothesis_id=entry.get("hypothesis_id"),
                observational=observational,
                label="post hoc analysis",
            )
    tiers = {
        (c.details or {}).get("experiment_id"): c.confirmation_tier.value for c in bundle.candidates
    }
    for entry in bundle.tried_ledger:
        candidate = entry.get("candidate")
        if not candidate:
            continue
        tier = tiers.get(candidate)
        claims[candidate] = Claim(
            id=candidate,
            verdict="confirmed_candidate" if tier in CONFIRMING_TIERS else "candidate",
            hypothesis_id=(entry.get("arguments") or {}).get("hypothesis_id"),
            observational=observational,
            label=f"exploration candidate ({entry.get('candidate_outcome') or tier or 'untested'})",
        )
    return claims


def _matches(group: str, plain: str) -> list[str]:
    """The words of ``group`` that ``plain`` uses as a claim (a negated use does not count)."""
    found = []
    for match in _PATTERNS[group].finditer(plain):
        if group in _NEGATABLE:
            # a negator negates only inside its own clause ("Without adjustment, X causes Y")
            clause = re.split(r"[,;:()–—]", plain[: match.start()])[-1]
            before = " ".join(_NOT_DENIALS.sub(" ", clause).split()[-4:])
            if _NEGATORS.search(before):
                continue
        found.append(match[0])
    return found


def claim_words(plain: str) -> list[str]:
    """Words that make an untagged sentence a claim about the study's own results: support,
    significance, causal verbs and overclaims. Strength words alone do not ("a strong
    assumption")."""
    words: list[str] = []
    for group in ("support_core", "significant", "causal_verbs", "overclaim"):
        words += _matches(group, plain)
    return words


def check_sentence(
    sentence: Sentence,
    claims: Mapping[str, Claim],
    facts: Mapping[str, Fact],
    results_scope: bool,
    implicit: bool = True,
) -> list[str]:
    """The problems of one sentence. ``results_scope`` is true in the sections that state the
    study's own results (abstract, results, discussion, conclusion). A sentence that names a
    claim's id (H1, C1) is held to that claim's words even without its token, and one that names
    the study ("this study") states a result, a citation or not; an overclaim is refused
    everywhere. ``implicit`` false checks only the claim tokens a sentence carries: the methods
    name hypotheses to describe them, not to state their results."""
    problems: list[str] = []
    short = sentence.plain[:80]
    tagged = sentence.of("claim")
    named = (
        [c for c in plan_ids(sentence.text) if c in claims and c not in tagged] if implicit else []
    )
    about_study = bool(named) or bool(_ABOUT_STUDY.search(sentence.plain))
    for claim_id in tagged:
        if claim_id not in claims:
            problems.append(f"'{short}': {{{{claim:{claim_id}}}}} is not a known claim")
    known = [claims[c] for c in tagged if c in claims]
    for ref in sentence.of("ref"):
        fact = facts.get(ref)
        if fact is not None and fact.claim and fact.claim not in tagged:
            problems.append(
                f"'{short}': it prints {{{{ref:{ref}}}}}, a result of {fact.claim}, so it needs "
                f"{{{{claim:{fact.claim}}}}}"
            )
    if not tagged:
        if about_study or (results_scope and not sentence.of("cite")):
            words = claim_words(sentence.plain)
        else:
            words = _matches("overclaim", sentence.plain)
        if words:
            problems.append(
                f"'{short}': '{words[0]}' states a result; add the {{{{claim:ID}}}} it states, "
                "or say it without that word"
            )
    for claim in [*known, *(claims[c] for c in named)]:
        groups = list(_FORBIDDEN.get(claim.verdict, ()))
        if claim.gate_closed and "significant" not in groups:
            groups.append("significant")
        if claim.exploratory:
            groups.append("confirmed")
        if claim.observational:
            groups.append("causal")
        for group in dict.fromkeys(groups):
            words = _matches(group, sentence.plain)
            if words:
                problems.append(_refusal(short, claim, group, words[0]))
        required = _REQUIRED.get(claim.verdict)
        if claim.id in tagged and required and not any(w in sentence.plain for w in required):
            problems.append(
                f"'{short}': a sentence about {claim.id} must say it is "
                + " or ".join(f"'{w}'" for w in required)
            )
    return list(dict.fromkeys(problems))


def _refusal(short: str, claim: Claim, group: str, word: str) -> str:
    if group == "causal":
        why = "the data are observational, so no result causes, raises or improves anything"
    elif group == "significant" and claim.gate_closed:
        why = "its gate was closed, so its p value was not adjusted and it is never significant"
    elif group == "confirmed" and claim.exploratory:
        why = "it is an exploratory hypothesis, so nothing about it is confirmed"
    else:
        why = f"its verdict is {claim.verdict}"
    fitting = FITTING.get(claim.verdict, "")
    return f"'{short}': '{word}' does not fit {claim.id}: {why}" + (
        f" (words that fit: {fitting})" if fitting else ""
    )
