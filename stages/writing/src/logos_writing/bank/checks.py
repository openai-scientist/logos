"""The bank's rules checked in the written text, each as the bank says it is checked (logos spec 11,
WB-612, WB-613, WB-622, WB-624, WB-701).

* A phrase a rule says to avoid (``spec.avoidPhrases``), in the rule's sections:
  - an approved ``mechanical`` rule blocks: code alone checks it, and the writer is told to fix it;
  - an approved ``heuristic`` or ``model`` rule is a signal code found, for the reviewer to confirm
    (code finds the signal, a reviewer reads it);
  - a draft whose source was checked warns; an unverified draft is left out (Q-B10).
* A word of a lexical set rated stronger than the claim its sentence carries may take warns: the
  sets are drafts, and logos's own word lists still block (WB-622, WB-623). A word counts only
  where it claims, read as logos's own strength check reads its words (Q-B21).
"""

from __future__ import annotations

import re
from functools import cache
from typing import Any, Literal

from logos_writing.bank.data import STRENGTHS, Bank, strength_rank
from logos_writing.bank.guidance import BANK_OF, use_of
from logos_writing.style import claim_spans, claimed_text, reads_as_claim
from logos_writing.tokens import CITE

Verdict = Literal["block", "review", "warn"]
#: A mechanical rule whose signal reads only part of a section, by the bank's own words: the
#: signal of ``rule.ws.avoid-undermining-resolution`` searches "the last two sentences" (of the
#: paper's resolution). A test holds the signal to those words.
LAST_SENTENCES = {"rule.ws.avoid-undermining-resolution": 2}


@cache
def _pattern(phrase: str) -> re.Pattern[str]:
    p = phrase.strip()
    head = r"\b" if p[:1].isalnum() else ""
    tail = r"\b" if p[-1:].isalnum() else ""
    return re.compile(head + re.escape(p) + tail, re.I)


def verdict_of(rule: dict[str, Any]) -> Verdict | None:
    use = use_of(rule)
    if use is None:
        return None
    if use == "suggestion":
        return "warn"
    return "block" if rule["check"]["mode"] == "mechanical" else "review"


def phrase_rules(bank: Bank) -> list[dict[str, Any]]:
    return [r for r in bank.entries("rules") if (r.get("spec") or {}).get("avoidPhrases")]


def applies_in(rule: dict[str, Any], section_id: str) -> bool:
    """A rule's sections, read for logos's: Limitations is the bank's Discussion move that bounds
    the claims (Q-B1), Data the bank's Methods."""
    bank_section = {"limitations": "discussion", "data": "methods"}.get(section_id, section_id)
    sections = rule.get("sections") or []
    return "any" in sections or bank_section in sections


def in_scope(rule: dict[str, Any], section_id: str, steps: set[str]) -> bool:
    """The rule's scope is its steps, else its sections (bank schema: "the scope is ``steps`` and
    ``sections``"). ``steps``: the step the sentence does, or the steps its moves draw on."""
    own = set(rule.get("steps") or [])
    if own:
        return bool(own & steps)
    return applies_in(rule, section_id)


def phrase_findings(
    bank: Bank, section_id: str, sentences: list[tuple[str, str, set[str]]]
) -> list[dict[str, Any]]:
    """Each phrase a rule says to avoid, in the sentences of one section given in their order
    (locator, text, steps), with what it does: block, review or warn."""
    out = []
    for rule in phrase_rules(bank):
        verdict = verdict_of(rule)
        if verdict is None:
            continue
        last = LAST_SENTENCES.get(rule["id"])
        if last:
            # Its signal reads a place in the section, not a step: the section's last sentences.
            scope = sentences[-last:] if applies_in(rule, section_id) else []
        else:
            scope = [x for x in sentences if in_scope(rule, section_id, x[2])]
        for locator, text, _ in scope:
            for phrase in rule["spec"]["avoidPhrases"]:
                if _pattern(phrase).search(text):
                    out.append(
                        {
                            "rule": rule["id"],
                            "status": rule["status"],
                            "mode": rule["check"]["mode"],
                            "verdict": verdict,
                            "locator": locator,
                            "phrase": phrase,
                            "statement": rule["statement"],
                        }
                    )
    return out


#: A word that turns what follows it, within its clause, into what is not claimed.
_NEGATION = re.compile(r"\b(?:not|no|never|neither|nor|cannot|without)\b|n't\b", re.I)
#: What a claim verb's subject names when the verb claims: the study, its results or the writers,
#: the subjects logos's own strength check reads "support" with (``s-strength-indicate-words``).
_CLAIMANT = re.compile(
    r"\b(?:we|evidence|results?|data|findings?|estimates?|analys[ie]s|gains?|study|this|these)\b"
    r"(?:\s+\S+){0,3}\s*$",
    re.I,
)
#: Sets whose members are verbs or modals.
VERB_KINDS = {"hedge_verbs", "hedge_modals", "association_verbs", "reporting_verbs"}


def negated(text: str, at: int) -> bool:
    """Whether the word at ``at`` is negated: a negation among the three words before it, in the
    same clause ("not as evidence of …"). A negated claim word claims nothing, as logos's own
    strength check reads a negated claim verb (``s-negated-claim-exempt``)."""
    clause = re.split(r"[,;:.]", text[:at])[-1]
    return bool(_NEGATION.search(" ".join(clause.split()[-3:])))


def claims_at(claimed: str, word: str, at: int, kind: str, verb: bool, spans) -> bool:
    """Whether the word of a rated set at ``at`` in a sentence's claimed text makes a claim
    (logos spec 11, Q-B18 (5), Q-B21), read as logos's own strength check reads its words:

    * a word logos's own lists hold counts where that check reads it as a claim word (``spans``);
    * any other verb or modal counts with the study, its results or the writers as its subject,
      and not when "not" follows it ("the team should assess" is advice; "would not hold" claims
      nothing); a reporting verb has the cited source as its subject, and its sentence cites;
    * a noun counts where it introduces what is claimed ("evidence that", "evidence for"); as a
      subject its verb carries the claim and is read by itself;
    * a negated word never counts."""
    if negated(claimed, at):
        return False
    after = claimed[at + len(word) :].split()
    if reads_as_claim(word):
        return any(s <= at < e for s, e in spans)
    if kind == "hedge_nouns":
        return bool(after) and after[0].lower().strip(",;:") in {"that", "for", "of"}
    if verb and kind != "reporting_verbs":
        if after and (after[0].lower() == "not" or after[0].lower().startswith("n't")):
            return False
        clause = re.split(r"[,;:.]", claimed[:at])[-1]
        return bool(_CLAIMANT.search(clause))
    return True


def lexical_findings(
    bank: Bank, sentences: list[tuple[str, str, str | None]]
) -> list[dict[str, Any]]:
    """Each word of a rated lexical set stronger than the level its sentence's claims may take
    (locator, text, logos level or None), once a word, at the strongest set that holds it. What
    claims nothing is read past, as logos's own strength check does: a negated claim verb, a
    negated word, a pointer to an exhibit and a word that does not claim (``claims_at``). A set of
    reporting verbs ("verbs by which the writer
    presents the cited result as true") reads only a sentence that cites a source: in a sentence
    that cites nothing its verbs report no one, as "identify" in "help identify students at risk".
    Warnings only: the sets are drafts (WB-622)."""
    rated = [s for s in bank.entries("lexical-sets") if s.get("strength") in STRENGTHS]
    out = []
    for locator, text, level in sentences:
        if level is None:
            continue
        allowed = BANK_OF[level]
        claimed = claimed_text(text)
        spans = claim_spans(text)
        cites = bool(CITE.search(text))
        found: dict[str, dict[str, Any]] = {}
        for lex in rated:
            if strength_rank(lex["strength"]) <= strength_rank(allowed):
                continue
            if lex.get("kind") == "reporting_verbs" and not cites:
                continue
            kind = lex.get("kind", "")
            for member in lex.get("members") or []:
                word = member.get("text") or ""
                verb = kind in VERB_KINDS or (member.get("voc") or "").endswith("-v")
                if not word or not any(
                    claims_at(claimed, word, m.start(), kind, verb, spans)
                    for m in _pattern(word).finditer(claimed)
                ):
                    continue
                key = word.lower()
                if key in found and strength_rank(found[key]["set_strength"]) >= strength_rank(
                    lex["strength"]
                ):
                    continue
                found[key] = {
                    "set": lex["id"],
                    "status": lex["status"],
                    "verdict": "warn",
                    "locator": locator,
                    "word": word,
                    "set_strength": lex["strength"],
                    "allowed": allowed,
                }
        out += found.values()
    return out
