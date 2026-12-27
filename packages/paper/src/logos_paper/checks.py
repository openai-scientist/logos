"""The four checks code runs on a draft: only what is true or false, never how it reads.

1. **Numbers**: every number in the prose is a value of the fact sheet, at the precision written
   (a share may be written as a percentage). Years, the ids of the paper (H1, S3, Figure 2) and
   counts up to ten are not read.
2. **Citations**: every marker ``[S3]`` names a paper the literature review kept.
3. **Conclusions**: the Results and the Abstract name each hypothesis with the conclusion its
   locked rule reached, and no paragraph names it with another conclusion.
4. **The level of the claim**: an exploration confirms nothing; an associational or comparative
   claim says no cause.

A failure names the section and the sentence, so the fix touches that sentence alone."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from logos_paper.facts import NUMBER, _value

Json = dict[str, Any]

#: the words a reader would take as each conclusion of a locked rule
CONCLUSION_WORDS: dict[str, tuple[str, ...]] = {
    "better_meaningful": ("meaningful", "by more than the smallest"),
    "better_size_unclear": ("better", "outperform", "higher", "lower"),
    "equivalent": ("equivalent",),
    "worse": ("worse",),
    "inconclusive": (
        "inconclusive",
        "could not tell",
        "cannot tell",
        "did not settle",
        "not detected",
        "no conclusion",
    ),  # fmt: skip
    "precise_enough": ("precise",),
    "not_precise_enough": ("precise",),
    "stable": ("stable",),
    "not_stable": ("not stable", "unstable"),
}
#: words that state a conclusion other than the one reached, by the conclusion reached
CONTRARY: dict[str, tuple[str, ...]] = {
    "equivalent": ("significantly better", "significantly worse", "outperformed", "superior"),
    "inconclusive": (
        "significantly better",
        "superior",
        "outperformed",
        "equivalent",
        "no difference",
    ),  # fmt: skip
    "worse": ("superior", "outperformed"),
    "better_size_unclear": ("meaningfully better", "by a meaningful", "equivalent"),
}
CONFIRMING = re.compile(r"\b(confirm(s|ed)?|prove[sd]?|establish(es|ed)|demonstrate[sd]? that)\b",
                        re.IGNORECASE)  # fmt: skip
CAUSAL = re.compile(
    r"\b(causes?|caused|causal(ly)?|leads? to|led to|resulted in|the effect of|"
    r"is responsible for)\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"^(19|20)\d\d$")
_IDS = re.compile(r"\b(?:[HSRLTF]\d+|Figure \d+|Table \d+|Section \d+|\d+-fold)\b")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_MARKER = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")


@dataclass(frozen=True)
class Failure:
    check: str
    section: str
    sentence: str
    why: str

    def as_dict(self) -> Json:
        return {"check": self.check, "section": self.section, "sentence": self.sentence,
                "why": self.why}  # fmt: skip


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE.split(text.replace("\n", " ")) if s.strip()]


def _allowed(values: list[float]) -> list[float]:
    out = set()
    for v in values:
        out.add(round(v, 6))
        out.add(round(abs(v), 6))
        out.add(round(v * 100, 6))
        out.add(round(abs(v) * 100, 6))
    return sorted(out)


def _matches(value: float, written: str, allowed: list[float]) -> bool:
    decimals = len(written.split(".", 1)[1]) if "." in written else 0
    step = 0.5 * 10 ** (-decimals)
    return any(abs(a - value) <= step + 1e-9 or abs(abs(a) - abs(value)) <= step + 1e-9
               for a in allowed)  # fmt: skip


def numbers(sections: dict[str, str], values: list[float]) -> list[Failure]:
    allowed = _allowed(values)
    out = []
    for name, body in sections.items():
        if name == "References":
            continue
        for sentence in _sentences(body):
            plain = _IDS.sub(" ", _MARKER.sub(" ", sentence))
            for token in NUMBER.findall(plain):
                raw = token.replace("−", "-").rstrip("%").replace(",", "")
                value = _value(token)
                if value is None or _YEAR.match(raw.lstrip("-")):
                    continue
                if "." not in raw and abs(value) <= 10:
                    continue
                if not _matches(value, raw.lstrip("-"), allowed):
                    out.append(Failure("number", name, sentence,
                                       f"{token} is not a value of the package"))  # fmt: skip
    return out


def citations(sections: dict[str, str], papers: list[str]) -> list[Failure]:
    known = set(papers)
    out = []
    for name, body in sections.items():
        for sentence in _sentences(body):
            for group in _MARKER.findall(sentence):
                for marker in re.split(r"\s*[,;]\s*", group):
                    if marker not in known:
                        why = f"[{marker}] is not a paper the review kept"
                        out.append(Failure("citation", name, sentence, why))
    return out


def conclusions(sections: dict[str, str], claims: dict[str, Json]) -> list[Failure]:
    out = []
    for member, claim in claims.items():
        reached = str(claim.get("conclusion") or "")
        words = CONCLUSION_WORDS.get(reached, ())
        for name in ("Abstract", "Results"):
            body = sections.get(name, "")
            said = [s for s in _sentences(body) if re.search(rf"\b{member}\b", s)]
            if not said:
                out.append(Failure("conclusion", name, "",
                                   f"{member} is not named with its conclusion"))  # fmt: skip
            elif words and not any(w in s.lower() for s in said for w in words):
                out.append(Failure("conclusion", name, said[0],
                                   f"{member}: the rule concluded '{reached}'"))  # fmt: skip
        for name, body in sections.items():
            for s in _sentences(body):
                if re.search(rf"\b{member}\b", s) and any(
                    w in s.lower() for w in CONTRARY.get(reached, ())
                ):
                    out.append(Failure("conclusion", name, s,
                                       f"{member}: the rule concluded '{reached}', "
                                       "this sentence says otherwise"))  # fmt: skip
    return out


_NEGATED = re.compile(r"\b(not|no|never|cannot|nor|without)\b(\W+\w+){0,3}\W*$", re.IGNORECASE)


def _asserted(pattern: re.Pattern[str], sentence: str) -> bool:
    """Whether the sentence asserts what ``pattern`` names: "does not confirm" and "has not
    been established" deny it."""
    return any(not _NEGATED.search(sentence[: m.start()]) for m in pattern.finditer(sentence))


def claim_level(sections: dict[str, str], level: str, claim: str | None) -> list[Failure]:
    out = []
    for name, body in sections.items():
        if name in ("References",):
            continue
        for s in _sentences(body):
            if level == "exploration" and _asserted(CONFIRMING, s):
                out.append(Failure("level", name, s,
                                   "an exploration confirms nothing: it is a lead"))  # fmt: skip
            if (
                claim != "causal"
                and CAUSAL.search(s)
                and not re.search(r"\b(not|no|cannot|does not)\b.{0,40}\bcaus", s, re.IGNORECASE)
            ):
                why = "the plan claims no cause: say association or comparison"
                out.append(Failure("level", name, s, why))
    return out


def run(sections: dict[str, str], found: Json, values: list[float]) -> list[Failure]:
    """Every check on a draft."""
    levels = {d.get("level") for d in found.get("designs") or []}
    level = "exploration" if levels == {"exploration"} else "confirmation"
    claims = {d.get("claim") for d in found.get("designs") or []}
    claim = "causal" if claims == {"causal"} else None
    return [
        *numbers(sections, values),
        *citations(sections, [p["id"] for p in found.get("papers") or []]),
        *conclusions(sections, found.get("claims") or {}),
        *claim_level(sections, level, claim),
    ]
