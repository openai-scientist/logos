"""The four checks code runs on a draft: only what is true or false, never how it reads.

1. **Numbers**: every number in the prose is a value of the fact sheet, at the precision written,
   with its sign ("0.2 lower" is -0.2) and its unit (a share may be written as a percentage), and
   where the sentence names a result or a hypothesis, not the number of another one. A number
   worked out from two values that stand in the same sentence passes when it is what the sentence
   calls it: the sum, the difference, the ratio, the share or the change of them.
   Years, the ids of the paper (H1, S3, Figure 2) and counts up to ten are not read. A number
   marked with its source ("[R2]", which no reader sees) is a number of that source.
2. **Citations**: every marker ``[S3]`` names a paper the literature review kept.
3. **Conclusions**: the Results and the Abstract give the conclusion the locked rule of each
   hypothesis reached (by its id where there are several), and no sentence gives another one, or
   any where the rule reached none.
4. **The level of the claim**: an exploration confirms nothing; an associational or comparative
   claim says no cause. What another paper found, and a cause that is only supposed, are free.

A failure names the section and the sentence, so the fix touches that sentence alone."""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from logos_paper.facts import MARK, NUMBER, SEVERAL, _value, last, naming
from logos_paper.facts import numbers as numbers_of

Json = dict[str, Any]

_OTHER_WAY = {"higher": "lower", "lower": "higher", "better": "worse", "worse": "better"}
_TELLS_NOTHING = r"inconclusive|(?:cannot|could not|can not|unable to) tell|no conclusion"
#: words that state a conclusion of a locked rule as the one reached
_STATES = {
    "equivalent": r"equivalen\w*(?!\W+(?:range|margin|bounds?|region|zone|limits?|threshold|rule))",
    "inconclusive": _TELLS_NOTHING,
    "meaningful": r"by a meaningful amount|meaningfully (?:better|worse|higher|lower)",
    "ahead": r"outperform\w*|superior\b|no difference",
    "apart": r"significantly (?:better|worse|higher|lower)(?! than zero)",
    "gain": r"meaningful (?:gain|improvement|benefit|advantage)",
    "precise": r"(?<!not )(?<!im)precise\w* enough|with the precision asked",
    "not_precise": r"not precise|imprecise|too wide",
    "stable": r"(?<!not )(?<!un)\bstable",
    "not_stable": r"not stable|unstable",
    "taken_back": r"withdrawn|no (?:usable|valid|reliable) (?:\w+ )?(?:result|finding|estimate)",
}
#: what an interval leaves possible, which is no conclusion: "it includes a meaningful gain"
_POSSIBLE = re.compile(
    r"\b(?:interval|range|bounds?|data)\b.*\b(?:includ\w*|contain\w*|cover\w*|span\w*|allow\w*|"
    r"extend\w*)\b|\b(?:possible|plausible|compatible with|consistent with|may|might|could)\b",
    re.IGNORECASE)  # fmt: skip
#: what another value would have made of a result is not what it is
_WOULD = re.compile(
    r"\b(?:would|could|might)\s+(?:\w+\s+)?(?:make|turn|change|move|render|leave)\b", re.IGNORECASE
)
#: "H1, that B is better by a meaningful amount, was inconclusive": what it says, and what came
_STATED = re.compile(
    r"(\bH\d+), (?:that|which|the hypothesis that)\b.+?,(?= (?:is|was|remain\w*)\b)"
)
#: "the interval reached beyond the range of practical equivalence": that is no equivalence
_PAST = re.compile(r"\b(?:beyond|outside|past)\b[^,;.]*?\bequivalen\w*", re.IGNORECASE)
#: the same, said of a result without its id
_TAKEN_BACK = re.compile(
    r"\b(?:estimate|result|finding|comparison)\b.{0,160}?\b(?:is|are|was|were)\W+"
    r"(?:\w+\W+){0,2}withdrawn\b", re.IGNORECASE)  # fmt: skip
#: what a reader must find said of a hypothesis, by the conclusion its rule reached. ``{side}``:
#: the word of the rule, "higher" where more is what the groups differ in
_SAID = {
    "better_meaningful": r"meaningful|by more than the smallest",
    "better_size_unclear": r"\b(?:better|outperform\w*|exceed\w*|{side})\b",
    "equivalent": r"equivalen",
    "worse_meaningful": r"meaningful|by more than the smallest",
    "worse": r"\b(?:worse|below|underperform\w*|{side})\b",
    "inconclusive": _TELLS_NOTHING + r"|(?:not|n't) (?:settle|detected)|undecided",
    "precise_enough": r"precis",
    "not_precise_enough": _STATES["not_precise"] + r"|not (?:\w+ )?with the precision",
    "stable": _STATES["stable"],
    "not_stable": _STATES["not_stable"],
}
#: the statements that contradict each conclusion
_AGAINST = {
    "better_meaningful": ("equivalent", "inconclusive", "side"),
    "better_size_unclear": ("equivalent", "inconclusive", "meaningful", "gain", "side"),
    "worse_meaningful": ("equivalent", "inconclusive", "side", "gain"),
    "worse": ("equivalent", "inconclusive", "side", "ahead", "gain"),
    "equivalent": ("inconclusive", "meaningful", "gain", "ahead", "apart"),
    "inconclusive": ("equivalent", "meaningful", "gain", "ahead", "apart"),
    "precise_enough": ("not_precise",),
    "not_precise_enough": ("precise",),
    "stable": ("not_stable",),
    "not_stable": ("stable",),
}
#: a sentence on what was expected, planned or tried beside the locked comparison
_BESIDE = re.compile(
    r"\b(develop\w*|explorat\w*|lead|robust\w*|sensitiv\w*|unadjusted|alternative\w*|exclud\w*|"
    r"predict\w*|expect\w*|ask(?:s|ed)?|if|would|"
    r"rule (?:calls|called|classif\w*|also|disting\w*))\b",
    re.IGNORECASE,
)
#: "a new sample is needed to confirm it", "must be confirmed": what is still to be done
_TO_DO = "(?i:{}|{})".format(
    "".join(
        rf"(?<!\b{w} )"
        for w in ("to", "must", "should", "could", "would", "might", "may", "can", "be")
    ),
    "|".join(rf"(?<=\b{w} )" for w in ("able to", "we can", "us to")),
)
CONFIRMING = re.compile(
    rf"\b{_TO_DO}(confirm(s|ed)?|prove[sd]?|"
    r"establish(es|ed)(?! (?:before|after|at)\b)|demonstrate[sd]? that)\b",
    re.IGNORECASE,
)
CAUSAL = re.compile(
    r"\b(causes?|caused|causal(ly)?|(?:leads? to|led to|resulted in)"
    # a rule leads to its conclusion: that is reasoning, and no cause in the world
    r"(?! (?:[\w-]+ ){0,4}(?:conclusions?|reading|answer|interpretation|decision|choice)\b)|"
    r"the effect of|is responsible for)\b",
    re.IGNORECASE,
)
_YEAR = re.compile(r"^(19|20)\d\d$")
_IDS = re.compile(
    r"\b(?:[HSRLTFX]\d+|LIM\d+|(?:Figure|Table|Section) \d+|\d+-fold|"
    rf"(?:(?P<fig>Figure)|(?P<tab>Table)|Section)s (?P<ids>{SEVERAL}))\b"
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
_MARKER = re.compile(r"\[(S\d+(?:\s*[,;]\s*S\d+)*)\]")
#: a paragraph, a heading or an item of a list: no sentence runs over it
_BLOCK = re.compile(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+[.)])\s)")
_HEADING = re.compile(r"^\s*#{1,6}\s.*$", re.MULTILINE)
#: a cause supposed, not claimed
_SUPPOSED = re.compile(
    r"\b(?:may|might|could|would|can|possib\w*|hypothes\w*|suppos\w*|assum\w*|predict\w*|"
    r"expect\w*|propos\w*|theor\w*|mechanism|rival|alternative|explanation|question)\b",
    re.IGNORECASE,
)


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
    return [s.strip() for block in _BLOCK.split(_HEADING.sub("\n\n", text))
            for s in _SENTENCE.split(" ".join(block.split())) if s.strip()]  # fmt: skip


#: words that give a number written without a sign the side below zero; the lower end of an
#: interval is none
_BELOW = re.compile(
    # "0.24, lower than 0.31" compares two values, and gives the first no sign
    r"\b(?!(?<=, )(?:\w+ than|below) \W?\d)(lower(?! (?:\w+ )?(?:bound|limit|end)\b)|less|"
    r"fewer|below|worse|smaller|shorter|"
    r"decreas\w*|reduc\w*|declin\w*|drop\w*|fell|fall\w*|loss|lost|negative|minus|disadvantage|behind)\b",
    re.IGNORECASE,
)
#: words that tell how far apart, and not which way
_APART = re.compile(r"\b(?:gaps?|beats?)\b[^.;,]{0,40}$", re.IGNORECASE)
_P_BELOW = re.compile(r"\bp\s*<\s*$", re.IGNORECASE)  # "p < 0.001"
_DEBT = re.compile(r"[-−]\s?[$€£¥]\s?$")  # "−$20.24"
_ABOUT = re.compile(r"\b(?:about|near|nearly|roughly|around|approximately)\s+$", re.IGNORECASE)
_SHARE = re.compile(r"\s*(?:%|percent)", re.IGNORECASE)
#: "20–35%", "20 and 35%": the sign after the last one may be said of both
_FIRST = re.compile(r"\s*(?:[-–]|to\b|and\b|or\b)\s*[-−+]?\d[\d.,]*\s*"
                    r"(?:%|percent|points?\b)", re.IGNORECASE)  # fmt: skip
#: a difference of two shares, and never the change of one
_POINTS = re.compile(r"\s*(?:%|percentage)[\s-]points?\b", re.IGNORECASE)
#: points of a scale, or percentage points said short: either
_EITHER = re.compile(r"\s*points?\b", re.IGNORECASE)
#: "+3.3 percentage points (95% interval, +0.5 to +6.1)": the interval is in the unit before it
_IN_POINTS = re.compile(r"(?:%|percentage)[\s-]points?\s*\([^()]*\binterval\b[^()]*$",
                        re.IGNORECASE)  # fmt: skip
_SUM = re.compile(
    r"\b(?:sums?|summed|totals?|totall?ing|together|combined|altogether|in all|plus|"
    r"add(?:s|ed|ing)?|both)\b|\+", re.IGNORECASE)  # fmt: skip
_RATIO = re.compile(
    r"\b(?:ratio|times|fold|factor|half|twice|double|multiple|per|average|each|divided|"
    r"relative to|as (?:large|big|high|many|much|wide|long))\b|[×/÷]", re.IGNORECASE)  # fmt: skip
_CHANGE_OF = re.compile(
    r"\b(?:higher|lower|more|less|fewer|greater|larger|smaller|increas\w*|decreas\w*|reduc\w*|"
    r"rose|rise|fell|fall|drop\w*|declin\w*|grew|growth|gain\w*|chang\w*|relative|above|below|"
    r"wider|narrower|longer|shorter|worse|better)\b", re.IGNORECASE)  # fmt: skip


def _holds(sentence: str, start: int, token: str, values: list[float]) -> bool:
    """Whether a number of a sentence is one of ``values``: its sign, unit and precision too."""
    raw = token.replace("−", "-").rstrip("%").replace(",", "")
    value = abs(float(raw))
    plain, _, power = raw.lower().partition("e")
    decimals = (len(plain.split(".", 1)[1]) if "." in plain else 0) - int(power or 0)
    if _ABOUT.search(sentence[:start]):  # "near 18,600" is rounded where its zeros begin
        decimals -= len(raw) - len(raw.rstrip("0")) if "." not in raw else 0
    near = 0.5 * 10 ** (-decimals) * (1 + 1e-6)
    if _P_BELOW.search(sentence[:start]):
        return any(0 <= v < value for v in values)
    after = start + len(token)
    counted = (
        (100,) if _shared(sentence, start, token)
        else (1, 100) if _EITHER.match(sentence, after) or _FIRST.match(sentence, after)
        or _IN_POINTS.search(sentence[:start])
        else (1,)
    )  # fmt: skip
    signs = (
        (-1,) if raw.startswith("-") or _DEBT.search(sentence[:start])
        else (1,) if sentence[:start].endswith("+")
        else (1, -1) if _BELOW.search(sentence) or _APART.search(sentence[:start])
        else (1,)
    )  # fmt: skip
    return any(abs(sign * v * unit - value) <= near
               for v in values for sign in signs for unit in counted)  # fmt: skip


def _shared(sentence: str, start: int, token: str) -> bool:
    """Whether a number of a sentence is a share: "20%", "20 percent", "20 percentage points"."""
    return token.endswith("%") or _SHARE.match(sentence, start + len(token)) is not None


#: a total and nothing else, or a distance: which of two numbers of a sentence it is
_TOTAL = re.compile(r"\b(?:sums?|summed|totals?|totall?ing)\b", re.IGNORECASE)
_DISTANCE = re.compile(r"\b(?:differ\w*|gaps?|minus|apart|points?)\b", re.IGNORECASE)
#: "5.34 units of 10,000 dollars, about 53,400 dollars": the unit a value is counted in
_COUNTED_IN = re.compile(r"\bunits? of (10{2,}|10{0,2}(?:,000)+)\b", re.IGNORECASE)
#: a count of things beside it is no value of that unit: "120 patients"
_THINGS = re.compile(r"\s+(?!(?:to|and|or|in|with|units?)\b)[a-z]")
_UP = re.compile(r"\b(?:higher|more|greater|larger|increas\w*|rose|rise|grew|growth|gain\w*|above|"
                 r"wider|longer|up)\b", re.IGNORECASE)  # fmt: skip
_DOWN = re.compile(r"\b(?:lower|less|fewer|smaller|decreas\w*|reduc\w*|fell|fall|drop\w*|"
                   r"declin\w*|below|narrower|shorter|down)\b", re.IGNORECASE)  # fmt: skip
_RATIO_OF = re.compile(r"\bratio of \S+ to\b", re.IGNORECASE)


def _worked_out(sentence: str, start: int, token: str, values: list[float]) -> bool:
    """Whether a number is what the sentence calls it of two values of the package that stand in it
    and are counted alike: their sum, difference, ratio or relative change, the count that a
    share of one of them is, or one of them out of the unit the sentence says it is counted in."""
    plain = _IDS.sub(lambda m: " " * len(m.group()), sentence)
    is_share = _shared(sentence, start, token)
    points = _POINTS.match(sentence, start + len(token.rstrip("%"))) is not None
    either = _EITHER.match(sentence, start + len(token)) is not None
    shares: list[tuple[int, float]] = []  # where each stands, and its value on either side of zero
    counts: list[tuple[int, float]] = []
    for m in NUMBER.finditer(plain):
        value = _value(m.group())
        if m.start() == start or value is None:
            continue
        if not _holds(sentence, m.start(), m.group(), values):
            continue
        signs = (1, -1) if value > 0 and _BELOW.search(sentence) else (1,)
        share = _shared(sentence, m.start(), m.group())
        if share or _FIRST.match(sentence, m.end()):
            shares += [(m.start(), s * value / 100) for s in signs]
        if not share:
            counts += [(m.start(), s * value) for s in signs]
            if points and abs(value) <= 1:  # "0.35 and 0.20, 15 percentage points apart"
                shares += [(m.start(), s * value) for s in signs]
    ratio, change = _RATIO.search(sentence), _CHANGE_OF.search(sentence)
    apart = _DISTANCE.search(sentence)
    one_ratio = ratio and ratio.group().lower() == "ratio" and "differ" not in sentence
    one_sum = _TOTAL.search(sentence) and not (apart or change or ratio)
    relative = is_share and not points and re.search(r"\brelative\b", sentence, re.IGNORECASE)
    ordered = _RATIO_OF.search(sentence)
    made: list[float] = []
    if (unit := _COUNTED_IN.search(sentence)) and not is_share and start > unit.start():
        made += [a * float(unit[1].replace(",", "")) for i, a in counts if i != unit.start(1)
                 and not _THINGS.match(plain, NUMBER.match(plain, i).end())]  # fmt: skip
    for alike, same_unit in ((shares, is_share or either), (counts, not is_share)):
        for (i, a), (j, b) in ((x, y) for x in alike for y in alike if x[0] != y[0]):
            if same_unit and not (one_ratio or one_sum or relative):
                made.append(a - b)
            # "120 women and 80 men, 200 people"
            people = (alike is counts and a % 1 == b % 1 == 0 and " and " in sentence
                      and not (apart or change or ratio))  # fmt: skip
            if same_unit and (_SUM.search(sentence) or people):
                made.append(a + b)
            if points or not b:
                continue
            if is_share and change:  # of where it began: 20% to 35% is a rise of 75%
                up, down = _UP.search(sentence), _DOWN.search(sentence)
                if up or not down if a / b > 1 else down or not up:
                    made += [a / b - 1, abs(a / b - 1)]
            if (is_share or ratio) and not (ordered and i > j):
                made.append(a / b)
    if _holds(sentence, start, token, made):
        return True
    count = _value(token)
    return (
        "." not in token
        and not is_share
        and any(  # "883 of 21,566 (4.09%)"
            _holds(sentence, m.start(), m.group(), [count / a])
            for _, a in counts
            if a > count
            for m in NUMBER.finditer(plain)
            if _shared(sentence, m.start(), m.group())
            and _holds(sentence, m.start(), m.group(), values)
        )
    )


def _written(body: str, most: dict[str, int] | None = None) -> list[tuple[str, int, str]]:
    """Each number of a text that is checked: its sentence, where it stands in it, and itself.
    ``most``: the last figure and table there are."""

    def ids(m: re.Match[str]) -> str:
        kind = "Figure" if m["fig"] else "Table" if m["tab"] else None
        rest = "" if kind is None or most is None else naming(
            m["ids"], most.get(kind, 0), m.string[m.end():])[1]  # fmt: skip
        return " " * (len(m.group()) - len(rest)) + rest

    out = []
    for sentence in _sentences(body):
        plain = sentence
        for marker in (_MARKER, MARK):
            plain = marker.sub(lambda m: " " * len(m.group()), plain)
        plain = _IDS.sub(ids, plain)
        for found in NUMBER.finditer(plain):
            raw, value = found.group().rstrip("%").replace(",", ""), _value(found.group())
            if value is None or _YEAR.match(raw):
                continue
            if (raw.lstrip("-−").isdigit() and abs(value) <= 10
                    and not _shared(sentence, found.start(), found.group())
                    and not _EITHER.match(sentence, found.end())):  # fmt: skip
                continue
            out.append((sentence, found.start(), found.group()))
    return out


def _last(found: Json) -> dict[str, int]:
    return last(x["id"] for k in ("figures", "tables") for x in found.get(k) or [])


def numbers(
    sections: dict[str, str], values: list[float], most: dict[str, int] | None = None
) -> list[Failure]:
    return [
        Failure("number", name, sentence, f"{token} is not a value of the package, as it is "
                "written (sign, unit, digits)")
        for name, body in sections.items() if name != "References"
        for sentence, start, token in _written(body, most)
        if not _holds(sentence, start, token, values)
        and not _worked_out(sentence, start, token, values)
    ]  # fmt: skip


def _values(found: Json, name: str) -> list[float]:
    """The numbers of one result, or of all that was found of a hypothesis."""
    if name[0] == "R":
        return numbers_of({"results": [r for r in found.get("results") or [] if r["id"] == name]})
    return numbers_of({k: [x for x in found.get(k) or [] if x.get("hypothesis") == name]
                       for k in ("results", "tables")})  # fmt: skip


#: "p < 0.05" as the line a rule draws, and not as what a test gave
_LINE = re.compile(
    r"\b(?:if|when\w*|threshold|criteri\w+|cut-?off|requir\w*|defin\w*|level)\b", re.I
)


def _p_of(x: Any, told: bool = False) -> list[float]:
    """The p-values a part of the sheet holds."""
    if isinstance(x, dict):
        return [p for k, v in x.items() for p in _p_of(v, told or re.match(r"p(?:$|_)", k))]
    if isinstance(x, list):
        return [p for v in x for p in _p_of(v, told)]
    return [float(x)] if told and isinstance(x, (int, float)) and not isinstance(x, bool) else []


_EACH = re.compile(r"\b(?:both|each|all)\s+(?:about\s+|at\s+)?[-−$€£]?$", re.IGNORECASE)


def _estimates(x: Any) -> list[float]:
    """What a part of the sheet measured: its estimates and their ends, and no count."""
    if isinstance(x, list):
        return [v for y in x for v in _estimates(y)]
    if not isinstance(x, dict):
        return []
    own = {k: x[k] for k in ("estimate", "low", "high", "difference") if k in x}
    counted = " ".join(str(x.get(k) or "") for k in ("units", "unit", "label"))
    own["units"] = "%" if re.search(r"%|percent", counted, re.IGNORECASE) else ""
    inside = [v for y in x.values() if isinstance(y, dict | list) for v in _estimates(y)]
    return numbers_of({"results": [own]}) + inside


def sources(found: Json) -> dict[str, tuple[list[float], list[float]]]:
    """What an author may mark a number with: all its numbers, and what it measured."""
    return {x["id"]: (numbers_of({"results": [x]}), _estimates(x))
            for k in ("results", "extra_analyses", "tables", "figures")
            for x in found.get(k) or [] if x.get("id")}  # fmt: skip


def _of_mark(part: str) -> list[str]:
    return [i for m in MARK.findall(part) for i in re.split(r"\s*[,;]\s*", m)]


def marked(sections: dict[str, str], found: Json) -> list[Failure]:
    """A number is of the source its sentence marks: two samples of a study hold the same
    quantities, and only the mark tells which of them is meant."""
    of = sources(found)
    beside = numbers_of({k: found.get(k) for k in ("designs", "data")})
    out = []
    for name, body in sections.items():
        for sentence, start, token in _written(body, _last(found)):
            if not MARK.search(sentence):
                continue
            part, _ = _around(sentence, start, ())
            marks = _of_mark(part)
            if none := [i for i in marks if i not in of]:
                out.append(Failure("number", name, sentence, f"[{none[0]}] is no source of it"))
                continue
            at, own = start - sentence.index(part), [v for i in marks for v in of[i][0]]
            if _holds(part, at, token, [*own, *beside]) or _worked_out(part, at, token, own):
                continue
            if others := [i for i, (_, measured) in of.items() if i[0] in "RX"
                          and i not in marks and _holds(part, at, token, measured)]:  # fmt: skip
                out.append(Failure("number", name, sentence, f"{token} is a value of {others[0]}, "
                                   f"not of {', '.join(marks)}"))  # fmt: skip
    return out


def unmarked(sections: dict[str, str], found: Json) -> list[Failure]:
    """The sentences that give an estimate and not where it comes from. No fault a reader sees:
    the author is asked once."""
    of = {i: measured for i, (_, measured) in sources(found).items() if i[0] in "RX"}
    beside = numbers_of({k: found.get(k) for k in ("designs", "data")})
    asked: dict[tuple[str, str], dict[str, None]] = {}
    for name, body in sections.items():
        for sentence, start, token in _written(body, _last(found)):
            if "." not in token or MARK.search(sentence) or _named(sentence, of):
                continue
            if not _holds(sentence, start, token, beside):
                asked.setdefault((name, sentence), {}).update(dict.fromkeys(
                    i for i, v in of.items() if _holds(sentence, start, token, v)))  # fmt: skip
    return [Failure("source", name, s, "true or not, it gives no source: mark after its estimate "
                    "the one it comes from, " + " or ".join(f"[{i}]" for i in ids))
            for (name, s), ids in asked.items() if ids]  # fmt: skip


def cited(sections: dict[str, str], found: Json) -> list[Failure]:
    """A decimal beside the id of a result, or of a hypothesis alone, is not the number of
    another one. What a mark says is read apart (``marked``)."""
    ids = [*(r["id"] for r in found.get("results") or []), *(found.get("claims") or {})]
    of = {n: _values(found, n) for n in ids}
    beside = numbers_of({k: v for k, v in found.items() if k not in ("results", "tables")})
    p_of = {n: _p_of([r for r in found.get("results") or [] if n in (r["id"], r.get("hypothesis"))])
            for n in ids}  # fmt: skip
    p_beside = _p_of({k: v for k, v in found.items() if k != "results"})
    out = []
    for name, body in sections.items():
        for sentence, start, token in _written(body, _last(found)):
            part, named = _around(sentence, start, of)
            at = start - sentence.index(part)
            if MARK.search(part) and not _P_BELOW.search(sentence[:start]):
                continue
            if _P_BELOW.search(sentence[:start]):
                least = min([*p_beside, *(p for n in named or ids for p in p_of[n])], default=1.0)
                if not (least < abs(_value(token)) or _LINE.search(part) or _denied(part, at)):
                    out.append(Failure("number", name, sentence,
                                       f"no p-value it speaks of is below {token}"))  # fmt: skip
                continue
            whole = token.lstrip("-−").replace(",", "").isdigit()
            each = _EACH.search(part[:at]) and _shared(part, at, token)
            if not named or whole and not each:
                continue
            if (
                _EACH.search(part[:at])
                and (lacks := [i for i in sorted(named) if not _holds(part, at, token, of[i])])
                and len(lacks) < len(named)
            ):  # said of each, and true of some
                out.append(Failure("number", name, sentence,
                                   f"{token} is no value of {', '.join(lacks)}"))  # fmt: skip
                continue
            if _holds(part, at, token, [*beside, *(v for i in named for v in of[i])]):
                continue
            others = [i for i in of if i[0] == [*named][0][0] and i not in named
                      and _holds(part, at, token, of[i])]  # fmt: skip
            if others:
                out.append(Failure("number", name, sentence, f"{token} is a value of "
                                   f"{others[0]}, not of {', '.join(sorted(named))}"))  # fmt: skip
    return out


_LEADS = re.compile(
    r"\W*(?:(?:and|but|while|whereas|although|in|for|under|on)\W+){0,2}[HR]\d+\b", re.I
)
_JOINT = re.compile(
    r";\s+|:\s+(?=[HR]\d+\s)|,?\s+(?=(?:while|whereas|but|although)\b)|"
    r",\s+(?=(?:and\s+)?(?:in\s+|for\s+)?[HR]\d+\s+\w)|"
    # "R3 was better and R4 was worse" are two; "R3 and R4 were better" is said of both
    r"\s+(?=and\s+[HR]\d+\s+(?:was|is|has|did|does|fell|rose|gave|showed|shows|reached|remained)\b)"
)
#: what is said of several results as one subject is said of each
_LIST = r"R\d+(?:, R\d+)*,? and R\d+\s+"
_OF_EACH = re.compile(
    rf"\b(?:{_LIST}(?:\w+\s+)?(?:were|are|both|all|each)|(?:both|each of|all of)\s+{_LIST}\w+)\s+"
    r"(?:\w+\s+){0,3}?(?:better|worse|higher|lower|equivalen\w*|meaningful\w*|inconclusive|stable|"
    r"precise|significantly|superior|withdrawn)\b(?!.*\brespectively\b)", re.IGNORECASE,
)  # fmt: skip
#: a result told as found, whatever its rule reached
_FOUND = (
    rf"{_STATES['equivalent']}|{_STATES['meaningful']}|{_STATES['ahead']}|{_STATES['gain']}|"
    r"\b(?:models?|comparisons?|configurations?|approach|methods?)\s+(?:is|was|were|are|performed|"
    r"scored)\s+(?:\w+ly\s+)?(?:better|worse)\b|\b(?:better|worse)\s+than\s+(?:the\s+)?baseline"
)
#: with its id, a bare "was higher" tells one too: without it, that may be said of any column
_FOUND_OF = re.compile(
    rf"{_FOUND}|\b[HR]\d+\s+(?:is|was|were|are)\s+(?:\w+ly\s+)?(?:better|worse|higher|lower)\b",
    re.IGNORECASE,
)
_FOUND = re.compile(_FOUND, re.IGNORECASE)


def _parts(sentence: str) -> list[str]:
    """A sentence that speaks of one id after the other ("R2 was worse, R3 better"), part by
    part, and one that marks its sources, each part up to its mark; any other one whole."""
    if marks := [m.end() for m in MARK.finditer(sentence)]:
        cuts = [0, *marks[:-1], len(sentence)]
        return [sentence[a:b] for a, b in zip(cuts, cuts[1:], strict=False)]
    open_text = re.sub(r"\([^()]*\)", lambda m: "_" * len(m.group()), sentence)
    cuts = [0, *(x for m in _JOINT.finditer(open_text) for x in m.span()), len(sentence)]
    parts = [p for a, b in zip(cuts[::2], cuts[1::2], strict=True) if (p := sentence[a:b])]
    # "The two disagree: R1 was better, whereas R2 was worse" opens on neither
    opens = parts and sentence[len(parts[0]) :].startswith(":")
    ids = parts[1:] if opens and not re.search(r"\b[HR]\d+\b", parts[0]) else parts
    return parts if len(parts) > 1 and all(_LEADS.match(p) for p in ids) else [sentence]


def _named(part: str, ids: Iterable[str]) -> set[str]:
    """The results a text names, else the hypotheses."""
    found = {i for i in re.findall(r"\b[HR]\d+\b", part) if i in ids}
    return {i for i in found if i[0] == "R"} or found


def _around(sentence: str, start: int, ids: Iterable[str]) -> tuple[str, set[str]]:
    at = 0
    for part in _parts(sentence):
        at = sentence.index(part, at) + len(part)
        if start < at:
            return part, _named(part, ids)
    return sentence, _named(sentence, ids)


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


def _side(c: Json) -> str:
    """The word of the rule for the side a result fell on: "Higher by a meaningful amount"."""
    word = (str(c.get("rule_says") or "").split() or [""])[0].strip(",.").lower()
    return word if word in _OTHER_WAY else str(c["conclusion"]).split("_")[0]


def _stands(name: str, text: str) -> int:
    """Where a name last stands in a text, -1 when it does not."""
    found = [m.start() for m in re.finditer(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)]
    return found[-1] if found else -1


def _turned(part: str, c: Json) -> bool:
    """Whether a text puts a result on the other side: "lower" where the rule said "higher". The
    group compared against does lie on that side."""
    word = _OTHER_WAY.get(_side(c))
    if word is None:
        return False
    # the digit of an id is no measured number
    bare = _IDS.sub(lambda m: "_" * len(m.group()), part)
    said = re.compile(
        rf"(?:\b(?:is|was|were|are|be|been|scored|performed|ranked)\W+"
        rf"(?:(?:both|all|each|\w+ly)\W+){{0,2}}|"
        rf"\d%?\s+(?:[\w-]+\s+){{0,8}}?)(?P<at>{word})\b(?!\W+(?:bound|limit|end)\b)|"
        rf"\b(?P<by>{word})\s+by\b",
        re.IGNORECASE,
    )
    names = re.match(r"(?:(?:As a lead only|In these rows): )?"
                     r"(.+?) is \w+ than (.+?)(?: by |;|\.|$)",
                     str(c.get("plan_says") or ""))  # fmt: skip
    for m in said.finditer(bare):
        before, at = part[: m.start()], m.start(m.lastgroup)
        if names and _stands(names[2], before) > _stands(names[1], before):
            continue
        if not re.search(r"\b[HR]\d", before) and re.match(
            rf"{word}\s+than\s+(?:the\s+)?[HR]\d", part[at:], re.IGNORECASE
        ):
            continue  # "the baseline was better than R1"
        if not _denied(part, at):
            return True
    return False


def _against(part: str, c: Json) -> bool:
    """Whether a text states of a result another conclusion than the one its rule reached."""
    kinds = _AGAINST.get(c["conclusion"], ())
    part = _PAST.sub("", _STATED.sub(r"\1", part))
    if _WOULD.search(part):
        part = "; ".join(x for x in _CLAUSE.split(part) if not _WOULD.search(x))
    if "side" in kinds and _turned(part, c):
        return True
    # what the interval leaves possible is told, and no conclusion
    sure = "; ".join(x for x in _CLAUSE.split(part) if not _POSSIBLE.search(x))
    return any(
        _asserted(re.compile(_STATES[k], re.IGNORECASE),
                  sure if k in ("gain", "meaningful") else part)
        for k in (*kinds, "taken_back") if k != "side"
    )  # fmt: skip


def conclusions(
    sections: dict[str, str], claims: dict[str, Json], results: Sequence[Json] = ()
) -> list[Failure]:
    """The Abstract and the Results say what was concluded of each hypothesis, and no sentence
    says otherwise of it or of a result."""
    out = []
    for member, claim in claims.items():
        reached = {str(c["conclusion"]): c for c in claim["comparisons"] if c["conclusion"]}
        ids = "|".join([member, *(str(c["result"]) for c in claim["comparisons"])])
        for name in ("Abstract", "Results"):
            # a sentence may name the hypothesis by the result it rests on, and one hypothesis
            # alone needs no name
            said = [s for s in _sentences(sections.get(name, ""))
                    if len(claims) == 1 or re.search(rf"\b(?:{ids})\b", s)]  # fmt: skip
            if not said:
                out.append(Failure("conclusion", name, "",
                                   f"{member} is not named with its conclusion"))  # fmt: skip
                continue
            for one, c in sorted(reached.items()):
                words = _SAID.get(one, "").format(side=_side(c))
                side = rf"\b{re.escape(_side(c))}\b"
                if words and not any(
                    _asserted(re.compile(words, re.IGNORECASE), p)
                    # "worse by a meaningful amount" does not tell the one that was better by it
                    and (re.search(side, p, re.IGNORECASE) or not _turned(p, c))
                    for s in said for p in _parts(s)
                ):  # fmt: skip
                    out.append(Failure("conclusion", name, said[0], f"{member}: the rule "
                                       f"concluded '{c.get('rule_says') or one}'"))  # fmt: skip
    by_id = {r["id"]: r for r in results if r.get("conclusion")}
    of = {i: [r] for i, r in by_id.items()} | {
        h: [by_id.get(c["result"], c) for c in claim["comparisons"] if c["conclusion"]]
        for h, claim in claims.items()
    }
    none = {i for i, held in of.items() if not held} | {
        r["id"] for r in results if not r.get("conclusion")}  # fmt: skip
    for name, body in sections.items():
        for s in _sentences(body):
            for part in _parts(s):
                named = _named(part, {*of, *none})
                if not named and _TAKEN_BACK.search(part) and by_id:
                    out.append(Failure("conclusion", name, s, "the study took no result back"))
                    break
                # it needs no name where the paper tells what it found
                alone = len(claims) == 1 and name in (
                    "Abstract", "Results", "Discussion", "Conclusion")  # fmt: skip
                told = named or (set(claims) if alone else set())
                if (told and told <= none and not _BESIDE.search(part) and not _MARKER.search(part)
                        and _asserted(_FOUND_OF if named else _FOUND, part)):  # fmt: skip
                    why = "the study reached no conclusion, this sentence gives one"
                    out.append(Failure("conclusion", name, s, f"{', '.join(sorted(told))}: {why}"))
                    break
                spoken = [c for i in named for c in of.get(i, ())]
                if not spoken or _BESIDE.search(part) and not any(i[0] == "R" for i in named):
                    continue
                if (any if _OF_EACH.search(part) else all)(_against(part, c) for c in spoken):
                    reached = sorted({c.get("rule_says") or c["conclusion"] for c in spoken})
                    out.append(Failure("conclusion", name, s, f"{', '.join(sorted(named))}: the "
                                       f"rule concluded '{', '.join(reached)}', this sentence "
                                       "says otherwise"))  # fmt: skip
                    break
    return out


_DENIES = re.compile(
    r"\b(?:not|no|nor|never|neither|nothing|cannot|without|whether|if|rather than|"
    r"instead of|unclear|exclud\w*|rul(?:es?|ed|ing) out)\b|n[’']t\b", re.IGNORECASE,
)  # fmt: skip
#: "no doubt", "not surprising": a denial in form only
_IDIOM = re.compile(
    r"\b(?:no (?:doubt|wonder|surprise)|not (?:surpris\w+|only|least|unexpected\w*))\b",
    re.IGNORECASE,
)
_CLAUSE = re.compile(
    r"[;:]|\bbut\b|,\s+(?:so|and|which|while|whereas|because|although)\b", re.IGNORECASE
)


def _denied(sentence: str, at: int) -> bool:
    """Whether the clause of a sentence denies what stands at ``at``."""
    before = _CLAUSE.split(_IDIOM.sub(" ", sentence[:at]))[-1]
    return _DENIES.search(before[-120:]) is not None


def _asserted(pattern: re.Pattern[str], sentence: str) -> bool:
    """Whether the sentence asserts what ``pattern`` names: "does not confirm" and "has not
    been established" deny it."""
    return any(not _denied(sentence, m.start()) for m in pattern.finditer(sentence))


#: a result of this study told to show something, whichever paper stands beside it
_OWN = re.compile(
    r"\bR\d+\s+(?:\w+ly\s+)?(?:show|suggest|indicat|demonstrat|establish|mean|impl)\w*"
)


def claim_level(
    sections: dict[str, str], level: str, claim: str | None, of: dict[str, str] | None = None,
    open_: Iterable[str] = (),
) -> list[Failure]:  # fmt: skip
    """``of``: the level of each hypothesis and of each result, for the sentences that name one;
    ``level`` for the others. ``open_``: the hypotheses the study did not bear out."""
    out = []
    those = f"(?:{'|'.join(open_) or '(?!)'})"
    borne = re.compile(
        rf"\b{_TO_DO}(?:confirm(?:s|ed)?|prove[sd]?)\s+(?:that\s+)?(?:hypothesis\s+)?{those}\b"
        r"(?!\s+(?:\w+\s+){0,2}not\b)|"
        rf"(?<!direction of )(?<!side of )(?<!sign of )"
        rf"\b{those}\s+(?:is|was|has been)\s+(?:\w+ly\s+)?(?:confirmed|proved|proven)\b"
    )
    for name, body in sections.items():
        if name in ("References",):
            continue
        for s in _sentences(body):
            why = [_level_of(part, s, name, level, of or {}, borne) for part in _parts(s)]
            out += [Failure("level", name, s, w) for w in dict.fromkeys(why) if w]
            if (claim != "causal"
                    and not (_MARKER.search(s) and not _OWN.search(s) or s.endswith("?"))
                    and not _SUPPOSED.search(s) and _asserted(CAUSAL, s)):  # fmt: skip
                why = "the plan claims no cause: say association or comparison"
                out.append(Failure("level", name, s, why))
    return out


def _level_of(part: str, sentence: str, section: str, level: str, of: dict[str, str],
              borne: re.Pattern[str]) -> str | None:  # fmt: skip
    """What is wrong with the level a part of a sentence claims for what it names."""
    named = {of[i] for i in _named(part, of)}
    if not named and (_MARKER.search(sentence) or sentence.endswith("?")):
        return None  # what another paper found, or a question
    lead = "exploration" in named if named else level == "exploration"
    if lead and (named or section != "Methods") and _asserted(CONFIRMING, part):
        return "an exploration confirms nothing: it is a lead"
    if _asserted(borne, part):
        return "the study did not confirm this hypothesis: say what each comparison concluded"
    return None


def standing(body: str, sentence: str) -> str | None:
    """The sentence of a section that ``sentence`` quotes, a slip of the copy allowed; None when
    the section holds none."""
    found = difflib.get_close_matches(" ".join(sentence.split()), _sentences(body), 1, 0.85)
    return found[0] if found else None


def quoted(failures: list[Failure]) -> list[tuple[str, list[str]]]:
    """Each sentence that fails, once, with every reason; the empty one is a sentence missing."""
    out: dict[str, list[str]] = {}
    for f in failures:
        out.setdefault(f.sentence, []).append(f.why)
    return list(out.items())


_ITEM = re.compile(r"^(?:[-*]|\d+[.)])(?:\s+|$)")


def mended(body: str, failures: list[Failure], written: Any) -> str:
    """The section with each failing sentence replaced by the one written for its number, and
    nothing else changed; one that is missing is added at the end."""
    written = written if isinstance(written, dict) else {}
    by_code = {f.sentence for f in failures if f.check != "reading"}
    was, places = body, []
    for i, (sentence, _) in enumerate(quoted(failures), start=1):
        text = written.get(str(i))
        if not isinstance(text, str) or not (text := " ".join(text.split())):
            continue
        stands = _place(was, sentence) if sentence else []
        # said twice, a reader's doubt may be about either: it stays. Code's is about both
        if len(stands) > 1 and sentence not in by_code:
            continue
        at = stands[0] if stands else None
        # the sentences beside it stand already: a rewrite that says them again would say them twice
        had = {_ITEM.sub("", s) for s in _sentences(_beside(was, *at) if at else was)
               if s != sentence}  # fmt: skip
        text = " ".join(s for s in _sentences(text) if _ITEM.sub("", s) not in had)
        if not _ITEM.sub("", text):
            continue  # it only says its neighbours again: what it was to mend is still wrong
        if (item := _ITEM.match(sentence)) and not _ITEM.match(text):
            text = item[0] + text  # an item of a list stays one
        if not sentence:
            body = f"{body.rstrip()}\n\n{text}"
            continue
        places += [(*x, text) for x in stands]
    # on the text as it stood, from its end: a sentence just written is never taken for another
    # two failures may quote one passage, one of them longer: the longer one is replaced, once
    kept: list[tuple[int, int, str]] = []
    for a, b, text in sorted(places, key=lambda x: (x[0] - x[1], x[0])):
        if not any(a < d and c < b for c, d, _ in kept):
            kept.append((a, b, text))
    for a, b, text in sorted(kept, reverse=True):
        body = body[:a] + text + body[b:]
    return body


def _place(body: str, sentence: str) -> list[tuple[int, int]]:
    """Where a sentence stands by itself: "H1 was positive." is no part of "We held that H1 was
    positive."."""
    begins = r"(?:^|\n\s*\n|[.!?][)\]”’\"']*\s|(?:^|\n)\s*#{1,6}\s[^\n]*\n)\s*$"
    if _ITEM.match(sentence):
        begins = r"(?:^|\n)\s*$"
    return [x for x in _places(body, sentence) if re.search(begins, body[: x[0]])]


def _beside(body: str, start: int, end: int) -> str:
    """The paragraph around a place."""
    first, last = body.rfind("\n\n", 0, start), body.find("\n\n", end)
    return body[first + 1 : None if last < 0 else last]


def _places(body: str, passage: str) -> list[tuple[int, int]]:
    """Where a section holds a passage whole, wherever its lines break: "0.5" is not in "10.5",
    "-5" not in "1e-5" and "= 1" not in "= 1.25"."""
    passage = passage.strip()
    words = r"\s+".join(re.escape(w) for w in passage.split())
    number = re.match(r"[-−+]?[.,]?\d", passage)
    whole = rf"(?<!\w)(?<!\d[.,]){words}" if number or passage[:1].isalnum() else words
    whole = rf"(?<![-−+]){whole}" if number else whole  # nor in "-0.5"
    if passage[-1:].isalnum():
        whole += r"(?!\w|[.,]\d)"
    elif re.search(r"\d[.,]$", passage):
        whole += r"(?!\d)"
    # each start is looked at by itself: a passage may overlap the next one like it
    return [m.span(1) for m in re.finditer(rf"(?=({whole}))", body)] if words else []


_CHANGE = re.compile(r"^<<<\s*\n(.*?)\n===[ \t]*\n(.*?)^>>>", re.DOTALL | re.MULTILINE)


def edited(body: str, said: str) -> tuple[str, int]:
    """The section with each passage an editor gave (``prompts.EDITOR``) changed, and how many were
    left as they stood: a passage is changed only where the section, as the editor read it, holds it
    once and no other change touches it."""
    changes: list[tuple[int, int, str]] = []
    left = 0
    for now, then in _CHANGE.findall(said):
        at = _places(body, now)
        if (
            len(at) != 1
            or re.search(r"^===\s*$", then, re.MULTILINE)
            or any(a < at[0][1] and at[0][0] < b for a, b, _ in changes)
        ):
            left += 1
            continue
        changes.append((*at[0], then.strip()))
    for a, b, then in sorted(changes, reverse=True):
        body = body[:a] + then + body[b:]
    body = re.sub(r"(?<=\S) +(?=\n)", "", re.sub(r"(?<=\S) {2,}(?=\S)", " ", body))
    return re.sub(r"\n{3,}", "\n\n", body).strip(), left


def run(sections: dict[str, str], found: Json, values: list[float]) -> list[Failure]:
    """Every check on a draft."""
    held = found.get("claims") or {}
    # a result nobody confirmed is a lead, whatever its plan aimed at
    of = {h: "confirmation" if c["level"] == "confirmation" else "exploration"
          for h, c in held.items()}  # fmt: skip
    level = "confirmation" if "confirmation" in of.values() else "exploration"
    of |= {r["id"]: "confirmation" if r.get("level") == "confirmation" else "exploration"
           for r in found.get("results") or []}  # fmt: skip
    open_ = [
        h
        for h, c in held.items()
        if c["disagree"]
        or not any(x["conclusion"] for x in c["comparisons"])
        or c["answer"] in ("no", "inconclusive", "not_answerable", "more_unclear_size")
    ]
    claims = {d.get("claim") for d in found.get("designs") or []}
    claim = "causal" if claims == {"causal"} else None
    return [
        *numbers(sections, values, _last(found)),
        *cited(sections, found),
        *marked(sections, found),
        *citations(sections, [p["id"] for p in found.get("papers") or []]),
        *conclusions(sections, held, found.get("results") or []),
        *claim_level(sections, level, claim, of, open_),
    ]
