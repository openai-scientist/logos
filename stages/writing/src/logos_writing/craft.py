"""The craft of a sentence, a paragraph and a word, after Gastel and Day (*How to Write and
Publish a Scientific Paper*) and Booth et al. (*The Craft of Research*, 4th ed., ch. 12, 13, 16,
17).

Rules come in three kinds:
- **hard**: breaking one makes a sentence wrong (a word that claims more than the evidence, a
  booster, a contraction). The draft and the verifier refuse it; the shared gate reports it.
- **issue**: breaking one makes a sentence harder to read. Code lists it for the revision pass
  that owns it; the model rewrites the sentence there, and code keeps the rewrite only if it
  says the same thing. Booth calls these "a principle of diagnosis and revision that you must
  apply judiciously" (17.2.5): none of them blocks.
- **safe rewrite**: a substitution that cannot change what a sentence says ("that is" for
  "i.e."); code makes it.

The revision passes, in Booth's order from the whole to the word (13.1): 2 the reverse outline,
3 flow and terms, 4 concision and the sentence, 5 consistency across sections.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from logos_writing.style import FUNCTION_WORDS, PEOPLE, plain, stem, stems, title_cased, words
from logos_writing.tokens import CITE, TOKEN

REVERSE_OUTLINE, FLOW, SENTENCE, CONSISTENCY = 2, 3, 4, 5
PASS_NAMES = {
    REVERSE_OUTLINE: "reverse outline",
    FLOW: "flow and terms",
    SENTENCE: "concision and the sentence",
    CONSISTENCY: "consistency across sections",
}


@dataclass(frozen=True)
class Issue:
    """A sentence (or a paragraph, when ``sentence_id`` is a paragraph id) a pass should look at,
    and why. ``policy``: the word policy that found it, which a sentence may set aside."""

    sentence_id: str
    pass_no: int
    why: str
    policy: str = ""


def _bare(text: str) -> str:
    """Text without marks or citations, for matching words: a mark could hold anything."""
    return CITE.sub(" ", TOKEN.sub(" ", text))


# ---------- hard rules ----------
#: Words that push certainty past what any study shows.
BOOSTER = re.compile(
    r"\b(clearly|obviously|undoubtedly|certainly|definitely|conclusively|"
    r"strongly suggest\w*|prove[sdn]?|proving)\b",
    re.I,
)
#: Inflation: the paper says what it found, not how impressive it is.
HYPE = re.compile(
    r"\b(novel|groundbreaking|unprecedented|remarkabl[ey]|striking(ly)?|dramatic(ally)?|"
    r"powerful|robust|state-of-the-art|paradigm\w*|game-changing|cutting-edge|very|really|"
    r"extremely)\b|\bthe first (study|paper|work|attempt|analysis|to)\b",
    re.I,
)
#: The one hype word a record's baseline may be named by (Writing Craft 6.8).
STATE_OF_THE_ART = re.compile(r"\bstate-of-the-art\b", re.I)


def hype_in(text: str, robustness: bool = False, names: Iterable[str] = ()) -> re.Match | None:
    """The first word of ``text`` that dresses a result up. Two are the record's own words
    (Writing Craft 6.8): "robust" of a sentence that reports a robustness analysis of the record
    (``robustness``), and "state-of-the-art" inside the name of a treatment the record compares
    (``names``)."""
    for name in names:
        if STATE_OF_THE_ART.search(name):
            text = re.sub(re.escape(name), " ", text, flags=re.I)
    for found in HYPE.finditer(text):
        if robustness and found[0].lower() == "robust":
            continue
        return found
    return None


#: Words that dress a result that missed its decision rule as one that almost met it.
NEAR_MISS = re.compile(
    r"\b(trend(s|ed)?|tendency|marginal(ly)?|approached|nearly|almost reached|"
    r"numerically (higher|lower)|fell just short)\b",
    re.I,
)
#: Sameness needs an equivalence analysis; without one an interval that holds zero is "no clear
#: difference".
SAMENESS = re.compile(
    r"\b(similar|comparable|equivalent|no difference|the same as)\b",
    re.I,
)
#: Words that deny what follows them in their clause ("cannot be treated as comparable"), set it
#: aside ("rather than treating similar ranking as …") or ask it ("whether … similar ranking").
DENIES = re.compile(
    r"\b(not|cannot|never|neither|nor|whether|rather than|instead of)\b[^,;:.]*$", re.I
)
#: The openers that state a view a reader might wrongly hold, which the next sentence answers
#: ("A natural first reading is that no clear difference means no difference exists"): the
#: words after them are the reader's, not the paper's claim.
READER_VIEW = re.compile(
    r"^\s*(?:a natural first reading is|it may seem|a reader may think|at first sight|"
    r"others might object|some evidence may suggest)\b",
    re.I,
)


def sameness_claimed(text: str) -> re.Match | None:
    """The first word that claims two things are the same, unless its clause denies or asks it
    ("cannot be treated as comparable", "whether … similar") or the sentence states a reader's
    view the paper answers."""
    if READER_VIEW.match(text):
        return None
    return next((m for m in SAMENESS.finditer(text) if not DENIES.search(text[: m.start()])), None)


STATISTICAL = re.compile(r"\bp\s*[<=>≤≥]\s*0?\.\d|\bstatistical(ly)?\b", re.I)
CORRELATION = re.compile(r"\bcorrelat\w*", re.I)
CONTRACTION = re.compile(
    r"\b\w+n't\b|\b(it's|that's|there's|let's|we're|we've|we'll|they're|you're|i'm)\b", re.I
)
ADDRESS = re.compile(r"\b(you|your|let us|note that)\b", re.I)

CONSENSUS = re.compile(
    r"\b(it is widely (accepted|agreed)|there is (a |broad |general )?consensus|studies agree|"
    r"it is well (established|known)|numerous studies (show|have shown))\b",
    re.I,
)
#: A citation that points without saying what the source shows.
HAND_WAVE = re.compile(r"\b(see|e\.g\.,?|cf\.)\s*\[@", re.I)
OUTPERFORM = re.compile(r"\b(outperform\w*|superior to|better than)\b", re.I)
PROMISING = re.compile(
    r"\b(promising|encouraging|positive signal|a step towards?)\b",
    re.I,
)
HIGHER_LOWER = re.compile(r"\b(higher|lower|greater|smaller) than\b", re.I)
#: A double negative around a result ("not insignificant", "not without"): a negated word that
#: is itself a negation of what was found; a plain negation ("not independent") is none.
DOUBLE_NEG = re.compile(
    r"\bnot\s+(?:un|in|im|ir|il|dis|non-?)(?:significant|important|likely|common|usual|"
    r"reasonable|relevant|possible|probable|clear|similar|like|substantial|negligible|trivial|"
    r"meaningful|modest|small|large|related|helpful|useful|consistent|agree|prove)\w*\b"
    r"|\bnot without\b",
    re.I,
)
MAX_WORDS = 60
#: A slot of a sentence frame left in the text ("{Phenomenon}", "⟨strength⟩"): a mark has two
#: braces, a slot one.
#: A brace after a word or a backslash is LaTeX (\mathrm{AUROC}), not a slot.
UNFILLED = re.compile(r"(?<![\w{\\])\{[A-Za-z][A-Za-z /]*\}(?!\})|⟨[a-z ]+⟩")
#: Endings that weaken a conclusion into a call for more work (Schimel, 9.1.1, 9.2.3); a specific
#: question the results raise is still allowed.
WEAK_END = re.compile(
    r"\b(more|further|additional) (research|work|studies) (is|are) (needed|required|warranted)|"
    r"\bdeserves? (more|further) (research|study|attention)|"
    r"\bremains? to be (established|determined|seen|shown)|\bha(s|ve) yet to be assessed\b",
    re.I,
)


def _open(text: str, pattern: re.Pattern[str]) -> bool:
    """The match sits in a question or a denial ("whether X outperformed Y", "did not
    outperform", "rather than that either predicts better than …"), so the sentence does not
    claim it."""
    found = pattern.search(text)
    before = text[: found.start()].lower().split()[-6:] if found else []
    return any(w in ("whether", "if", "not", "no", "never", "rather") for w in before)


def positive_wording_allowed(supported: bool, exploratory: bool) -> bool:
    """Whether a sentence may word its result as a success ("promising", "encouraging"): every
    hypothesis it carries was supported, and it carries no exploratory analysis. A sentence that
    carries a supported and an unsupported result is split first, so the praise does not spread
    to the result that missed its rule. How strongly it may claim is held to its statements by
    the claim-strength rule; words of a near miss are refused whatever this says."""
    return supported and not exploratory


def hard_problems(
    sentence: str,
    *,
    significant: bool = False,
    correlation: bool = False,
    equivalence: bool = False,
    cards: bool = False,
    supported: bool = False,
    exploratory: bool = False,
    claim: bool = False,
    question: bool = False,
    conclusion: bool = False,
    robustness: bool = False,
    names: Iterable[str] = (),
    reported: bool = False,
) -> list[str]:
    """What makes a sentence wrong, whatever its section. ``reported``: it says what a cited study
    found, and nothing of this one's results. ``supported``: every hypothesis the
    sentence carries was supported; ``exploratory``: it carries an exploratory analysis;
    ``robustness``: it carries or prints a robustness analysis of the record; ``names``: the
    names of the treatments the record compares;
    ``claim``: it carries a statement or a result; ``question``: the sentence may ask the
    research question (the Introduction); ``conclusion``: it is in the Conclusion, which ends on
    what was learned, never on a call for more work."""
    text = _bare(sentence)
    out = []
    booster = BOOSTER.search(text)
    if booster:
        out.append(f"“{booster[0]}”: a booster claims more certainty than any study gives; drop it")
    hype = hype_in(text, robustness, names)
    if hype:
        out.append(f"“{hype[0]}”: say what was found, not how impressive it is; drop it")
    for pattern, why in (
        (
            NEAR_MISS,
            "a result that missed its decision rule is not “almost” met; say what the interval "
            "shows",
        ),
        (CONTRACTION, "no contractions in a research article"),
        (ADDRESS, "the paper does not address its reader; state the point"),
    ):
        found = pattern.search(text)
        if found:
            out.append(f"“{found[0]}”: {why}")
    if HAND_WAVE.search(sentence):
        out.append(f"“{HAND_WAVE.search(sentence)[0]}”: a citation says what the source shows")
    if "!" in text:
        out.append("no exclamation marks in a research article")
    if text.rstrip(" *_").endswith("?") and not question:
        out.append("no rhetorical questions; state the question as “whether …”")
    if not equivalence and (same := sameness_claimed(text)):
        out.append(
            f"“{same[0]}” claims sameness, which needs an equivalence "
            "analysis; write “no clear difference” with its interval"
        )
    if not significant and STATISTICAL.search(text):
        out.append(
            f"“{STATISTICAL.search(text)[0]}” implies a test the study did not run; say what the "
            "interval shows"
        )
    if not correlation and CORRELATION.search(text):
        out.append(
            f"“{CORRELATION.search(text)[0]}”: the study reports no correlation coefficient; say "
            "what was compared"
        )
    if not cards and CONSENSUS.search(text):
        out.append(
            f"“{CONSENSUS.search(text)[0]}” claims a consensus no checked source shows; say how "
            "many sources report it, or drop it"
        )
    # What a cited study found is that study's comparison, said in its terms ("self-organizing
    # maps outperformed k-means [@…]"): this study's hypotheses decide nothing of it.
    beaten = OUTPERFORM.search(text) and not _open(text, OUTPERFORM)
    if beaten and not supported and not reported:
        out.append(
            f"“{OUTPERFORM.search(text)[0]}” is said only of a comparison whose hypothesis was "
            "supported"
        )
    if not positive_wording_allowed(supported, exploratory) and PROMISING.search(text):
        out.append(f"“{PROMISING.search(text)[0]}” is said only of supported confirmatory results")
    if HIGHER_LOWER.search(text) and not TOKEN.search(sentence):
        out.append(
            f"“{HIGHER_LOWER.search(text)[0]}” needs the estimate with its interval in the sentence"
        )
    if claim and DOUBLE_NEG.search(text):
        out.append(
            f"“{DOUBLE_NEG.search(text)[0]}” blurs how strong the result is; say it directly"
        )
    if significant and STATISTICAL.search(text) and not TOKEN.search(sentence):
        out.append(
            f"“{STATISTICAL.search(text)[0]}” without the size of the result: give the estimate "
            "first and the test after it (Schimel, 8.2.4)"
        )
    if conclusion and WEAK_END.search(text):
        out.append(
            f"“{WEAK_END.search(text)[0]}”: the Conclusion ends on what was learned; name the "
            "specific question the results raise, or drop it"
        )
    if UNFILLED.search(sentence):
        out.append(
            f"“{UNFILLED.search(sentence)[0]}” is a slot of a sentence frame: fill it from the "
            "record, or drop the sentence"
        )
    if words(sentence) > MAX_WORDS:
        out.append(f"over {MAX_WORDS} words; split it")
    return out


# ---------- safe rewrites ----------
SAFE: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bi\.e\.,?\s*", re.I), "that is, "),
    (re.compile(r"\be\.g\.,?\s*", re.I), "for example, "),
    (re.compile(r"\bdata (is|was|has)\b"), "data {0}"),
    (re.compile(r"\bimpacted\b"), "affected"),
    (re.compile(r"\bimpacting\b"), "affecting"),
    (re.compile(r"\bto impact\b"), "to affect"),
]
PLURAL = {"is": "are", "was": "were", "has": "have"}

#: British and American spellings (the first is British).
SPELLINGS = [
    ("analyse", "analyze"),
    ("analysed", "analyzed"),
    ("analysing", "analyzing"),
    ("generalise", "generalize"),
    ("hypothesise", "hypothesize"),
    ("randomise", "randomize"),
    ("randomised", "randomized"),
    ("summarise", "summarize"),
    ("summarised", "summarized"),
    ("optimise", "optimize"),
    ("optimised", "optimized"),
    ("characterise", "characterize"),
    ("normalise", "normalize"),
    ("normalised", "normalized"),
    ("prioritise", "prioritize"),
    ("minimise", "minimize"),
    ("organisation", "organization"),
    ("generalisation", "generalization"),
    ("enrolment", "enrollment"),
    ("enrolments", "enrollments"),
    ("enrolled", "enrolled"),
    ("modelling", "modeling"),
    ("labelled", "labeled"),
    ("labelling", "labeling"),
    ("behaviour", "behavior"),
    ("programme", "program"),
    ("centre", "center"),
    ("colour", "color"),
    ("favour", "favor"),
    ("judgement", "judgment"),
]


def _spelled(word: str, spelling: str) -> str | None:
    lower = word.lower()
    for gb, us in SPELLINGS:
        src, dst = (gb, us) if spelling == "en-US" else (us, gb)
        if lower == src and src != dst:
            return dst if word.islower() else dst.capitalize() if word[0].isupper() else dst
    return None


def respell(text: str, spelling: str) -> str:
    """The text in one spelling. Marks, citations and ids keep theirs: they are names."""
    keep: list[str] = []

    def hold(m: re.Match) -> str:
        keep.append(m[0])
        return f"\x00{len(keep) - 1}\x00"

    held = CITE.sub(hold, TOKEN.sub(hold, text))
    out = re.sub(r"[A-Za-z]+", lambda m: _spelled(m[0], spelling) or m[0], held)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m[1])], out)


def substitute(text: str) -> tuple[str, list[str]]:
    """The sentence with every safe substitution made, and what was changed."""
    changed = []
    out = text
    for pattern, repl in SAFE:
        found = pattern.search(out)
        if found:
            changed.append(found[0].strip())
            out = pattern.sub(
                lambda m, r=repl: r.format(PLURAL.get(m.group(1), "")) if "{0}" in r else r, out
            )
    return out, changed


#: Counts written as words that the scientific style prints as numerals.
COUNT_NUMERALS = {
    w: str(n)
    for n, w in enumerate(
        ("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), start=2
    )
}
#: A count word inside a sentence: after a word or a comma, never opening the sentence, not
#: part of a compound ("two-sided"), and not before another number, where one of the two stays a
#: word ("three 1:1 correction strategies" printed "3 1:1", run 4d857d45).
COUNT_WORD = re.compile(rf"(?<=[a-z0-9,;:)] )({'|'.join(COUNT_NUMERALS)})\b(?!-| \d)", re.I)


#: A count word that stands for the things themselves ("the two are read as equivalent"): after a
#: determiner, with no noun after it but the clause's next grammatical word or its end.
STANDS_FOR = re.compile(
    rf"\b(?:the|these|those|all) (?P<count>{'|'.join(COUNT_NUMERALS)})"
    r"(?=\s*[.,;:)]|\s+(?:is|are|was|were|be|as|has|have|had|do|does|did|may|might|can|could|must|"
    r"shall|should|will|would|not|and|or|but|if|when|while|which|that|to|in|on|at|by|with|from)\b|$)",
    re.I,
)


def numerals(text: str, terms: list[str] = ()) -> str:
    """Counts as numerals inside a sentence (the scientific style of the Council of Science
    Editors): "compared four models" prints "compared 4 models"; a sentence still never opens
    on a numeral, "one" stays a word, a name and a quotation keep their own words, and a count
    that stands for the things themselves stays a word ("reads the two as equivalent"; I16
    printed "the 2")."""
    kept = [m.span() for t in terms if t for m in re.finditer(re.escape(t), text, re.I)]
    kept += [m.span("count") for m in STANDS_FOR.finditer(text)]
    # Quoted words stay as their source has them ("“They are the three studies …”").
    kept += [m.span() for m in re.finditer(r"“[^”]*”", text)]

    def swap(m: re.Match[str]) -> str:
        if any(a <= m.start() < b for a, b in kept):
            return m[0]
        return COUNT_NUMERALS[m[1].lower()]

    return COUNT_WORD.sub(swap, text)


def polish(
    text: str, spelling: str = "en-US", terms: list[str] = (), numbers: str = "default"
) -> str:
    """Text as the paper prints it: one spelling, each term written in lower case inside a
    sentence when its running form is lower case, and counts in the paper's number style
    (``numbers``: "cse" prints them as numerals, "default" as the writer gave them)."""
    out = respell(text, spelling)
    # A title-case heading keeps its capitals: the running case is the case inside a sentence.
    for term in () if title_cased(out) else terms:
        upper = term[:1].upper() + term[1:]
        if upper != term:
            out = re.sub(rf"(?<=[a-z,;:] ){re.escape(upper)}\b", term, out)
    if numbers == "cse":
        out = numerals(out, terms)
    return out


# ---------- issues for the passes ----------
#: Nominalisations: abstract nouns made from verbs or adjectives (17.2.2).
NOMINAL = re.compile(r"\b[a-z]+(tion|ment|ence|ance|ness|ity|sion)s?\b", re.I)
#: Empty verbs that carry an action named by a noun (17.2.3): "conducted an evaluation of".
EMPTY_VERB = re.compile(
    r"\b(performed|perform|carried out|conducted|conduct|made|make|undertook|undertaken|gave|"
    r"give) (an? |the )?[a-z]+(tion|ment|ence|ance|sion)\b",
    re.I,
)
NOUN_OF = re.compile(r"\bthe [a-z]+(tion|ment|ence|ance|sion) of\b", re.I)
DANGLING = re.compile(r"^(Using|After|By|Having|Based on)\b[^,]*,", re.I)
PASSIVE_MAIN = re.compile(r"\b(was|were|is|are|been|being)\s+(\w+ly\s+)?\w+(ed|en)\b", re.I)
IT_THERE = re.compile(r"^(It (is|was)|There (is|are|was|were))\b")
#: A claim announced by its scope ("For PR-C, the results indicate that GB-C …"): the scope stands
#: before the claim it bounds, and names one side of a comparison as if it were the subject.
SCOPE_FIRST = re.compile(
    r"^((?:for|within|in|across|under|among|at)\b[^,]{1,90}),\s*(?:the|these|our)\s+"
    r"(?:results?|findings?|evidence|analys[ie]s|data|estimates?)\s+"
    r"(?:suggests?|indicates?|shows?|supports?)\b",
    re.I,
)
#: An opener that hides who acts behind "it" (“it can be concluded that”, “it must be
#: acknowledged that”, “it is worth noting that”): wordy throat-clearing before the point.
IMPERSONAL = re.compile(
    r"\bit (?:(?:can|could|may|might|must|should) be|is|was) (?:concluded|suggested|argued|"
    r"found|seen|shown|noted|acknowledged|emphasi[sz]ed|stressed|mentioned|observed|"
    r"recogni[sz]ed|admitted|pointed out) that\b|"
    r"\bit is (?:worth|important to|interesting to) (?:noting|mentioning|note|mention|stress|"
    r"emphasi[sz]e|point out) that\b",
    re.I,
)
BARE_THIS = re.compile(
    r"^(This|These|That|Those|It) (is|are|was|were|shows?|showed|suggests?|"
    r"indicates?|means|meant|reflects?|confirms?)\b"
)
THIS_NOUN = re.compile(r"\b(this|these|such) ([a-z][a-z-]+)", re.I)
#: Nouns that sum up what the sentence before said ("this finding"): old information by their
#: nature (17.2.5–17.2.6).
SUMMING = frozenset(
    [
        "finding",
        "findings",
        "result",
        "results",
        "gain",
        "gains",
        "estimate",
        "estimates",
        "analysis",
        "analyses",
        "comparison",
        "comparisons",
        "study",
        "paper",
        "check",
        "checks",
        "interval",
        "intervals",
        "difference",
        "differences",
        "question",
        "questions",
        "approach",
        "pattern",
        "value",
        "values",
        "share",
        "limitation",
        "limitations",
        "assumption",
        "assumptions",
        "evidence",
        "observation",
        "choice",
        "step",
        "setting",
        "work",
        "issue",
        "gap",
        "problem",
        "point",
        "claim",
        "method",
        "methods",
        "model",
        "models",
        "data",
        "record",
        "way",
        "kind",
        "type",
        "case",
        "figure",
        "table",
        "section",
        "source",
        "sources",
        "studies",
        "authors",
    ]
)
REPORT_NO_THAT = re.compile(
    r"\b(found|showed|shows|suggest|suggests|suggested|indicate|indicates|indicated) "
    r"(?!that\b|the\b|a\b|an\b|no\b|its?\b|their\b|this\b|these\b|\{\{)([a-z]+) (was|were|is|are)\b"
)
PARENS = re.compile(r"\(([^()]*)\)")
CONDITIONAL_WORDY = {
    "perform": "a specific verb",
    "performed": "a specific verb",
    "approximately": "about",
    "sufficient": "enough",
    "facilitate": "help",
    "a number of": "some, several, or the number",
    "initiate": "start",
    "commence": "start",
    "terminate": "end",
}
OVERUSED = ("case", "issue", "aspect", "highlight", "in terms of")
IDIOMS = re.compile(
    r"\b(shed(s)? light on|pave(s|d)? the way|double-edged sword|tip of the iceberg|"
    r"piece of the puzzle|at the end of the day|in the wake of|holy grail|low-hanging fruit|"
    r"a wide range of|plays? a (key|crucial|vital|pivotal) role)\b",
    re.I,
)
WHICH_RESTRICTIVE = re.compile(r"([a-z]+) which\b")
#: Words after which "which" asks rather than defines ("cannot establish which model ranked
#: higher", "of which", "on which"): no relative clause, so no comma is missing.
WHICH_ASKS = {
    "establish",
    "determine",
    "decide",
    "show",
    "shows",
    "showed",
    "know",
    "known",
    "tell",
    "say",
    "see",
    "assess",
    "test",
    "tested",
    "examine",
    "identify",
    "clarify",
    "predict",
    "explain",
    "understand",
    "ask",
    "asked",
    "indicate",
    "reveal",
    "learn",
    "settle",
    "about",
    "of",
    "in",
    "on",
    "by",
    "for",
    "from",
    "to",
    "with",
    "at",
    "under",
    "into",
    "through",
    "during",
    "between",
    "among",
    "whether",
}
WHILE_SINCE = re.compile(r"\b(while|since)\b", re.I)
VAGUE = re.compile(
    r"\b(many|most|some|a large share|often|frequently|a great deal|a majority)\b", re.I
)
MEASURE_HEDGE = re.compile(r"\b(may|might|appears? to|seems? to|possibly)\b", re.I)
#: The hedges of the "suggest" level, and the adverbs that hedge again.
HEDGE = re.compile(
    r"\b(suggest(?:s|ed)?|(?:is|are|was|were) consistent with|may|might|could|points? to|"
    r"possibly|perhaps|appears? to|seems? to)\b",
    re.I,
)
#: A claim verb and a modal in the clause it governs, however many commas set off an aside
#: between them: "the results suggest that, for this setting, the model may help".
UNDER_CLAIM = re.compile(
    r"\b(?:suggest(?:s|ed)?|indicat(?:e|es|ed))\s+that\b"
    r"(?:(?!\b(?:but|whereas|although|while|because)\b)[^;:.])*?\b(?:may|might|could)\b",
    re.I,
)
#: Where one clause ends and the next begins.
CLAUSE_BREAK = re.compile(r"[;:,]|\b(?:and|but|whereas|although|because|while)\b", re.I)
#: The break between two clauses that each say something a source could support.
CLAUSES = re.compile(r";|,\s*(?:and|but|whereas|while|although)\b|\b(?:whereas|although)\b", re.I)
PROCESS = re.compile(
    r"^(We (first|then|next|finally)|First, we|Then,? we|Next, we|Finally, we (conclude|turn)|"
    r"The (first|second|next) (issue|step|question) was)\b",
)
FUTURE_SELF = re.compile(r"\bwe will (show|demonstrate|argue|present)\b", re.I)
RANGE_DASH = re.compile(r"\d\s*[–-]\s*\d")
#: Fuzzy verbs (Schimel, table 14.1) that name no action: say what changed.
FUZZY_VERB = re.compile(
    r"\b(occur(s|red|ring)?|facilitat(e|es|ed|ing)|implement(s|ed|ing)?|affect(s|ed|ing)?)\b",
    re.I,
)
#: Adjectives made nouns (table 14.3): "there was a difference between", "has the ability to".
#: A "no clear difference" is how an inconclusive result is said, and a named difference is a
#: result, so neither is one.
ADJECTIVE_NOUN = re.compile(
    r"\bthere (?:was|were|is|are) an? (?:\w+ )?difference\b|\b(?:has|have|had) the ability to\b|"
    r"\bthe ability of\b|\bcapabilit(?:y|ies)\b|\bdifficult(?:y|ies) (?:in|of)\b|"
    r"\bsimilarit(?:y|ies) (?:between|of|in|to)\b",
    re.I,
)
#: Three linked "of" phrases: a noun train turned inside out (15.4).
OF_CHAIN = re.compile(r"\bof (?:the |a |an )?[\w-]+ of (?:the |a |an )?[\w-]+ of\b", re.I)
#: Long French or Latin words with a short word that does the same job (table 15.1); a
#: suggestion only.
LATINATE = {
    "duration": "length or time",
    "consume": "eat or use",
    "mortality": "death",
    "permit": "let",
    "necessary": "needed",
    "demonstrate": "show",
    "initiate": "start",
    "attempt": "try",
    "methodology": "method",
}
#: Empty amplifiers (table 16.1) not already refused as overclaiming. The adjectives "high",
#: "certain", "simple" and "real" are left out: in a study they usually say something ("high
#: risk", "certain students"), which 16.4.1 counts as a good modifier.
AMPLIFIER = re.compile(
    r"\b(entire(ly)?|highly|quite|rather(?! than)|simply|substantial(ly)?)\b",
    re.I,
)
#: Talk about the talk (16.5): new data need no "we found that".
METADISCOURSE = re.compile(
    r"^(we found that|in this (study|paper), we|we argue that|to conclude,?|"
    r"our initial hypothesis was that)\b",
    re.I,
)
#: Words a noun train follows, and words it never holds.
DETERMINERS = frozenset(
    ["the", "a", "an", "this", "these", "that", "those", "our", "its", "their", "each", "every"]
)
#: Words that may stand between a determiner and the nouns it governs ("the first semester …").
ORDINAL = frozenset(
    ["first", "second", "third", "last", "next", "new", "main", "early", "late", "initial"]
    + ["final", "primary", "planned", "clinical"]
)
NOT_IN_TRAIN = frozenset(
    ["not", "between", "below", "above", "among", "within", "without", "per", "via", "than"]
    + ["versus", "across", "after", "before", "during", "under", "over"]
    + ["higher", "lower", "greater", "smaller", "larger", "better", "worse", "other"]
    + ["cannot", "whether", "which", "who", "whom", "where", "when", "while", "because", "also"]
)
#: Endings of words that are not nouns, for a noun train: "-er" and "-al" end too many nouns
#: ("semester", "interval") to count.
TRAIN_NOT_NOUN = re.compile(r"(ive|ous|ic|able|ible|ed|ing|ly|ful|less|est)$")
#: A long sentence reads in one pass when its main clause comes first (12.6): subject and verb
#: within this many words.
LEAD_CLAUSE = 15
#: Words that mark how a sentence relates to the one before (6.5, 6.19).
CONNECTIVES = (
    "also",
    "in addition",
    "moreover",
    "however",
    "in contrast",
    "by comparison",
    "whereas",
    "although",
    "even though",
    "nevertheless",
    "first",
    "second",
    "then",
    "finally",
    "for example",
    "for instance",
    "specifically",
    "in particular",
    "in sum",
    "overall",
    "more important",
    "a further question",
    "one complication",
    "turning to",
)
ARGUMENT_ORDER = re.compile(
    r"^(More important|A further question|One complication|Some have objected|Turning to|"
    r"First|Second|Third|Finally|In contrast|However|By comparison|Although|Beyond|"
    r"A second|Another)\b",
)
LONG = 35
TOO_LONG = 45


#: British and American spellings of one word, folded to one before terms are matched.
VARIANTS = [
    (re.compile(r"\benroll?ments?\b"), "enrolment"),
    (re.compile(r"\b(model|label|cancel|travel)l(ing|ed|er|ers)\b"), r"\1\2"),
    (re.compile(r"\b(behavi|col|fav|hon|lab|neighb)our"), r"\1or"),
    (re.compile(r"\bcentre"), "center"),
    (
        re.compile(
            r"\b(optim|normal|standard|general|regular|character|organ|recogn|summar|minim|"
            r"maxim|util|visual|random|categor|priorit|harmon|stabil)is(e|es|ed|ing|ations?)\b"
        ),
        r"\1iz\2",
    ),
]
#: A number a term holds ("20%" in "recall at 20% flagged"): the text says the same number.
TERM_NUMBER = re.compile(r"\d+(?:\.\d+)?%?")
#: How many more words than its own a term's words may spread over and still be the term.
TERM_SPREAD = 2
#: The stems of the function words, which never make a term.
FUNCTION_STEMS = frozenset(stems(" ".join(FUNCTION_WORDS)))


def _folded(text: str) -> str:
    text = _bare(text).lower()
    for pattern, to in VARIANTS:
        text = pattern.sub(to, text)
    return text


#: Head nouns a writer swaps for one another under the same modifier: "first-semester records"
#: for "first-semester results", "enrolment information" for "enrolment data".
SWAPPED_HEADS = (
    "data",
    "records",
    "record",
    "information",
    "results",
    "features",
    "variables",
    "inputs",
    "grades",
    "marks",
    "performance",
    "scores",
    "attributes",
)


def term_variants(text: str, terms: Iterable[str]) -> list[tuple[str, str]]:
    """Variants of the key terms in a text, each with its term: the term's modifier before
    another head noun ("first-semester records"), or the term run together with hyphens into a
    modifier ("recall-at-20% gain"). A key term is locked; a variant reads as another thing."""
    folded = _folded(text)
    out: list[tuple[str, str]] = []
    for term in terms:
        words = _folded(term).split()
        if len(words) < 2:
            continue
        *modifier, head = words
        if head in SWAPPED_HEADS:
            pattern = rf"\b{re.escape(' '.join(modifier))}\s+({'|'.join(SWAPPED_HEADS)})\b"
            for m in re.finditer(pattern, folded):
                if m[1] != head and m[0] not in out:
                    out.append((m[0], term))
        # Two words hyphenated before a noun are the term as a modifier ("enrolment-data
        # models"); three or more run together are a new name.
        if len(words) >= 3:
            joined = re.escape("-".join(words[:3]))
            for m in re.finditer(rf"(?<![\w-]){joined}[\w%-]*", folded):
                out.append((m[0], term))
    return list(dict.fromkeys(out))


def has_term(text: str, term: str) -> bool:
    """The text uses the term: every content word of the term, in any form and either spelling,
    close together ("first-semester academic results" uses "first-semester results", "the
    results at the end of the first semester" does not), with every number the term holds
    ("recall at 10% flagged" is not "recall at 20% flagged")."""
    term, text = _folded(term), _folded(text)
    function = FUNCTION_STEMS
    want = list(dict.fromkeys(stem(w) for w in re.findall(r"[a-z]{3,}", term)))
    want = [w for w in want if w not in function]
    if not want or not set(TERM_NUMBER.findall(term)) <= set(TERM_NUMBER.findall(text)):
        return False
    said = [stem(w) for w in re.findall(r"[a-z]{3,}", text)]
    where = [n for n, w in enumerate(said) if w in want]
    reach = len(want) + TERM_SPREAD
    return any(set(want) <= set(said[n : n + reach]) for n in where)


def style_stems(text: str) -> set[str]:
    """The stems of a text's words as terms are matched: either spelling, no marks."""
    return stems(_folded(text))


def same_term(a: str, b: str) -> bool:
    """Two names of one term, whatever their case or spelling ("Recall at 20% flagged" and
    "recall at 20% flagged")."""
    return has_term(a, b) and has_term(b, a)


def diagnose(sentence: str) -> dict[str, str]:
    """The two windows Booth reads a sentence by (17.2, 17.5): its first seven words (who acts,
    doing what, from what the reader knows) and its last six (what is new)."""
    ws = plain(sentence).split()
    return {"opens": " ".join(ws[:7]), "ends": " ".join(ws[-6:])}


@dataclass(frozen=True)
class Limits:
    """The numbers the prose is held to where the books give none: the stage's defaults, which
    an admin may change in the settings. Every rule they set is a soft one."""

    paragraph_sentences: tuple[int, int] = (3, 7)
    paragraph_words_min: int = 80
    paragraph_words: int = 220
    one_paragraph_words: int = 250
    road_map_sentences: int = 2
    #: The share of sentence pairs in a paragraph whose second opens on the first's stress.
    stress_linked: float = 0.5
    #: The share of a section's paragraphs that use a key term.
    key_term_share: float = 0.8

    @classmethod
    def of(cls, settings: Any) -> Limits:
        return cls(
            paragraph_sentences=(
                settings.paragraph_sentences_min,
                settings.paragraph_sentences_max,
            ),
            paragraph_words_min=settings.paragraph_words_min,
            paragraph_words=settings.paragraph_words_max,
            one_paragraph_words=settings.one_paragraph_words_max,
            road_map_sentences=settings.road_map_sentences_max,
            stress_linked=settings.stress_link_share,
            key_term_share=settings.key_term_share,
        )


DEFAULT_LIMITS = Limits()


def stress_links(texts: list[str]) -> int:
    """How many sentences of a paragraph open on what the sentence before ended on (13)."""
    return sum(
        bool(_content(_opening(_bare(b))) & _content(_stress(a)))
        for a, b in zip(texts, texts[1:], strict=False)
    )


def _content(text: str) -> set[str]:
    return stems(text) - FUNCTION_STEMS


def _stress(text: str) -> str:
    """The second half of a sentence, where it puts what is new (12.1)."""
    w = _bare(plain(text)).split()
    return " ".join(w[len(w) // 2 :])


def _opening(text: str, n: int = 7) -> str:
    return " ".join(plain(text).split()[:n])


VERB = re.compile(
    r"(is|are|was|were|has|have|had|can|could|may|might|will|would|did|does|do|should|must|"
    r"[a-z]+ed|brings?|provides?|describes?|uses?|includes?|shows?|leaves?|gives?|makes?|"
    r"lacks?|applies|apply|suggests?|indicates?|remains?|reports?|reaches|reach|holds?|"
    r"supports?|covers?|needs?|lies|lie|differs?|contains?|yields?|allows?|ranks?|flags?|"
    r"found|made|gave|took|held|led|left|met|ran|rose|fell|kept|got|saw|sat|began|became|chose|"
    r"drew|grew|shares?|seems?|appears?|depends?|requires?|adds?|sets?|puts?)",
)
#: Openings that are not the subject: an adverbial phrase before it.
LEAD_IN = re.compile(
    r"^(At|In|For|Without|With|After|Before|Across|Among|Under|Within|Although|Because|When|"
    r"While|Likewise|However|Overall|Here|Thus|As|On|By|Of|Unlike|Like|Beyond|Despite|During|"
    r"Following|Using|Given|Compared|Since|Once|Through|To)\b",
)


def _subject(text: str) -> str | None:
    """The words before the main verb, or None when code cannot tell where the subject ends."""
    body = plain(text)
    if LEAD_IN.match(body):
        if "," not in body:
            return None
        body = body.split(",", 1)[1]
    out = []
    for w in body.split()[:14]:
        if VERB.fullmatch(w.lower().strip(",;:")):
            return " ".join(out)
        out.append(w)
    return None


#: Words that describe people by a deficit ("weak students", "failing students").
PEOPLE_LABEL = re.compile(
    rf"\b(?:weak|failing|poor|bad|struggling|problem|at-risk) (?:{PEOPLE})\b",
    re.I,
)
#: "a" or "an" before an abbreviation of capitals.
WRONG_ARTICLE = re.compile(r"\b(an?) ([A-Z][A-Z0-9]+(?:-[A-Z0-9]+)*)\b")
#: Capitals said as a vowel sound when read letter by letter: "an F1 score", "an HR model".
VOWEL_LETTERS = set("AEFHILMNORSX")
#: Abbreviations read as words, whose article goes by the word's sound.
SAID_AS_WORDS = {"AUROC": "an", "AUC": "an", "NATO": "a", "UCI": "a", "SHAP": "a", "LASSO": "a"}


def wrong_article(found: re.Match[str]) -> bool:
    """ "a AUROC", "an GB-E": the article does not match how the abbreviation is said."""
    article, abbr = found[1].lower(), found[2]
    head = abbr.split("-")[0]
    wanted = SAID_AS_WORDS.get(head) or ("an" if head[0] in VOWEL_LETTERS else "a")
    return article != wanted


def sentence_issues(
    sid: str,
    text: str,
    section_id: str,
    *,
    measured: bool = False,
    story: bool = False,
    characters: set[str] = frozenset(),
    cites_per_bracket: int = 4,
) -> list[Issue]:
    """Issues of one sentence for the sentence pass. ``measured``: the sentence only reports a
    value; ``story``: the story plans the sentence, so it is shortened, never split;
    ``characters``: the words that name the paper's characters (glossary terms, key terms), whose
    abstract nouns are allowed (17.2.5); ``cites_per_bracket``: the most sources the journal lets
    one bracket cite."""
    bare = _bare(text)
    terms = {w.lower() for c in characters for w in c.split()}
    out: list[Issue] = []

    def add(why: str, policy: str = "") -> None:
        out.append(Issue(sid, SENTENCE, why, policy))

    for pattern, why in (
        (PEOPLE_LABEL, "describes people by a deficit; name them by what happened to them"),
        (WRONG_ARTICLE, "the article goes by how the abbreviation is said"),
    ):
        found = pattern.search(bare)
        if found and (pattern is not WRONG_ARTICLE or wrong_article(found)):
            add(f"“{found[0]}” {why}")
    n = words(text)
    if n > LONG and lead_develop(text):
        pass  # main clause first, the rest developing it: long but read in one pass (12.6)
    elif n > TOO_LONG:
        add(
            f"{n} words: {'shorten it and keep one sentence' if story else 'split it'} "
            "(old information first, the new and complex at the end)"
        )
    elif n > LONG:
        add(f"over {LONG} words: {'shorten it' if story else 'split it if it reads as two'}")
    if IT_THERE.match(plain(text)):
        add("opens with “It is” or “There is”: open with who or what acts")
    scope = SCOPE_FIRST.match(plain(bare).strip())
    if scope:
        add(
            f"“{scope[1]}, …” opens on the claim's scope: open on what the claim is about (“B had "
            "a lower error than A …”) and set the scope after what it bounds"
        )
    if IMPERSONAL.search(bare):
        add(
            f"“{IMPERSONAL.search(bare)[0]}”: say who does it (“We conclude that …”, “We cannot "
            "rule out that …”), or say the point itself"
        )
    if NOUN_OF.search(bare) or (EMPTY_VERB.search(bare) and NOMINAL.search(bare)):
        found = NOUN_OF.search(bare) or EMPTY_VERB.search(bare)
        add(f"“{found[0]}”: make the action a verb (“evaluated”, not “conducted an evaluation of”)")
    subject = _subject(text) or ""
    head = subject.split()[-1].lower() if subject else ""
    if (
        NOMINAL.fullmatch(head)
        and head not in terms
        and head not in SUMMING
        and not THIS_NOUN.match(subject)
        and len(subject.split()) >= 2
    ):
        add(f"the subject “{subject}” is an abstraction: make a character the subject")
    for clause in re.split(r"[,;]| and | but ", bare):
        nouns = {m[0].lower() for m in NOMINAL.finditer(clause)} - terms
        if len(nouns) >= 3:
            add(f"abstraction on abstraction ({', '.join(sorted(nouns))}): say who did what")
            break
    if len(subject.split()) > 8 and re.match(r"(The|A|An|This|These|Our|Each|Every)\b", subject):
        add(
            f"the subject runs {len(subject.split())} words before its verb: move the long "
            "part to the end"
        )
    if DANGLING.match(plain(text)) and PASSIVE_MAIN.search(plain(text).split(",", 1)[-1]):
        add("opens with a participle whose doer is not the subject: say who acted")
    if BARE_THIS.match(plain(text)):
        add("“This” alone: name what it refers to (“This gain …”)")
    if REPORT_NO_THAT.search(bare):
        add("keep “that” after a reporting verb (“suggest that the gain was …”)")
    inserts = [
        p
        for p in PARENS.findall(bare)
        if p.strip(" ,;")
        and not re.fullmatch(r"[A-Z0-9][A-Za-z0-9-]*(, [A-Z0-9-]+)*", p.strip())
        and not re.match(r"\s*(\d|n =|95%)", p)
    ]
    if len(inserts) > 1:
        add("more than one bracketed aside: keep one, or make the others sentences")
    for word, instead in CONDITIONAL_WORDY.items():
        if re.search(rf"\b{word}\b", bare, re.I):
            add(f"“{word}”: prefer {instead}")
    idiom = IDIOMS.search(bare)
    if idiom:
        add(f"“{idiom[0]}” is an idiom: say it literally")
    if any(m[1].lower() not in WHICH_ASKS for m in WHICH_RESTRICTIVE.finditer(bare)):
        add("“which” without a comma before it: use “that” for a defining clause")
    for m in WHILE_SINCE.finditer(bare):
        add(f"“{m[0]}” is for time; use “whereas” or “because”")
        break
    if measured and MEASURE_HEDGE.search(bare):
        add(f"“{MEASURE_HEDGE.search(bare)[0]}” hedges a measured value: say it directly")
    for clause in CLAUSE_BREAK.split(bare):
        hedges = [m[0] for m in HEDGE.finditer(clause or "")]
        if len(hedges) > 1:
            add(f"“{' … '.join(hedges)}” hedges one clause twice: keep one hedge a clause")
            break
    else:
        under = UNDER_CLAIM.search(bare)
        if under:
            add(
                f"“{under[0].split()[0]} … {under[0].split()[-1]}” hedges one clause twice: the "
                "claim verb is the hedge; keep one hedge a clause"
            )
    for m in CITE.finditer(text):
        if len(m[1].split(";")) > cites_per_bracket:
            add(
                f"one bracket cites {len(m[1].split(';'))} sources: at most {cites_per_bracket}; "
                "cite each where the point it supports is made"
            )
            break
    brackets = list(CITE.finditer(text))
    if (
        len(brackets) == 1
        and not text[brackets[0].end() :].strip(" .")
        and CLAUSES.search(_bare(text[: brackets[0].start()]))
    ):
        add("one citation at the end of two claims: cite each source at the claim it supports")
    if VAGUE.search(bare) and TOKEN.search(text) is None:
        add(f"“{VAGUE.search(bare)[0]}”: give the value if the study has it")
    if FUTURE_SELF.search(bare):
        add("“we will show”: say what the paper shows")
    if RANGE_DASH.search(bare):
        add("a range in a sentence is “from a to b”")
    fuzzy = FUZZY_VERB.search(bare)
    if fuzzy:
        add(
            f"“{fuzzy[0]}” names no action: say what changed (increased, decreased, inhibited …)",
            "fuzzy-verbs",
        )
    made = ADJECTIVE_NOUN.search(bare)
    if made:
        add(f"“{made[0]}” makes an adjective a noun: “X differed from Y”, “can”", "adjective-nouns")
    if OF_CHAIN.search(bare):
        add(
            f"“{OF_CHAIN.search(bare)[0]} …”: three “of” phrases in a row; join two of them",
            "noun-trains",
        )
    train = noun_train(bare, terms)
    if train:
        add(
            f"“{train}”: four nouns in a row; break the train with a preposition (15.4.1)",
            "noun-trains",
        )
    for word, short in LATINATE.items():
        if re.search(rf"\b{word}\w*", bare, re.I):
            add(f"“{word}”: consider “{short}”", "short-words")
            break
    amp = AMPLIFIER.search(bare)
    if amp:
        add(f"“{amp[0]}” intensifies without adding meaning: drop it", "empty-amplifiers")
    meta = METADISCOURSE.match(plain(text))
    if meta:
        add(
            f"“{meta[0]}”: say the result itself; the paper reports what this study found",
            "metadiscourse",
        )
    return out


@dataclass(frozen=True)
class WordPolicy:
    """A named list of words the paper's sentences are held to. ``kind``: H refuses a sentence
    and is never set aside; M marks it for the revision; G only suggests."""

    name: str
    version: int
    kind: str
    source: str


POLICIES = [
    WordPolicy("boosters", 1, "H", "The Craft of Research, 8.3.2"),
    WordPolicy("hype", 1, "H", "Schimel, Writing Science, table 16.1, and words of inflation"),
    WordPolicy("near-miss", 1, "H", "results that missed their decision rule"),
    WordPolicy("fuzzy-verbs", 1, "M", "Schimel, Writing Science, table 14.1"),
    WordPolicy("adjective-nouns", 1, "M", "Schimel, Writing Science, table 14.3"),
    WordPolicy("noun-trains", 1, "M", "Schimel, Writing Science, 15.4.1"),
    WordPolicy("empty-amplifiers", 1, "M", "Schimel, Writing Science, table 16.1"),
    WordPolicy("metadiscourse", 1, "M", "Schimel, Writing Science, 16.5"),
    WordPolicy("short-words", 1, "G", "Schimel, Writing Science, table 15.1"),
]


def lead_develop(text: str) -> bool:
    """The sentence opens on its main clause: a subject and its verb within the first
    ``LEAD_CLAUSE`` words, before any comma (12.6)."""
    head = _bare(plain(text)).split(",")[0].split()
    return len(head) > 2 and any(VERB.fullmatch(w.lower()) for w in head[1:LEAD_CLAUSE])


def noun_train(text: str, keep: set[str] = frozenset()) -> str | None:
    """Four or more nouns in a row after a determiner (15.4.1: "resource allocation
    modification"), outside the glossary's own names. A noun that modifies the next one is
    singular, so a plural before the last word ends the run."""
    run: list[str] = []
    after_determiner = False
    for w in re.findall(r"[A-Za-z][A-Za-z-]*|[^\sA-Za-z]", text):
        low = w.lower()
        noun = (
            (run or after_determiner)
            and w.isalpha()
            and w.islower()
            and low not in FUNCTION_WORDS
            and low not in NOT_IN_TRAIN
            and low not in ORDINAL
            and low not in keep
            and len(low) > 2
            and not TRAIN_NOT_NOUN.search(low)
            and not VERB.fullmatch(low)
        )
        if noun:
            run.append(w)
            if len(run) >= 4:
                return " ".join(run)
            if low.endswith("s") and not low.endswith("ss"):
                run = []  # a plural ends a train: only its last noun may be plural
        else:
            run = []
        after_determiner = low in DETERMINERS or (
            after_determiner and not run and (low in ORDINAL or bool(TRAIN_NOT_NOUN.search(low)))
        )
    return None


def paragraph_issues(
    pid: str,
    sentences: list[tuple[str, str]],
    section_id: str,
    key_terms: list[str],
    earlier: str = "",
    limits: Limits = DEFAULT_LIMITS,
) -> list[Issue]:
    """Issues of one paragraph: its flow (old before new, topic strings, connectives) for the
    flow pass, and its shape for the sentence pass. ``earlier``: the paragraph before it, which a
    reference back may point into."""
    out: list[Issue] = []
    if len(sentences) < 2:
        return out
    texts = [t for _, t in sentences]
    # Old before new (17.3): a body sentence opens with what the reader has met.
    seen = stems(_bare(texts[0]))
    fresh = []
    for (sid, text), before in zip(sentences[1:], texts, strict=False):
        opening = _opening(_bare(text))
        old = (
            stems(opening) & (stems(_bare(before)) | seen)
            or THIS_NOUN.search(opening)
            or any(has_term(opening, t) for t in key_terms)
        )
        if not old:
            fresh.append(sid)
            out.append(
                Issue(
                    sid,
                    FLOW,
                    f"opens with “{opening}”, which the paragraph has not met: begin with what "
                    "the reader knows, end with what is new",
                )
            )
        seen |= stems(_bare(text))
    # A reference back to something never named before it ("this deviation").
    named = stems(_bare(earlier)) | stems(_bare(texts[0]))
    for sid, text in sentences[1:]:
        for m in THIS_NOUN.finditer(_bare(text)):
            noun = m[2].lower()
            if (
                noun in FUNCTION_WORDS
                or noun in SUMMING
                or len(noun) < 4
                or "-" in noun
                or VERB.fullmatch(noun)
                or re.search(r"(al|ive|ous|ic|able|ible|ing)$", noun)
                or noun in ("exact", "same", "other", "specific", "particular", "latter", "former")
            ):
                continue
            if stem(noun) not in named:
                out.append(
                    Issue(
                        sid,
                        FLOW,
                        f"“{m[0]}” refers back to something the paragraph has not named: name it",
                    )
                )
                break
        named |= stems(_bare(text))
    # Connectives: not two sentences in a row, at most one "however" a paragraph.
    opens = [next((c for c in CONNECTIVES if plain(t).lower().startswith(c)), None) for t in texts]
    for (sid, _), a, b in zip(sentences[1:], opens, opens[1:], strict=False):
        if a and b:
            out.append(Issue(sid, FLOW, "two sentences in a row open with a connective"))
    if sum("however" in plain(t).lower() for t in texts) > 1:
        out.append(Issue(sentences[-1][0], FLOW, "more than one “however” in the paragraph"))
    # Stress to topic (Schimel, ch. 13, fig. 13.2): most sentences open on what the one before
    # ended on, so the reader carries the thread forward.
    pairs = list(zip(texts, texts[1:], strict=False))
    if len(pairs) >= 2:
        linked = stress_links(texts)
        if linked < limits.stress_linked * len(pairs):
            out.append(
                Issue(
                    sentences[1][0],
                    FLOW,
                    f"only {linked} of {len(pairs)} sentences open on what the sentence before "
                    "ended on: let each pick up the word the last one stressed",
                )
            )
    # Three sentences in a row on the same subject read as a list (13), unless the first
    # sentence leads into them.
    subjects = [(_subject(t) or "").lower() for t in texts]
    for i in range(len(subjects) - 2):
        same = subjects[i] and subjects[i] == subjects[i + 1] == subjects[i + 2]
        if same and i != 1:
            out.append(
                Issue(
                    sentences[i + 2][0],
                    FLOW,
                    f"three sentences in a row open on “{subjects[i]}”: a list; lead into it, or "
                    "let each sentence pick up the one before",
                )
            )
            break
    # Choppy (17.1): three short sentences in a row.
    short = 0
    for sid, text in sentences:
        short = short + 1 if words(text) < 10 else 0
        if short == 3:
            out.append(Issue(sid, SENTENCE, "three short sentences in a row: join them"))
            break
    # Key terms the paragraph develops are announced in its first sentences (13.5).
    if len(sentences) >= 4:
        later = [stems(_bare(t)) for t in texts[2:]]
        head = stems(_bare(" ".join(texts[:2])))
        developed = {s for s in set.union(*later) if sum(s in x for x in later) >= 2}
        content = {s for s in developed if len(s) > 4} - FUNCTION_STEMS
        if content and not content & head:
            out.append(
                Issue(
                    sentences[0][0],
                    FLOW,
                    "the opening sentences do not name the terms the paragraph goes on to "
                    f"develop ({', '.join(sorted(content)[:3])})",
                )
            )
    return out


def section_issues(
    section_id: str,
    paragraphs: list[tuple[str, list[tuple[str, str]]]],
    key_terms: list[str],
    limits: Limits = DEFAULT_LIMITS,
) -> list[Issue]:
    """Issues across one section: a connective or an overused word used too often, process
    narration outside Methods (12.2, item 1), and, when fewer than ``limits.key_term_share`` of
    its paragraphs use a key term, those that do not (13.4, item 1: "at least one of those key
    terms in most paragraphs")."""
    out: list[Issue] = []
    every = [(sid, t) for _, ss in paragraphs for sid, t in ss]
    for c in CONNECTIVES:
        hits = [
            sid
            for sid, t in every
            if plain(t).lower().startswith(c + " ") or plain(t).lower().startswith(c + ",")
        ]
        if len(hits) > 2:
            out.append(Issue(hits[-1], FLOW, f"“{c}” opens {len(hits)} sentences in the section"))
    for w in OVERUSED:
        hits = [sid for sid, t in every if re.search(rf"\b{w}\b", _bare(t), re.I)]
        if len(hits) > 1:
            out.append(Issue(hits[-1], SENTENCE, f"“{w}” is used {len(hits)} times in the section"))
    if section_id not in ("methods", "data"):
        told = [sid for sid, t in every if PROCESS.match(plain(t))]
        if len(told) >= 3:
            out += [
                Issue(sid, REVERSE_OUTLINE, "tells how the work was done, not what it argues")
                for sid in told
            ]
    if key_terms:
        body = [ss for _, ss in paragraphs if len(ss) >= 2]
        termless = [
            ss for ss in body if not any(has_term(" ".join(t for _, t in ss), k) for k in key_terms)
        ]
        if body and len(body) - len(termless) < limits.key_term_share * len(body):
            # The term is reminded where the paragraph lands its point, never put in the words it
            # opens on: a paragraph opens on its own subject, and a term pressed into every
            # opening makes each open alike.
            out += [
                Issue(
                    ss[-1][0],
                    FLOW,
                    "the paragraph uses none of the paper's key terms "
                    f"({', '.join(key_terms[:4])}): readers may think it wanders; remind one "
                    "where the paragraph states its point, not in its opening words",
                )
                for ss in termless
            ]
    return out


#: Sentences that say where the paper goes next ("Section 2 describes …").
ROAD_MAP = re.compile(
    r"\b(?:section \d+ (?:describes|presents|reports|discusses)|the (?:next|following) sections?|"
    r"the (?:rest|remainder) of (?:the|this) paper)\b",
    re.I,
)
#: Sentences that tell the reader how a long section is laid out.
ORIENTING = re.compile(
    r"\b(?:we (?:first|then|next|finally) |this section |first,|then,|the paragraphs below)",
    re.I,
)
#: Sections a reader is oriented in when they run to this many paragraphs.
ORIENTED = ("results", "discussion", "limitations")
ORIENTED_PARAGRAPHS = 3


def paragraph_shape_issues(
    section_id: str,
    paragraphs: list[tuple[str, list[tuple[str, str]]]],
    limits: Limits = DEFAULT_LIMITS,
    single_sentence: frozenset[str] = frozenset(),
) -> list[Issue]:
    """The paragraphs of one section as a reader meets them: each long enough to develop its idea
    and short enough to hold to it; no run of short ones; two in a row never open alike; an
    Introduction's road map in two sentences at most; a long section opens by saying how it is
    laid out. ``paragraphs``: every sentence, the code's included; ``single_sentence``: the
    paragraphs their plan declares one sentence (a transition, a declaration, an enumeration),
    which are not held to a body paragraph's length."""
    out: list[Issue] = []
    single = section_id == "conclusion" and len(paragraphs) == 1
    short = 0
    low = limits.paragraph_sentences[0]
    for pid, ss in paragraphs:
        texts = [t for _, t in ss]
        if not texts or any("[[To be completed by the authors:" in t for t in texts):
            short = 0
            continue
        n, w = len(texts), sum(words(t) for t in texts)
        most = limits.one_paragraph_words if single else limits.paragraph_words
        if n > limits.paragraph_sentences[1] or w > most:
            out.append(
                Issue(pid, REVERSE_OUTLINE, f"{n} sentences, {w} words: it may wander; split it")
            )
        elif pid not in single_sentence and (n < low or w < limits.paragraph_words_min):
            out.append(
                Issue(
                    pid,
                    REVERSE_OUTLINE,
                    f"{n} sentence{'s' if n != 1 else ''}, {w} words: too short to develop its "
                    f"point; a body paragraph takes {low}-{limits.paragraph_sentences[1]} "
                    f"sentences, {limits.paragraph_words_min}-{most} words",
                )
            )
        short = short + 1 if n < limits.paragraph_sentences[0] else 0
        if short == 3:
            out.append(
                Issue(pid, REVERSE_OUTLINE, "three short paragraphs in a row: develop the idea")
            )
    firsts = [(pid, ss[0][1]) for pid, ss in paragraphs if ss]
    for (_, a), (pid, b) in zip(firsts, firsts[1:], strict=False):
        opens = [c for c in CONNECTIVES if all(plain(t).lower().startswith(c) for t in (a, b))]
        subject = _subject(a)
        if opens or (subject and subject == _subject(b)):
            same = opens[0] if opens else subject
            out.append(Issue(pid, FLOW, f"opens like the paragraph before it (“{same}”)"))
    every = [t for _, ss in paragraphs for _, t in ss]
    if section_id == "introduction":
        mapped = [t for t in every if ROAD_MAP.search(t)]
        if len(mapped) > limits.road_map_sentences:
            out.append(
                Issue(
                    paragraphs[-1][0],
                    FLOW,
                    f"a road map of {len(mapped)} sentences; keep it to "
                    f"{limits.road_map_sentences} (The Craft of Research, 12.1.1: make it short)",
                )
            )
    oriented = paragraphs and any(ORIENTING.search(t) for _, t in paragraphs[0][1])
    if section_id in ORIENTED and len(paragraphs) >= ORIENTED_PARAGRAPHS and not oriented:
        out.append(
            Issue(
                paragraphs[0][0],
                FLOW,
                f"{len(paragraphs)} paragraphs and no sentence that says how they are laid "
                "out (“We first …, then …”)",
            )
        )
    return out


def class_label_issues(sid: str, text: str, labels: set[str]) -> list[Issue]:
    """A class of the data ("Dropout") names the label or the model's class; people are named
    for what happened to them ("students who dropped out")."""
    bare = _bare(text)
    if re.search(r"\b(?:label|class|category|categories|coded)\b", bare, re.I):
        return []
    return [
        Issue(
            sid,
            SENTENCE,
            f"“{label}” is a class of the data; name the people for what happened to them "
            "(“those who …”), not by the class",
        )
        for label in sorted(labels)
        if re.search(rf"(?<=[a-z,;] ){re.escape(label)}\b", bare)
    ]


#: Openings that reach for the wrong readers (The Craft of Research, 16.7): a dictionary entry,
#: a grand sweep of history, a vague now.
CLICHE_OPENING = re.compile(
    r"^(?:according to (?:the )?[\w ]*dictionary|since the dawn of|throughout (?:human )?history|"
    r"for centuries|in recent years|in today's world|nowadays|with the rapid development of|"
    r"in the modern era)\b",
    re.I,
)
#: The share of an opening's words that may be the brief's: more maps the paper onto what the
#: system was asked (12.2, the third flawed plan).
BRIEF_ECHO = 0.6


def opening_issues(sid: str, text: str, brief: str) -> list[Issue]:
    """The first sentence of the Introduction or the abstract opens on the reader's ground, not
    on a cliché or on the words the system was given (16.7; 12.2)."""
    out = []
    if CLICHE_OPENING.match(plain(text)):
        out.append(Issue(sid, SENTENCE, "opens on a cliché; open on the problem's ground"))
    mine = _content(text)
    if mine and brief and len(mine & _content(brief)) >= BRIEF_ECHO * len(mine):
        out.append(
            Issue(
                sid,
                SENTENCE,
                "repeats the words of the research brief; say it as the paper's own opening",
            )
        )
    return out


#: Words that point back to something said before ("have also been used"): a text's first
#: sentence has nothing before it to point to.
POINTS_BACK = re.compile(
    r"\b(also|likewise|similarly|again|moreover|furthermore|additionally|in addition|as well)\b",
    re.I,
)
#: Where a sentence's first clause ends: words after it may point within the sentence.
FIRST_CLAUSE_END = re.compile(r",\s*(?:and|but|whereas|although)\b|;|\b(?:and|but)\s+also\b", re.I)
#: A demonstrative a sentence opens on, after an adverbial word if any ("In this …", "These …").
DEMONSTRATIVE_OPENING = re.compile(
    r"^(?:(?:in|for|under|across|from|with|at|on|of|by|among|within|over|during)\s+)?"
    r"(this|these|those|such|that)\b",
    re.I,
)
#: What a demonstrative may name with nothing before it: the paper and its study.
OWN_WORK = frozenset(["study", "paper", "article", "work", "research", "report", "evaluation"])
#: Words of a demonstrative phrase that name nothing of their own ("that same dataset").
NAMES_NOTHING = frozenset(["same", "very", "one", "two", "three", "first", "second", "last"])


def _demonstrated(text: str) -> tuple[str, list[str], bool] | None:
    """The demonstrative a sentence opens on, the words of the phrase it heads ("In this
    exploratory analysis, …": exploratory, analysis) and whether an adverbial word comes before
    it ("In this …"); None when it opens on none. The phrase ends at its comma or at its first
    function word or verb."""
    body = plain(_bare(text)).strip()
    found = DEMONSTRATIVE_OPENING.match(body)
    if not found:
        return None
    phrase = []
    for w in body[found.end() :].split(",", 1)[0].split()[:6]:
        word = w.strip(",;:.()").lower()
        if not word or word in FUNCTION_WORDS or VERB.fullmatch(word):
            break
        phrase.append(word)
    return found.group(1).lower(), phrase, found.group(0).lower() != found.group(1).lower()


def opens_pointing_back(text: str) -> bool:
    """A sentence opens on a demonstrative ("This gap …", "In these data, …") that names what the
    sentence before it named, not the paper itself ("In this study, …")."""
    found = _demonstrated(text)
    return found is not None and not (found[1] and OWN_WORK & set(found[1]))


#: A demonstrative with the kind of thing a sentence would point back to: "that value", "these
#: results". Singular with "this" and "that" (as a determiner, never "showed that results …"),
#: plural with "these" and "those".
EARLY_DEMONSTRATIVE = re.compile(
    r"\b(?:that|this)\s+(?:value|gain|result|finding|effect|question|gap|difference|approach|"
    r"benefit|contribution|improvement|relationship|pattern|change)\b|\b(?:these|those)\s+"
    r"(?:values|gains|results|findings|effects|questions|gaps|differences|benefits|contributions|"
    r"improvements|patterns|changes)\b",
    re.I,
)
#: A demonstrative determiner inside a clause ("tested this proposed trade-off").
INNER_DEMONSTRATIVE = re.compile(r"\b(this|these|those|such)\s+", re.I)
#: Words a sentence opens with before a demonstrative in it can point to something it said.
EARLY_WORDS = 8


def back_reference(text: str, before: str = "") -> str | None:
    """The words with which a sentence points back to what nothing before it names, or None. A
    section's first sentence (``before`` empty) has nothing to point back to: it opens on no
    demonstrative but one naming the paper itself ("In this study"), and its first clause holds
    no word that adds to what was said ("have also been used"). A later sentence that opens its
    scope on a demonstrative ("In this exploratory analysis, …") names what the text before it
    named; one that sums up the sentence before it ("These studies …") is left to the reader.
    ``before``: the text a reader has read before it in its section."""
    body = plain(_bare(text)).strip()
    found = _demonstrated(text)
    if not before.strip():
        if found is not None and not (found[1] and OWN_WORK & set(found[1])):
            return " ".join([found[0], *found[1][:3]])
        point = POINTS_BACK.search(FIRST_CLAUSE_END.split(body, maxsplit=1)[0])
        if point:
            return point.group(0)
        # A thing named by a demonstrative in the first words, before the sentence has named
        # anything it could be: "This study aimed to assess that value" (v128's abstract).
        early = EARLY_DEMONSTRATIVE.search(body)
        if early and len(body[: early.start()].split()) < EARLY_WORDS:
            return early.group(0)
        # Any demonstrative of the first clause heads a thing nothing before has named, unless
        # it names the study itself: "We tested this proposed trade-off" (I05's abstract).
        clause = FIRST_CLAUSE_END.split(body, maxsplit=1)[0]
        for m in INNER_DEMONSTRATIVE.finditer(clause):
            if found is not None and m.start() < len(found[0]) + 12 and m.start() <= 12:
                continue  # the opening demonstrative, read above
            phrase: list[str] = []
            for w in clause[m.end() :].split(",", 1)[0].split()[:6]:
                word = w.strip(",;:.()").lower()
                # a participle right after the determiner describes the thing ("this proposed
                # trade-off"); a verb after the noun ends the phrase
                if not word or word in FUNCTION_WORDS or (phrase and VERB.fullmatch(word)):
                    break
                phrase.append(word)
            if phrase and not OWN_WORK & set(phrase):
                return " ".join([m.group(1).lower(), *phrase[:3]])
        return None
    if found is None or not found[2] or not found[1] or found[1][-1] in OWN_WORK:
        return None
    said = stems(_bare(before))
    missing = [
        w
        for w in found[1]
        if w not in SUMMING
        and not all(
            stems(part) <= said
            for part in w.split("-")
            if part not in FUNCTION_WORDS and part not in NAMES_NOTHING
        )
    ]
    return " ".join([found[0], *missing]) if missing else None


def discussion_openers(paragraphs: list[tuple[str, list[tuple[str, str]]]]) -> list[Issue]:
    """Each new paragraph of the Discussion says how it relates to the one before (12.1.3;
    13.4, item 3, asks it of each section)."""
    out = []
    for _pid, ss in paragraphs[1:]:
        if ss and not ARGUMENT_ORDER.match(plain(ss[0][1])):
            out.append(
                Issue(
                    ss[0][0],
                    FLOW,
                    "the paragraph's first sentence does not say how it relates to the one "
                    "before (“More important, …”, “A further question is …”, “In contrast, …”)",
                )
            )
    return out


NEAR_REPEAT = 0.6
NEAR_REPEAT_WORDS = 8
#: Why a sentence is said twice when a later sentence, written by code from the record, says it.
CODE_SAYS_IT = (
    "says what a later sentence code writes from the record says: keep only what is your own "
    "here (an objection ends on the objection), and leave the rest to"
)


def content_words(text: str) -> set[str]:
    """A sentence's content words, stemmed: what two sentences must share to say one thing."""
    return {stem(w) for w in re.findall(r"[a-z0-9@.-]+", text.lower()) if w not in FUNCTION_WORDS}


#: How alike three sentences are, their ids aside, to say one thing of different ids.
SAME_OF_IDS = 0.75
#: An id of the record ("a1", "h4", "d1") once a text is lower case.
RECORD_ID = re.compile(r"^[a-z]+\d+$")


def _masked(words: set[str]) -> frozenset[str]:
    return frozenset("#" if RECORD_ID.match(w) else w for w in words)


#: A value of the record a sentence prints ("{{A3b}}", "{{A3b.ci}}", "{{P1c-6|+.2f}}"), by the
#: result it belongs to; a table or a figure it points to is no value.
VALUE_MARK = re.compile(r"\{\{(?!(?:tab|fig):)([^}|.]+)[^}]*\}\}")


def _values(text: str) -> frozenset[str]:
    return frozenset(m[1].strip() for m in VALUE_MARK.finditer(text))


def near_repeats(sentences: list[tuple[str, str, bool]]) -> list[Issue]:
    """Pairs anywhere in the paper where one sentence says again what another said: their shared
    content words over those of the shorter reach 0.6, both having at least eight. A short
    sentence repeats one of the two before it when it says nothing that one did not ("H4 was not
    shown." after "…, and H4 was not shown"), and three sentences in a row that say one thing of
    different ids ("The rerun for A1 left its verdict unchanged.") say it three times. A pair of
    sentences code wrote is left alone: code prints each result where the plan puts it. Nor do two
    sentences repeat each other that each print results of the record and share none: what a
    sentence says new is read by its values too (WR-1810), and parallel sentences of different
    values are no repeat (WR-2502). The Results of a paper on three studies were sent back seven
    times for the ROC AUC of one study beside that of another.
    ``sentences``: (id, text, written by code)."""
    seen: list[tuple[str, set[str], bool]] = []
    printed: dict[str, frozenset[str]] = {}
    out = []
    for sid, text, code in sentences:
        ws = content_words(text)
        printed[sid] = here_values = _values(text)
        recent = seen[-2:]
        if 2 <= len(ws) < NEAR_REPEAT_WORDS and not code:
            twin = next((o for o, os, _ in reversed(recent) if ws <= os), None)
            if twin:
                out.append(
                    Issue(
                        sid,
                        CONSISTENCY,
                        f"says nothing {twin}, just before it, did not say: drop it",
                    )
                )
        # And a short sentence the next one says again in full.
        if recent and not code and not recent[-1][2]:
            before, words, _ = recent[-1]
            if 2 <= len(words) < NEAR_REPEAT_WORDS and words <= ws and len(ws) > len(words):
                out.append(
                    Issue(
                        before,
                        CONSISTENCY,
                        f"says nothing {sid}, just after it, does not say: drop it",
                    )
                )
        if len(recent) == 2 and not code:
            masks = [_masked(os) for _, os, _ in recent]
            ids = [{w for w in os if RECORD_ID.match(w)} for _, os, _ in recent]
            mine = {w for w in ws if RECORD_ID.match(w)}
            here = _masked(ws)
            if (
                mine
                and all(len(m & here) / len(m | here) >= SAME_OF_IDS for m in masks)
                and len({frozenset(i) for i in [*ids, mine]}) == 3
            ):
                first, second = recent[0][0], recent[1][0]
                named = ", ".join(sorted(w.upper() for w in [*ids[0], *ids[1], *mine]))
                out.append(
                    Issue(
                        first,
                        CONSISTENCY,
                        f"this sentence, {second} and {sid} say one thing of different ids: say "
                        f"it here once, of {named}",
                    )
                )
                out += [
                    Issue(x, CONSISTENCY, f"drop it: {first} says it of {named}")
                    for x in (second, sid)
                ]
        if len(ws) >= NEAR_REPEAT_WORDS and not code:
            twin = next(
                (
                    other
                    for other, os, _ in seen
                    if len(os) >= NEAR_REPEAT_WORDS
                    and len(ws & os) / min(len(ws), len(os)) >= NEAR_REPEAT
                    and not (here_values and printed[other] and not here_values & printed[other])
                ),
                None,
            )
            if twin:
                out.append(
                    Issue(
                        sid,
                        CONSISTENCY,
                        f"says again what {twin} said: keep only what is new here, or refer back "
                        "to it in a few words",
                    )
                )
        # A sentence code writes that says what the writer's sentence before it in the same
        # paragraph said (an objection's sentence that already gave the answer code prints
        # next): code's sentence stays, so the writer's sentence says only what is its own.
        # Code's Methods restate the Introduction's question and hypotheses by design.
        if len(ws) >= NEAR_REPEAT_WORDS and code:
            twin = next(
                (
                    other
                    for other, os, by_code in seen
                    if not by_code
                    and other.rsplit(".s", 1)[0] == sid.rsplit(".s", 1)[0]
                    and len(os) >= NEAR_REPEAT_WORDS
                    and len(ws & os) / min(len(ws), len(os)) >= NEAR_REPEAT
                ),
                None,
            )
            if twin:
                out.append(Issue(twin, CONSISTENCY, f"{CODE_SAYS_IT} {sid}"))
        seen.append((sid, ws, code))
    return out


def hedge_rate(texts: list[str]) -> float:
    """Hedges per 100 words."""
    joined = " ".join(_bare(t) for t in texts)
    n = len(joined.split()) or 1
    return (
        100
        * len(
            re.findall(
                r"\b(may|might|could|suggest\w*|appears?|seems?|possibly|"
                r"likely|perhaps)\b",
                joined,
                re.I,
            )
        )
        / n
    )
