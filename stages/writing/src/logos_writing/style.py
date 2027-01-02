"""The rules of scientific style that code can hold a text to, after Gastel and Day, *How to Write
and Publish a Scientific Paper* (9th ed., 2022): claim strength, words that claim what the
evidence does not, wordiness, readability, abbreviations, and the conventions of a title and an
abstract.

Two kinds of rule live here. A **hard** rule changes what the paper claims when broken (a cause,
"significant" without a test, a verb stronger than the evidence allows); the read-back and the
review treat a break as blocking. A **style** rule only makes the text harder to read; it is
measured, fixed where a plain substitution is safe, and otherwise reported.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from statistics import mean

from logos_writing.tokens import CITE, TOKEN

Strength = str  # "none" | "suggest" | "indicate" | "show"
ORDER = {"none": 0, "suggest": 1, "indicate": 2, "show": 3}

# ---------- claim strength ----------
_SHOW = re.compile(
    r"\b(prove[sdn]?|proving|demonstrat\w*|establish(es|ed)?|confirm(s|ed)?|"
    r"show(s|ed|n)?|reveal(s|ed)?)\b",
    re.I,
)
# "the evidence supports a claim", "provides evidence that": evidence that supports a claim,
# not a verdict ("H1 was supported") nor a use ("a ranking supports a decision by people").
_INDICATE = re.compile(
    r"\bindicat(e|es|ed|ing)\b|"
    r"\b(?:evidence|results?|data|findings?|estimates?|analys[ie]s|gains?|study|this|these)\b"
    r"(?:\s+\w+){0,3}?\s+support(?:s|ed)?\s+(?:a|an|the|that|this|these|our)\b|"
    r"\bprovid(e|es|ed|ing)\s+(?:\w+\s+)?evidence\s+(that|for)\b",
    re.I,
)
_CLAIM_VERB = (
    r"(?:prove[sdn]?|demonstrat\w*|establish(?:es|ed)?|confirm(?:s|ed)?|show(?:s|ed|n)?|"
    r"reveal(?:s|ed)?|indicat(?:e|es|ed))\b"
)
# "did not show", "was not established", "cannot be confirmed", "neither … nor … was
# established": a negated claim verb claims nothing.
_NEGATED_CLAIM = re.compile(
    r"(?:\b(?:not|never|cannot)|n't)\s+(?:be\s+|been\s+|yet\s+)?"
    r"(?:(?:by\s+(?:themselves|itself)|on\s+(?:their|its)\s+own|alone|necessarily|directly|"
    r"clearly|fully)\s+)?" + _CLAIM_VERB + r"|\bneither\b[^.;]*?\bnor\b[^.;]*?"
    r"\b(?:is|are|was|were|has\s+been|have\s+been)\s+(?:yet\s+)?"
    + _CLAIM_VERB
    # A claim verb whose objects are denied: "it establishes neither equivalence nor …"
    # (v142pf3 discussion-104); "shows no difference" stays a claim, of absence.
    + r"|"
    + _CLAIM_VERB
    + r"\s+neither\b",
    re.I,
)
_SUGGEST = re.compile(
    r"\b(suggest(s|ed)?|may|might|could|appear(s|ed)? to|(is|are|was|were) consistent with|"
    r"point(s|ed)? to)\b",
    re.I,
)
# "Table 2 shows", "{{fig:fig1}} shows": a pointer to an exhibit, not a claim.
_EXHIBIT_VERB = re.compile(
    r"(\{\{(?:fig|tab):[^}]+\}\}|\b(?:Table|Figure)\s+\d+)\s+(show|shows|showed|reveal|reveals)\b",
    re.I,
)


def claimed_text(sentence: str) -> str:
    """The sentence without what claims nothing: a negated claim verb ("did not show") and a
    pointer to an exhibit ("Table 2 shows")."""
    return _NEGATED_CLAIM.sub(" ", _EXHIBIT_VERB.sub(" ", sentence))


def strength_of(sentence: str) -> str:
    """The strongest claim verb of a sentence: show, indicate, suggest or none."""
    text = claimed_text(sentence)
    if _SHOW.search(text):
        return "show"
    if _INDICATE.search(text):
        return "indicate"
    if _SUGGEST.search(text):
        return "suggest"
    return "none"


VERB_OF = {"show": "show", "indicate": "indicate", "suggest": "suggest", "none": "observe"}


def claim_spans(sentence: str) -> list[tuple[int, int]]:
    """Where this check reads a claim word in a sentence, as spans of ``claimed_text(sentence)``:
    "support" only with a result as its subject ("the results support the …"), not as a use
    ("decision support")."""
    text = claimed_text(sentence)
    return [m.span() for rx in (_SHOW, _INDICATE, _SUGGEST) for m in rx.finditer(text)]


def reads_as_claim(word: str) -> bool:
    """Whether this check's word lists hold ``word`` as a claim word: it is read in the plainest
    claim, "The results <word> that the gain holds"."""
    at = len("The results ")
    return any(s <= at < e for s, e in claim_spans(f"The results {word} that the gain holds."))


def strong_claim_verb(sentence: str) -> str | None:
    """The words that make a sentence claim as strongly as "show" or "indicate" ("demonstrated",
    "established"), if any."""
    text = _NEGATED_CLAIM.sub(" ", _EXHIBIT_VERB.sub(" ", sentence))
    found = _SHOW.search(text) or _INDICATE.search(text)
    return found[0] if found else None


def negated_claim(sentence: str) -> str | None:
    """A negated claim verb in a sentence ("did not show", "was not established"), if any."""
    found = _NEGATED_CLAIM.search(sentence)
    return found[0] if found else None


# ---------- words that claim what the evidence may not ----------
_NEGATED = r"(?<!\bno\s)(?<!\bnot\s)(?<!\bnever\s)"
# "Results in" is left out: in a study of students "first-semester results in a ranking" is a noun.
CAUSAL = re.compile(
    _NEGATED + r"\b(caus(e|es|ed|ing)|causal(ly)?|lead(s)? to|led to|result(ed)? in|"
    r"effect of|impact of|drive(s|n)?|because of the)\b",
    re.I,
)
SIGNIFICANT = re.compile(r"\bsignifican(t|tly|ce)\b", re.I)
# An inconclusive result is "no clear difference", never "no difference".
NULL_OVERSTATED = re.compile(
    r"\b(no|did not (?:find|show|improve|change)|does not (?:improve|change)|had no)\s+"
    r"(?!clear\b)(effect|difference|gain|improvement|benefit|change)\b",
    re.I,
)
#: Criticism aimed at the researcher rather than the work (The Craft of Research, 10.5.1, item
#: 4; 10.5.2): a label on the person ("naive researchers"), or a verb of neglect whose subject is
#: the people, by name or by their citation ("Smith [@smith] ignored"). Aimed at the work it is a
#: response the book offers ("the analysis overlooks key factors", "the argument is simplistic").
_PEOPLE = r"(?:authors?|researchers?|scholars?|investigators?|scientists?|they|et al\.?)"
_NEGLECT = r"(?:have\s+|had\s+)?(?:failed to|ignored|neglected(?: to)?|overlooked)\b"
PEJORATIVE = re.compile(
    rf"\b(?:naive|careless|lazy|sloppy)\s+(?:\w+\s+)?{_PEOPLE}"
    rf"|\b(?:{_PEOPLE}|(?-i:[A-Z][a-z]+))\s*(?:\[@[^\]]+\]\s*)?{_NEGLECT}"
    rf"|\[@[^\]]+\]\s*{_NEGLECT}",
    re.I,
)
#: A passage in quotation marks long enough to be a source's words rather than a name: four
#: words or more, the stage's own line between a quoted name and a quotation.
QUOTED = re.compile(r"[“\"]([^”\"]*(?:\s+[^”\"\s]+){3,}[^”\"]*)[”\"]")
#: The length at which a quotation leaves the sentence for a block of its own: 40 words (APA
#: Publication Manual, 7th ed., 8.26-8.27), unless the journal says otherwise. A paper's
#: sentences run only shorter quotations; a block is set by the authors.
QUOTE_WORDS = 40
#: Verbs that say a source found something: wrong of a source whose content the run could not
#: read, which the paper may only list among the studies of its topic.
FINDING_VERB = re.compile(
    r"\b(report(?:s|ed)?|finds?|found|show(?:s|ed|n)?|demonstrat\w*|observ\w*|conclud\w*|"
    r"suggest\w*|indicat\w*|reveal\w*|confirm\w*|establish\w*|achiev\w*|reach\w*)\b",
    re.I,
)


def _same(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("’", "'").replace("‘", "'")).strip(" .,;:").strip()


def quotation_problems(
    sentence: str, quotes: list[str], block_words: int = QUOTE_WORDS
) -> list[str]:
    """A quotation stands only in quotation marks, with its citation, shorter than
    ``block_words`` (the journal's block length), and word for word one of the sentences the
    cited sources state (``quotes``)."""
    problems = []
    for m in QUOTED.finditer(sentence):
        span = m[1]
        if not CITE.search(sentence):
            problems.append(f"the quotation “{span[:40]}…” needs the citation of its source")
        elif len(span.split()) >= block_words:
            problems.append(
                f"the quotation runs {len(span.split())} words: fewer than {block_words} run "
                "inside a sentence; say the rest in your own words"
            )
        elif not any(_same(span) in _same(q) for q in quotes):
            problems.append(
                f"“{span[:40]}…” is not word for word what the cited source states: quote it "
                "exactly, or say it in your own words without quotation marks"
            )
    return problems


#: The word a figure or table mark prints, typed again before it ("Table {{tab:main}}" reads
#: "Table Table 1").
TYPED_LABEL = re.compile(r"\b(?:Tables?|Figures?|Figs?\.)\s*(?=\(?\{\{(?:tab|fig):)", re.I)
#: A note for the authors in single brackets: only code prints what the authors complete.
AUTHOR_NOTE = re.compile(
    r"(?<!\[)\[(?![\[@])[^\]]*\b(?:authors?|todo|tbd|insert|to be completed|placeholder)\b"
    r"[^\]]*\](?!\])",
    re.I,
)
EXHIBIT_FILLER = re.compile(
    r"\bit (is|was|can be) (clearly |readily |easily )?(shown|seen|observed|evident) "
    r"(in|from) (\{\{(?:tab|fig):|table|figure)",
    re.I,
)


#: The results as the subject of a claim verb: "the results suggest", "the evidence supports".
RESULTS_CLAIM = re.compile(
    r"\b(?:results|findings|evidence|analysis|analyses)\s+(?:also\s+|therefore\s+|thus\s+)?"
    r"(?:suggest(?:s|ed)?|show(?:s|ed)?|indicate(?:s|d)?|support(?:s|ed)?|demonstrate(?:s|d)?|"
    r"point(?:s|ed)?\s+to)\b",
    re.I,
)


def unclaimed_problems(sentence: str) -> list[str]:
    """A sentence that carries no finding, conclusion or implication words no claim of the
    results: what the results suggest is the claim's own sentence, said once (a sentence on how
    a model is meant to be used that says what the results suggest says the implication early)."""
    found = RESULTS_CLAIM.search(sentence)
    if not found:
        return []
    return [
        f"“{found[0]}” words a claim of the results, but the sentence carries no finding, "
        "conclusion or implication: say only what its own statements give, and leave the claim to "
        "the sentence that carries it"
    ]


def hard_problems(
    sentence: str,
    *,
    allowed: str,
    causes: bool,
    significant: bool,
    inconclusive: bool,
    claim: bool,
) -> list[str]:
    """What a sentence claims beyond the evidence. ``claim``: the sentence carries a finding,
    conclusion or implication; only those take a strength."""
    problems = []
    if claim and ORDER[strength_of(sentence)] > ORDER[allowed]:
        problems.append(
            f"claims with “{strength_of(sentence)}” where the evidence allows at most "
            f"“{VERB_OF[allowed]}”"
        )
    if not causes and claim and CAUSAL.search(sentence):
        problems.append(
            f"causal wording “{CAUSAL.search(sentence)[0]}” in a study that may not claim causes"
        )
    if not significant and SIGNIFICANT.search(sentence):
        problems.append(
            "“significant” implies a statistical test the study did not run; say what the "
            "interval shows"
        )
    if inconclusive and NULL_OVERSTATED.search(sentence):
        problems.append(
            f"“{NULL_OVERSTATED.search(sentence)[0]}” overstates an inconclusive result; "
            "write “no clear difference” with its interval"
        )
    return problems


# ---------- wordiness (safe substitutions) ----------
WORDY: list[tuple[re.Pattern[str], str]] = [
    (re.compile(p, re.I), r)
    for p, r in [
        (r"\bin order to\b", "to"),
        (r"\bdue to the fact that\b", "because"),
        (r"\bin view of the fact that\b", "because"),
        (r"\bin the event that\b", "if"),
        (r"\bat this point in time\b", "now"),
        (r"\bprior to\b", "before"),
        (r"\bsubsequent to\b", "after"),
        (r"\ba majority of\b", "most"),
        (r"\bhas the ability to\b", "can"),
        (r"\bhave the ability to\b", "can"),
        (r"\bin close proximity to\b", "near"),
        (r"\bon a daily basis\b", "daily"),
        (r"\butiliz(e|es)\b", r"use"),
        (r"\butilized\b", "used"),
        (r"\butilizing\b", "using"),
        (r"\butilization\b", "use"),
        (r"\bit should be noted that\s+", ""),
        (r"\bit is (interesting|worth noting|important) to note that\s+", ""),
        (r"\ba plethora of\b", "many"),
        (r"\bin terms of\b", "in"),
    ]
]


def unwordy(sentence: str) -> tuple[str, list[str]]:
    """The sentence with safe wordiness substitutions made, and what was changed. Marks and
    citations are untouched (no rule matches inside them)."""
    changed = []
    out = sentence
    for pattern, repl in WORDY:
        match = pattern.search(out)
        if match:
            changed.append(match[0].strip())
            out = pattern.sub(repl, out)
    if out and out[0].islower() and sentence[:1].isupper():
        out = out[0].upper() + out[1:]
    return out, changed


#: Nouns for where, or over whom, a result could hold: a claim that carries it to other ones
#: carries it past the sample. Settings of many fields alike (education, health, business,
#: public life, the field itself), so no one field's places are favoured.
PLACES = (
    r"institutions?|organi[sz]ations?|sites?|settings?|cent(?:re|er)s?|countries|regions?|"
    r"populations?|contexts?|places?|cohorts?|universit(?:y|ies)|schools?|colleges?|"
    r"hospitals?|clinics?|wards?|firms?|compan(?:y|ies)|stores?|shops?|markets?|banks?|"
    r"cit(?:y|ies)|districts?|provinces?|plants?|factories|farms?"
)
#: Where a record states the setting of its rows: "at one Portuguese polytechnic", "from a
#: regional hospital", "in the city". The setting's head noun is the phrase's last word.
_SETTING = re.compile(r"\b(?:at|in|from)\s+(?:a|an|the|one|a single|each)\s+([^,.;:()\d]+)", re.I)
_SETTING_STOP = re.compile(
    r"\s+(?:in|of|at|from|with|who|which|that|and|or|between|during|for|by|over|since)\b", re.I
)


def setting_nouns(*texts: str | None) -> list[str]:
    """The head nouns of the settings a record states, as patterns that take their plural:
    the places the record's rows come from, which a claim carries past when it speaks of other
    ones. Read from the record, so the nouns of any field count, not only those of ``PLACES``."""
    out: list[str] = []
    for text in texts:
        for m in _SETTING.finditer(text or ""):
            phrase = _SETTING_STOP.split(m[1], maxsplit=1)[0].split()
            head = phrase[-1] if phrase else ""
            if not re.fullmatch(r"[a-z][a-z-]{2,}", head):
                continue
            stem = head[:-1] + "(?:y|ies)" if head.endswith("y") else re.escape(head) + "(?:e?s)?"
            out.append(stem)
    return list(dict.fromkeys(out))


def places(extra: list[str] | tuple[str, ...] = ()) -> str:
    """``PLACES`` with the setting nouns a record states."""
    return "|".join([*extra, PLACES]) if extra else PLACES


#: Nouns for people in general, across fields: a deficit adjective before one labels them.
PEOPLE = (
    r"people|persons|individuals|participants|subjects|respondents|patients|clients|customers|"
    r"users|employees|workers|students|learners|pupils|residents|members|applicants"
)

# ---------- readability ----------
IT_THERE = re.compile(r"^(It is|It was|There (is|are|was|were))\b")
DOUBLE_NEG = re.compile(r"\bnot (un|in|im|non)\w+", re.I)
LONG_SENTENCE = 35
DEFAULT_TERMS = {
    "people studied": ["participants", "subjects", "respondents", "learners"],
    "comparison group": ["control group", "comparison group", "reference group"],
}
PASSIVE = re.compile(r"\b(was|were|is|are|been|being|be)\s+(\w+ly\s+)?\w+(ed|en)\b", re.I)
HEDGES = re.compile(r"\b(may|might|could|suggest\w*|indicat\w*|appear\w*|likely|possibly)\b", re.I)


PROPER = re.compile(
    r"^(Bayesian|Gaussian|Poisson|Markov|Bernoulli|Cox|Fisher|Student|Brier|Pearson|Spearman|"
    r"Kendall|Wilcoxon|Mann|Kaplan|Cohen|Hosmer|Wald|Welch|Bonferroni|Holm|Benjamini|McNemar|"
    r"DeLong|Shapley|Gini|Youden|Matthews)\b"
)


def running(name: str) -> str:
    """A name as it reads inside a sentence: "Gradient boosting on enrolment data" is written
    "gradient boosting on enrolment data"; an acronym or a person's name keeps its capital."""
    first, *rest = name.split(" ")
    # A capital further on marks a proper name of several words ("Capital Bikeshare"), unless a
    # person's name it holds explains it ("Mean Poisson deviance" reads "mean Poisson deviance").
    named = any(w[:1].isupper() and not PROPER.match(w) for w in rest)
    if first[:1].isupper() and first[1:].islower() and not PROPER.match(name) and not named:
        return name[:1].lower() + name[1:]
    return name


def plain(text: str) -> str:
    """Text as a reader counts it: a mark is one word, a citation none."""
    return CITE.sub("", TOKEN.sub("X", text)).strip()


def words(text: str) -> int:
    return len(plain(text).split())


@dataclass
class Readability:
    sentences: int = 0
    mean_words: float = 0.0
    max_words: int = 0
    long: list[str] = field(default_factory=list)
    it_there: list[str] = field(default_factory=list)
    double_negatives: list[str] = field(default_factory=list)
    passive_share: float = 0.0
    hedge_rate: float = 0.0  # hedges per 100 words
    term_variants: dict[str, list[str]] = field(default_factory=dict)

    def as_json(self) -> dict:
        return {
            "sentences": self.sentences,
            "mean_words": round(self.mean_words, 1),
            "max_words": self.max_words,
            "long": self.long,
            "it_there": self.it_there,
            "double_negatives": self.double_negatives,
            "passive_share": round(self.passive_share, 3),
            "hedge_rate": round(self.hedge_rate, 2),
            "term_variants": self.term_variants,
        }


def readability(sentences: list[str], terms: dict[str, list[str]] | None = None) -> Readability:
    texts = [plain(s) for s in sentences if words(s) > 2]
    lens = [len(t.split()) for t in texts]
    total = sum(lens) or 1
    joined = " ".join(texts)
    variants: dict[str, list[str]] = {}
    for concept, names in {**DEFAULT_TERMS, **(terms or {})}.items():
        rest = joined
        found = []
        for name in sorted(names, key=len, reverse=True):
            pattern = re.compile(rf"\b{re.escape(name)}\b", re.I)
            if pattern.search(rest):
                found.append(name)
                rest = pattern.sub(" ", rest)
        if len(found) > 1:
            variants[concept] = found
    return Readability(
        sentences=len(texts),
        mean_words=mean(lens) if lens else 0.0,
        max_words=max(lens, default=0),
        long=[t for t, n in zip(texts, lens, strict=True) if n > LONG_SENTENCE],
        it_there=[t for t in texts if IT_THERE.match(t)],
        double_negatives=[t for t in texts if DOUBLE_NEG.search(t)],
        passive_share=sum(bool(PASSIVE.search(t)) for t in texts) / (len(texts) or 1),
        hedge_rate=100 * len(HEDGES.findall(joined)) / total,
        term_variants=variants,
    )


# ---------- abbreviations ----------
#: An abbreviation to define; initials with full stops ("D.C.", "U.S.") are not one.
ABBREV = re.compile(r"(?<![A-Z]\.)\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*\b(?!\.[A-Z])")
COMMON = {
    "AI",
    "UK",
    "USA",
    "US",
    "EU",
    "UCI",
    "OK",
    "ID",
    "CI",
    "SD",
    "PDF",
    "URL",
    "DOI",
    "GPU",
    "CPU",
    "I",
    "A",
    "II",
    "III",
    "IV",
    "H",
    "R",
}


def undefined_abbreviations(body: list[str], known: dict[str, str]) -> list[str]:
    """Abbreviations of the study (``known``: abbreviation -> its long form) used in the body
    before a sentence introduces them as "long form (ABBR)"."""
    defined: set[str] = set()
    out: list[str] = []
    for sentence in body:
        text = plain(sentence)
        for abbr, long in known.items():
            if re.search(rf"\({re.escape(abbr)}\)", text) and long.lower() in text.lower():
                defined.add(abbr)
        for token in ABBREV.findall(text):
            if token in known and token not in defined and token not in out:
                out.append(token)
    return out


# ---------- title and abstract ----------
TITLE_FILLER = re.compile(
    r"^(a |an |the )?(study|studies|investigation|investigations|observations|analysis) "
    r"(of|on|into)\b|^(a|an|the)\s",
    re.I,
)


#: A title that states its result as a sentence ("X Improves Y"): a verb that claims a finding.
TITLE_CLAIM = re.compile(
    r"\b(?:improve|increase|raise|reduce|outperform|boost|enhance|predict|beat|add|show|reveal|"
    r"demonstrate|cause|prove)s?\b",
    re.I,
)


def title_problems(title: str, abbreviations: set[str]) -> list[str]:
    problems = []
    claim = TITLE_CLAIM.search(title)
    if claim and not title.rstrip().endswith("?"):
        problems.append(
            f"“{claim[0]}” makes the title a sentence that states the result; a title is a label "
            "that names the subject, the outcome and the setting (a question is welcome)"
        )
    n = len(plain(title).split())
    if not 6 <= n <= 20:
        problems.append(f"the title has {n} words; a label of 6-20 words describes a paper")
    if TITLE_FILLER.search(title.strip()):
        problems.append("start the title with its subject, not “A study of” or an article")
    used = sorted(t for t in ABBREV.findall(plain(title)) if t in abbreviations)
    if used:
        problems.append(f"no abbreviations in a title: {', '.join(used)}")
    if TOKEN.search(title):
        problems.append("no values in a title")
    return problems


def abstract_problems(abstract: str) -> list[str]:
    problems = []
    if CITE.search(abstract):
        problems.append("no citations in an abstract")
    if re.search(r"\{\{(?:fig|tab):", abstract):
        problems.append("an abstract names no figure or table")
    if not any(
        not k.startswith(("fig:", "tab:"))
        for k, _ in [(m[1], m[2]) for m in TOKEN.finditer(abstract)]
    ):
        problems.append("an abstract gives the main results with their numbers")
    return problems


def sentence_style_problems(sentence: str) -> list[str]:
    """Style breaks a reviewer would mark: a sentence that opens with a numeral, an exhibit
    named as the subject of filler, a slight of another author."""
    problems = []
    stripped = sentence.lstrip("*_ ")
    if re.match(r"^\d", stripped):
        problems.append("a sentence never opens with a numeral")
    if stripped.startswith("{{") and not stripped.startswith(("{{fig:", "{{tab:")):
        problems.append("a sentence never opens with a value")
    if EXHIBIT_FILLER.search(sentence):
        problems.append("put the finding first and the exhibit in brackets: “X rose (Table 1)”")
    if TYPED_LABEL.search(sentence):
        problems.append(
            "a figure or table mark prints “Table n” or “Figure n” itself: do not type the word "
            "before it"
        )
    if AUTHOR_NOTE.search(sentence):
        problems.append(
            f"“{AUTHOR_NOTE.search(sentence)[0]}”: only code prints what the authors complete; "
            "write what the record states, or leave the sentence out"
        )
    if PEJORATIVE.search(sentence) and CITE.search(sentence):
        problems.append(
            f"“{PEJORATIVE.search(sentence)[0]}” aims at other authors, not their work; say what "
            "the work did not examine (“the analysis did not examine …”)"
        )
    return problems


FUNCTION_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "which",
        "with",
    ]
)
REPEAT_WORDS = 8  # shorter sentences may share their words by chance
REPEAT_OVERLAP = 0.7


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9@]+", text.lower()) if w not in FUNCTION_WORDS}


def _values(text: str) -> set[str]:
    """The record values a sentence reports, each by its id: ``{{A2-peak.ci}}`` reports A2-peak.
    A figure or table mark points at an exhibit and reports no value."""
    return {
        m.split(".", 1)[0]
        for m in re.findall(r"\{\{([^}]+)\}\}", text)
        if not m.startswith(("fig:", "tab:"))
    }


def repeats(sentences: list[tuple[str, str]], fixed: frozenset[str] = frozenset()) -> list[str]:
    """Sentences that say again what an earlier one said: most of their words are the same.
    ``fixed``: the sentences code writes; two of them share their words because code reports
    each result in one form, which no writer can mend, so they are not taken for each other.
    Two sentences that report different values, none in common ("the difference in the peak
    hours was {{A2-peak}}", "… in the other hours was {{A2-other}}"), report two results in one
    form: that is parallel reporting, not one thing said twice."""
    seen: list[tuple[str, set[str], set[str]]] = []
    out = []
    for sid, text in sentences:
        words, values = _content(text), _values(text)
        if len(words) >= REPEAT_WORDS:
            twin = next(
                (
                    other
                    for other, ws, vs in seen
                    if len(ws) >= REPEAT_WORDS
                    and not (sid in fixed and other in fixed)
                    and not (values and vs and not values & vs)
                    and len(words & ws) / len(words | ws) >= REPEAT_OVERLAP
                ),
                None,
            )
            if twin:
                out.append(f"{sid}: repeats {twin}; say it once")
        seen.append((sid, words, values))
    return out


#: Words a title-case heading keeps in lower case.
MINOR = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "with"}


#: Prepositions a title-case heading may keep in lower case under one style and capitalize under
#: another ("from" in Chicago, "From" in APA): a heading is title case either way.
LOWER_IN_TITLES = MINOR | {
    "about",
    "across",
    "after",
    "against",
    "among",
    "before",
    "between",
    "from",
    "into",
    "over",
    "per",
    "than",
    "through",
    "under",
    "versus",
    "via",
    "vs",
    "within",
    "without",
}


def title_cased(text: str) -> bool:
    """A heading in title case ("Predicting Student Dropout from First-Semester Results"): every
    word but the small ones opens with a capital."""
    major = [
        w for w in re.findall(r"[A-Za-z][A-Za-z-]*", text)[1:] if w.lower() not in LOWER_IN_TITLES
    ]
    ends = text.rstrip().endswith(".")
    return len(major) >= 2 and not ends and all(w[0].isupper() for w in major)


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z{\[(\"*])")
#: A full stop that ends an abbreviation, not a sentence: "Martins et al. (2023) reported".
ABBREVIATION_END = re.compile(r"\b(?:al|e\.g|i\.e|vs|cf|approx|etc|Fig|Figs|Tab|No|Eq)\.$", re.I)


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for part in (s.strip() for s in SENTENCE_SPLIT.split(text.strip())):
        if not part:
            continue
        if out and ABBREVIATION_END.search(out[-1]):
            out[-1] = f"{out[-1]} {part}"
        else:
            out.append(part)
    return out


#: The words that mark a possible explanation as one: the Discussion may offer it, marked.
SPECULATION = re.compile(
    r"\b(one possible (?:reason|explanation)(?: for [^.;]{1,80}?)? is|"
    r"a possible explanation(?: for [^.;]{1,80}?)? is|this may reflect|we cannot rule out|"
    r"it is possible that)\b",
    re.I,
)


#: The ending a stem drops, and a doubled last consonant it keeps once ("fitted" -> "fit").
STEM_SUFFIX = re.compile(r"(ions?|ing|ed|es|s)$")
DOUBLED_END = re.compile(r"([b-df-hj-np-tv-z])\1$")


@functools.lru_cache(maxsize=50_000)  # the same words, over a million times a paper
def stem(word: str) -> str:
    """A crude stem, enough to match "fitted" with "fit" and "selection" with "selected". A word
    and its plural share it whatever the word ends on: the plural of a word on "e" or "y" lost
    more than the word did ("scor" of "scores", "score" of "score"), so an abstract that opened on
    "Brier scores" was told four times that it carried no key term (COIL run 52a0fa62)."""
    word = DOUBLED_END.sub(r"\1", STEM_SUFFIX.sub("", word))
    if len(word) > 2 and word.endswith("e"):
        word = word[:-1]
    return f"{word[:-1]}i" if len(word) > 3 and word.endswith("y") else word


def stems(text: str) -> set[str]:
    """The stems of the words of three or more letters of a text."""
    return {stem(w) for w in re.findall(r"[a-z]{3,}", text.lower())}
