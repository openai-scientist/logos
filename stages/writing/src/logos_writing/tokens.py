"""The marks a writer puts in the text, and how code turns them into printed values.

``{{A1}}``         a ledger value, printed by code (``{{A5|pct}}``: a share as a percentage)
``{{fig:fig2}}``   "Figure 2"; ``{{tab:main}}``: "Table 1"
``[@kapoor2023]``  a citation; several: ``[@a; @b]``

A writer never types a result. :func:`typed_number_problems` finds the numbers typed outside
the marks (as numerals or as words) that are neither a year, nor a part of the paper, nor a name
the package gives (a course, a metric), nor the size of a list code knows; each one is a problem
to fix. A count prints with its noun ("34 dropouts"), so it never reads as an id.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field

from logos_writing.evidence import POOLED, Entry, places_for
from logos_writing.studies import HYPOTHESIS

TOKEN = re.compile(r"\{\{\s*([A-Za-z0-9_.:\-]+?)\s*(?:\|\s*([a-z0-9]+)\s*)?\}\}")
#: What a mark that points nowhere becomes once the writer has had its last try: visible, and
#: still a problem until a later step fixes it.
UNRESOLVED_OPEN = "⟦unresolved:"
UNRESOLVED = UNRESOLVED_OPEN + " {}⟧"
CITE = re.compile(r"\[@([^\]\s;]+(?:\s*;\s*@[^\]\s;]+)*)\]")
#: A citation mark a writer typed round brackets about: the mark prints its own, so the typed
#: pair goes ("([@a; @b])" printed "((A, 2020; B, 2021))").
WRAPPED_CITE = re.compile(r"\(\s*(" + CITE.pattern + r")\s*\)")
FORMATS = ("pct", "d1", "d2", "d3", "d4", "int", "signed")
MINUS = "−"
# A numeral not glued to a word: "GB-ES1", "t06" and "H2" are names, not numbers.
NUMERAL = re.compile(r"(?<![A-Za-z0-9_.\-/])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)(?![A-Za-z0-9_])")
# Numerals that name a part of the paper or a year.
NAMED = re.compile(
    r"\b(?:Figure|Fig\.|Table|Section|Eq\.|Equation|Appendix|Supplementary(?: Table| Figure)?)"
    r"\s+S?\d+",
    re.I,
)
NUMBER_WORDS = {
    w: n
    for n, w in enumerate(
        [
            *("two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
            *("eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen"),
            *("eighteen", "nineteen", "twenty"),
        ],
        start=2,
    )
}
WORD_NUMBER = re.compile(r"\b(" + "|".join(NUMBER_WORDS) + r")\b", re.I)
#: Words that name one thing by its number in any study: a count right after one reads as that
#: thing's id. The record adds its own (``id_words``).
ID_WORDS = ("run", "seed", "split", "id", "fold", "model", "version", "group", "cluster", "batch")
#: A word the record's own labels put before a number ("course 171", "site 4").
_NUMBERED = re.compile(r"\b([A-Za-z]{3,})\s+\d")
_NOT_NAMES = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "over",
        "than",
        "that",
        "this",
        "was",
        "were",
        "are",
        "its",
        "of",
        "at",
        "in",
        "on",
        "to",
        "by",
    ]
)


def id_words(ledger: dict[str, Entry]) -> frozenset[str]:
    """The words that name one thing by its number: those of any study, and those the record's
    own labels put before a number, so a field's units (a course, a ward, a store) are read as
    the record names them, never from a list of one field."""
    found = {m.lower() for e in ledger.values() for m in _NUMBERED.findall(e.label)}
    return frozenset(ID_WORDS) | (found - _NOT_NAMES)


#: Nouns a count prints with: typed again right after a count, the reader sees them twice.
COUNT_NOUNS = {
    *("row", "record", "run", "seed", "split", "case", "participant", "observation"),
    *("column", "retrie"),
}
# An estimate, its interval and their ends print on the scale of the tables: a percentage of a
# difference would read as a relative change, and "percentage points" beside a printed share
# changes its unit.
ON_TABLE_SCALE = ("estimate", "interval", "bound")
POINTS = re.compile(r"\bpercentage[- ]points?\b", re.I)


def cite_keys(text: str) -> list[str]:
    keys: list[str] = []
    for match in CITE.finditer(text):
        keys += [k.strip().lstrip("@") for k in match[1].split(";")]
    return keys


def token_keys(text: str) -> list[tuple[str, str | None]]:
    return [(m[1], m[2]) for m in TOKEN.finditer(text)]


def _number(value: float, places: int, signed: bool = False) -> str:
    places = places_for([value], places)
    if round(value, places) == 0:
        value = 0.0  # never "−0.000": a value that rounds to zero has no sign
    text = f"{value:+.{places}f}" if signed else f"{value:.{places}f}"
    return text.replace("-", MINUS)


def head_noun(noun: str) -> str:
    """What a count counts, without where it was counted: "flagged dropouts" of "flagged
    dropouts across the 5 test sets"."""
    return noun.split(POOLED, 1)[0]


def counted(n: int, noun: str) -> str:
    """ "34 dropouts", "1 dropout": a count with its noun."""
    if not noun:
        return f"{n:,}"
    if n == 0:
        return f"no {noun}"  # "no failed runs", never "0 failed runs"
    if n == 1:
        head, _, last = noun.rpartition(" ")
        last = last[:-3] + "y" if last.endswith("ies") else last.removesuffix("s")
        noun = f"{head} {last}".strip()
    return f"{n:,} {noun}"


def render_value(entry: Entry, form: str | None, beside: Entry | None = None) -> str:
    """The printed form of a ledger value: three decimals for estimates and shares, a count with
    its noun and thousands separators, a signed estimate, an interval in brackets. ``beside``:
    the value's own interval, which gives the decimals it needs (I16: "0.001 (95% interval
    [0.00042, 0.00103])" for a difference of 0.00072); ``printed`` finds it."""
    value = entry.value
    if entry.places is not None and form is None and entry.kind in ("estimate", "interval"):
        # at the decimals its analysis and every recheck of it are printed at
        if entry.kind == "interval":
            lo, hi = value  # type: ignore[misc]
            return f"[{_number(lo, entry.places)}, {_number(hi, entry.places)}]"
        return _number(value, entry.places, signed=True)  # type: ignore[arg-type]
    if (
        beside is not None
        and form is None
        and beside.kind == "interval"
        and entry.kind in ("estimate", "number", "share")
        and isinstance(value, int | float)
        and (entry.unit or "").lower() != "count"
    ):
        lo, hi = beside.value  # type: ignore[misc]
        places = places_for([value, lo, hi])
        if places > places_for([value]):
            return _number(value, places, signed=entry.kind == "estimate")
    if entry.kind == "word":
        return str(value)
    if entry.kind == "interval":
        lo, hi = value  # type: ignore[misc]
        if form == "pct":
            # the interval of a share printed as a percentage, on its scale (I16: "98.5% (95%
            # interval [0.977, 0.993])")
            return f"[{lo * 100:.1f}%, {hi * 100:.1f}%]".replace("-", MINUS)
        places = places_for([lo, hi], int(form[1]) if form and form.startswith("d") else 3)
        return f"[{_number(lo, places)}, {_number(hi, places)}]"
    assert isinstance(value, int | float)
    if form == "pct" or (form is None and entry.percent):
        return f"{value * 100:.1f}%".replace("-", MINUS)
    if form == "int":  # a count without its noun, as the end of a range the noun follows
        return f"{round(value):,}"
    if entry.kind == "count":
        return counted(round(value), entry.noun)
    if (entry.unit or "").lower() == "count" and float(value).is_integer():
        # a value the record counts (its unit says so) prints whole whatever format is asked:
        # "67 rows", never "67.000" (C01 v5)
        return f"{round(value):,}"
    if (entry.unit or "").lower() == "p-value" and value < 0.001:
        return "<0.001"
    if form and form.startswith("d"):
        return _number(value, int(form[1]), signed=entry.kind == "estimate")
    if form == "signed":
        return _number(value, 3, signed=True)
    if entry.kind == "number" or (entry.kind == "share" and " or " in entry.unit):
        # A plain number keeps the precision the package gives it, up to three decimals; so does
        # a value the record's unit leaves open ("share or mean": a penalty of 0.01 chosen by a
        # search printed "0.010" beside its grid "0.001, 0.01, 0.1").
        given = len(repr(float(value)).split(".")[1].rstrip("0"))
        return _number(value, min(given, 3))
    return _number(value, 3, signed=entry.kind == "estimate")


#: The two ends of an interval, in the order it prints them.
ENDS = ("lo", "hi")


def printed(ledger: dict[str, Entry], key: str, form: str | None = None) -> str:
    """A ledger value as the paper prints it, at the decimals its own interval needs wherever it
    stands: COIL's text printed one difference as "+0.00060" beside its interval and "+0.001" in
    the table, and its rechecks "+0.001, +0.001 and +0.001". An end of an interval prints as the
    interval prints it ("0.00133", never "0.001" beside "[−0.00011, 0.00133]")."""
    base, _, end = key.rpartition(".")
    whole = ledger.get(f"{base}.ci") if end in ENDS and form is None else None
    if whole is not None and whole.kind == "interval":
        return render_value(whole, None).strip("[]").split(", ")[ENDS.index(end)]
    return render_value(ledger[key], form, ledger.get(f"{key}.ci"))


#: A mark with a brace short on either side ("{{tab:main}", "{A1}}"), or a whole one.
HALF_MARK = re.compile(r"(?<!\{)\{\{?\s*([A-Za-z0-9_.:\-]+)\s*\}?\}(?!\})")
#: A decimal typed as a number, the form a ledger value prints in ("0.094", "-1.25").
DECIMAL = re.compile(r"(?<![\w.{|])-?\d+\.\d+(?![\w.}%])")


def mend_marks(
    text: str, ledger: dict[str, Entry], labels: Iterable[str], planned: Collection[str] = ()
) -> str:
    """The text with what code can mend in its marks mended, so the writer is not sent back for
    it: a mark short of a brace around a key of this paper made whole; a figure or table label
    typed as text put in its mark; a format the value cannot take left out; a decimal typed as a
    number put in the mark of the one ledger value that prints exactly so. Nothing is mended where
    the key or the value is not this paper's, or where two ledger values print alike: those faults
    still go back to the writer. ``planned``: the numbers the plan fixed, which a writer may type:
    the margin of H1 ("lower by at least 0.01") became the mark of a penalty of 0.01, and the
    sentence was refused for printing that result."""
    exhibits = {x for x in labels if x.startswith(("fig:", "tab:"))}
    known = set(ledger) | exhibits

    def whole(m: re.Match[str]) -> str:
        return f"{{{{{m[1]}}}}}" if m[1] in known else m[0]

    text = HALF_MARK.sub(whole, text)
    text = fitting_formats(text, ledger)
    for label in sorted(exhibits, key=len, reverse=True):
        text = re.sub(rf"(?<![\w:\-{{]){re.escape(label)}(?![\w\-}}])", f"{{{{{label}}}}}", text)
    prints: dict[str, list[str]] = {}
    for key, entry in ledger.items():
        if entry.kind != "word":
            prints.setdefault(printed(ledger, key), []).append(key)

    def own(m: re.Match[str]) -> str:
        keys = [] if m[0] in planned else prints.get(m[0], [])
        return f"{{{{{keys[0]}}}}}" if len(keys) == 1 else m[0]

    # A sentence that cites a study may give that study's own figure, which can print like one of
    # this paper's values: its numbers stay for the check to judge.
    if "[@" in text:
        return text
    # Only the text between marks: a mark's own key or format is never touched.
    pieces, last = [], 0
    for m in TOKEN.finditer(text):
        pieces += [DECIMAL.sub(own, text[last : m.start()]), m[0]]
        last = m.end()
    return pct_intervals("".join([*pieces, DECIMAL.sub(own, text[last:])]), ledger)


#: The words that say the scale after a mark: with one of them, the scale is the writer's to mend.
SCALE_AFTER = re.compile(r"\s*(?:%|per\s?cent|percentage|points?\b)", re.I)


def fitting_formats(text: str, ledger: dict[str, Entry]) -> str:
    """The marks without a format their value cannot take ("{{E2-4|pct}}", a rate the record
    holds as a number, sent a Discussion back whole for three such marks: COIL run 8e6e2995).
    One followed by words of its scale stays, for the writer to say otherwise."""

    def plain(m: re.Match[str]) -> str:
        entry = ledger.get(m[1])
        if entry is None or m[2] is None or SCALE_AFTER.match(text, m.end()):
            return m[0]
        no_share = m[2] == "pct" and entry.kind != "share" and not _share_interval(m[1], ledger)
        return f"{{{{{m[1]}}}}}" if entry.kind == "word" or no_share else m[0]

    return TOKEN.sub(plain, text)


def _share_interval(key: str, ledger: dict[str, Entry]) -> bool:
    """Whether the key is the interval of a share (``E6-5.ci`` of the share ``E6-5``)."""
    base = ledger.get(key.removesuffix(".ci")) if key.endswith(".ci") else None
    entry = ledger.get(key)
    return (
        base is not None
        and base.kind == "share"
        and entry is not None
        and (entry.kind == "interval")
    )


def pct_intervals(text: str, ledger: dict[str, Entry]) -> str:
    """The interval of a share printed as a percentage takes the same scale: ``{{X.ci}}`` becomes
    ``{{X.ci|pct}}`` where the text prints ``{{X|pct}}`` (I16: "98.5% (95% interval [0.977,
    0.993])", one value on two scales)."""
    shown = {key for key, form in token_keys(text) if form == "pct"}

    def scaled(m: re.Match[str]) -> str:
        key, form = m[1], m[2]
        if (
            form is None
            and key.endswith(".ci")
            and key[:-3] in shown
            and _share_interval(key, ledger)
        ):
            return f"{{{{{key}|pct}}}}"
        return m[0]

    return TOKEN.sub(scaled, text) if shown else text


def token_problems(
    text: str,
    ledger: dict[str, Entry],
    labels: dict[str, str],
    references: Iterable[str],
) -> list[str]:
    """Marks that point nowhere: an unknown ledger key, figure or table, a format a value cannot
    take, a citation of a source that is not in the verified reference list."""
    problems: list[str] = []
    refs = set(references)
    alone = {
        m[1] for m in TOKEN.finditer(text) if m[2] == "int" and counted_things(text[m.end() :])
    }
    for key, form in token_keys(text):
        if key.startswith(("fig:", "tab:")):
            if key not in labels:
                problems.append(f"{{{{{key}}}}} names no figure or table of this paper")
            continue
        entry = ledger.get(key)
        if entry is None:
            problems.append(f"{{{{{key}}}}} is not a ledger key")
        elif form is not None and form not in FORMATS:
            problems.append(f"{{{{{key}|{form}}}}} uses an unknown format; use one of {FORMATS}")
        elif form is not None and entry.kind == "word":
            problems.append(f"{{{{{key}|{form}}}}}: a verdict takes no format")
        elif form == "pct" and _share_interval(key, ledger):
            pass
        elif form == "pct" and entry.kind in ON_TABLE_SCALE:
            problems.append(
                f"{{{{{key}|pct}}}}: an estimate, its interval and their ends print as in the "
                f"tables; write {{{{{key}}}}} without |pct"
            )
        elif form == "pct" and entry.kind != "share":
            problems.append(
                f"{{{{{key}|pct}}}}: only a share prints as a percentage; write {{{{{key}}}}}"
            )
        elif form == "int" and entry.kind == "count" and key in alone:
            # The number alone, as ``noun_after_count_problems`` advises: refused here, the
            # writer went from the one rule to the other and back (COIL run c8ae194c, abstract).
            pass
        elif form is not None and entry.kind == "count":
            problems.append(
                f"{{{{{key}|{form}}}}}: a count prints with its noun; write {{{{{key}}}}}"
            )
        elif entry.kind == "word" and re.search(
            rf"\b{re.escape(str(entry.value))}\b", TOKEN.sub(" ", text), re.I
        ):
            problems.append(
                f"{{{{{key}}}}} prints “{entry.value}”; do not type the verdict word again: let "
                f"the mark say it where the word stands (“was {{{{{key}}}}}”, never “was "
                f"{entry.value} … ({{{{{key}}}}})”)"
            )
    # What is left of a double brace once every whole mark is gone is a broken mark; single
    # braces belong to inline math.
    left = TOKEN.sub(" ", text)
    if "{{" in left or "}}" in left:
        broken = re.search(r"\S*(\{\{|\}\})\S*", left)
        problems.append(
            f"a broken mark (“{broken[0] if broken else ''}”): write each mark as {{{{key}}}}"
        )
    # A label of one of this paper's figures or tables typed outside a mark prints as it stands
    # ("(tab:main)"): an exhibit is pointed at by its mark.
    problems += [
        f"“{label}” is typed as text and would print as it stands: point at it by its mark "
        f"{{{{{label}}}}}"
        for label in sorted(labels)
        if re.search(rf"(?<![\w:\-]){re.escape(label)}(?![\w\-])", left)
    ]
    problems += exhibit_place_problems(text)
    problems += count_problems(text, ledger)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        problems += verdict_problems(sentence, ledger)
    if POINTS.search(strip_marks(text)):
        problems.append("“percentage points”: values print on the scale of the tables; drop it")
    unknown = sorted({k for k in cite_keys(text) if k not in refs})
    if unknown:
        problems.append("cites sources outside the verified reference list: " + ", ".join(unknown))
    return problems


#: Words after which a mark stands for a value: a figure or table there reads as one.
AS_VALUE = re.compile(
    r"\b(was|were|is|are|be|been|than|reached|gave|equals?|equall?ed|totall?ed)\s*$", re.I
)


def exhibit_place_problems(text: str) -> list[str]:
    """A figure or table is pointed at, never put where a value goes ("recall was Figure 1")."""
    out = []
    for m in TOKEN.finditer(text):
        before = AS_VALUE.search(text[: m.start()])
        if m[1].startswith(("fig:", "tab:")) and before:
            out.append(
                f"{{{{{m[1]}}}}} stands where a value goes (after “{before[1]}”); print the value "
                "with its key and point at the exhibit in parentheses, or drop the pointer"
            )
    return out


def strip_marks(text: str) -> str:
    return CITE.sub(" ", TOKEN.sub(" ", text))


def numerals_of(texts: Iterable[str]) -> set[str]:
    """Every numeral in these texts, without thousands separators: what may be typed as is."""
    found: set[str] = set()
    for text in texts:
        for match in NUMERAL.finditer(text):
            found.add(match[1].replace(",", "") + (match[2] or ""))
    return found


def count_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A count read as an id ("course {{A4-171.n}}"), and a count whose noun is typed again
    after it ("{{A4-171.n}} dropouts" prints "34 dropouts dropouts")."""
    out = []
    named: frozenset[str] | None = None
    counted: frozenset[str] | None = None
    for m in TOKEN.finditer(text):
        entry = ledger.get(m[1])
        if entry is None or entry.kind != "count":
            continue
        before = re.search(r"([A-Za-z]+)\s*$", text[: m.start()])
        if before and named is None:
            named = id_words(ledger)
        if before and before[1].lower() in (named or ()):
            out.append(
                f"{{{{{m[1]}}}}} prints a count ({render_value(entry, None)}), not the "
                f"{before[1].lower()} id; type the {before[1].lower()}'s own name as the package "
                "gives it"
            )
        nouns = {w.lower().rstrip("s") for w in head_noun(entry.noun).split(" ") if len(w) > 3}
        nouns |= COUNT_NOUNS
        rest = TOKEN.sub(" # ", text[m.end() :])
        following = re.match(r"[^.;:,()#]*", rest)[0]
        typed = re.findall(r"[A-Za-z]+", following)
        repeated = [w for w in typed[:3] if w.lower().rstrip("s") in nouns]
        # A noun of several words says more than what is counted ("runs per condition",
        # "inconclusive tests"): one of its words again in the same clause says it twice
        # ("5 runs per condition were evaluated per condition").
        if len(head_noun(entry.noun).split()) > 1:
            own = nouns - COUNT_NOUNS
            repeated += [w for w in typed[3:] if w.lower().rstrip("s") in own]
        if entry.noun and repeated:
            out.append(
                f"{{{{{m[1]}}}}} already prints its noun (“{render_value(entry, None)}”); do not "
                f"name what it counts again after it (“{repeated[0]}”)"
            )
            continue
        # The word right after a count is another thing the record counts ("3,630 records
        # students"): two nouns in a row, where the mark has said what is counted.
        after = re.match(r"\s*([A-Za-z]+)", rest)
        if entry.noun and after:
            if counted is None:
                counted = counted_nouns(ledger)
            word = after[1].lower().rstrip("s")
            if word in counted and word not in nouns:
                out.append(
                    f"{{{{{m[1]}}}}} prints “{render_value(entry, None)}”, and “{after[1]}” right "
                    "after it names what is counted a second time, in another word: let the "
                    "mark say what is counted, and say the rest after a preposition "
                    f"(“{render_value(entry, None)} of …”, “… for …”)"
                )
    return out


def recount_problems(text: str, ledger: dict[str, Entry], lists: dict[str, set[int]]) -> list[str]:
    """A count followed by another noun of the record that the package's own texts use for a
    list of the same size ("{{signals.confirmatory_tests}} planned comparisons" prints "3
    confirmatory tests planned comparisons", where the package says "three planned comparisons"):
    the same things counted twice, in two names. ``lists``: the noun of each list the package
    states, with its sizes (``TypedNumbers.lists``)."""
    out = []
    counted: frozenset[str] | None = None
    for m in TOKEN.finditer(text):
        entry = ledger.get(m[1])
        if entry is None or entry.kind != "count" or not entry.noun:
            continue
        value = _value_of(str(entry.value))
        rest = TOKEN.sub(" # ", text[m.end() :])
        words = re.findall(r"[A-Za-z]+", re.match(r"[^.;:,()#]*", rest)[0])[:2]
        if value is None or not words:
            continue
        if counted is None:
            counted = counted_nouns(ledger)
        own = {w.lower().rstrip("s") for w in head_noun(entry.noun).split()}
        again = [
            w
            for w in words
            if w.lower().rstrip("s") in counted - own and value in lists.get(w.lower(), ())
        ]
        if again:
            out.append(
                f"{{{{{m[1]}}}}} prints “{render_value(entry, None)}”, and “{' '.join(words)}” "
                f"after it counts the same {value} things again in other words: let the mark say "
                "what is counted"
            )
    return out


def counted_nouns(ledger: dict[str, Entry]) -> frozenset[str]:
    """What the record's counts count, each as one word without its plural ending: the noun
    itself, the last word of what a count prints ("dropouts" of "flagged dropouts")."""
    return frozenset(
        head_noun(e.noun).split(" ")[-1].lower().rstrip("s")
        for e in ledger.values()
        if e.kind == "count" and e.noun and len(head_noun(e.noun).split(" ")[-1]) > 3
    )


def verdict_word(verdict: object) -> str:
    """The word a verdict prints where it is said of its hypothesis: two things are equivalent,
    the hypothesis that says so is supported. What compares the verdicts of hypotheses compares
    these words, not what the record holds."""
    return "supported" if str(verdict) == "equivalent" else str(verdict)


def verdict_marks(text: str, ledger: dict[str, Entry]) -> list[tuple[str, str]]:
    """The verdict marks of a text, each with the word it prints there: said of the hypothesis
    by its id ("H2 was {{H2.verdict}}"), or of the things it compares ("the two models were
    {{H2.verdict}}")."""
    of_hypothesis = {m.start(2) for m in HYPOTHESES_WERE.finditer(text)}
    out = []
    for m in TOKEN.finditer(text):
        entry = ledger.get(m[1])
        if entry is not None and entry.kind == "word" and m[1].endswith(".verdict"):
            word = str(entry.value)
            out.append((m[1], verdict_word(word) if m.start(1) in of_hypothesis else word))
    return out


def _numbered(hypothesis: str) -> tuple[int, str]:
    """A hypothesis id in the order of its number: H2 before H10."""
    digits = re.sub(r"\D", "", hypothesis)
    return int(digits or 0), hypothesis


def verdict_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """Several verdict marks that print the same word in one sentence: name the hypotheses
    together once ("H3, H5 and H6 were {{H3.verdict}}"), never "deferred, deferred and
    deferred". Held for the words as printed: "H1 was supported, and H2 and H3 were supported"
    stood in four sections, one verdict kept as "supported" and one as "equivalent" (COIL run
    c8ae194c)."""
    by_word: dict[str, list[str]] = {}
    for key, word in verdict_marks(text, ledger):
        by_word.setdefault(word, []).append(key.removesuffix(".verdict"))
    out = []
    for word, ids in by_word.items():
        if len(dict.fromkeys(ids)) < 2:
            continue
        # Every hypothesis the sentence names under those marks, as the one sentence names them.
        named = list(
            dict.fromkeys(
                h
                for m in HYPOTHESES_WERE.finditer(text)
                if m[2].removesuffix(".verdict") in ids
                for h in re.findall(rf"\b{HYPOTHESIS}\b", m[1])
            )
        )
        ids = list(dict.fromkeys([*named, *ids]))
        # Said of the hypotheses, as the sentence asked for says it, another mark of the text may
        # print that word too: "H2 and H3 were …" was written as told, then refused for H1 (COIL
        # run 8e6e2995, three sections).
        alike = {
            key.removesuffix(".verdict")
            for key, _ in verdict_marks(text, ledger)
            if verdict_word(ledger[key].value) == verdict_word(word)
        }
        if alike - set(ids):
            ids, word = sorted({*ids, *alike}, key=_numbered), verdict_word(word)
        out.append(
            f"{', '.join(ids)} are all {word}: name them together once, as in "
            f"“{', '.join(ids[:-1])} and {ids[-1]} were {{{{{ids[0]}.verdict}}}}”, or, where the "
            "reader has not met these labels, by what they compare, with one mark for all"
        )
    return out


def scale_problems(
    texts: Iterable[tuple[str, str]], by_code: Mapping[str, bool] | None = None
) -> list[str]:
    """A value printed on two scales in one paper (a percentage in one place, a fraction in
    another) reads as two values. ``by_code``: the values code's own sentences print, and
    whether as a percentage. The place named is then the one that prints it otherwise: code's
    sentence is no writer's to change, and naming it sent its paragraph back four times for
    nothing (COIL run fef1934e)."""
    by_code = by_code or {}
    places: dict[str, dict[bool, str]] = {}
    for loc, text in texts:
        for key, form in token_keys(text):
            if key.startswith(("fig:", "tab:")):
                continue
            places.setdefault(key, {}).setdefault(form == "pct", loc)
    out = []
    for k, at in places.items():
        if len(at) < 2:
            continue
        kept = by_code.get(k)
        where = next(iter(at.values())) if kept is None else at[not kept]
        way = "" if kept is None else f", as {'a percentage' if kept else 'a fraction'}"
        out.append(
            f"{where}: {{{{{k}}}}} prints both as a percentage and as a fraction in the paper; "
            f"print it one way everywhere{way}"
        )
    return out


def pointer_problems(text: str, shown: dict[str, set[str]]) -> list[str]:
    """A sentence that prints values and points at a table or figure must print a value that
    table or figure shows: a pointer next to values it does not show sends the reader to the
    wrong place. A pointer with no value of its own ("Table 2 lists the comparisons") is fine."""
    keys = [k for k, _ in token_keys(text)]
    values = {k for k in keys if not k.startswith(("fig:", "tab:"))}
    out = [
        f"{{{{{k}}}}} is named, but it shows none of the values the sentence prints; "
        + held_where(values, shown)
        for k in dict.fromkeys(keys)
        if values and k in shown and shown[k] and not values & shown[k]
    ]
    # A pointer closes the clause it ends: the values of that clause (since the last semicolon)
    # are what it sends the reader to, not those of an earlier clause the table happens to show
    # ("… changed recall by +0.002 (95% interval …); among 721, 22.6% had … (Table 2)", v142).
    # A supplementary table is named by its number in words ("Supplementary Table S2").
    pointers = [(m.start(), m[1], f"{{{{{m[1]}}}}}") for m in TOKEN.finditer(text)]
    pointers += [(m.start(), m[0], m[0]) for m in SUPPLEMENTARY_POINTER.finditer(text)]
    for at, k, named in sorted(pointers):
        if not (k.startswith(("fig:", "tab:")) or k in shown) or not shown.get(k):
            continue
        if any(named in o for o in out):
            continue
        clause = text[:at].rsplit(";", 1)[-1]
        said = {x for x, _ in token_keys(clause) if not x.startswith(("fig:", "tab:"))}
        if said and not said & shown[k]:
            out.append(
                f"{named} closes a clause whose values it does not show "
                f"({', '.join(sorted(said))}); " + held_where(said, shown)
            )
    return out


def held_where(values: set[str], shown: dict[str, set[str]]) -> str:
    """Where the reader finds ``values``: the exhibit that shows them all, named as the text
    names it, or no pointer."""
    holds = sorted(t for t, keys in shown.items() if values <= keys)
    if not holds:
        return "point at the exhibit that shows them, or drop the pointer"
    where = f"{{{{{holds[0]}}}}}" if holds[0].startswith(("fig:", "tab:")) else holds[0]
    return f"they are shown in {where}: point there"


#: A supplementary table named in words, as the paper names it.
SUPPLEMENTARY_POINTER = re.compile(r"Supplementary Table S\d+")


#: How many of a table's values one sentence prints when it points at that table: the one or
#: two its claim needs; the reader reads the rest in the table.
TABLE_VALUES = 2


def table_count_problems(text: str, shown: dict[str, set[str]]) -> list[str]:
    """A sentence that points at a table prints at most two of the values the table shows (an
    estimate and its interval, or two estimates): listing the table in the text makes the
    reader read it twice. A verdict is a word, not a value."""
    keys = [k for k, _ in token_keys(text)]
    values = [
        k
        for k in dict.fromkeys(keys)
        if not k.startswith(("fig:", "tab:")) and not k.endswith(".verdict")
    ]
    out = []
    for table in dict.fromkeys(k for k in keys if k.startswith("tab:")):
        held = [k for k in values if k in shown.get(table, set())]
        if len(held) > TABLE_VALUES:
            out.append(
                f"prints {len(held)} values that {{{{{table}}}}} shows; print the one or two the "
                "claim needs and leave the rest to the table"
            )
    return out


def carried_pointer_problems(
    text: str, carried: Iterable[Iterable[str]], shown: dict[str, set[str]]
) -> list[str]:
    """The same for a pointer whose clause prints no value while the sentence carries
    statements: it points at an exhibit for what those statements rest on, so the exhibit must
    show one of their values ("the reruns are reported (Table 2)" when Table 2 holds none of the
    reruns' values). A clause that prints values is held by ``pointer_problems``; the clause is
    the pointer's own, back to the last semicolon (v142pf3: "GB-ES1 had higher recall … than
    GB-E (Supplementary Table S2); H1 was {{H1.verdict}}" passed, the verdict being a value).
    ``carried``: the keys of each statement the sentence carries."""
    rests = {
        base
        for ks in carried
        for k in ks
        if not k.startswith(("fig:", "tab:"))
        for base in (k, k.removesuffix(".ci"), k.split(".")[0])
    }
    if not rests:
        return []
    # A supplementary table is named in words; v143 sent the H2 and H4 results, which Table 2
    # shows, to "Supplementary Table S2" (results by group).
    pointers = [(m.start(), m[1], f"{{{{{m[1]}}}}}") for m in TOKEN.finditer(text)]
    pointers += [(m.start(), m[0], m[0]) for m in SUPPLEMENTARY_POINTER.finditer(text)]
    known = {k for k in rests if any(k in v for v in shown.values())}
    out: list[str] = []
    for at, k, named in sorted(pointers):
        if k not in shown or not shown[k] or rests & shown[k]:
            continue
        # The pointer's clause, from the semicolon before it to the one after it: a pointer may
        # stand before the values it shows ("gives {{fig:fig3}} {{A4-171.n}}").
        clause = text[:at].rsplit(";", 1)[-1] + text[at:].split(";", 1)[0]
        # A verdict is not a value an exhibit shows: a clause that prints only verdicts points
        # for what the verdicts rest on (v144: "H1 was {{H1.verdict}} (Supplementary Table S1)",
        # the table of the runs, where the comparison H1 rests on is in Table 2).
        if any(
            not x.startswith(("fig:", "tab:")) and not x.endswith(".verdict")
            for x, _ in token_keys(clause)
        ):
            continue  # it prints values: the rule above holds it
        problem = (
            f"{named} is named, but it shows none of the values of what the sentence says; "
            + held_where(known, shown)
        )
        if problem not in out:
            out.append(problem)
    return out


#: Words a share's denominator follows when it is written as what the share is taken over.
OVER = re.compile(r"\b(of|among|out of|across|over)\s+(the\s+)?$", re.I)
#: A verb right after a share's denominator makes the denominator the things with the property.
HAS_PROPERTY = re.compile(
    r"^\s*(had|has|have|lacked|lack|sat|were|was|did|showed|scored|received|missed)\b", re.I
)


#: A share printed in brackets right after the count it is taken over: "Of {{A5.n}} ({{A5|pct}}),
#: students had …" reads as the count being that share of something else (v143 results-6).
SHARE_AFTER_OWN_N = re.compile(r"\{\{([^{}|]+)\.n\}\}\s*\(\s*\{\{\1(?:\|[a-z]+)?\}\}\s*\)")


def share_after_count_problems(text: str) -> list[str]:
    """A share set in brackets after its own denominator: the reader takes the count for the
    part and the share for its size in some other whole. The share says how many of the count
    have the property."""
    return [
        f"{{{{{m[1]}}}}} is set in brackets after {{{{{m[1]}.n}}}}, the count it is taken over: "
        f"say what share of them has the property (“{{{{{m[1]}|pct}}}} of {{{{{m[1]}.n}}}} had …”)"
        for m in SHARE_AFTER_OWN_N.finditer(text)
    ]


def denominator_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """The n of a share printed as the things that have the property ("720 flagged dropouts had
    no evaluation") instead of as what the share is taken over ("22.4% of 720 flagged
    dropouts")."""
    out = []
    for m in TOKEN.finditer(text):
        key = m[1]
        base = key.removesuffix(".n")
        if key == base or ledger.get(base) is None or ledger[base].kind != "share":
            continue
        if HAS_PROPERTY.match(text[m.end() :]) and not OVER.search(text[: m.start()]):
            out.append(
                f"{{{{{key}}}}} is how many {{{{{base}}}}} is taken over, not how many have the "
                f"property: write it after “of” or “among” (“{{{{{base}|pct}}}} of {{{{{key}}}}}”)"
            )
    return out


#: Typed words that say what a share is taken over, after it ("of flagged students") or before it
#: in its clause ("among flagged students, the share … was"): up to four words.
TYPED_OVER_AFTER = re.compile(r"^\s+(?:of|among)\s+((?:[A-Za-z-]+\s+){0,3}[A-Za-z-]+)")
TYPED_OVER_BEFORE = re.compile(r"\bamong\s+((?:[A-Za-z-]+\s+){0,3}[A-Za-z-]+)", re.I)


def taken_over_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A share whose record says what it is taken over (its unit, "share of flagged dropout
    cases", with a count of them) is said of that, not of another thing typed beside it: a share
    of cases said of students reads as a share of students (an outside review of v142: cases
    and students told apart). Typed words that name no plural thing are left alone."""
    out = []
    for m in TOKEN.finditer(text):
        key = m[1]
        entry = ledger.get(key)
        if entry is None or entry.kind != "share" or f"{key}.n" not in ledger:
            continue
        unit = (entry.unit or "").lower()
        if not unit.startswith("share of "):
            continue
        own = unit.split()[-1].rstrip("s")
        start = max(text.rfind(";", 0, m.start()), text.rfind(". ", 0, m.start()))
        before = text[start + 1 : m.start()]
        end = min(
            [i for i in (text.find(";", m.end()), text.find(". ", m.end())) if i >= 0]
            or [len(text)]
        )
        phrases = []
        if (after := TYPED_OVER_AFTER.match(text[m.end() : end])) is not None:
            phrases.append(after[1])
        if "{{" not in before and (among := TYPED_OVER_BEFORE.search(before)) is not None:
            phrases.append(among[1])
        for phrase in phrases:
            words = [w.lower() for w in phrase.split()]
            plural = [w for w in words if w.endswith("s") and len(w) > 3]
            if plural and own not in {w.rstrip("s") for w in words}:
                out.append(
                    f"{{{{{key}}}}} is a {unit}; “{phrase}” names another thing it is not taken "
                    f"over: say it of the {unit.removeprefix('share of ')}, or print what it is "
                    f"taken over by its mark ({{{{{key}.n}}}})"
                )
    return out


#: What a share is taken over, right after it: "of" or "among" and its n's mark.
TAKEN_OVER = re.compile(
    r"^\s+(?:of|among|out of)\s+(?:the\s+)?\{\{\s*([A-Za-z0-9_.:\-]+?)\.n\s*\}\}"
)


def share_form_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A share printed as a fraction right before what it is taken over reads as a count:
    "0.224 of 720 flagged dropouts" seems to say 0.224 dropouts. Before its n it prints as a
    percentage ("22.4% of 720 flagged dropouts")."""
    out = []
    for m in TOKEN.finditer(text):
        key, form = m[1], m[2]
        entry = ledger.get(key)
        if entry is None or entry.kind != "share" or form == "pct":
            continue
        over = TAKEN_OVER.match(text[m.end() :])
        if over and over[1] == key:
            out.append(
                f"{{{{{key}}}}} prints a fraction right before what it is taken over, which reads "
                f"as a count; write {{{{{key}|pct}}}} of {{{{{key}.n}}}}, or, where the tables "
                f"print it as a fraction, “among {{{{{key}.n}}}}, the share … was {{{{{key}}}}}”"
            )
    return out


#: What a value printed before it is "of": a noun, as the whole document's check reads it.
OF_NOUN = re.compile(r"^\s+of\s+(?:the\s+|all\s+)?[a-z]+")


def fraction_of_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A value printed as a fraction of one right before "of" and a noun reads as a share of that
    noun, as the document's last check finds it ("0.006 of room", v142pf9 Limitations): a
    difference is said as how far one value is from another ("fell 0.006 below the ceiling"),
    and a share before what it is taken over prints as a percentage (``share_form_problems``)."""
    out = []
    for m in TOKEN.finditer(text):
        key, form = m[1], m[2]
        entry = ledger.get(key)
        if entry is None or entry.kind in ("count", "word", "interval") or form in ("pct", "int"):
            continue
        rest = text[m.end() :]
        if TAKEN_OVER.match(rest) or not OF_NOUN.match(rest):
            continue
        # "within 0.006 of the highest value" says how far: a distance, not a share.
        if re.search(r"\bwithin\s*$", text[: m.start()]):
            continue
        if re.fullmatch(r"[+−-]?0\.\d{2,3}", render_value(entry, form)):
            of = OF_NOUN.match(rest)[0].strip()
            out.append(
                f"{{{{{key}}}}} prints a fraction of one right before “{of}”, which reads as a "
                "share of it: say how far one value is from the other (“fell "
                f"{{{{{key}}}}} below …”), or print a share as {{{{{key}|pct}}}}"
            )
    return out


VALUE_KINDS = ("estimate", "interval", "bound", "share", "number")
MAX_VALUES = 4  # readers keep a few numbers straight in a sentence; more belong in a table


def values_of(keys: Iterable[str], ledger: dict[str, Entry]) -> set[str]:
    """The values a reader counts among ``keys``: an estimate and its interval are one."""
    return {
        re.sub(r"\.(ci|lo|hi)$", "", key)
        for key in keys
        if key in ledger and ledger[key].kind in VALUE_KINDS
    }


def value_list_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A sentence that lists more values than a reader can keep straight: a table holds them,
    and the sentence prints only the ones its claim needs. An estimate and its interval count
    once."""
    values = values_of((key for key, _ in token_keys(text)), ledger)
    if len(values) <= MAX_VALUES:
        return []
    return [
        f"prints {len(values)} values; a sentence prints at most {MAX_VALUES} (an estimate and "
        "its interval count once): the tables show the rest, so print only the values the claim "
        "needs and point at the table"
    ]


def counted_things(after: str) -> tuple[str, ...]:
    """The words right after a count's mark that name what it counts ("sealed customers"): one or
    two, none a function word, the last a plural. Empty when they name nothing."""
    from logos_writing.style import FUNCTION_WORDS

    m = re.match(r"\s+(?:([a-z][a-z-]*)\s+)?([a-z][a-z-]*s)\b", after)
    words = tuple(w for w in m.groups() if w) if m else ()
    return () if {*words} & FUNCTION_WORDS or words[:1] and words[0].startswith("wh") else words


def noun_after_count_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A count prints its noun, so a second noun phrase right after it reads as one run-on noun
    ("{{signals.inconclusive_tests}} confirmatory intervals included zero" printed "2
    inconclusive tests confirmatory intervals …", v142pf5 Limitations): the writer took the mark
    for a bare number. Read as two words after the mark, neither a function word, the second a
    plural."""
    out = []
    for m in TOKEN.finditer(text):
        entry = ledger.get(m[1])
        if entry is None or entry.kind != "count" or not entry.noun or m[2]:
            continue
        # A relative word opens a clause about the counted things ("… whose intervals …").
        after = counted_things(text[m.end() :])
        if len(after) == 2:
            named = " ".join(after)
            out.append(
                f"{{{{{m[1]}}}}} prints “{counted(round(entry.value), entry.noun)}” itself, so "
                f"“{named}” after it makes one run-on noun: say what the "
                f"{entry.noun} have (“{{{{{m[1]}}}}}, whose {named} …”), or print "
                f"the number alone (“{{{{{m[1]}|int}}}} {named}”)"
            )
    return out


def noun_repeat_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A count prints its own noun, so the same noun written beside it says it twice ("Of the
    flagged dropouts, 22.4% of 720 flagged dropouts had …"). Only nouns of two or more words:
    one word ("dropouts") recurs in a sentence for good reasons. Each sentence is read on its
    own: a sentence before may name what the next one counts."""
    out = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        out += _noun_repeat_problems(sentence, ledger)
    return list(dict.fromkeys(out))


def _noun_repeat_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    words = TOKEN.sub(" ", text)
    out = []
    for key, _ in token_keys(text):
        entry = ledger.get(key)
        noun = head_noun(entry.noun) if entry is not None else ""
        if entry is None or entry.kind != "count" or len(noun.split()) < 2:
            continue
        if re.search(rf"\b{re.escape(noun)}\b", words, re.I):
            base = key.removesuffix(".n")
            # The n of a share says what the share is of: the mark after "of" names it once.
            way = f": write “{{{{{base}}}}} of {{{{{key}}}}} …”" if base != key else ""
            out.append(
                f"{{{{{key}}}}} prints “{noun}” itself; do not write the words again in the "
                f"same sentence{way}"
            )
    return out


@dataclass
class TypedNumbers:
    """What a writer may type as a number. ``names``: phrases the package gives as names (a
    course, a metric, a treatment, an interval level); ``lists``: the size of each list code
    knows, by the noun that counts it ("splits": {5})."""

    names: list[str] = field(default_factory=list)
    lists: dict[str, set[int]] = field(default_factory=dict)
    #: Numerals that set what a metric measures ("20%" in "recall at 20% flagged").
    parameters: set[str] = field(default_factory=set)


def _value_of(numeral: str) -> int | None:
    word = NUMBER_WORDS.get(numeral.lower())
    if word is not None:
        return word
    plain = numeral.replace(",", "")
    return int(plain) if plain.isdigit() else None


#: A word of a sentence: "train/test" and "80/20" are one word each.
WORD = re.compile(r"[A-Za-z0-9/-]+")
#: How far after a count the noun it counts may stand ("five stratified 80/20 train/test splits").
COUNT_WINDOW = 4
#: Words that never name what a count counts.
FILLER = frozenset(
    (
        *("a", "an", "and", "as", "at", "by", "each", "for", "from", "in", "into", "is", "its"),
        *("of", "on", "or", "over", "per", "than", "the", "their", "to", "up", "with", "within"),
    )
)


def _counts_a_list(rest: str, value: int, lists: dict[str, set[int]]) -> bool:
    """True when one of the next words is a noun of a list of exactly ``value`` things
    ("five splits", "three planned hypotheses", "five stratified 80/20 train/test splits")."""
    return any(value in lists.get(w.lower(), ()) for w in WORD.findall(rest)[:COUNT_WINDOW])


def stated_counts(text: str) -> list[tuple[str, int]]:
    """The counts a text of the package states, each with the words after it, up to the next
    punctuation, that may name what it counts ("Three planned comparisons, each …": planned and
    comparisons, three). A writer may give the same count with the same noun."""
    found = [(m.end(), _value_of(m[1])) for m in NUMERAL.finditer(text) if not m[2] and not m[3]]
    found += [(m.end(), NUMBER_WORDS[m[1].lower()]) for m in WORD_NUMBER.finditer(text)]
    return [
        (w.lower(), n)
        for end, n in found
        if n is not None
        for w in WORD.findall(re.split(r"[.,;:()]", text[end:], maxsplit=1)[0])[:COUNT_WINDOW]
        if w.lower() not in FILLER and re.search(r"[A-Za-z]", w)
    ]


def typed_number_problems(
    text: str, ledger: dict[str, Entry], allowed: TypedNumbers, given: Iterable[str] = ()
) -> list[str]:
    """Numbers typed outside the marks (numerals and number words from two up) that are not a
    year, not the number of a figure, table or section, not inside a name the package gives,
    not printed by a mark in the same sentence, and not the size of a list code knows. "One" is
    not counted: it is a pronoun as often as a number. ``given``: the figures a source's own
    sentence gives, which a comparison with that source may state as the source does."""
    by_marks = {
        n
        for k, form in token_keys(text)
        if k in ledger
        for n in numerals_of([printed(ledger, k, form)])
    } | set(given)
    # A source that writes "all 4 algorithms" is stated by "all four algorithms".
    counts = {v for n in given if (v := _value_of(n)) is not None}
    bare = NAMED.sub(" ", strip_marks(text))
    # Plain-ASCII text can hold a plain-ASCII name only if its lowercase form holds the name's:
    # the regex runs only for the few names a sentence may use.
    ascii_text = bare.isascii()
    lower = bare.lower()
    for name in sorted(allowed.names, key=len, reverse=True):
        if ascii_text and name.isascii() and name.lower() not in lower:
            continue
        bare = re.sub(re.escape(name), " ", bare, flags=re.I)
        lower = bare.lower()
    out: list[str] = []
    found = [
        (m.start(), m.end(), m[0], m[1].replace(",", "") + (m[2] or ""))
        for m in NUMERAL.finditer(bare)
    ]
    found += [(m.start(), m.end(), m[0], m[1]) for m in WORD_NUMBER.finditer(bare)]
    for _, end, shown, number in sorted(found):
        if number in by_marks or shown in allowed.parameters:
            continue
        value = _value_of(number)
        if value is not None and value in counts and "%" not in shown:
            continue
        if value is not None and "." not in number and "%" not in shown:
            if 1900 <= value <= 2100 and shown.isdigit():
                continue
            if _counts_a_list(bare[end:], value, allowed.lists):
                continue
        out.append(shown)
    return list(dict.fromkeys(out))


def twin_word_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """Two marks joined by "and" that print the same words, with no number among them, read as
    one word said twice ("the claims remain inconclusive and inconclusive"): the words are said
    once for both."""
    out = []
    marks = list(TOKEN.finditer(text))
    for a, b in zip(marks, marks[1:], strict=False):
        if text[a.end() : b.start()].strip(" ,") != "and":
            continue
        first, second = ledger.get(a[1]), ledger.get(b[1])
        if first is None or second is None:
            continue
        said = render_value(first, a[2])
        if said == render_value(second, b[2]) and not any(c.isdigit() for c in said):
            out.append(
                f"{a[0]} and {b[0]} print the same words, which reads “{said} and {said}”: say "
                "them once for both, with one of the marks"
            )
    return out


def render(
    text: str,
    ledger: dict[str, Entry],
    labels: dict[str, str],
    cite: Callable[[list[str]], str],
) -> str:
    """The text with every mark replaced: values, figure and table names, citations."""

    def value(match: re.Match[str]) -> str:
        key, form = match[1], match[2]
        if key in labels:
            return labels[key]
        return printed(ledger, key, form)

    def citation(match: re.Match[str]) -> str:
        return cite([k.strip().lstrip("@") for k in match[1].split(";")])

    return CITE.sub(citation, TOKEN.sub(value, before_marks(WRAPPED_CITE.sub(r"\1", text), ledger)))


#: Hypotheses named as the subject of a verdict, by their ids or by the word: "H2 and H3 were
#: {{H2.verdict}}", "the hypothesis of practical equivalence was {{H2.verdict}}", also with a word
#: that shares the verdict out between ("H3a, H3b and H3c were each equivalent", merged run 2).
HYPOTHESES_WERE = re.compile(
    rf"((?:\b{HYPOTHESIS}\b(?:(?:,\s*{HYPOTHESIS})*,?\s+and\s+{HYPOTHESIS}\b)?"
    r"|\bhypothes[ie]s\b(?:\s+of\s+[^.,;:(){}]+?)?)(?:\s*\([^(){}]*\))?"
    r"\s+(?:was|were|is|are)\s+(?:(?:each|both|all|also|again|thus|therefore)\s+)?)"
    rf"\{{\{{\s*({HYPOTHESIS}\.verdict)\s*\}}\}}"
    # Two verdicts said "respectively" stay as they are: "supported and equivalent".
    rf"(?!\s*,?\s*and\s*\{{\{{\s*{HYPOTHESIS}\.verdict)"
)


def equivalence_supported(text: str, ledger: dict[str, Entry]) -> str:
    """A hypothesis is supported, the two things it compares are equivalent: where the verdict
    "equivalent" is said of the hypothesis by its id, it prints as "supported" ("H2 was
    equivalent", six times in the paper of COIL run fef1934e). An equivalence the rule shows is
    the claim holding (``axis.STATUS_OF``)."""

    def said(m: re.Match[str]) -> str:
        entry = ledger.get(m[2])
        return f"{m[1]}supported" if entry is not None and entry.value == "equivalent" else m[0]

    return HYPOTHESES_WERE.sub(said, text)


#: Values side by side ("{{a}}, {{b}} and {{c}}, respectively"), with the verb that says a value
#: did not move, up to where the clause ends or a word that places them all.
SIDE_BY_SIDE = re.compile(
    rf"(\b(?:remain|stay)(?:s|ed)?\s+)?({TOKEN.pattern}(?:,\s*{TOKEN.pattern})*,?\s+and\s+"
    rf"{TOKEN.pattern})(?:,\s*respectively\b)?(?=\s*(?:[.,;:)]|$)|\s+(?:after|before|with|when)\b)",
    re.I,
)


def said_once_for_all(text: str, ledger: dict[str, Entry]) -> str:
    """Values side by side that print the same are said once: "ROC AUC values of 0.715 and 0.715,
    respectively" reads "ROC AUC values of 0.715 each", and "remained 0.610 and 0.610" reads
    "remained 0.610" (every paper of COIL 2000 and Adult printed one). A verdict said of several
    hypotheses is another rule's (``verdict_problems``)."""

    def once(m: re.Match[str]) -> str:
        marks = list(TOKEN.finditer(m[2]))
        held = [ledger.get(x[1]) for x in marks]
        if any(e is None or e.kind == "word" for e in held):
            return m[0]
        if len({printed(ledger, x[1], x[2]) for x in marks}) > 1:
            return m[0]
        return f"{m[1]}{marks[0][0]}" if m[1] else f"{marks[0][0]} each"

    return SIDE_BY_SIDE.sub(once, text)


def before_marks(text: str, ledger: dict[str, Entry]) -> str:
    """A text as every rendering reads it before its marks are replaced: what depends on the
    words around a mark is settled here, once, for the Markdown and the PDF alike (the PDF of
    COIL run c8ae194c printed "H2 and H3 were equivalent" where its Markdown printed
    "supported")."""
    text = equivalence_supported(pct_intervals(ranges_once(text, ledger), ledger), ledger)
    return minus_signs(said_once_for_all(text, ledger))


#: A hyphen typed before a number as its sign, outside code; the hyphen of a range, a name or a
#: path follows a character of it.
TYPED_MINUS = re.compile(r"`[^`]*`|(?<![\w.,/)\]}-])-(?=\d)")


def minus_signs(text: str) -> str:
    """A negative number typed with a hyphen, as the record's own words give one, with the sign
    the paper prints its values with ("-0.012 (-0.023 to -0.002)" beside "−0.1415")."""
    return TYPED_MINUS.sub(lambda m: m[0] if m[0].startswith("`") else MINUS, text)


def ranges_once(text: str, ledger: dict[str, Entry]) -> str:
    """Two counts of one noun as the ends of a range: the noun follows the range once ("26–37
    more dropouts"), in the Markdown and in the LaTeX alike (v143's PDF printed "28 more
    dropouts to 38 more dropouts")."""

    def ranged(match: re.Match[str]) -> str:
        low, high = ledger.get(match[1]), ledger.get(match[3])
        if low and high and low.kind == high.kind == "count" and low.noun == high.noun:
            return f"{{{{{match[1]}|int}}}}{match[2]}{{{{{match[3]}}}}}"
        return match[0]

    return COUNT_RANGE.sub(ranged, text)


#: Two plain marks joined as the ends of a range.
COUNT_RANGE = re.compile(r"\{\{([^{}|]+)\}\}(\s*(?:–|-|to)\s*)\{\{([^{}|]+)\}\}")
