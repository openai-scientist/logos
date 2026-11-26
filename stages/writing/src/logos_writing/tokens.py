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
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from logos_writing.evidence import POOLED, Entry

TOKEN = re.compile(r"\{\{\s*([A-Za-z0-9_.:\-]+?)\s*(?:\|\s*([a-z0-9]+)\s*)?\}\}")
#: What a mark that points nowhere becomes once the writer has had its last try: visible, and
#: still a problem until a later step fixes it.
UNRESOLVED_OPEN = "⟦unresolved:"
UNRESOLVED = UNRESOLVED_OPEN + " {}⟧"
CITE = re.compile(r"\[@([^\]\s;]+(?:\s*;\s*@[^\]\s;]+)*)\]")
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


def render_value(entry: Entry, form: str | None) -> str:
    """The printed form of a ledger value: three decimals for estimates and shares, a count with
    its noun and thousands separators, a signed estimate, an interval in brackets."""
    value = entry.value
    if entry.kind == "word":
        return str(value)
    if entry.kind == "interval":
        lo, hi = value  # type: ignore[misc]
        places = int(form[1]) if form and form.startswith("d") else 3
        return f"[{_number(lo, places)}, {_number(hi, places)}]"
    assert isinstance(value, int | float)
    if form == "pct":
        return f"{value * 100:.1f}%".replace("-", MINUS)
    if form == "int":  # a count without its noun, as the end of a range the noun follows
        return f"{round(value):,}"
    if entry.kind == "count":
        return counted(round(value), entry.noun)
    if form and form.startswith("d"):
        return _number(value, int(form[1]), signed=entry.kind == "estimate")
    if form == "signed":
        return _number(value, 3, signed=True)
    if entry.kind == "number":
        # A plain number keeps the precision the package gives it, up to three decimals.
        given = len(repr(float(value)).split(".")[1].rstrip("0"))
        return _number(value, min(given, 3))
    return _number(value, 3, signed=entry.kind == "estimate")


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
        elif form == "pct" and entry.kind in ON_TABLE_SCALE:
            problems.append(
                f"{{{{{key}|pct}}}}: an estimate, its interval and their ends print as in the "
                f"tables; write {{{{{key}}}}} without |pct"
            )
        elif form == "pct" and entry.kind != "share":
            problems.append(
                f"{{{{{key}|pct}}}}: only a share prints as a percentage; write {{{{{key}}}}}"
            )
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
        repeated = [
            w for w in re.findall(r"[A-Za-z]+", following)[:3] if w.lower().rstrip("s") in nouns
        ]
        if entry.noun and repeated:
            out.append(
                f"{{{{{m[1]}}}}} already prints its noun (“{render_value(entry, None)}”); do not "
                f"name what it counts again after it (“{repeated[0]}”)"
            )
    return out


def verdict_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """Several verdict marks with the same verdict in one sentence: name the hypotheses together
    once ("H3, H5 and H6 were {{H3.verdict}}"), never "deferred, deferred and deferred"."""
    by_value: dict[str, list[str]] = {}
    for key, _ in token_keys(text):
        entry = ledger.get(key)
        if entry is not None and entry.kind == "word" and key.endswith(".verdict"):
            by_value.setdefault(str(entry.value), []).append(key.removesuffix(".verdict"))
    return [
        f"{', '.join(ids)} are all {value}: name them together once, as in "
        f"“{', '.join(ids[:-1])} and {ids[-1]} were {{{{{ids[0]}.verdict}}}}”"
        for value, ids in by_value.items()
        if len(dict.fromkeys(ids)) > 1
    ]


def scale_problems(texts: Iterable[tuple[str, str]]) -> list[str]:
    """A value printed on two scales in one paper (a percentage in one place, a fraction in
    another) reads as two values."""
    forms: dict[str, set[bool]] = {}
    where: dict[str, str] = {}
    for loc, text in texts:
        for key, form in token_keys(text):
            if key.startswith(("fig:", "tab:")):
                continue
            forms.setdefault(key, set()).add(form == "pct")
            where.setdefault(key, loc)
    return [
        f"{where[k]}: {{{{{k}}}}} prints both as a percentage and as a fraction in the paper; "
        "print it one way everywhere"
        for k, f in forms.items()
        if len(f) > 1
    ]


def pointer_problems(text: str, shown: dict[str, set[str]]) -> list[str]:
    """A sentence that prints values and points at a table or figure must print a value that
    table or figure shows: a pointer next to values it does not show sends the reader to the
    wrong place. A pointer with no value of its own ("Table 2 lists the comparisons") is fine."""
    keys = [k for k, _ in token_keys(text)]
    values = {k for k in keys if not k.startswith(("fig:", "tab:"))}
    return [
        f"{{{{{k}}}}} is named, but it shows none of the values the sentence prints; point at "
        f"the exhibit that shows them, or drop the pointer"
        for k in dict.fromkeys(keys)
        if values and k in shown and shown[k] and not values & shown[k]
    ]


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
    """The same for a sentence that prints no value but carries statements: it points at an
    exhibit for what those statements rest on, so the exhibit must show one of their values
    ("the reruns are reported (Table 2)" when Table 2 holds none of the reruns' values).
    ``carried``: the keys of each statement the sentence carries."""
    keys = [k for k, _ in token_keys(text)]
    if any(not k.startswith(("fig:", "tab:")) for k in keys):
        return []  # it prints values: the rule above holds it
    rests = {
        base
        for ks in carried
        for k in ks
        if not k.startswith(("fig:", "tab:"))
        for base in (k, k.removesuffix(".ci"), k.split(".")[0])
    }
    return [
        f"{{{{{k}}}}} is named, but it shows none of the values of what the sentence says; "
        "point at the exhibit that shows them, or drop the pointer"
        for k in dict.fromkeys(keys)
        if rests and k in shown and shown[k] and not rests & shown[k]
    ]


#: Words a share's denominator follows when it is written as what the share is taken over.
OVER = re.compile(r"\b(of|among|out of|across|over)\s+(the\s+)?$", re.I)
#: A verb right after a share's denominator makes the denominator the things with the property.
HAS_PROPERTY = re.compile(
    r"^\s*(had|has|have|lacked|lack|sat|were|was|did|showed|scored|received|missed)\b", re.I
)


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


VALUE_KINDS = ("estimate", "interval", "bound", "share", "number")
MAX_VALUES = 4  # readers keep a few numbers straight in a sentence; more belong in a table


def value_list_problems(text: str, ledger: dict[str, Entry]) -> list[str]:
    """A sentence that lists more values than a reader can keep straight: a table holds them,
    and the sentence prints only the ones its claim needs. An estimate and its interval count
    once."""
    values = {
        re.sub(r"\.(ci|lo|hi)$", "", key)
        for key, _ in token_keys(text)
        if key in ledger and ledger[key].kind in VALUE_KINDS
    }
    if len(values) <= MAX_VALUES:
        return []
    return [
        f"prints {len(values)} values; a sentence prints at most {MAX_VALUES} (an estimate and "
        "its interval count once): the tables show the rest, so print only the values the claim "
        "needs and point at the table"
    ]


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


def typed_number_problems(text: str, ledger: dict[str, Entry], allowed: TypedNumbers) -> list[str]:
    """Numbers typed outside the marks (numerals and number words from two up) that are not a
    year, not the number of a figure, table or section, not inside a name the package gives,
    not printed by a mark in the same sentence, and not the size of a list code knows. "One" is
    not counted: it is a pronoun as often as a number."""
    printed = {
        n
        for k, form in token_keys(text)
        if k in ledger
        for n in numerals_of([render_value(ledger[k], form)])
    }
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
        if number in printed or shown in allowed.parameters:
            continue
        value = _value_of(number)
        if value is not None and "." not in number and "%" not in shown:
            if 1900 <= value <= 2100 and shown.isdigit():
                continue
            if _counts_a_list(bare[end:], value, allowed.lists):
                continue
        out.append(shown)
    return list(dict.fromkeys(out))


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
        return render_value(ledger[key], form)

    def citation(match: re.Match[str]) -> str:
        return cite([k.strip().lstrip("@") for k in match[1].split(";")])

    def ranged(match: re.Match[str]) -> str:
        # Two counts of one noun as the ends of a range: the noun follows the range once
        # ("26–37 more dropouts").
        low, high = ledger.get(match[1]), ledger.get(match[3])
        if low and high and low.kind == high.kind == "count" and low.noun == high.noun:
            return f"{{{{{match[1]}|int}}}}{match[2]}{{{{{match[3]}}}}}"
        return match[0]

    return CITE.sub(citation, TOKEN.sub(value, COUNT_RANGE.sub(ranged, text)))


#: Two plain marks joined as the ends of a range.
COUNT_RANGE = re.compile(r"\{\{([^{}|]+)\}\}(\s*(?:–|-|to)\s*)\{\{([^{}|]+)\}\}")
