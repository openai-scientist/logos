"""Where a sentence cites a study and how it names one: what a rule settles on its own is mended
by code in the writer's answer, before the answer is checked, so no writer is asked again for it
and no reader meets a finding with another study's name behind it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from logos_writing.paper import own_words, source_spans
from logos_writing.render import _named, year_of
from logos_writing.sources import Source
from logos_writing.tokens import CITE, cite_keys

#: The authors after the first, as a sentence names them.
WITH_OTHERS = r"(?:\s+et\s+al\.?|\s+and\s+[A-Z][\w'’-]+)"
#: Where a sentence turns from what one study found to what another did.
TURNS = re.compile(
    r"\s*;\s+|,?\s+(?=(?:while|whereas)\b)|,?\s+(?=(?:and|but)\s+(?:another|others|the\s+other)\b)"
    r"|,\s+(?=(?:and|but)\s)",
    re.I,
)
#: The one bracket that closes a sentence, with the stop after it.
CLOSING = re.compile(rf"\s*{CITE.pattern}\s*([.!?]?)\s*$")
#: How many words of its own a clause must share with a study, beyond what any other clause
#: does, for code to say the study is the clause's.
SETTLES = 2
#: The fewest words of its own that make a part of a sentence a clause that may say a finding.
CLAUSE_WORDS = 3


def _family(source: Source) -> str:
    return source.authors[0].split(",")[0].strip() if source.authors else ""


def dated(text: str, sources: Iterable[Source]) -> str:
    """Each study the sentence names by its authors, with its year after them ("Ahn et al.
    (2026) reported"): the paper then prints it once. Only where one work can be meant: the one
    the sentence cites, or the only one of those authors."""
    cited = set(cite_keys(text))
    by_family: dict[str, list[Source]] = {}
    for s in sources:
        if _family(s):
            by_family.setdefault(_family(s), []).append(s)
    for family, works in by_family.items():
        if family not in text:
            continue
        meant = [s for s in works if s.key in cited] or works
        if len(meant) != 1 or _named(meant[0], text):
            continue
        name, key = re.escape(family), re.escape(meant[0].key)
        # Alone, a family name may be a word of the sentence ("Long"): only its own mark right
        # after it says the study is meant.
        text = re.sub(
            rf"(?<!\band )(?<!& )\b({name}{WITH_OTHERS})(?!['’])(?=\s+(?:\[@|[a-z]))"
            rf"|(?<!\band )(?<!& )\b({name})(?=\s+\[@[^\]]*{key}\b)",
            lambda m, s=meant[0]: f"{m[1] or m[2]} ({year_of(s)})",
            text,
            count=1,
        )
    return text


def cited_where_said(text: str, says: Mapping[str, str], families: Mapping[str, str]) -> str:
    """A sentence that says one study found this "while another" found that, with both cited at
    its end, prints a bracket no reader can take apart ("… reported by Saerens et al. (2002)
    (Rahayu, 2026)", COIL run 7): each study goes to the end of the clause that says what it
    found. ``says``: what each study states, by key; ``families``: its first author's name.

    The clause is a study's when it names it, or shares with it more of its own words than any
    other clause does. Every study must lean to one clause, all but one of them clearly
    (``SETTLES``), and every clause must get one; otherwise the sentence stays as written."""
    closing = CLOSING.search(text)
    if closing is None or len(CITE.findall(text)) != 1:
        return text
    keys = [k.strip().lstrip("@") for k in closing[1].split(";")]
    body = text[: closing.start()]
    cuts = list(TURNS.finditer(body))
    if len(keys) < 2 or not cuts:
        return text
    starts = [0, *(m.end() for m in cuts)]
    ends = [*(m.start() for m in cuts), len(body)]
    clauses = [body[a:b] for a, b in zip(starts, ends, strict=True)]
    words = [own_words(c) for c in clauses]
    own = [
        w - set().union(*(x for j, x in enumerate(words) if j != i)) for i, w in enumerate(words)
    ]
    if any(len(w) < CLAUSE_WORDS for w in own):
        return text
    naming = {
        i: k
        for i, c in enumerate(clauses)
        for k in keys
        if families.get(k) and re.search(rf"\b{re.escape(families[k])}\b", c)
    }
    held: list[list[str]] = [[] for _ in clauses]
    unsure = 0
    for k in keys:
        if k in naming.values():
            held[next(i for i, x in naming.items() if x == k)].append(k)
            continue
        theirs = own_words(says.get(k, ""))
        # a clause that names a study speaks of that one
        score = [-1 if i in naming else len(w & theirs) for i, w in enumerate(own)]
        best = max(range(len(clauses)), key=score.__getitem__)
        next_best = max((n for i, n in enumerate(score) if i != best), default=-1)
        if score[best] < 1 or score[best] == next_best:
            return text
        unsure += score[best] - next_best < SETTLES
        held[best].append(k)
    if not all(held) or unsure > 1:
        return text
    out = ""
    for i, (clause, mine) in enumerate(zip(clauses, held, strict=True)):
        out += f"{clause} [{'; '.join('@' + k for k in mine)}]"
        out += body[ends[i] : starts[i + 1]] if i < len(cuts) else closing[2]
    return out


@dataclass
class Studies:
    """The studies a paper may cite, as its sentences are mended by them: the works, what each
    states, and its first author's name."""

    sources: list[Source]
    says: dict[str, str]
    families: dict[str, str]

    @classmethod
    def of(cls, sources: Iterable[Source]) -> Studies:
        held = list(sources)
        says = {s.key: s.title for s in held}
        for span in source_spans(held):
            says[span["source"]] += f" {span['text']}"
        return cls(held, says, {s.key: _family(s) for s in held})

    def mend(self, text: str) -> str:
        """The sentence with its studies dated and each cited where it is spoken of."""
        if "[@" not in text and not any(f and f in text for f in self.families.values()):
            return text
        return cited_where_said(dated(text, self.sources), self.says, self.families)
