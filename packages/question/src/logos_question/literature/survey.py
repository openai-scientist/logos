"""The literature survey that code runs: what to look for, where, which papers to open and how
many, so how widely a study is grounded does not rest on how long an assistant feels like reading.

It starts from three places, not one: the question, what the data say of themselves (who built
them, on what model) and the mechanism behind the outcome; each is searched under the names the
fields that study it use. An index and the open web are asked side by side, since each misses what
the other holds. Papers are ranked for this question and picked with places kept for the kinds a
plain ranking drops: a review, a result that disagrees, where the data come from.

The models and the sources come in as ports (``Ask``, ``LiteraturePort``), so the same code runs
in the platform and in a measurement of it.

What the person brings stays with the calls that only read: a search, of an index or of the web, is
given the study's ``Terms`` and no more, without the names the brief holds (``outward``)."""

from __future__ import annotations

import asyncio
import dataclasses
import re
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, PrivateAttr

from logos_data.reads import as_written, normal
from logos_question.literature import fulltext
from logos_question.literature.dedup import deduplicate
from logos_question.literature.models import (
    Paper,
    SearchReport,
    SourceRecord,
    SourceStats,
    normalise_doi,
    normalise_title,
    open_first,
    title_key,
)
from logos_question.literature.note import PaperAppraisal, PaperFinding
from logos_question.objects import Stance

#: papers chosen in one survey, and of them the first ones, opened at once: the others are read by
#: their abstracts, so many in one call
CHOSEN, OPENED, SKIMMED_AT_ONCE = 60, 24, 6
#: then those whose abstract gives a size are opened too, a wave at a time, until a wave brings none
MORE, WAVE = 16, 8
#: places kept among the papers chosen for each part a paper can play
PLACES: dict[str, int] = {"origin": 2, "review": 3, "disagrees": 3, "condition": 3, "explains": 2}
#: papers one query asks of a source, papers judged in one call
PER_QUERY, JUDGED_AT_ONCE = 25, 30
#: papers whose citations are followed, and how many each gives in either direction: the works a
#: field builds on carry other words than the question, and are found by who cites them
SEEDS, PER_SEED = 15, 100
#: characters of an abstract a paper is judged by
ABSTRACT = 350
#: the sources asked by topic: they rank by relevance. ``SPARE`` holds more works and ranks them
#: badly, so it answers by title, and by topic only when the others give nothing
MAPPED, SPARE = ("openalex", "semantic_scholar", "arxiv", "europepmc"), "crossref"
#: the source of a work no index holds, read at the address a web search gave
WEB = "web"


Fetch = Callable[[str], Awaitable[str | None]]


class Ask(Protocol):
    async def __call__[T: BaseModel](
        self, prompt: str, shape: type[T], *, effort: str = "low", web: bool = False,
        outside: str = "",
    ) -> T: ...  # fmt: skip


Part = Literal["same", "origin", "review", "disagrees", "condition", "explains", "none"]
PARTS = (
    "same: the same comparison on the same outcome, in any setting, also under another field's "
    "name; origin: where this dataset, its model or its measure comes from, or work on the very "
    "same data; review: a review or meta-analysis of the comparison or the outcome; disagrees: a "
    "null or opposite result; condition: shows what makes the effect larger or smaller; explains: "
    "the mechanism, or what else drives the outcome; none: none of these."
)


class Terms(BaseModel):
    """What the study is a case of, in the words of those who study it."""

    question: str = Field(
        description="The question in one plain English sentence, adding nothing, with no name and "
        "no result of the brief."
    )
    private: list[str] = Field(
        default=[],
        description="Every name the brief or its documents give of a person, a business, a school, "
        "a site, a small place, an account or an address, each as written: they are kept out of "
        "every search. Not the published dataset, instrument or model the data come from.",
    )
    data: str = Field(
        default="",
        description="What one row is and what the columns measure, in general words, no numbers.",
    )
    practice: str = Field(description="What practice, cause and outcome this is a case of.")
    names: list[str] = Field(
        description="What each research field that studies it calls the comparison, the outcome or "
        "the mechanism: up to 8, each with its field."
    )
    origin: str = Field(
        description="Where the data come from as published work: the model, benchmark, instrument, "
        "survey or paper the data document names or is plainly built on; empty when none."
    )
    queries: list[str] = Field(
        description="14 queries for a scholarly index, 2 to 6 key terms each, none naming a "
        "person, a business or a place of the brief: 4 for the comparison on the outcome under "
        "different fields' names, 2 for reviews and meta-analyses of it, 2 for null or opposite "
        "results, 2 for what makes the effect larger or smaller, 2 for the mechanism or other "
        "drivers of the outcome, 2 for the origin of the data or work on the same kind of data."
    )
    #: the names code saw in the brief, whatever the model said of them (``proper_names``)
    _seen: tuple[str, ...] = PrivateAttr(default=())


class Named(BaseModel):
    title: str = Field(description="The full title, without a link.")
    year: int | None = None
    url: str = ""
    doi: str = ""
    found: str = Field(default="", description="What it found in one line, with its number.")


class Seen(BaseModel):
    """What a search of the web brought."""

    papers: list[Named] = Field(description="Up to 14, nearest first, only ones really found.")


class Mark(BaseModel):
    n: int
    part: Part
    worth: int = Field(description="0 to 10: how much reading it could change this study.")


class Marks(BaseModel):
    papers: list[Mark]


#: What each search of the web is sent for.
ERRANDS: dict[str, str] = {
    "nearest": "Find the published studies nearest to this question: the same comparison on the "
    "same outcome, randomised trials and meta-analyses first, then natural experiments, then "
    "observational studies. When the subject is a trade or a product, look at the trade's own "
    "tests and reports too.",
    "origin": "Find where these data come from and what is built on it: the paper, model, "
    "instrument or survey the data were made with, the studies that first explained this outcome "
    "with these variables, and the best known later work that tested or changed them.",
    "disagreeing": "Find published studies that disagree about this, or show when it works and "
    "when it does not: null and opposite results, what makes the effect larger or smaller (dose, "
    "length, who, setting), and reviews that explain why studies differ.",
}
ERRAND = """{errand}

THE QUESTION {question}
A CASE OF {practice}
NAMES FIELDS USE {names}
THE DATA {data}
THEY COME FROM {origin}

First say to yourself which other names the field uses. Search under those names, change your \
words after each result, and use up to 5 searches. Do not rule out \
a study because its setting is another one."""
JUDGE = """A study asks: {question}
It is a case of: {practice}. Fields call it: {names}. Its data come from: {origin}.

Mark each paper below. {parts}
A paper matters when what it holds could change the question, the expected size, the explanation \
or the claim of what is new, wherever it was done and whatever its words. Judge what it is about, \
not whether it repeats the words of the question: the work a dataset is built on is worth 8 or \
more, and so is a study that measured a like cause on a like outcome in another trade. A classic \
of general theory that measured nothing of the kind is worth 5 at most, a paper only on the topic \
3 at most."""


def told(terms: Terms) -> dict[str, str]:
    return {
        "question": terms.question, "practice": terms.practice,
        "names": "; ".join(terms.names), "origin": terms.origin or "not told",
        "data": terms.data or "not told",
    }  # fmt: skip


_REACHED_AT = re.compile(r"\S+@\S+|https?://\S+|\+?\d[\d ()./-]{7,}\d")
#: what a result looks like: a share, or a number with decimals
_RESULT = re.compile(r"[-+]?\d+(?:[.,]\d+)?\s*(?:%|per ?cent\b|phần trăm)|[-+]?\d+[.,]\d+", re.I)


#: two or more words in a row that begin with a capital, joined by "of" or "and" at most
_PROPER = re.compile(
    r"(?<![\w-])[^\W\d_a-z][\w'’-]*"
    r"(?:[ \t]+(?:(?:of|and|&|de|van|von)[ \t]+)?[^\W\d_a-z][\w'’-]*)+"
)


def proper_names(about: str, origin: str) -> tuple[str, ...]:
    """What is written as a name of several words in the brief: a person, a school, a town. The
    model says which names to keep back; one it forgets is kept back all the same. The published
    ``origin`` of the data is no secret, and a line in capitals no name."""
    found = {" ".join(m.group().split()) for m in _PROPER.finditer(about)}
    # the word that begins a sentence may stand before the name: "At Binh Minh Market"
    found |= {rest for n in found if len((rest := n.partition(" ")[2]).split()) > 1}
    names = (n for n in found if n[0].isupper() and n != n.upper() and all(
        w[0].isupper() or w.islower() or w == "&" for w in n.split()))  # fmt: skip
    return tuple(sorted((n for n in names if normal(n) not in normal(origin)), key=len)[::-1])


def scrubbed(terms: Terms, text: str) -> str:
    """``text`` without the names the brief holds, an address or a number to reach someone, nor
    a share or a number with decimals, as a result of their own data would be."""
    for name in sorted({n.strip() for n in terms.private if len(n.strip()) > 1}, key=len)[::-1]:
        # a name of two letters is one only as it is written: "Li", not the end of a word
        flags = re.I if len(name) > 2 else re.NOFLAG
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=flags)
    for name in terms._seen:  # as written: "Reading Room" is a name, "reading room" is none
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text)
    return " ".join(_RESULT.sub(" ", _REACHED_AT.sub(" ", text)).split())


def outward(terms: Terms) -> Terms:
    """The terms as every search is given them."""
    clean = [scrubbed(terms, q) for q in terms.queries]
    return terms.model_copy(update={
        **{k: scrubbed(terms, getattr(terms, k))
           for k in ("question", "practice", "origin", "data")},
        "names": [n for name in terms.names if (n := scrubbed(terms, name))],
        "queries": [q for q in clean if len(q.split()) > 1],
    })  # fmt: skip


@dataclass
class Found:
    """What the searches brought: every paper once, who named it, and how it was marked."""

    terms: Terms
    papers: dict[str, Paper] = field(default_factory=dict)
    reports: list[tuple[str, SearchReport]] = field(default_factory=list)
    #: paper id -> what a search of the web said of it
    named: dict[str, Named] = field(default_factory=dict)
    marks: dict[str, Mark] = field(default_factory=dict)
    #: paper id -> how many of the papers first chosen cite it or are cited by it
    linked: dict[str, int] = field(default_factory=dict)
    #: how many searches of the web answered
    web: int = 0
    #: what could not be asked, in words
    limits: list[str] = field(default_factory=list)


def bare(title: str) -> str:
    """A title without the link a web answer hangs on it."""
    return re.split(r"\s*\(?\[|\s*\(?https?://", title or "")[0].strip()


def unlinked(text: str) -> str:
    """A sentence without the links a web answer hangs on it."""
    return re.sub(r"\s*\(?\[[^\]]*\]\([^)]*\)\)?", "", text).strip()


def same_title(one: str, other: str) -> bool:
    """Whether two titles name one work: equal, or one is the other without its subtitle."""
    a, b = sorted((title_key(bare(one)), title_key(bare(other))), key=len)
    return a == b or (len(a) >= 30 and b.startswith(a))


def same_work(one: Paper, other: Paper) -> bool:
    """Whether two records tell of one work: its DOI, else its title with a year and a first author
    that do not speak against it. Two works may share a title."""
    a, b = normalise_doi(one.doi), normalise_doi(other.doi)
    if a and b:
        return a == b
    if title_key(one.title) != title_key(other.title):
        return False
    if one.year and other.year and abs(one.year - other.year) > 1:
        return False
    if not one.authors or not other.authors:
        return True
    first = {w for w in normalise_title(one.authors[0].name).split() if len(w) > 1}
    return bool(first & set(normalise_title(other.authors[0].name).split()))


async def terms_of(ask: Ask, about: str) -> Terms:
    made = await ask(
        "Somebody without research training wants to study what stands below. Say what it is a "
        "case of and how to find what is already known.", Terms, effort="medium", outside=about,
    )  # fmt: skip
    made._seen = proper_names(about, made.origin)
    return outward(made)


async def search(
    ask: Ask, port: Any, terms: Terms, *,
    sources: Collection[str] | None = None, year_min: int = 0, web: bool = True,
) -> Found:  # fmt: skip
    """Ask the index and the web side by side, then follow the citations of the papers one would
    open so far, both ways."""
    out = Found(terms)
    said = told(terms)

    async def index() -> None:
        queries = [q for q in dict.fromkeys(terms.queries) if q.strip()]
        wanted = {q: [s for s in MAPPED if sources is None or s in sources] for q in queries}
        report = await port.search(queries, limit=PER_QUERY, year_min=year_min, sources=wanted)
        out.reports.append(("map", report))
        # the widest index silent (its quota of the day spent, say) leaves whole fields unasked
        main = report.per_source.get("openalex")
        silent = not report.papers or (main is not None and not main.papers)
        if silent and (sources is None or SPARE in sources):
            spare = {q: (SPARE,) for q in queries}
            report = await port.search(queries, limit=10, year_min=year_min, sources=spare)
            out.reports.append(("map", report))

    async def errand(name: str) -> list[Named]:
        try:
            seen = await ask(ERRAND.format(errand=ERRANDS[name], **said), Seen, web=True)
        except Exception as error:  # noqa: BLE001 - one search that fails never costs the others
            out.limits.append(f"the web search for {name} studies gave nothing: {error}")
            return []
        out.web += 1
        return seen.papers

    _, *seen = await asyncio.gather(index(), *(errand(name) for name in ERRANDS if web))
    named = [p for papers in seen for p in papers if len(bare(p.title)) >= 12]
    await take_named(port, out, named, sources=sources)
    for _, report in out.reports:
        gather(out, report.papers)
    await abstracts(port, out, sources=sources)
    await mark(ask, out)
    await follow(ask, port, out, sources=sources)
    return out


async def follow(
    ask: Ask, port: Any, out: Found, *, sources: Collection[str] | None = None
) -> None:
    """Add what the papers one would open so far cite, and what cites them."""
    seeds = [p for i in await pick(ask, out, SEEDS) if (p := out.papers[i]).doi]
    if seeds and hasattr(port, "chase"):
        report = await port.chase(
            [(p.paper_id, p.doi) for p in seeds], ["references", "cited_by"], limit=PER_SEED,
            only=sources,
        )  # fmt: skip
        out.reports.append(("citations", report))
        gather(out, report.papers)
        for by_source in report.ranked.values():
            for i in {i for papers in by_source.values() for i in gather(out, papers)}:
                out.linked[i] = out.linked.get(i, 0) + 1
        await abstracts(port, out, sources=sources)
        await mark(ask, out)


async def abstracts(port: Any, out: Found, *, sources: Collection[str] | None = None) -> None:
    """Look up by DOI the abstract of every paper that came without one: publishers keep theirs
    from one index and give them to another. A paper judged and read by its title alone is as good
    as not found."""
    for source in ("europepmc", "semantic_scholar"):
        lacking = [p.doi for i, p in out.papers.items()
                   if p.doi and not p.abstract and i not in out.marks]  # fmt: skip
        if lacking and (sources is None or source in sources):
            report = await port.lookup(lacking, only=(source,))
            out.reports.append(("lookup", report))
            gather(out, [p for p in report.papers if p.abstract or p.is_retracted])


async def take_named(
    port: Any, out: Found, named: Sequence[Named], *, sources: Collection[str] | None = None
) -> dict[str, str]:
    """Put the papers a web search named among those found, each as an index holds it (looked up
    by DOI, else by title); the id of each found, by the key of the title it was named with."""
    todo: dict[str, Named] = {}
    for p in named:
        todo.setdefault(title_key(bare(p.title)), p)
    held: dict[str, Paper] = {}
    dois = {k: normalise_doi(p.doi) for k, p in todo.items() if p.doi.strip().startswith("10.")}
    if dois:
        report = await port.lookup(sorted(set(dois.values())), only=sources)
        by_doi = {normalise_doi(p.doi): p for p in report.papers}
        held |= {k: by_doi[d] for k, d in dois.items()
                 if d in by_doi and same_title(by_doi[d].title, todo[k].title)}  # fmt: skip
        out.reports.append(("lookup", report))
    # a search by words costs OpenAlex ten times what fifty DOIs do: the free indexes give the DOI
    by_title: list[Paper] = []
    for asked in (("europepmc", "crossref"), ("openalex",)):
        titled = [s for s in asked if sources is None or s in sources]
        left = {re.sub(r"[^\w\s]", " ", bare(p.title)): k
                for k, p in todo.items() if k not in held}  # fmt: skip
        if not left or not titled:
            continue
        report = await port.search(list(left), limit=4, sources={q: titled for q in left})
        kept = []
        for query, by_source in report.ranked.items():
            key = left[query]
            hit = next((p for papers in by_source.values() for p in papers
                        if same_title(p.title, todo[key].title)), None)  # fmt: skip
            if hit is not None:
                kept.append(hit)
                held[key] = hit
        by_title += kept if "openalex" not in asked else []
        # what a title search brings beside the paper named is not what was looked for
        report.papers = deduplicate(kept)
        report.ranked = {q: {s: [p for p in papers if same_title(p.title, todo[left[q]].title)]
                             for s, papers in by.items()}
                         for q, by in report.ranked.items()}  # fmt: skip
        out.reports.append(("lookup", report))
    # a trade report, a thesis or a working paper no index holds is read where it was found
    alone = SearchReport()
    ids = {}
    for key, p in todo.items():
        url = p.url.strip() if p.url.strip().startswith("http") else ""
        if key not in held:
            if not url:
                continue
            held[key] = deduplicate(
                [
                    Paper(
                        paper_id="",
                        title=bare(p.title),
                        year=p.year or 0,
                        url=url,
                        oa_urls=(url,),
                        pub_type="web page",
                        source_records=(SourceRecord(WEB, url, url),),
                    )
                ]
            )[0]
            alone.papers.append(held[key])
        elif url and url not in held[key].oa_urls:
            held[key] = dataclasses.replace(held[key], oa_urls=(*held[key].oa_urls, url))
        paper = gather(out, [held[key]])[0]
        out.named.setdefault(paper, p)
        ids[key] = paper
    if (known := sorted({p.doi for p in by_title if p.doi})) and (
        sources is None or "openalex" in sources
    ):  # its record says where the work stands open
        report = await port.lookup(known, only=("openalex",))
        out.reports.append(("lookup", report))
        gather(out, report.papers)
    if alone.papers:
        alone.per_query = {bare(p.title): {WEB: 1} for p in alone.papers}
        alone.per_source = {WEB: SourceStats(papers=len(alone.papers))}
        alone.ranked = {bare(p.title): {WEB: [p]} for p in alone.papers}
        out.reports.append((WEB, alone))
    return ids


def gather(out: Found, papers: Iterable[Paper]) -> list[str]:
    """Add ``papers`` to those found; the id each has there."""
    ids = []
    for given in papers:
        p = given if given.paper_id else deduplicate([given])[0]
        same = next((i for i, q in out.papers.items() if i == p.paper_id or same_work(p, q)), None)
        if same is None:
            out.papers[p.paper_id] = p
        else:
            held = out.papers[same]
            kept, other = (p, held) if p.abstract and not held.abstract else (held, p)
            out.papers[same] = dataclasses.replace(
                kept, paper_id=same, is_retracted=kept.is_retracted or other.is_retracted,
                oa_urls=tuple(open_first([*kept.oa_urls, *other.oa_urls])),
            )  # fmt: skip
        ids.append(same or p.paper_id)
    return ids


async def mark(ask: Ask, out: Found) -> None:
    """Mark every paper not marked yet, some at a time; one call that fails leaves its papers
    marked as nothing known, never the survey undone."""
    left = [i for i, p in out.papers.items() if i not in out.marks and not p.is_retracted]
    said = told(out.terms)

    def hint(paper_id: str) -> str:
        return out.named[paper_id].found if paper_id in out.named else ""

    async def some(ids: list[str]) -> None:
        rows = "\n".join(
            f"{n}. {out.papers[i].title} ({out.papers[i].year or 'no year'}) "
            f"{out.papers[i].abstract[:ABSTRACT] or hint(i)}" for n, i in enumerate(ids, 1)
        )  # fmt: skip
        try:
            made = await ask(JUDGE.format(parts=PARTS, **said), Marks, outside=rows)
        except Exception as error:  # noqa: BLE001
            out.limits.append(f"{len(ids)} papers were not ranked: {error}")
            return
        for m in made.papers:
            if 1 <= m.n <= len(ids):
                out.marks[ids[m.n - 1]] = m

    await asyncio.gather(
        *(some(left[k : k + JUDGED_AT_ONCE]) for k in range(0, len(left), JUDGED_AT_ONCE))
    )


def weight(out: Found, paper_id: str) -> float:
    """How much a paper is worth opening: its mark, one more when a search that read about it
    named it, and one more when several of the papers chosen first are tied to it."""
    return (out.marks[paper_id].worth + (paper_id in out.named)
            + (out.linked.get(paper_id, 0) >= 2))  # fmt: skip


def best(out: Found) -> list[tuple[str, Paper]]:
    ranked = sorted(
        (i for i, m in out.marks.items()
         if m.part != "none" and i in out.papers and not out.papers[i].is_retracted),
        key=lambda i: (-weight(out, i), -out.papers[i].citation_count),
    )  # fmt: skip
    return [(i, out.papers[i]) for i in ranked]


def choose(out: Found, count: int = OPENED, *, places: Mapping[str, int] = PLACES) -> list[str]:
    """The papers to open: the best of each part a paper can play, in turn, up to its places,
    then the best of all. A paper worth little is not opened to fill a place."""
    ranked = [i for i, _ in best(out) if weight(out, i) >= 5]
    kept: list[str] = []
    for part, room in places.items():
        kept += [i for i in ranked if out.marks[i].part == part][:room]
    kept = sorted(kept, key=lambda i: -weight(out, i))[: max(0, count - 3)]
    kept += [i for i in ranked if i not in kept][: count - len(kept)]
    return sorted(kept, key=ranked.index)


class Picked(BaseModel):
    n: int
    why: str = Field(description="What it would settle or change here, in a few words.")


class Picks(BaseModel):
    papers: list[Picked]


#: papers set side by side for the last choice
SIDE_BY_SIDE = 140
PICK = """A study asks: {question}
It is a case of: {practice}. Fields call it: {names}. Its data come from: {origin}.

These are the best papers a wide search found. Choose the {count} to open, the one that matters \
most first, as a referee of this \
field who will ask the author "did you read ...?". Take first those that measured this comparison \
or one like it on this outcome or one like it, with numbers, a trade's own tests too; then a \
review of such studies; a null or opposite result; a study of what makes the effect larger or \
smaller; the work the data come from and the ones that tested it. One tied to many of the best \
(citing them or cited by them) is what this field builds on. Not two that say the same, not \
a general classic, a textbook, a news item or a page of raw data. Fewer when fewer deserve it."""


async def pick(ask: Ask, out: Found, count: int = OPENED) -> list[str]:
    """The papers to open, chosen side by side: marks given in separate calls are not one scale.
    Without an answer, the ones ``choose`` takes from the marks."""
    ranked = [i for i, _ in best(out) if weight(out, i) >= 4]
    shown = [i for i in ranked if i in out.named][:SIDE_BY_SIDE // 2]
    for part in PLACES | {"same": 0}:
        shown += [i for i in ranked if out.marks[i].part == part and i not in shown][:12]
    shown += [i for i in ranked if i not in shown][: max(0, SIDE_BY_SIDE - len(shown))]

    def row(n: int, i: str) -> str:
        p, said = out.papers[i], out.named[i].found[:250] if i in out.named else ""
        tied = f", tied to {out.linked[i]} of the best" if out.linked.get(i, 0) > 1 else ""
        return (f"{n}. {p.title} ({p.year or 'no year'}, {out.marks[i].part}, cited "
                f"{p.citation_count}{tied}) {said} "
                f"{p.abstract[: 250 if said else 350]}")  # fmt: skip

    try:
        made = await ask(
            PICK.format(count=count, **told(out.terms)), Picks, effort="medium",
            outside="\n".join(row(n, i) for n, i in enumerate(shown, 1)))  # fmt: skip
    except Exception as error:  # noqa: BLE001
        out.limits.append(f"the papers to open were chosen by their marks alone: {error}")
        return choose(out, count)
    kept = list(dict.fromkeys(shown[p.n - 1] for p in made.papers if 1 <= p.n <= len(shown)))
    return kept[:count] or choose(out, count)


# ---- reading ------------------------------------------------------------------------------------


class Reading(BaseModel):
    """What one paper says for this study, read from its text."""

    is_it: Literal["the work itself", "its abstract", "a page about it", "something else"]
    keep: bool = Field(description="Whether anything it found bears on this study.")
    reason: str = Field(description="Why it is kept or set aside, in a sentence.")
    findings: list[PaperFinding] = Field(
        default=[],
        description="Up to 3 results that bear on the study, the main one first; a result whose "
        "numbers stand in a table is quoted by the row or the sentence that holds them.",
    )
    stance: Stance = ""
    appraisal: PaperAppraisal | None = None
    no_finding: str = Field(
        default="", description="For a paper with nothing usable: what it lacks."
    )


@dataclass
class Read:
    """A paper opened: its text, where it was read, and what the reader took from it."""

    paper: Paper
    depth: Literal["full_text", "abstract"]
    text: str
    url: str = ""
    reading: Reading | None = None
    #: the other pages that opened, and why no text could be had
    pages: list[tuple[str, str]] = field(default_factory=list)
    unread: str = ""

    @property
    def whole(self) -> bool:
        """Whether the reader was given all of the work's text."""
        return self.depth == "full_text" and len(self.text) <= HEAD + TAIL


READ = """A study asks: {question}
It is a case of: {practice}.

Read this work for that study, from the text below only. Give each result that bears on the \
question, on its size, on what changes the effect or on what drives the outcome, with both \
groups' levels in `effect` when the text gives them, else the number it gives with its unit. \
Copy each quote exactly, with its numbers. Leave `closest` out of `answers`: it is decided \
across all papers. Say in `appraisal` how far the result can be trusted: who chose the groups, \
how many there were, what was held equal. {language}"""
#: the text a reader is given of a long work: its beginning and its end
HEAD, TAIL = 80_000, 20_000


async def read(ask: Ask, fetch: Fetch, terms: Terms, paper: Paper, *, language: str = "") -> Read:
    """Open ``paper`` where an open copy stands, else take its abstract, and read it."""
    made = Read(paper, "abstract", paper.abstract)
    try:
        (made.url, made.text), *made.pages = await fulltext.read_open(paper.oa_urls, fetch)
        made.depth = "full_text"
        # an address told by an index or a search may hold another work, a book that cites it say
        if paper.pub_type != "web page" and not is_copy(paper, made.text):
            made = Read(paper, "abstract", paper.abstract, unread=f"{made.url} gave another work")
    except fulltext.Unread as error:
        made.unread = str(error)
    if not made.text.strip():
        return made
    said = told(terms)

    async def reader(kind: str, text: str) -> Reading:
        whole = text if len(text) <= HEAD + TAIL else f"{text[:HEAD]}\n[...]\n{text[-TAIL:]}"
        return await ask(READ.format(
            question=said["question"], practice=said["practice"], language=language,
        ), Reading, outside=f"TITLE {paper.title} ({paper.year or 'no year'})\n{kind}\n{whole}",
        )  # fmt: skip

    made.reading = await reader(
        "WHAT ITS ADDRESS GAVE" if made.depth == "full_text" else "ITS ABSTRACT", made.text
    )
    # a page that only speaks of a work is not the work read
    if made.depth == "full_text" and made.reading.is_it != "the work itself":
        made.unread = f"{made.url} gave {made.reading.is_it}, not the work"
        made.depth, made.text, made.url, made.pages = "abstract", paper.abstract, "", []
        made.reading = await reader("ITS ABSTRACT", made.text) if made.text.strip() else None
    return made


class Skim(BaseModel):
    n: int
    keep: bool = Field(description="Whether anything it found bears on this study.")
    reason: str = Field(description="Why it is kept or set aside, in a sentence.")
    findings: list[PaperFinding] = Field(
        default=[], description="Its main result and at most one more that bears on the study."
    )
    appraisal: PaperAppraisal | None = None


class Skims(BaseModel):
    papers: list[Skim]


async def skim(
    ask: Ask, terms: Terms, papers: Sequence[Paper], *, language: str = "",
    limits: list[str] | None = None,
) -> list[Read]:  # fmt: skip
    """Read ``papers`` by their abstracts, some in one call; one call that fails is said."""
    said = told(terms)

    async def some(part: Sequence[Paper]) -> list[Read]:
        below = "\n\n".join(
            f"{n}. TITLE {p.title} ({p.year or 'no year'})\nITS ABSTRACT\n{p.abstract}"
            for n, p in enumerate(part, 1)
        )
        prompt = READ.format(question=said["question"], practice=said["practice"],
                             language=language)  # fmt: skip
        try:
            made = await ask(f"{prompt}\nSeveral works stand below, each with its abstract. "
                             "Answer for each by its number.", Skims, outside=below)  # fmt: skip
        except Exception as error:  # noqa: BLE001
            if limits is not None:
                limits.append(f"{len(part)} abstracts were not read: {error}")
            return []
        return [Read(p, "abstract", p.abstract, reading=Reading(
                    is_it="its abstract", keep=s.keep, reason=s.reason, findings=s.findings,
                    appraisal=s.appraisal))
                for s in {s.n: s for s in made.papers}.values() if 1 <= s.n <= len(part)
                for p in [part[s.n - 1]]]  # fmt: skip

    parts = [papers[i : i + SKIMMED_AT_ONCE] for i in range(0, len(papers), SKIMMED_AT_ONCE)]
    return [r for made in await asyncio.gather(*(some(p) for p in parts)) for r in made]


def gives_size(read: Read) -> bool:
    """Whether the reader took from it a size with a number."""
    return bool(read.reading and read.reading.keep and any(
        "size" in f.answers and numbers(f.effect) for f in read.reading.findings))  # fmt: skip


#: the source of a work the person put among the documents of the study
OWN = "project_documents"


class Document(BaseModel):
    n: int
    is_study: bool = Field(
        description="Whether it is a paper, a review, a thesis or a report that tells what a "
        "study found; false for a description of data, a form, a rule book, a note or a plan."
    )
    title: str = Field(description="The work's own title, copied as it stands in the text.")
    year: int | None = None
    doi: str = Field(default="", description="Its own DOI where the text gives it.")


class Documents(BaseModel):
    documents: list[Document]


async def own_papers(ask: Ask, texts: Mapping[str, str]) -> list[Paper]:
    """Which of the person's documents (their text by the address each is read at) are studies,
    each as a paper that is read there. A title the text does not hold is not taken."""
    given = [(at, text) for at, text in texts.items() if text.strip()]
    if not given:
        return []
    made = await ask(
        "Below stands the front of each document somebody put into a study. Say of each, by its "
        "number, whether it is itself a study and which.", Documents,
        outside="\n\n".join(f"{n}. DOCUMENT\n{text[:FRONT]}"
                            for n, (_, text) in enumerate(given, 1)))  # fmt: skip
    papers = []
    for d in {d.n: d for d in made.documents if d.is_study and 1 <= d.n <= len(given)}.values():
        at, text = given[d.n - 1]
        front, title = text[:FRONT], bare(d.title)
        if len(title_key(title)) > 8 and title_key(title) in title_key(front):
            papers.append(deduplicate([Paper(
                paper_id="", title=title, year=d.year or 0, oa_urls=(at,),
                doi=d.doi if d.doi and d.doi.casefold() in front.casefold() else "",
                source_records=(SourceRecord(OWN, at, ""),))])[0])  # fmt: skip
    return papers


def take_own(out: Found, own: Sequence[Paper]) -> list[str]:
    """Put the person's papers among those found, each read first at their copy; their ids."""
    ids = []
    for paper in own:
        (key,) = gather(out, [paper])
        held = out.papers[key]
        rest = [url for url in held.oa_urls if url not in paper.oa_urls]
        out.papers[key] = dataclasses.replace(held, oa_urls=(*paper.oa_urls, *rest))
        ids.append(key)
    if own:
        report = SearchReport()
        report.papers = [out.papers[key] for key in ids]
        report.per_query = {p.title: {OWN: 1} for p in own}
        report.per_source = {OWN: SourceStats(papers=len(own))}
        report.ranked = {p.title: {OWN: [out.papers[key]]}
                         for p, key in zip(own, ids, strict=True)}  # fmt: skip
        out.reports.append((OWN, report))
    return list(dict.fromkeys(ids))


async def read_all(
    ask: Ask, fetch: Fetch, terms: Terms, papers: Sequence[Paper], *, language: str = "",
    limits: list[str] | None = None,
) -> list[Read]:  # fmt: skip
    """Read ``papers`` side by side; one that fails is said (``limits``) and costs no other."""

    async def one(paper: Paper) -> Read | None:
        try:
            return await read(ask, fetch, terms, paper, language=language)
        except Exception as error:  # noqa: BLE001
            if limits is not None:
                limits.append(f"{paper.title}: not read ({error})")
            return None

    return [r for r in await asyncio.gather(*(one(p) for p in papers)) if r is not None]


class Copy(BaseModel):
    n: int
    url: str = Field(description="The address that gives the work's own text, opened by you.")


class Copies(BaseModel):
    copies: list[Copy]


COPIES = """For each work below find a copy that anybody can open: a working paper, a preprint, a \
repository, an author's or an institute's page, a thesis or report that holds it. Its title may \
have changed between versions. Give the address of the text itself, a PDF when there is one, never \
a page that sells it or only tells of it; leave out a work you find no open copy of."""
#: works one search for open copies is given, and how many such searches a survey makes
COPIES_EACH, COPIES_ASKED = 8, 2


async def copies(ask: Ask, reads: Sequence[Read], limits: list[str]) -> dict[str, list[str]]:
    """Where the works of ``reads`` can be opened, by paper id, as searches of the web say."""
    parts = [reads[i : i + COPIES_EACH] for i in range(0, len(reads), COPIES_EACH)][:COPIES_ASKED]

    async def one(part: Sequence[Read]) -> list[tuple[str, str]]:
        listed = "\n".join(
            f"{n}. {r.paper.title} ({', '.join(a.name for a in r.paper.authors[:3])}, "
            f"{r.paper.year or 'no year'}) {r.paper.doi}" for n, r in enumerate(part, 1)
        )  # fmt: skip
        try:
            made = await ask(COPIES, Copies, web=True, outside=listed)
        except Exception as error:  # noqa: BLE001
            limits.append(f"nobody looked for open copies of {len(part)} works: {error}")
            return []
        return [(part[c.n - 1].paper.paper_id, c.url.strip()) for c in made.copies
                if 0 < c.n <= len(part) and c.url.strip().startswith("http")]  # fmt: skip

    found: dict[str, list[str]] = {}
    for paper, url in (x for xs in await asyncio.gather(*(one(p) for p in parts)) for x in xs):
        found.setdefault(paper, []).append(url)
    return found


#: how much of a text is its front: a cover page, its title, its authors
FRONT = 3500


def is_copy(paper: Paper, text: str) -> bool:
    """Whether the front of ``text`` names ``paper``: most of its title at the top, an author and
    half of the title, or two of its authors, since a version may change its title. A work of others
    under a like title is not it. Files lose the spaces between words: none is counted on."""
    front, top = title_key(text[:FRONT]), title_key(text[: FRONT // 6])
    words = set(normalise_title(bare(paper.title)).split())
    title = long if len(long := {w for w in words if len(w) > 3}) > 2 else words
    held, above = (sum(w in x for w in title) / max(1, len(title)) for x in (front, top))
    by = sum(any(len(w) > 3 and w in front for w in normalise_title(a.name).split())
             for a in paper.authors)  # fmt: skip
    enough = 0.2 if by > 1 else 0.5 if by else 1.1 if paper.authors else 0.8
    return above >= 0.8 or held >= enough


async def opened(
    ask: Ask, fetch: Fetch, terms: Terms, reads: list[Read], *, language: str, limits: list[str]
) -> list[Read]:  # fmt: skip
    """``reads`` with the works whose text was not had read again where an open copy was found,
    those with nothing to read first."""
    closed = [r for r in reads if r.depth != "full_text"]
    closed.sort(key=lambda r: r.reading is not None)
    where = await copies(ask, closed, limits) if closed else {}
    again = await read_all(ask, fetch, terms, [
        dataclasses.replace(r.paper, oa_urls=tuple(where[r.paper.paper_id]))
        for r in closed if r.paper.paper_id in where], language=language)  # fmt: skip
    new = {r.paper.paper_id: r for r in again if r.depth == "full_text" and r.reading}
    return [new.get(r.paper.paper_id, r) for r in reads]


# ---- what the papers add up to ------------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """One finding of the evidence table, under a short name the model cites it by."""

    key: str
    read: Read
    finding: PaperFinding

    def said(self) -> str:
        f, p = self.finding, self.read.paper
        judged = self.read.reading.appraisal if self.read.reading else None
        by = ", ".join(a.name for a in p.authors[:2])
        return " | ".join(x for x in (
            f"[{self.key}] {p.title} ({', '.join(x for x in (by, str(p.year or 'no year')) if x)})",
            f.study_design, f.population,
            f.claim, f"effect: {f.effect} {f.uncertainty}".strip(),
            f"risk of bias {judged.risk_of_bias}: {judged.reason}" if judged else "",
            "from its abstract only" if self.read.depth == "abstract" else "",
            "not in a scholarly index" if p.providers == (WEB,) else "",
        ) if x)  # fmt: skip


def table(reads: Sequence[Read], *, start: int = 1) -> list[Row]:
    """The findings kept whose passage stands in the text read, each in the source's own words."""
    rows = []
    for r in reads:
        for f in r.reading.findings if r.reading and r.reading.keep else []:
            if passage := as_written(f.quote, r.text):
                kept = f.model_copy(update={"quote": passage})
                rows.append(Row(f"F{start + len(rows)}", r, kept))
    return rows


class SizeStep(BaseModel):
    """One published size put in this study's own unit."""

    finding: str = Field(description="The finding it comes from: F1, F2 ...")
    low: str = Field(
        description="The arithmetic that gives the lower end here, numbers and + - * / ( ) only: "
        "the number in the finding's `effect`, then the number of this file it is applied to. "
        "'0.05 * 540'. A number of neither is refused, but for a change of units (100, 12, 52)."
        " A share is applied to the value that is usual here: the median where a few extreme "
        "values or two mixed scales carry the mean away from it. A spread they swell is no "
        "standard deviation to multiply by: leave such a size out and say so. A result the "
        "outcome cannot take is wrong."
    )
    high: str = Field(description="The same for the upper end; the same expression for one number.")
    how: str = Field(description="The step in words, and what differs between there and here.")


class LeftOut(BaseModel):
    finding: str
    why: str


class Expected(BaseModel):
    """What earlier studies make one expect here, before the result is seen."""

    unit: str = Field(
        description="The outcome's own unit, as the file has it. How often something happens is "
        "in percentage points, so many more in 100, never as a fraction; every step gives that."
    )
    above_zero: str = Field(
        default="",
        description="What a size above zero means, in a few plain words that name both groups: "
        "'more patients come after a voice message than after a letter'. Every step keeps to it.",
    )
    one_trial: list[list[str]] = Field(
        default=[],
        description="Findings of different works that rest on the same people: two reports of one "
        "trial (the same authors, place and years), or a review and a trial it holds. Each group "
        "by its F-numbers; empty when there is none.",
    )
    steps: list[SizeStep] = Field(
        description="A like cause on a like outcome, with a comparison group first; a study of "
        "another setting counts and its step says how far it is. Empty when no row measured one."
    )
    left_out: list[LeftOut] = Field(
        description="Sizes in the table that look usable and were not used, each with why."
    )
    against_what_matters: str = Field(
        description="At most two short sentences to the person. The first says plainly whether "
        "to expect more than, less than or about the smallest difference they said is worth it, "
        "or that the studies do not agree on that; the second, how much that can be relied on."
    )
    trust: Literal["good", "fair", "weak", "none"]
    why: str = Field(description="Why it is trusted that far, or why there is none; one sentence.")


class Opening(BaseModel):
    """Something earlier studies leave open that these data can speak to."""

    kind: Literal["context", "conflict", "method", "measurement"]
    known: str = Field(description="What the studies cited have settled.")
    rests_on: list[str] = Field(description="The findings that show it: F1, F2 ...")
    open: str = Field(
        description="What is not known, in one general sentence that others would care about: "
        "never that nobody did it on this file, in this place or this year."
    )
    adds: str = Field(description="What this study would teach about it, with these columns.")
    question: str = Field(description="The question that would answer it, in one sentence.")
    columns: list[str]
    if_yes: str
    if_no: str
    repeats_the_question: bool = Field(
        description="Whether it only says the person's own question again."
    )


class Weighed(BaseModel):
    """The evidence table read as a whole."""

    closest: str = Field(description="The finding nearest to this comparison and outcome, or ''.")
    settled: str = Field(description="What the studies agree on, one or two plain sentences.")
    unsettled: str = Field(description="Where they are at odds or unsure, and what may explain it.")
    expected: Expected
    openings: list[Opening] = Field(description="At most 2, the one most worth doing first.")


WEIGH = """A study asks: {question}
It is a case of: {practice}.

Below stand what the person brings and the evidence table. Weigh the table \
as a careful researcher of this field.
Expected size: put each usable size in the outcome's own unit with numbers the person's file \
gives (its mean or its spread), so that it can be computed again. Use a row whose size is of a \
like cause on a like outcome, even from another setting; never a before-and-after change where a \
row with a comparison group exists. One step for a study, at most five, the nearest first: what \
people did before what they said they would do, which is left out when the other exists. Do not \
reach: a row on another cause gives no size, and no steps with trust none is a right answer. A \
size you leave out is named with why.
Openings: where the rows are at odds, unsure, or silent on a condition a mechanism makes likely, \
and where THESE columns and THIS way of forming the groups can say something. Better none than \
one that is there only because a column exists. Name no person, business or place. {language}"""


def before(about: str, rows: Sequence[Row]) -> str:
    """What the person brings and the evidence table, as the calls that weigh are given them."""
    return "\n".join(("WHAT THE PERSON BRINGS", about, "", "EVIDENCE TABLE",
                      *(r.said() for r in rows)))  # fmt: skip


async def weigh(ask: Ask, about: str, terms: Terms, rows: Sequence[Row], *, language: str = ""):
    """What the table settles, leaves open and makes one expect. Only rows that exist are cited."""
    made = await ask(WEIGH.format(
        question=terms.question, practice=terms.practice, language=language),
        Weighed, effort="medium", outside=before(about, rows))  # fmt: skip
    keys = {r.key for r in rows}
    openings = [o.model_copy(update={"rests_on": kept}) for o in made.openings[:2]
                if not o.repeats_the_question
                and (kept := [k for k in o.rests_on if k in keys])]  # fmt: skip
    return made.model_copy(update={
        "closest": made.closest if made.closest in keys else "", "openings": openings})  # fmt: skip


_SUM = re.compile(r"[\d.\s+\-*/()]+")


def computed(expression: str) -> float | None:
    """The value of an arithmetic expression of numbers; None for anything else."""
    text = expression.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    if not _SUM.fullmatch(text) or "**" in text or "//" in text or len(text) > 200:
        return None
    try:
        value = eval(text, {"__builtins__": {}}, {})  # noqa: S307 - digits and + - * / ( ) only
    except (SyntaxError, ZeroDivisionError, TypeError, ValueError):
        return None
    return float(value) if isinstance(value, int | float) else None


_NUMBER = re.compile(r"\d+(?:\.\d+)?|(?<!\d)\.\d+")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_SHARE = re.compile(r"(\d*\.?\d+)\s*-?\s*(?:%|per\s?cent|percentage|pp\b|phần trăm|điểm)", re.I)
#: numbers that only change a unit: shares, quarters, months, weeks, days, hours (of a week of
#: work too), powers of ten
UNITS = frozenset(map(float, (1, 2, 3, 4, 7, 10, 12, 24, 30, 40, 52, 60, 100, 365, 1000)))


def numbers(text: str) -> list[str]:
    return _NUMBER.findall(_THOUSANDS.sub("", text))


_P_VALUE = re.compile(r"\bp(?:\s*[- ]?values?)?\s*(?:[<>=≤≥]|of|was|is)+\s*\d*\.?\d+", re.I)


def _added(expression: str) -> list[str]:
    """The numbers of an expression that stand alone beside a plus or a minus."""
    terms = re.split(r"[+\-\u2212()]", expression)
    return [t.strip() for t in terms if len(terms) > 1 and _NUMBER.fullmatch(t.strip())]


@dataclass(frozen=True)
class Size:
    """A published size in this study's unit, computed by code."""

    step: SizeStep
    row: Row
    low: float
    high: float


def sizes(
    expected: Expected, rows: Sequence[Row], about: str
) -> tuple[list[Size], list[tuple[Row, str]]]:
    """The sizes whose arithmetic holds, and those left out, each with why. Each end starts from a
    number the finding gives as its effect and the paper's own text holds, no p-value; every other
    number in it is one of the person's file, no year, or changes a unit, which multiplies or
    divides and is never added. A study counts once, by the first step given of it: a second
    result of its own, of a subgroup say, is no second study, nor is another report of it."""
    by = {r.key: r for r in rows}
    own = [n for n in map(float, numbers(about)) if not (n.is_integer() and 1900 <= n <= 2100)]
    kept, out = [], []

    def of_the_file(n: str) -> bool:
        digits = len(n.partition(".")[2])
        return any(round(m, digits) == float(n) for m in own)

    for step in expected.steps:
        if (row := by.get(step.finding)) is None:
            continue
        low, high = computed(step.low), computed(step.high)
        said = _P_VALUE.sub(" ", f"{row.finding.effect} {row.finding.uncertainty}")
        text = {float(n) for n in numbers(row.read.text)}
        there = {float(n) for n in numbers(said) if float(n) in text}
        there |= {float(n) / 100 for n in _SHARE.findall(said) if float(n) in text}
        why = ""
        if low is None or high is None:
            why = "its arithmetic does not compute"
        for end in (numbers(step.low), numbers(step.high)):
            if not there & {float(n) for n in end}:
                why = why or "no number of its effect stands in the arithmetic"
            if odd := [n for n in end if float(n) not in there | UNITS and not of_the_file(n)]:
                why = why or f"{', '.join(odd)} is a number of neither the study nor the file"
        for end in (step.low, step.high):
            # a share taken from the whole (1 or 100) is the one change of unit that subtracts
            if any(float(n) not in there | {1, 100} and not of_the_file(n) for n in _added(end)):
                why = why or "a number that changes a unit was added or taken away"
        if why:
            out.append((row, why))
        elif all(s.row.read is not row.read for s in kept):
            if other := next((s for s in kept if _one_trial(expected, by, s.row, row)), None):
                out.append((row, f"{SAME_PEOPLE} {other.row.read.paper.title}"))
            else:
                kept.append(Size(step, row, *sorted((low, high))))
    return kept, out


#: why a size is left out that no arithmetic puts right
SAME_PEOPLE = "it rests on the same people as"


def _one_trial(expected: Expected, by: Mapping[str, Row], one: Row, other: Row) -> bool:
    """Whether the two rows' works are named together as reports of the same people."""
    a, b = one.read.paper.paper_id, other.read.paper.paper_id
    groups = ({by[k].read.paper.paper_id for k in group if k in by} for group in expected.one_trial)
    return any({a, b} <= group for group in groups)


class Look(BaseModel):
    finding: str
    says: Literal["more", "less", "no difference", "does not say"]
    its_size: bool = Field(
        description="Whether the numbers given are the size of that difference or the two levels "
        "it is made of; false for a p value, a count of people, or another comparison or outcome."
    )


class Looks(BaseModel):
    looks: list[Look]


LOOK = """Somebody asks: {question}
They say of each study below: above zero means {above}.

Read each passage by itself, from its own words only. Does the study say that this holds (more), \
the opposite (less), or that there is no difference? Mind which group is named first, and whether \
the passage counts the wanted outcome or its opposite, those who missed say. Then say whether the \
numbers listed with it are the size of that difference."""
#: characters of the text on each side of a passage that the second reader is shown
BESIDE = 400


async def looked(ask: Ask, terms: Terms, expected: Expected, kept: Sequence[Size]):
    """The sizes a second reader, who does not see what was computed, reads the other way round or
    as no size of this at all, each with why."""
    if not kept or not expected.above_zero:
        return []
    below = []
    for s in kept:
        text, quote = s.row.read.text, s.row.finding.quote
        at = max(0, text.find(quote))
        below.append(f"[{s.row.key}] {s.row.read.paper.title}\nPASSAGE "
                     f"{text[max(0, at - BESIDE) : at + len(quote) + BESIDE]}\nNUMBERS "
                     f"{', '.join(dict.fromkeys(numbers(s.row.finding.effect)))}")  # fmt: skip
    made = await ask(LOOK.format(question=terms.question, above=expected.above_zero), Looks,
                     effort="medium", outside="\n\n".join(below))  # fmt: skip
    said = {x.finding.strip("[]"): x for x in made.looks}
    wrong = []
    for s in kept:
        look, middle = said.get(s.row.key), (s.low + s.high) / 2
        if look is None:
            continue
        if (look.says == "more" and middle < 0) or (look.says == "less" and middle > 0):
            wrong.append((s, "a second reader takes its direction the other way round"))
        elif not look.its_size:
            wrong.append((s, "a second reader does not take its numbers as the size of this"))
    return wrong


class Placed(BaseModel):
    """What becomes of each study given: a step, or why it gives none."""

    steps: list[SizeStep]
    left_out: list[LeftOut]


PLACE = """A study asks: {question}
Above zero means: {above}. Its unit is: {unit}.

Below stand what the person brings and some studies that measured a size, each with its findings. \
Judge every study by itself, whatever the others found and whether its result is large, small, \
null or the other way round. When what it sets against what is like this question's two sides, on \
a like outcome, give one step that puts its size in the unit, from another setting too, a trial \
above all. When either side or the outcome is another thing (one side against nothing at all is \
not one side against the other), leave it out and say in a few words what differs. None is passed \
over in silence. Where a step was refused, put it right with numbers that are there, or leave it \
out with why. {language}"""
#: studies one call judges
PLACED_AT_ONCE = 5


class Told(BaseModel):
    """What the sizes say together, once code has computed them."""

    one_trial: list[list[str]] = Expected.model_fields["one_trial"]
    against_what_matters: str = Expected.model_fields["against_what_matters"]
    trust: Literal["good", "fair", "weak", "none"]
    why: str = Expected.model_fields["why"]


TELL = """A study asks: {question}
Above zero means: {above}. The unit is: {unit}.

Below stand what the person brings and every published size that could be put in that unit, as \
code computed it. Say what they let the person expect. Studies that point both ways are said to, \
and one far from the rest is no reason to leave the others. {language}"""


def unsaid(expected: Expected, rows: Sequence[Row]) -> list[str]:
    """The rows that give a size, one for a study, of the studies ``expected`` neither uses nor
    leaves out by name: a range is not chosen by silence."""
    by = {r.key: r.read.paper.paper_id for r in rows}
    said = {by.get(x.finding) for x in [*expected.steps, *expected.left_out]}
    first: dict[str, str] = {}
    for r in rows:
        if "size" in r.finding.answers and numbers(r.finding.effect):
            first.setdefault(r.read.paper.paper_id, r.key)
    return [key for paper, key in first.items() if paper not in said]


async def sized(
    ask: Ask, about: str, terms: Terms, weighed: Weighed, rows: Sequence[Row], *,
    language: str = "", second: Ask | None = None, limits: list[str] | None = None,
) -> tuple[Weighed, list[Size], list[tuple[Row, str]]]:  # fmt: skip
    """The sizes whose arithmetic holds and whose direction a second reader finds in the passage
    too. Every study that measured one and was refused or not spoken of is judged once more, a
    few in a call; what is said of them all is said of the sizes that hold."""

    async def checked(expected: Expected) -> tuple[list[Size], list[tuple[Row, str]]]:
        kept, refused = sizes(expected, rows, about)
        try:
            wrong = await looked(second or ask, terms, expected, kept)
        except Exception as error:  # noqa: BLE001 - the sizes stand, and that nobody looked is said
            if limits is not None:
                limits.append(f"no second reader checked the direction of the sizes: {error}")
            return kept, refused
        out = {s.row.key for s, _ in wrong}
        return ([s for s in kept if s.row.key not in out],
                [*refused, *((s.row, why) for s, why in wrong)])  # fmt: skip

    def undone(refused: Sequence[tuple[Row, str]]) -> list[tuple[Row, str]]:
        return [(row, why) for row, why in refused if not why.startswith(SAME_PEOPLE)]

    given = weighed.expected
    kept, refused = await checked(given)
    by, silent = {r.key: r for r in rows}, unsaid(given, rows)
    if not (undone(refused) or silent):
        return weighed, kept, refused
    why = {row.key: said for row, said in undone(refused)}
    fine = {s.row.key for s in kept}
    left = list(dict.fromkeys([*(k for k in why if k not in fine), *silent]))
    parts = [left[i : i + PLACED_AT_ONCE] for i in range(0, len(left), PLACED_AT_ONCE)]
    asked = {"question": terms.question, "above": given.above_zero or "more on the first side",
             "unit": given.unit, "language": language}  # fmt: skip

    async def place(part: Sequence[str]) -> Placed:
        papers = {by[k].read.paper.paper_id for k in part}
        shown = [r for r in rows if r.read.paper.paper_id in papers]
        below = "\n".join((before(about, shown), "REFUSED",
                           *(f"{k}: {why[k]}" for k in part if k in why)))  # fmt: skip
        try:
            made = await ask(PLACE.format(**asked), Placed, effort="medium", outside=below)
        except Exception as error:  # noqa: BLE001 - the sizes that hold stand without the others
            if limits is not None:
                limits.append(f"{len(part)} studies that measured a size were not judged: {error}")
            return Placed(steps=[], left_out=[])
        ours = {r.key for r in shown}
        return Placed(steps=[s for s in made.steps if s.finding in ours],
                      left_out=[x for x in made.left_out if x.finding in ours])  # fmt: skip

    placed = await asyncio.gather(*(place(part) for part in parts))
    held = [s.step for s in kept]
    given = given.model_copy(update={
        "steps": [*held, *(s for made in placed for s in made.steps)],
        "left_out": [*given.left_out, *(x for made in placed for x in made.left_out)]})  # fmt: skip
    kept, refused = await checked(given)
    refused += [(by[k], "it measured a size, and nobody said why it is left out")
                for k in unsaid(given, rows)]  # fmt: skip
    said = Told(against_what_matters="", trust="weak" if kept else "none", why="")
    if kept:
        below = "\n".join((
            "WHAT THE PERSON BRINGS", about, "", "SIZES",
            *(f"{s.low:.4g} to {s.high:.4g} | {s.row.said()} | {s.step.how}"
              for s in kept)))  # fmt: skip
        try:
            said = await ask(TELL.format(**asked), Told, effort="medium", outside=below)
        except Exception as error:  # noqa: BLE001
            if limits is not None:
                limits.append(f"nobody said what the sizes let one expect: {error}")
    given = given.model_copy(update=said.model_dump())
    _, twice = sizes(given.model_copy(update={"steps": [s.step for s in kept]}), rows, about)
    out = {row.key for row, _ in twice}
    return (weighed.model_copy(update={"expected": given}),
            [s for s in kept if s.row.key not in out], [*refused, *twice])  # fmt: skip


# ---- brought under fire -------------------------------------------------------------------------


class Against(Named):
    weight: Literal["answers it", "answers part", "near"]


class Attack(BaseModel):
    names_tried: list[str]
    against: list[Against] = Field(
        description="At most 8 studies, strongest first, only ones really found."
    )
    verdict: Literal["answered already", "partly answered", "stands"]
    left: str = Field(description="What is still open after these studies; '' when nothing.")


class Missing(BaseModel):
    papers: list[Named] = Field(
        description="At most 8 studies, the one that matters most first, only ones really found."
    )


class Rewritten(BaseModel):
    drop: bool = Field(description="True when nothing left would teach others anything.")
    why: str
    opening: Opening | None = None


ATTACK = """Somebody wants to build a study on a claim that something is NOT known. The claim \
and the nearest studies already known stand below.

Your only job is to bring it down, as a hostile reviewer who knows the field.
1. Say to yourself what practice, cause and outcome this is a case of, and by what other names \
other fields (economics, marketing, medicine, education, engineering, psychology) study it.
2. Search under those names, not the claim's own words: randomised trials and meta-analyses \
first, then natural experiments, then large observational studies, also in neighbouring settings \
where the same cause works on the same kind of outcome.
3. Read what comes back, change your words, search again. Use up to 6 searches; stop when two in \
a row bring nothing nearer."""
APART = """A study asks: {question}
It is a case of: {practice}.

You will referee it, and you know nothing of what its authors read. With your own searches of the \
web, up to 6, under the names each field uses, find the studies that any review of this question \
must hold: first one or a meta-analysis that finds nothing, much less or the opposite; then the \
ones that measured this comparison best, or on the most people; then a landmark no reader of this \
field would leave out."""
REWRITE = """An idea for a study was attacked. Below stand the idea, the studies brought against \
it, what the attacker says is left, what the person brings and the evidence table.

Rewrite the idea so that each study that was read is already granted: say what they settled, and \
place the claim where they leave real doubt that these columns can speak to. A study nobody could \
open is a lead: it settles nothing by its title. Do not save the idea by shrinking it \
to this place, this year or a rare group, nor by asking whether it differs between two kinds of \
the thing when no study or mechanism in the table says why it would: when only that is left, \
drop it. Change the question \
with the claim, and cite the rows that show what is known, the new ones too. {language}"""

#: what became of an idea: answered by a study that was read; standing with what was found granted;
#: given up, since what is left would teach nobody; not tested, since nobody could look; not
#: finished, since a step gave no answer
Status = Literal["answered", "stands", "dropped", "untested", "unfinished"]


@dataclass
class Tested:
    """An opening after somebody tried to bring it down."""

    first: Opening
    opening: Opening | None
    attack: Attack | None
    status: Status
    why: str = ""


async def attack(
    ask: Ask, terms: Terms, opening: Opening, rows: Sequence[Row]
) -> Attack | None:  # fmt: skip
    """The studies that answer what ``opening`` says is not known; None when nobody could look."""
    by = {r.key: r for r in rows}
    near = "\n".join(f"{by[k].read.paper.title}: {scrubbed(terms, by[k].finding.claim)}"[:260]
                     for k in opening.rests_on)  # fmt: skip
    try:
        return await ask(
            ATTACK, Attack, web=True, effort="low",
            outside=f"THE CLAIM: {scrubbed(terms, opening.open)}\nKNOWN\n{near}",
        )
    except Exception:  # noqa: BLE001 - an idea nobody could test is said to be untested
        return None


async def apart(ask: Ask, terms: Terms, limits: list[str], second: Ask | None) -> list[Named]:
    """The studies a referee names who sees nothing of the review: ``second``, on another model,
    where that one can search the web."""
    prompt, why = APART.format(question=terms.question, practice=terms.practice), None
    for one in (second, ask):
        if one is None:
            continue
        try:
            return (await one(prompt, Missing, web=True)).papers[:8]
        except Exception as error:  # noqa: BLE001
            why = error
    limits.append(f"nobody looked for the studies apart from the review: {why}")
    return []


async def rewrite(
    ask: Ask, about: str, opening: Opening, found: Attack, rows: Sequence[Row],
    read: Mapping[str, str], *, language: str = "",
) -> Tested:  # fmt: skip
    """``opening`` with what was brought against it granted, or dropped. ``read``: the row of each
    study that was read, by the key of its title."""
    against = "\n".join(
        f"- {a.title} ({a.year or 'no year'}), {a.weight}: "
        + (f"read, {read[key]} in the table" if (key := title_key(bare(a.title))) in read
           else f"not opened; the attacker says: {a.found}") for a in found.against
    )  # fmt: skip
    below = "\n".join((
        "THE IDEA", opening.model_dump_json(), "STUDIES BROUGHT AGAINST IT", against or "none",
        "WHAT THE ATTACKER SAYS IS LEFT", found.left, before(about, rows)))  # fmt: skip
    made = await ask(
        REWRITE.format(language=language), Rewritten, effort="medium", outside=below
    )
    keys, new = {r.key for r in rows}, made.opening
    if new is not None:
        new = new.model_copy(update={"rests_on": [k for k in new.rests_on if k in keys]})
    stands = not made.drop and new is not None and bool(new.rests_on) and (
        not new.repeats_the_question)  # fmt: skip
    return Tested(opening, new if stands else None, found,
                  "stands" if stands else "dropped", made.why)  # fmt: skip


# ---- the whole of it ----------------------------------------------------------------------------


@dataclass
class Outcome:
    """What a survey made, for whoever puts it on the record."""

    found: Found
    reads: list[Read] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    weighed: Weighed | None = None
    sizes: list[Size] = field(default_factory=list)
    #: sizes that are not in the range, each with why
    unsized: list[tuple[Row, str]] = field(default_factory=list)
    tested: list[Tested] = field(default_factory=list)
    limits: list[str] = field(default_factory=list)
    #: studies a referee named who had seen nothing of the review, and those of them already read
    apart: int = 0
    held: int = 0


async def run(
    ask: Ask, port: Any, fetch: Fetch, about: str, *, sources: Collection[str] | None = None,
    year_min: int = 0, web: bool = True, language: str = "",
    searched: Callable[[Found], Awaitable[None]] | None = None,
    found: Found | None = None, admitted: Collection[str] | None = None,
    second: Ask | None = None, own: Sequence[Paper] = (),
) -> Outcome:  # fmt: skip
    """Search, open the papers worth it and read the next ones by their abstracts, weigh them, and
    try to bring down the ideas they leave open; a referee who sees nothing of it names meanwhile
    the studies it must hold. Then weigh again with what that brought. ``second``: another model,
    which referees and reads the sizes a second time. ``own``: the papers
    the person holds (``own_papers``), read whatever the choice says, approved or not.
    ``web``: whether the open web may be searched; without it nobody looks again, and that is
    said. ``searched`` is told when the papers are found, before they are read.
    ``found`` with ``admitted``: a search made before, and the papers of it that may be read."""
    if found is None:
        found = await search(ask, port, await terms_of(ask, about), sources=sources,
                             year_min=year_min, web=web)  # fmt: skip
    out, terms = Outcome(found), found.terms
    held = take_own(found, own)
    if searched is not None:
        await searched(found)
    chosen = [found.papers[i] for i in dict.fromkeys([*held, *(
        await pick(ask, found, CHOSEN) if admitted is None
        else [i for i, p in found.papers.items()
              if i in admitted and not p.is_retracted])])]  # fmt: skip

    async def reading(papers: Sequence[Paper]) -> list[Read]:
        return await read_all(ask, fetch, terms, papers,
                              language=language, limits=out.limits)  # fmt: skip

    referee = asyncio.create_task(apart(ask, terms, out.limits, second)) if web else None
    try:
        after = chosen[OPENED:]
        out.reads, skims = await asyncio.gather(
            reading(chosen[:OPENED]),
            skim(ask, terms, [p for p in after if p.abstract], language=language,
                 limits=out.limits),
        )  # fmt: skip
        # one with no abstract is known by its title alone until it is opened
        waiting = [p for p in after if not p.abstract]
        waiting = [r.paper for r in skims if gives_size(r)] + waiting
        for i in range(0, min(MORE, len(waiting)), WAVE):
            wave = await reading(waiting[i : min(MORE, i + WAVE)])
            out.reads += wave
            if not any(r.depth == "full_text" and gives_size(r) for r in wave):
                break
        if web:
            out.reads = await opened(
                ask, fetch, terms, out.reads, language=language, limits=out.limits
            )
        tried = {r.paper.paper_id for r in out.reads}
        out.reads += [r for r in skims if r.paper.paper_id not in tried]
    except BaseException:
        if referee is not None:
            referee.cancel()
        raise
    lacking = await referee if referee is not None else []
    out.rows = table(out.reads)
    if not out.rows:
        return out
    try:
        out.weighed = await weigh(ask, about, terms, out.rows, language=language)
    except Exception as error:  # noqa: BLE001 - the evidence read stands without its summary
        out.limits.append(f"the evidence was not weighed: {error}")
        return out

    openings = out.weighed.openings
    attacks: list[Attack | None] = [None] * len(openings)
    if web:
        attacks = await asyncio.gather(*(attack(ask, terms, o, out.rows) for o in openings))
    else:
        out.limits.append("nobody looked for the studies apart from the review: no web search")
    named = [a for tried in attacks if tried for a in tried.against if a.weight != "near"]
    ids = await take_named(port, found, [*named[:6], *lacking], sources=sources)
    await abstracts(port, found, sources=sources)
    known = {r.paper.paper_id for r in out.reads}
    theirs = {title_key(bare(p.title)) for p in lacking}
    out.apart = len(theirs)
    out.held = sum(i in known for i in {ids[k] for k in theirs if k in ids})
    new = [p for i in dict.fromkeys(ids.values())
           if i not in known and not (p := found.papers[i]).is_retracted]  # fmt: skip
    if new and admitted is not None:
        out.limits.append(
            "found after the papers were approved, and not read: " + "; ".join(p.title for p in new)
        )
        new = []
    more = await reading(new)
    out.reads += more
    if added := table(more, start=len(out.rows) + 1):
        out.rows += added
    # a second index may know of a retraction the first did not tell of
    if withdrawn := [r for r in out.reads if found.papers[r.paper.paper_id].is_retracted]:
        out.limits += [f"retracted, and left out: {r.paper.title}" for r in withdrawn]
        out.reads = [r for r in out.reads if r not in withdrawn]
        out.rows = [r for r in out.rows if r.read not in withdrawn]
    rows: dict[str, str] = {}
    for r in reversed(out.rows):
        rows[r.read.paper.paper_id] = r.key
    read = {key: rows[i] for key, i in ids.items() if i in rows}

    async def weighed_again() -> None:
        if added or withdrawn:
            try:
                out.weighed = await weigh(ask, about, terms, out.rows, language=language)
            except Exception as error:  # noqa: BLE001
                titles = "; ".join(dict.fromkeys(r.read.paper.title for r in added))
                out.limits.append(f"the summary was written before these were read: {titles}")
                out.limits.append(f"the evidence was not weighed again: {error}")

    async def again(opening: Opening, tried: Attack | None) -> Tested:
        if tried is None:
            return Tested(opening, opening, None, "untested",
                          "nobody could look for an answer elsewhere")  # fmt: skip
        by = [a.title for a in tried.against
              if a.weight == "answers it" and title_key(bare(a.title)) in read]  # fmt: skip
        try:
            made = await rewrite(ask, about, opening, tried, out.rows, read, language=language)
            # the attacker's word is not enough: who weighs what that study found gives it up too
            if made.status == "dropped" and tried.verdict == "answered already" and by:
                why = f"answered by {'; '.join(by)}"
                return dataclasses.replace(made, status="answered", why=why)
            return made
        except Exception as error:  # noqa: BLE001
            return Tested(opening, None, tried, "unfinished",
                          f"what was found was not weighed: {error}")  # fmt: skip

    _, *out.tested = await asyncio.gather(
        weighed_again(), *(again(o, a) for o, a in zip(openings, attacks, strict=True))
    )
    out.weighed, out.sizes, out.unsized = await sized(
        ask, about, terms, out.weighed, out.rows, language=language, second=second,
        limits=out.limits,
    )  # fmt: skip
    return out
