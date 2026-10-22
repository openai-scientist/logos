"""A bench case: what a real paper tells us, derived by code only (no model writes a case)."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from logos_contract.case import Intent, IntentKind, Problem, ResearchCase
from logos_hypothesis.literature.models import normalise_doi
from logos_hypothesis.literature.providers.openalex import reconstruct_abstract
from pydantic import BaseModel

#: A sentence ends at . ! ? before a capital letter, digit or opening mark.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
CLAIM_MARKERS = ("we show", "we find", "outperform", "improve")

#: Known benchmark and dataset names. A match is a weak signal: a name in an abstract does not
#: mean the paper's evidence depends on it.
KNOWN_DATASETS = (
    "ImageNet", "CIFAR-10", "CIFAR-100", "MNIST", "COCO", "GLUE", "SuperGLUE", "SQuAD",
    "MMLU", "GSM8K", "HumanEval", "MBPP", "SWE-bench", "BigCodeBench", "Defects4J",
    "CodeSearchNet", "LiveCodeBench", "HellaSwag", "TruthfulQA", "WikiText", "OpenWebText",
    "LAION", "CodeXGLUE", "BIG-Bench", "Codeforces", "Spider", "WMT", "CNN/DailyMail",
    "Natural Questions", "TriviaQA", "MATH", "ARC", "WinoGrande", "BBH", "Vul4J", "BugsInPy",
    "ManyBugs", "QuixBugs", "DevEval", "ClassEval", "RepoBench", "CrossCodeEval",
)  # fmt: skip


class Reference(BaseModel):
    openalex_id: str
    doi: str = ""
    title: str = ""
    year: int = 0


class Target(BaseModel):
    openalex_id: str
    doi: str = ""
    title: str
    date: date


class Datasets(BaseModel):
    names: list[str]
    #: Extracted by a name list from the abstract only.
    weak: bool = True


class Case(BaseModel):
    id: str
    #: ``ml`` or ``se``.
    area: str
    topic: str
    #: The day before the target paper appeared: the search may not see anything newer.
    published_before: date
    gold_references: list[Reference]
    target: Target
    #: The abstract's main claim. Searched without the date filter, ``target`` should test it.
    novelty_claim: str
    datasets: Datasets


def research_case(case: Case, domains: list[str]) -> dict[str, Any]:
    """The settled research case a stage receives in ``inputs.params.case`` for a bench case: the
    case topic is the problem, nothing else is given."""
    return ResearchCase(
        status="settled",
        intent=Intent(
            kind=IntentKind.compare,
            text="Benchmark case: compare methods and generate testable hypotheses for this topic",
        ),
        problem=Problem(text=case.topic),
        domains=domains,
    ).model_dump(mode="json")


def short_id(openalex_url: str) -> str:
    """``https://openalex.org/W123`` -> ``W123``."""
    return openalex_url.rstrip("/").rsplit("/", 1)[-1]


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BREAK.split(" ".join(text.split())) if s.strip()]


def claim_sentence(sentences: list[str]) -> str:
    """The first sentence with a claim marker; else the second sentence (the first if alone)."""
    for sentence in sentences:
        lowered = sentence.lower()
        if any(marker in lowered for marker in CLAIM_MARKERS):
            return sentence
    return sentences[1] if len(sentences) > 1 else sentences[0]


def extract_datasets(abstract: str) -> list[str]:
    """Known dataset names found in the abstract, in list order."""
    found = []
    for name in KNOWN_DATASETS:
        if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", abstract):
            found.append(name)
    return found


def make_topic(title: str, first_sentence: str) -> str:
    title = " ".join(title.split())
    joiner = " " if title.endswith((".", "?", "!")) else ". "
    return f"{title}{joiner}{first_sentence}"


def work_date(work: dict[str, Any]) -> date | None:
    try:
        return date.fromisoformat(str(work.get("publication_date") or ""))
    except ValueError:
        return None


def build_case(work: dict[str, Any], references: list[dict[str, Any]], area: str) -> Case:
    """The case of one OpenAlex work and its referenced works. Raises ValueError when the work
    cannot make one (no date, no title, fewer than two abstract sentences)."""
    published = work_date(work)
    title = " ".join(str(work.get("title") or "").split())
    sentences = split_sentences(reconstruct_abstract(work.get("abstract_inverted_index")))
    if published is None or not title or len(sentences) < 2:
        raise ValueError(f"{work.get('id')}: no date, title or two abstract sentences")
    abstract = " ".join(sentences)
    wid = short_id(str(work["id"]))
    return Case(
        id=f"{area}-{wid}",
        area=area,
        topic=make_topic(title, sentences[0]),
        published_before=published - timedelta(days=1),
        gold_references=[
            Reference(
                openalex_id=short_id(str(ref["id"])),
                doi=normalise_doi(str(ref.get("doi") or "")),
                title=" ".join(str(ref.get("title") or "").split()),
                year=int(ref.get("publication_year") or 0),
            )
            for ref in references
        ],
        target=Target(
            openalex_id=wid,
            doi=normalise_doi(str(work.get("doi") or "")),
            title=title,
            date=published,
        ),
        novelty_claim=claim_sentence(sentences),
        datasets=Datasets(names=extract_datasets(abstract)),
    )
