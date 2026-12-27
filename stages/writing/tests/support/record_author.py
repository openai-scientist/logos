"""The scripted author on a record other than the dropout fixture.

:class:`~tests.support.author.Author` copies a statement's text, which a writer never does, and
names the fixture's own analysis and hypothesis. Here it says a statement of the record in words
that carry no id of it, keeps a sentence short, prints a value where its task asks for one, and
finds the record's own results. The references are those the record's literature cards name."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import unquote

import httpx
from logos_contract import ModelConfig, ModelRole
from logos_engine import UsageMeter

from . import author
from .author import Author, AuthorFactory
from .data import FakeSources

#: An analysis named by its id, outside a mark.
BARE_ID = re.compile(r"(?<![\w{.#-])A\d+[a-z]?(?![\w}-])")
MARK = re.compile(r"\{\{.*?\}\}")
PIECE = re.compile(r"\{\{.*?\}\}[.,;:]?|\[@.*?\][.,;:]?|\S+")
LONGEST = 40


def _short(text: str) -> str:
    """At most ``LONGEST`` words, with every citation the rest held."""
    parts = PIECE.findall(text)
    if len(parts) <= LONGEST:
        return text
    cites = [x.rstrip(".,;:") for x in parts[LONGEST:] if x.startswith("[@")]
    return " ".join([*parts[:LONGEST], *cites]).rstrip(".,;:") + "."


def _without_ids(answer: Any) -> Any:
    if isinstance(answer, dict):
        text = answer.get("text")
        if isinstance(text, str) and BARE_ID.search(MARK.sub(" ", text)):
            answer["text"] = "No recheck of a planned analysis changed what that analysis found."
        for v in answer.values():
            _without_ids(v)
    elif isinstance(answer, list):
        for v in answer:
            _without_ids(v)
    return answer


class RecordAuthor(Author):
    def _statements(self, task: dict) -> dict:
        out = super()._statements(task)
        for s in out["statements"]:
            if s["text"].startswith("The study reports "):
                s["text"] = author._bare(self.script)
        return out

    def _section(self, task: dict) -> dict:
        return _without_ids(super()._section(task))

    def _front(self, task: dict) -> dict:
        out = super()._front(task)
        held = re.findall(r"([\w.\-]+) = ", "; ".join(task.get("ledger", [])))
        if "A1" not in held:
            verdict = next(k for k in held if k.endswith(".verdict"))
            # the comparison that decides a hypothesis is the first the record prints as such
            result = next(k[:-3] for k in held if re.fullmatch(r"A3[a-z]?\.ci", k))
            out["abstract"] = (
                out["abstract"]
                .replace("{{A1}} {{A1.ci}}", f"{{{{{result}}}}} {{{{{result}.ci}}}}")
                .replace("{{H1.verdict}}", f"{{{{{verdict}}}}}")
            )
        return out

    def _free_section(self, task: dict) -> dict:
        out = _without_ids(super()._free_section(task))
        said = [x for p in out["paragraphs"] for x in p["sentences"]]
        self._own_words(said)
        self._in_place(task["section"]["heading"], said)
        self._print_what_must_be(task, said)
        return out

    def _own_words(self, said: list[dict]) -> None:
        opened: dict[str, int] = {}
        openings = iter(author.TURNS)
        for x in said:
            text = _short(x["text"])
            if any(y.startswith("W-") for y in x["statements"]) and "assum" not in text:
                text = "We assume that " + text[:1].lower() + text[1:]
            head = " ".join(text.lower().split()[:3])
            opened[head] = opened.get(head, 0) + 1
            if opened[head] > 2:
                text = f"{next(openings)} {text[:1].lower()}{text[1:]}"
            x["text"] = text

    def _in_place(self, heading: str, said: list[dict]) -> None:
        """What another section says in its own words is said anew here."""
        elsewhere = {
            "Limitations": r"C\d",
            "Introduction": r"H\d+[a-z]?|O1|C\d",
            "Conclusion": r"H\d+[a-z]?|O1|C\d",
        }.get(heading)
        for x in said:
            if elsewhere and any(re.fullmatch(elsewhere, y) for y in x["statements"]):
                x["text"] = author._bare(self.script)

    def _print_what_must_be(self, task: dict, said: list[dict]) -> None:
        keys = {y["statement_id"]: y.get("keys", []) for y in task["statements"]}
        for asked in task.get("must_print", []):
            for group in asked["print_one_of_each"]:
                key = group[0].strip("{}")
                home = next(
                    (x for x in said if any(key in keys.get(y, []) for y in x["statements"])),
                    said[0],
                )
                if key not in home["text"]:
                    home["text"] = f"{home['text'].rstrip('.')}, from a value of {group[0]}."


class RecordAuthorFactory(AuthorFactory):
    def __call__(self, role: ModelRole, config: ModelConfig, usage: UsageMeter, settings=None):
        return RecordAuthor(role, self.script)


class CardSources(FakeSources):
    """Crossref as the literature cards of a record describe it: the title, and the sentence the
    card quotes as the abstract. Every other lookup finds nothing."""

    def __init__(self, evidence: dict):
        super().__init__()
        self.cards = {c["doi"].lower(): c for c in evidence["cards"] if c.get("doi")}

    def __call__(self, url: str, params: dict[str, str]) -> httpx.Response:
        works = "https://api.crossref.org/works/"
        if not url.startswith(works):
            return super().__call__(url, params)
        request = httpx.Request("GET", url, params=params)
        doi = unquote(url.removeprefix(works)).lower()
        if doi not in self.cards:
            return httpx.Response(404, request=request)
        letter = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[sorted(self.cards).index(doi) % 26]
        card = self.cards[doi]
        work = {
            "title": [card["title"]],
            "author": [{"family": f"Author{letter}", "given": "A."}, {"family": "Second"}],
            "issued": {"date-parts": [[2020]]},
            "type": "journal-article",
            "container-title": ["A Journal"],
            "volume": "7",
            "page": "1-10",
            "abstract": f"<jats:p>{card.get('findings') or ''}</jats:p>",
        }
        return httpx.Response(200, json={"message": work}, request=request)
