"""The tool that proposes who published the data: a DOI the researcher's documentation names, with
the passage that names it, and what DataCite states of that DOI. A proposal is not a fact: it goes
into the provenance question with its source, and only the researcher's approval confirms it. Only
the DOI leaves the stage, and not at all for data that stays local or has strict disclosure."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import httpx
from logos_contract.actions import ActionGroup, ActionType
from logos_discovery.pipeline import public_client
from logos_discovery.sources.datacite import Record, lookup
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset import documents, local
from logos_dataset.workspace import PRIMARY, put, sources_of

DATA_SOURCE = "data_source"
PROPOSE_DATA_SOURCE = ActionType(
    name="dataset.propose_data_source", group=ActionGroup.content_judgment
)

_SUMMARY = (
    "Propose where the data was published, from a DOI the documentation names. Read the documents "
    "with read_document first, then send the DOI and the exact passage that names it. Code looks "
    "the DOI up at DataCite (the DOI alone is sent, and nothing for local or strict-disclosure "
    "data) and proposes the creators, the release, the licence, the address and a citation it "
    "composes itself. The researcher confirms or corrects the proposal at the provenance question. "
    "A DOI the researcher typed needs no passage (leave quote out). When neither the documents "
    "nor the researcher name a DOI, do not call this tool."
)
_EXAMPLE = (
    'propose_data_source(doi="10.24432/C5TG6P", quote="Please cite: P. Cortez and A. Silva, '
    'Using data mining to predict secondary school student performance, 2008.")'
)
_DOI = re.compile(r"^10\.\d{4,9}/\S+$")
_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)\s*", re.IGNORECASE)


class ProposeArgs(BaseModel):
    doi: str
    quote: str = ""


def _normal(doi: str) -> str:
    return _PREFIX.sub("", doi.strip()).rstrip(".,;)")


normal_doi = _normal


def uploaded(ws: Any) -> bool:
    """True when the primary source is a file the researcher brought: not found by the agent in a
    repository and not carrying a DOI of its own."""
    primary = next((s for s in sources_of(ws) if s["id"] == PRIMARY), None)
    return primary is not None and primary.get("origin") != "public" and not primary.get("doi")


class _Call:
    def __init__(
        self, ws: Any, doi: str, quote: str, min_chars: int, said: Sequence[str] = ()
    ) -> None:
        self.ws, self.doi, self.quote, self.min_chars = ws, doi, quote, min_chars
        self.said = said  # words the researcher typed that the decision log does not hold yet


def _shape(call: _Call) -> str | None:
    return None if _DOI.match(call.doi) else f"'{call.doi}' is not a DOI (10.xxxx/...)"


def typed_words(ws: Any) -> list[str]:
    """What the researcher typed: their words at the questions of the stage, the problem they
    gave and what they said they will do with the result."""
    intent = ws.get("intent") or {}
    brief = [intent.get("objective"), intent.get("problem"), intent.get("intent_text")]
    said = ws.researcher_words(with_approved=True)
    return [*said, *(t for t in brief if isinstance(t, str) and t)]


def _typed(call: _Call) -> bool:
    """True when the researcher typed this DOI themselves: it is their fact, so no document has to
    name it. It still goes through the DataCite lookup."""
    doi = call.doi.lower()
    heard = [*typed_words(call.ws), *call.said]
    return any(doi in documents._flat(words).lower() for words in heard)


def _named(call: _Call) -> str | None:
    if _typed(call):
        return None
    if call.doi.lower() not in documents._flat(call.quote).lower():
        return "the passage does not hold the DOI"
    return documents.quote_refusal(call.ws, call.quote, call.min_chars)


RULES = (
    ToolRule("The doi is a DOI.", _shape, "send the DOI as the documentation writes it"),
    ToolRule(
        "The DOI is one the researcher typed, or the passage is copied exactly from a document "
        "read_document gives, and it holds the DOI.",
        _named,
        "copy the passage that holds the DOI again from read_document",
    ),
)


def _surname(name: str) -> str:
    return name.split(",")[0].strip()


def citation_of(record: Record) -> str:
    """The citation code composes from the record: Author, year. Title. Publisher. DOI."""
    head = _surname(record.creators[0]) if record.creators else ""
    if len(record.creators) > 1:
        head += " et al."
    lead = ", ".join(x for x in (head, str(record.year) if record.year else "") if x)
    link = f"https://doi.org/{record.doi}"
    return ". ".join(x for x in (lead, record.title, record.publisher, link) if x)


def fields_of(record: Record) -> dict[str, str]:
    """The provenance parts a DataCite record states."""
    found = {
        "doi": record.doi,
        "created_by": "; ".join(record.creators),
        "release": record.version or "",
        "licence": record.license or "",
        "source_url": record.url,
        "citation": citation_of(record),
    }
    return {part: text for part, text in found.items() if text}


def _may_look_up(ctx: RunContext) -> str | None:
    """Why no lookup is made for this data, or None when one may be."""
    if local.is_local(ctx):
        return "the data stays on the researcher's machine, so nothing was looked up"
    if local.dataset_info(ctx).get("disclosure") == "strict":
        return "the data has strict disclosure, so nothing was looked up"
    return None


def _propose(ctx: RunContext, args: Any) -> dict[str, Any]:
    given = args if isinstance(args, ProposeArgs) else ProposeArgs.model_validate(args)
    return propose_from(ctx, current_workspace(), given)


def propose_from(
    ctx: RunContext, ws: Any, given: ProposeArgs, said: Sequence[str] = ()
) -> dict[str, Any]:
    """Propose the data source of a DOI: the tool's body, for code that holds a DOI the researcher
    typed (``said`` are words of theirs the decision log does not hold yet)."""
    doi = _normal(given.doi)
    call = _Call(ws, doi, given.quote, ctx.settings.quote_min_chars, said)
    if found := violations(RULES, call):
        return observation(found)
    if _typed(call):
        named = "the DOI you gave in your own words"
    else:
        evidence = documents.evidence_of(ws, given.quote)
        named = f'the documentation names it: "{evidence["quote"]}" ({evidence["locator"]})'
    fields = {"doi": doi, "source_url": f"https://doi.org/{doi}"}
    sources = dict.fromkeys(fields, named)
    structured: dict[str, Any] = {}
    note = _may_look_up(ctx)
    if note is None:
        try:
            with public_client() as client:
                record = lookup(client, doi)
        except (httpx.HTTPError, OSError, ValueError, KeyError) as error:
            note = f"DataCite could not be read ({type(error).__name__}); the DOI is as named"
            structured = {"lookup_failed": True}
        else:
            if record is None or record.kind != "Dataset":
                note = "DataCite holds no dataset record of this DOI; it is as named"
                structured = {"lookup_failed": True}
            else:
                fields = fields_of(record)
                sources = dict.fromkeys(fields, f"the DataCite record of {doi} ({record.url})")
                structured = {"creators": list(record.creators), "year": record.year}
    held = {"doi": doi, "fields": fields, "sources": sources, "note": note, **structured}
    put(ws, DATA_SOURCE, held, Actor.agent)
    return accepted(proposed=sorted(fields), **({"note": note} if note else {}))


def data_source_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_data_source",
                describe(_SUMMARY, RULES, [_EXAMPLE]),
                ProposeArgs,
                _propose,
                mutates=True,
            ),
            PROPOSE_DATA_SOURCE.name,
        )
    ]
