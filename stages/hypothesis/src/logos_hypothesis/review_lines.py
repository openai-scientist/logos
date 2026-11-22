"""What the question at the end of the stage shows of the literature the review read: the counts of
the search and each included paper with what its card says of each exposure and outcome. Code
builds it from the stored records and cards; no model words any of it."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.evidence.search import build_prisma

#: The most papers the question lists; the others are counted.
_PAPERS = 20


def _label_of(ws: Workspace) -> dict[str, str]:
    raw = ws.get("protocol")
    if not raw:
        return {}
    protocol = Protocol.model_validate(raw)
    return {c.key: c.label for c in [*protocol.exposures, *protocol.outcomes]}


def _says(card: dict[str, Any], labels: dict[str, str]) -> str:
    effects = card.get("effects") or []
    if not effects:
        return "reports no result for a pair of the question"
    return "; ".join(
        f"{labels.get(e['exposure'], e['exposure'])} -> {labels.get(e['outcome'], e['outcome'])}: "
        f"{e['direction']}"
        for e in effects
    )


def review_lines(ws: Workspace) -> list[str]:
    """The counts line and one line for each included paper (title, year, what its card says);
    nothing before a search has run."""
    log = ws.get("search_log") or []
    if not log:
        return []
    prisma = build_prisma(
        log, ws.get("records") or [], ws.get("screening") or [], ws.get("not_screened") or []
    )
    sources = len(prisma.identified_by_source)
    lines = [
        f"Searched {prisma.identified} records in {sources} source{'s' if sources != 1 else ''}; "
        f"included {prisma.included}."
    ]
    records = {r["record_id"]: r for r in ws.get("records") or []}
    labels = _label_of(ws)
    cards = ws.get("cards") or []
    for card in cards[:_PAPERS]:
        record = records.get(card["record_id"], {})
        year = f" ({record['year']})" if record.get("year") else ""
        lines.append(f"- {record.get('title') or card['record_id']}{year}: {_says(card, labels)}")
    if len(cards) > _PAPERS:
        lines.append(f"- and {len(cards) - _PAPERS} more papers")
    return lines
