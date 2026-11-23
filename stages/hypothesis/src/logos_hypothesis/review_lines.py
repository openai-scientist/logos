"""What the question at the end of the stage shows of the literature the review read: the counts of
the search, each source that failed, and a table of the included papers (author, year, sample size,
country, what the study found for each exposure and outcome, and whether the cell counts it). Code
builds it from the stored records and cards; no model words any of it. The sample size and the
country are the source's own words, or "not reported"."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import Workspace
from logos_engine.i18n import add_words

from logos_hypothesis.evidence.concept import CONCEPT_MATCH
from logos_hypothesis.evidence.models import Protocol
from logos_hypothesis.evidence.search import (
    CAUSE_NOT_CONFIGURED,
    CAUSE_QUOTA,
    CAUSE_RATE,
    CAUSE_TIMEOUT,
    CAUSE_UNKNOWN,
    CAUSE_UNREACHABLE,
    build_prisma,
    coverage_line,
    failed_sources,
    source_causes,
    unsent_sources,
)

#: The most papers the question lists; the others are counted.
_PAPERS = 20
#: The most characters of a quoted field shown in a row.
_QUOTED = 100
NOT_REPORTED = "not reported"


def _label_of(ws: Workspace) -> dict[str, str]:
    raw = ws.get("protocol")
    if not raw:
        return {}
    protocol = Protocol.model_validate(raw)
    return {c.key: c.label for c in [*protocol.exposures, *protocol.outcomes]}


def _author(record: dict[str, Any]) -> str:
    """The first author's family name and "et al." for more; the record's own words."""
    names = record.get("authors") or []
    if not names:
        return "authors " + NOT_REPORTED
    family = names[0].split()[-1] if names[0].split() else names[0]
    return f"{family} et al." if len(names) > 1 else family


def _quoted(field: dict[str, Any] | None) -> str:
    """The source's words for a field of the card, or "not reported"; nothing is parsed."""
    text = " ".join(((field or {}).get("quote") or "").split())
    if not text:
        return NOT_REPORTED
    return text if len(text) <= _QUOTED else text[: _QUOTED - 1] + "…"


def _says(card: dict[str, Any], labels: dict[str, str]) -> str:
    effects = card.get("effects") or []
    if not effects:
        return "reports no result for a pair of the question"
    parts = []
    for e in effects:
        exposure = e.get("exposure_text") or labels.get(e["exposure"], e["exposure"])
        outcome = e.get("outcome_text") or labels.get(e["outcome"], e["outcome"])
        size = f" ({e['measure']} {e['value']})" if e.get("value") is not None else ""
        parts.append(f"{exposure} -> {outcome}: {e['direction']}{size}")
    return "; ".join(parts)


def _related_reasons(ws: Workspace, card: dict[str, Any]) -> list[str]:
    """For each effect of the card the concept check judged another construct, the judge's reason
    and the effect's quote."""
    checks = {c["card_id"]: c for c in ws.get(CONCEPT_MATCH) or []}
    reasons = []
    for found in (checks.get(card["card_id"]) or {}).get("effects") or []:
        if found["verdict"] == "different" and found["effect"] <= len(card.get("effects") or []):
            quote = card["effects"][found["effect"] - 1].get("quote", "")
            reasons.append(f"{found['reason']} (\"{quote}\")")
    return reasons


def _status(ws: Workspace, card: dict[str, Any], counted: set[str], related: set[str]) -> str:
    if card["card_id"] in counted:
        return "counted in the evidence map"
    if card["card_id"] in related:
        why = "; ".join(_related_reasons(ws, card))
        return "related, not counted" + (f": {why}" if why else "")
    return "not placed in a cell"


def _source_lines(log: list[dict[str, Any]]) -> list[str]:
    """Each source that failed for a query, with its last error: shown, so a missing source is not
    mistaken for a source with nothing to say."""
    lines = []
    unsent = unsent_sources(log)
    causes = source_causes(log)
    for source, queries in sorted(failed_sources(log).items()):
        sent = len(queries) - len(unsent.get(source, []))
        lines.append(
            f"Source {source} failed for {len(queries)} "
            f"quer{'y' if len(queries) == 1 else 'ies'} ({sent} asked, "
            f"{len(unsent.get(source, []))} not sent): {causes[source]}. What it holds is missing."
        )
    return lines


_COVERAGE = re.compile(
    r"^Coverage: (\d+) of (\d+) sources answered every query(?: \(([^)]*)\))?\."
    r"(?: Not answered in full: (.*)\.)?$",
    re.M,
)
_CAUSES_VI = {
    CAUSE_QUOTA: "hết hạn mức",
    CAUSE_RATE: "bị giới hạn tốc độ",
    CAUSE_TIMEOUT: "quá thời gian chờ",
    CAUSE_UNREACHABLE: "không kết nối được",
    CAUSE_NOT_CONFIGURED: "chưa cấu hình",
    CAUSE_UNKNOWN: "dừng sau các lỗi trước đó",
    "no API key configured": "chưa cấu hình khóa API",
    "refused": "bị từ chối",
}


def _cause_vi(cause: str) -> str:
    for english, shown in sorted(_CAUSES_VI.items(), key=lambda kv: -len(kv[0])):
        cause = cause.replace(english, shown)
    return cause


def _coverage_vi(found: re.Match[str]) -> str:
    answered, total, names, failed = found.groups()
    line = f"Phạm vi tìm: tìm được ở {answered}/{total} nguồn" + (f" ({names})" if names else "")
    if failed:
        line += "; " + "; ".join(_cause_vi(part) for part in failed.split("; "))
    return line + "."


add_words("vi", anchored=[(_COVERAGE, _coverage_vi)])


def review_lines(ws: Workspace) -> list[str]:
    """The counts line, each failed source, and one table row for each included paper
    (``Author (year) | n | country | finding | status``); nothing before a search has run."""
    log = ws.get("search_log") or []
    if not log:
        return []
    prisma = build_prisma(
        log, ws.get("records") or [], ws.get("screening") or [], ws.get("not_screened") or []
    )
    sources = len(prisma.identified_by_source)
    rounds = max(e["round"] for e in log)
    lines = [
        f"Searched {prisma.identified} records in {sources} source{'s' if sources != 1 else ''} "
        f"over {rounds} round{'s' if rounds != 1 else ''}; included {prisma.included}."
    ]
    lines.append(coverage_line(log))
    lines += _source_lines(log)
    if prisma.not_screened:
        lines.append(f"{prisma.not_screened} records the search found were never screened.")
    records = {r["record_id"]: r for r in ws.get("records") or []}
    labels = _label_of(ws)
    cards = ws.get("cards") or []
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    counted = {i for c in cells for i in c.get("card_ids") or []}
    related = {i for c in cells for i in c.get("related_card_ids") or []}
    if cards:
        lines.append("Author (year) | sample size | country | finding | status")
    for card in cards[:_PAPERS]:
        record = records.get(card["record_id"], {})
        year = f" ({record['year']})" if record.get("year") else ""
        lines.append(
            f"- {_author(record)}{year} | n: {_quoted(card.get('sample_size'))} | "
            f"country: {_quoted(card.get('setting'))} | {_says(card, labels)} | "
            f"{_status(ws, card, counted, related)} | {record.get('title') or card['record_id']}"
        )
    if len(cards) > _PAPERS:
        lines.append(f"- and {len(cards) - _PAPERS} more papers")
    return lines
