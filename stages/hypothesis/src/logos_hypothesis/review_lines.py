"""What the question at the end of the stage shows of the literature the review read: the counts of
the search, each source that failed, and a table of the included papers (author, year, sample size
and whether the cell counts it; the country, the findings and the reasons stay in the card). Code
builds it from the stored records and cards; no model words any of it. The sample size is the
source's own words, or "not reported"."""

from __future__ import annotations

import re
from typing import Any

from logos_engine.harness import Workspace
from logos_engine.i18n import add_templates, add_words

from logos_hypothesis.evidence.models import NotScreenedReason
from logos_hypothesis.evidence.screening import unscreened_lines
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
    not_searched,
    not_searched_line,
    source_causes,
    unsent_sources,
)
from logos_hypothesis.literature.models import SKIPPED_NO_KEY

#: The most papers the question lists; the others are counted.
_PAPERS = 20
#: The most characters of a quoted field shown in a row.
_QUOTED = 100
NOT_REPORTED = "not reported"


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


def _status(card: dict[str, Any], counted: set[str], related: set[str]) -> str:
    if card["card_id"] in counted:
        return "counted in the evidence map"
    if card["card_id"] in related:
        return "related, not counted"
    return "not placed in a cell"


def _source_lines(log: list[dict[str, Any]]) -> list[str]:
    """Each source that failed for a query, with its last error: shown, so a missing source is not
    mistaken for a source with nothing to say."""
    unsent = unsent_sources(log)
    causes = source_causes(log)
    never = not_searched(log)
    failed = []
    for source, queries in sorted(failed_sources(log).items()):
        sent = len(queries) - len(unsent.get(source, []))
        failed.append((source, len(queries), sent, len(unsent.get(source, [])), causes[source]))
    lines = [
        f"{not_searched_line(source, why)}; what it holds is missing from the review."
        for source, why in sorted(never.items())
    ]
    if not failed:
        return lines
    # one line for every failed source, each with its first real cause, not the breaker's last error
    cases = "; ".join(
        f"{s} ({n} queries: {a} asked, {u} not sent): {c}" for s, n, a, u, c in failed
    )
    return [*lines, f"Failed sources: {cases}."]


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
    SKIPPED_NO_KEY: "bỏ qua, không có khóa",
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


#: The counts line of the search, as ``(English source, Vietnamese)``: the different records
#: first, then what the sources returned and how many of those were repeats.
_SEARCHED = (
    "Records: {unique} different; search results: {identified}; duplicates: {duplicates}; "
    "sources: {sources}; rounds: {rounds}; included: {included}.",
    "Tài liệu: {unique} khác nhau; kết quả tìm: {identified}; trùng: {duplicates}; "
    "số nguồn: {sources}; số vòng: {rounds}; đã đưa vào: {included}.",
)
add_templates("vi", [_SEARCHED])


def review_lines(ws: Workspace) -> list[str]:
    """The counts line, each failed source, and one table row for each included paper
    (``Author (year) | n | country | finding | status``); nothing before a search has run."""
    log = ws.get("search_log") or []
    if not log:
        return []
    found = ws.get("records") or []
    prisma = build_prisma(log, found, ws.get("screening") or [], ws.get("not_screened") or [])
    sources = len(prisma.identified_by_source)
    rounds = max(e["round"] for e in log)
    lines = [
        _SEARCHED[0].format(
            unique=len(found),
            identified=prisma.identified,
            duplicates=prisma.duplicates_removed,
            sources=sources,
            rounds=rounds,
            included=prisma.included,
        )
    ]
    lines.append(coverage_line(log))
    lines += _source_lines(log)
    lines += unscreened_lines(
        [NotScreenedReason(n["reason"]) for n in ws.get("not_screened") or []]
    )
    records = {r["record_id"]: r for r in ws.get("records") or []}
    cards = ws.get("cards") or []
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    counted = {i for c in cells for i in c.get("card_ids") or []}
    related = {i for c in cells for i in c.get("related_card_ids") or []}
    by_status: dict[str, list[str]] = {}
    for card in cards[:_PAPERS]:
        record = records.get(card["record_id"], {})
        size = _quoted(card.get("sample_size"))
        year = [str(record["year"])] if record.get("year") else []
        detail = ", ".join([*year, *([] if size == NOT_REPORTED else [f"n: {size}"])])
        shown = _author(record) + (f" ({detail})" if detail else "")
        by_status.setdefault(_status(card, counted, related), []).append(shown)
    if cards:
        lines.append("Included papers:")
    lines += [
        f"- {status} ({len(papers)}): {'; '.join(papers)}" for status, papers in by_status.items()
    ]
    if len(cards) > _PAPERS:
        lines.append(f"- and {len(cards) - _PAPERS} more papers")
    return lines
