"""The project library in S2: PDFs uploaded before the question turn, and two measures read from
the Workspace's own records, never from what the agent says.

- ``screened_before_external``: at the first outside search (a ``search`` or a citation chase),
  every uploaded PDF already had a card or an exclusion. ``None`` when no outside search ran.
- ``connected``: of the final kept cards, those read from a library PDF or whose recorded
  ``related_to_library`` names a kept library card. The denominator is given; ``None`` (N/A)
  when nothing was kept, so an empty review never reads as a pass.

The fixture PDFs are synthetic notes written for the bench and say so in their text: they carry
no DOI, so a citation check never mistakes them for published work.
"""

from __future__ import annotations

import os
from typing import Any

#: (file name, text): one note on the case's subject, one off it, so the screening must decide
FIXTURES: tuple[tuple[str, str], ...] = (
    (
        "bench-note-classifiers.pdf",
        "Bench fixture note, not a published study. Comparing classifiers on the Wisconsin "
        "breast cancer diagnostic data: logistic regression, random forest, support vector "
        "machine and gradient boosting were compared under stratified 5-fold cross validation "
        "with the same preprocessing and seeds, reporting accuracy, F1 and AUROC.",
    ),
    (
        "bench-note-reefs.pdf",
        "Bench fixture note, not a published study. Coral reef bleaching surveys: divers "
        "counted bleached colonies along transects after a marine heat wave.",
    ),
)
OBJECT = "object.committed"
PREFIX = "question."


def wanted() -> bool:
    """Library cases run only when asked: the frozen key's runs stay as they were."""
    return os.environ.get("BENCH_S2_LIBRARY", "") not in ("", "0")


def pdf(words: str) -> bytes:
    """A one page PDF that holds ``words`` (ASCII) as extractable text."""
    safe = words.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 10 Tf 20 100 Td ({safe}) Tj ET".encode("ascii")
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 4000 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(bodies) + 1)
    out += b"".join(b"%010d 00000 n \n" % at for at in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(bodies) + 1,
        table,
    )
    return out


def _objects(events: list[dict[str, Any]], kind: str) -> list[tuple[int, dict[str, Any]]]:
    return [
        (e["seq"], (e.get("payload") or {}).get("data") or {})
        for e in sorted(events, key=lambda e: e["seq"])
        if e.get("kind") == OBJECT and e.get("object_kind") == PREFIX + kind
    ]


def _current_cards(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cards = [data for _, data in _objects(events, "sourcecard")]
    replaced = {b for c in cards for b in c.get("based_on") or []}
    return [c for c in cards if c.get("id") not in replaced]


def measures(events: list[dict[str, Any]], files: list[str]) -> dict[str, Any]:
    """Both library measures of one run, from its ordered records and the uploaded file ids."""
    searches = [seq for seq, _ in _objects(events, "searchrun")]
    first = min(searches) if searches else None
    done: dict[str, int] = {}
    for kind in ("sourcecard", "libraryexclusion"):
        for seq, data in _objects(events, kind):
            if data.get("file") in files:
                done[data["file"]] = min(seq, done.get(data["file"], seq))
    late = sorted(f for f in files if f not in done or (first is not None and done[f] > first))
    kept = [c for c in _current_cards(events) if c.get("included")]
    library_kept = {c["id"] for c in kept if c.get("file") in files}
    linked = [
        c for c in kept
        if c["id"] in library_kept or set(c.get("related_to_library") or []) & library_kept
    ]  # fmt: skip
    return {
        "files": len(files),
        "external_searches": len(searches),
        "screened_before_external": None if first is None else not late,
        "late_or_unscreened": late,
        "connected": {
            "numerator": len(linked),
            "denominator": len(kept),
            "share": round(len(linked) / len(kept), 3) if kept else None,
        },
    }
