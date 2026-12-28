"""The files a person takes away from any Workspace, made from its results: the generic ones (the
analyses as a spreadsheet, the timeline, the results as JSON, the report to read) and the zip that
holds them with their hashes. A kind adds its own (``data.files``, ``question.files``)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Callable, Mapping
from typing import IO, Any

from fastapi import Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

from management.audit.service import record_audit
from management.infra.file_store import iter_file
from management.workspace import guard


def package(
    results: dict[str, Any], makers: Mapping[str, Callable], written: Mapping[str, bytes]
) -> bytes:
    """Every file that holds no row, with ``SHA256SUMS``. A file that cannot be made is left out
    and named, with why, in ``FAILED.txt``: the others still come."""
    failed: list[dict[str, str]] = []
    made = {
        name: content
        for name, make in makers.items()
        if (content := guard.call(f"file {name}", lambda m=make: m(results), None, failed))
        is not None
    } | dict(written)
    if failed:
        made["FAILED.txt"] = "".join(f"{x['what']}: {x['error']}\n" for x in failed).encode()
    made["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in made.items()
    ).encode()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in made.items():
            z.writestr(name, content)
    return buffer.getvalue()


async def delivered(db, principal, project_id, kind: str, kept_id, name: str) -> None:
    """The audit of a file that holds rows of the data."""
    record_audit(db, actor_user_id=principal.user.id, action="data.delivered", resource_type=kind,
                 resource_id=kept_id, project_id=project_id, details={"what": name})  # fmt: skip
    await db.commit()


def sent(content: bytes | IO[bytes], media_type: str, headers: Mapping[str, str]) -> Response:
    """A file as the answer; one kept on disk is read in parts, then closed."""
    if isinstance(content, bytes):
        return Response(content, media_type=media_type, headers=dict(headers))
    return StreamingResponse(iter_file(content), media_type=media_type, headers=dict(headers),
                             background=BackgroundTask(content.close))  # fmt: skip


#: the longest text a spreadsheet cell holds, and the mark left where one was cut
LONGEST = 32_000
CUT = " [cut: full text in results.json]"


def cell(value: Any) -> Any:
    """A value a spreadsheet can hold; text that would run as a formula is marked as text."""
    if isinstance(value, list | dict):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str):
        value = "".join(c for c in value if c in "\t\n" or ord(c) >= 32)
        if len(value) > LONGEST:
            value = value[: LONGEST - len(CUT)] + CUT
        return f"'{value}" if value[:1] in ("=", "+", "-", "@") else value
    return value


def table(rows: list[dict[str, Any]]) -> bytes:
    names = list(dict.fromkeys(k for r in rows for k in r))
    buffer = io.StringIO(newline="")
    out = csv.writer(buffer)
    out.writerow(names)
    out.writerows([cell(r.get(k)) for k in names] for r in rows)
    return buffer.getvalue().encode("utf-8-sig")


def analyses_xlsx(results: dict[str, Any]) -> bytes:
    from openpyxl import Workbook

    book = Workbook(write_only=True)
    made = (results.get("overview") or {}).get("analyses") or []
    names = [_sheet(i, a) for i, a in enumerate(made, 1)]
    index = book.create_sheet("contents")
    index.append(["sheet", "question", "outcome", "rows read", "part read", "table", "empty",
                  "hidden", "notes"])  # fmt: skip
    for name, a in zip(names, made, strict=True):
        about = [a.get(k) for k in ("question", "outcome", "n", "part", "table", "empty", "hidden")]
        about.append("; ".join(map(str, a.get("notes") or [])))
        index.append([name, *map(cell, about)])
    for name, a in zip(names, made, strict=True):
        _rows(book.create_sheet(name), a.get("rows") or [])
    # what each phase gathered, as tables: every part that is a list of records
    used = set(names) | {"contents"}
    for p in results.get("phases") or []:
        for part in p.get("parts") or []:
            data = part.get("data")
            if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
                name = f"{p.get('key', '')} {part.get('key', '')}"[:31].strip()
                while name in used:
                    name = name[:28] + f" {len(used) % 100}"
                used.add(name)
                _rows(book.create_sheet(name), data)
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


def _rows(sheet: Any, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    sheet.append(fields)
    for r in rows:
        sheet.append([cell(r.get(k)) for k in fields])


def _sheet(i: int, a: dict[str, Any]) -> str:
    kept = "".join(c if c.isalnum() or c == "_" else " " for c in str(a.get("key", "analysis")))
    return f"{i} {kept}"[:31].strip()


def json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, indent=1, default=str).encode()


def timeline_csv(results: dict[str, Any]) -> bytes:
    return table([
        {"phase": p["key"], **{k: e.get(k) for k in ("at", "kind", "by", "text", "why", "answer",
                                                     "decision", "status", "reads_outcome")}}
        for p in results["phases"] for e in p["ran"]
    ])  # fmt: skip


def report_md(
    results: dict[str, Any],
    *more: tuple[str, list[str]],
    lead: tuple[tuple[str, list[str]], ...] = (),
) -> bytes:
    """The whole in reading order: the first screen, each of ``lead`` (a title and its lines),
    the assistant's words, every takeaway, then each of ``more`` and the limitations."""
    first, o = results["first_screen"] or {}, results["overview"] or {}
    out = [f"# {results['workspace']['name']}", ""]
    out += [str(first[k]) for k in ("what_it_is", "about", "what_was_done") if first.get(k)]
    if first.get("why_it_matters"):
        out += ["", f"Why it matters: {first['why_it_matters']}"]
    if decides := first.get("decides"):
        held, other = (str(decides.get(k) or "").rstrip(".") for k in ("if_it_holds", "if_not"))
        out += ["", f"What the answer decides: if it holds, {held}; if not, {other}."]
    for title, lines in lead:
        out += ["", f"## {title}", "", *lines]
    written = o.get("report")
    if written:
        for key, sentences in written["sections"].items():
            out += ["", f"## {key.replace('_', ' ').capitalize()}", ""]
            out.append(" ".join(
                s["text"] + (f" [not found in its source: {', '.join(s['not_found'])}]"
                             if s.get("not_found") else "") for s in sentences))  # fmt: skip
    out += ["", "## What stands out", ""]
    for t in o.get("takeaways") or []:
        out.append(f"- ({t['because']}) {t['text']}" + (f" {t['why']}" if t.get("why") else ""))
        out += [f"  - {t[k]}" for k in ("challenge", "stands", "decided") if t.get(k)]
    for title, lines in more:
        out += ["", f"## {title}", "", *lines]
    limits = results.get("limitations") or []
    out += ["", "## Limits", "", *(f"- {x.get('text', x) if isinstance(x, dict) else x}"
                                   for x in limits)]  # fmt: skip
    return ("\n".join(map(str, out)) + "\n").encode()
