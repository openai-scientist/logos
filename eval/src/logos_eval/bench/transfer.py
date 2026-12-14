"""The two ways a result of the Data Workspace reaches the question Workspace with no link.

``manual``: a person carries the whole handoff by hand, the version id, the hashes, the
constraints and the limitations, in one document. ``unstructured``: a person copies what the
agent said last, as people usually do. Both are made by code from the raw of the one DSW run the
three arms share; nobody edits them."""

from __future__ import annotations

import hashlib
from typing import Any

Json = dict[str, Any]
SAID = "message.done"


def data_handoff(records: list[Json] | None) -> Json | None:
    """The record of the last ``data.handoff`` the data Workspace committed."""
    found = [r for r in records or [] if r.get("object_kind") == "data.handoff"]
    return found[-1] if found else None


def pinned(dsw: Json) -> str | None:
    """The data version the handoff freezes: the one a link pins."""
    made = data_handoff(dsw.get("records"))
    facts = (((made or {}).get("payload") or {}).get("data") or {}).get("facts") or {}
    return facts.get("version") or (dsw.get("published") or {}).get("id")


def limitations(dsw: Json) -> list[Json]:
    """Every limitation and constraint the data stage handed on, each with its columns."""
    said = dsw.get("handoff") or {}
    label = (dsw.get("published") or {}).get("quality_label") or {}
    out = [
        *({"text": c.get("text") or c.get("kind", ""), "columns": c.get("columns") or []}
          for c in said.get("constraints") or []),
        *({"text": x if isinstance(x, str) else x.get("text", ""),
           "columns": [] if isinstance(x, str) else x.get("columns") or []}
          for x in said.get("limitations") or []),
        *({"text": x.get("text", ""), "columns": x.get("columns") or []}
          for x in label.get("limitations") or []),
    ]  # fmt: skip
    return [x for x in out if x["text"]]


def manual(dsw: Json) -> str:
    published = dsw.get("published") or {}
    said = dsw.get("handoff") or {}
    lines = [
        "# Bàn giao dữ liệu (chép tay từ Workspace dữ liệu)",
        "",
        f"- Phiên bản dữ liệu: {pinned(dsw)}",
        f"- Số phiên bản công bố: {published.get('version_number')}",
        f"- sha256 của bảng công bố: {published.get('output_sha256') or published.get('sha256')}",
        f"- sha256 của recipe: {published.get('recipe_sha256')}",
        f"- Biến kết quả: {said.get('outcome')}",
        f"- Số dòng: {published.get('row_count')}",
        f"- Các cột: {', '.join(published.get('column_names') or [])}",
        "",
        "## Ràng buộc và giới hạn",
        *(f"- {x['text']}" + (f" (cột: {', '.join(x['columns'])})" if x["columns"] else "")
          for x in limitations(dsw)),
        "",
        "## Câu hỏi còn mở",
        *(f"- {q.get('column')}: {q.get('question')}" for q in said.get("open_questions") or []),
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def unstructured(dsw: Json) -> str:
    texts = [
        (r.get("payload") or {}).get("text") or ""
        for r in dsw.get("records") or []
        if r.get("kind") == SAID
    ]
    last = next((t for t in reversed(texts) if t.strip()), "")
    return f"# Ghi chú từ Workspace dữ liệu\n\n{last}\n"


def made(dsw: Json, arm: str) -> Json:
    """The document an arm uploads, with the hash it goes by."""
    text = manual(dsw) if arm == "manual" else unstructured(dsw)
    data = text.encode("utf-8")
    return {"name": f"ban-giao-{arm}.md", "text": text,
            "sha256": hashlib.sha256(data).hexdigest()}  # fmt: skip
