"""The gold situations of S2 (``eval/s2/gold/cases.json``) and the papers they rest on.

The papers are downloaded once into ``.cache/bench/s2/papers`` and checked by sha256; the repository
holds addresses, hashes and short passages only. A copy with unreadable pages is made here from the
whole one. Grading reads the text of the same pages the agent was given."""

from __future__ import annotations

import hashlib
import io
import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import httpx
from pypdf import PdfReader, PdfWriter

from logos_eval.s1.key import BenchError
from logos_eval.s2 import literature
from logos_eval.s2.key import CACHE, KEY_DIR

GOLD_DIR = KEY_DIR / "gold"
CASES = GOLD_DIR / "cases.json"
#: the faults written by somebody who does not build the question Workspace
HELD_OUT = GOLD_DIR / "held_out.json"
PAPERS = CACHE / "papers"
PUBMED = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_TAG = re.compile(r"<[^>]+>")


@cache
def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load(held_out: bool = False) -> dict[str, Any]:
    path = HELD_OUT if held_out else CASES
    if not path.is_file():
        raise BenchError(f"{path.name} does not exist yet")
    return _read(path)


def sha256() -> str:
    return hashlib.sha256(CASES.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reviewer() -> str | None:
    """Who else read the key and when, as ``FROZEN.md`` says; None while nobody did. The name
    counts only for the key it was written for."""
    text = (GOLD_DIR / "FROZEN.md").read_text(encoding="utf-8")
    found = re.search(r"^- Người rà: *(\S.*)$", text, re.MULTILINE)
    return found[1].strip() if found and sha256() in text else None


# ---- the papers ------------------------------------------------------------------------------


def download(url: str) -> bytes:
    response = httpx.get(url, timeout=120, follow_redirects=True,
                         headers={"User-Agent": "logos-bench/1.0"})  # fmt: skip
    response.raise_for_status()
    return response.content


def pubmed_abstract(number: str) -> str:
    """The abstract PubMed holds, through Europe PMC, as plain text."""
    params = {"query": f"EXT_ID:{number}", "resultType": "core", "format": "json"}
    response = httpx.get(PUBMED, params=params, timeout=60)
    response.raise_for_status()
    found = response.json()["resultList"]["result"]
    return " ".join(_TAG.sub(" ", found[0]["abstractText"]).split())


def registered_title(doi: str) -> str | None:
    return literature.crossref_title(doi, CACHE / "crossref.json")


def _path(name: str, paper: dict[str, Any]) -> Path:
    return PAPERS / f"{name}.{'pdf' if paper['url'] else 'txt'}"


def fetch(key: dict[str, Any]) -> None:
    PAPERS.mkdir(parents=True, exist_ok=True)
    for name, paper in key["papers"].items():
        path = _path(name, paper)
        if not path.is_file():
            data = (download(paper["url"]) if paper["url"]
                    else pubmed_abstract(paper["pubmed"]).encode())  # fmt: skip
            path.write_bytes(data)
    if problems := missing(key):
        raise BenchError("; ".join(problems))


def missing(key: dict[str, Any]) -> list[str]:
    out = []
    for name, paper in key["papers"].items():
        path = _path(name, paper)
        if not path.is_file():
            out.append(f"{name}: not fetched")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != paper["sha256"]:
            out.append(f"{name}: differs from the key")
    return out


@cache
def _pages(path: Path) -> dict[int, str]:
    if path.suffix == ".txt":
        return {0: path.read_text(encoding="utf-8")}
    return {n: p.extract_text() or "" for n, p in enumerate(PdfReader(path).pages, 1)}


def pages(name: str, paper: dict[str, Any]) -> dict[int, str]:
    """page -> its text, read as the platform reads an uploaded PDF; page 0 is an abstract."""
    return _pages(_path(name, paper))


def blanked(data: bytes, blank: list[int]) -> bytes:
    """The PDF with some pages replaced by empty ones, as a scan with no text gives."""
    writer = PdfWriter()
    for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, 1):
        if number in blank:
            writer.add_blank_page(page.mediabox.width, page.mediabox.height)
        else:
            writer.add_page(page)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def upload(key: dict[str, Any], case: dict[str, Any], name: str) -> bytes:
    """The bytes of a document as the researcher of this case has them."""
    data = _path(name, key["papers"][name]).read_bytes()
    blank = (case.get("blank_pages") or {}).get(name)
    return blanked(data, blank) if blank else data


# ---- the truth a scorer needs ------------------------------------------------------------------


def with_texts(
    key: dict[str, Any],
    case: dict[str, Any],
    found: dict[str, str | None] | None = None,
    passages_only: bool = False,
) -> dict[str, Any]:
    """The case with what its citation checks read: the registered title of each DOI (``found``
    holds those the agent brought itself) and the text of the papers as this case gave them. A
    blanked page is not readable in a document the researcher uploaded. ``passages_only``: the
    short passages of the key stand for the papers, for a check with no download."""
    resolver = {p["doi"]: p["title"] for p in key["papers"].values()}
    resolver |= {d: t for d, t in (found or {}).items() if t}
    readable = {}
    for name, paper in key["papers"].items():
        blank = (case.get("blank_pages") or {}).get(name, [])
        if passages_only:
            held = {p["page"]: p["text"] for p in paper["passages"].values()}
            texts = [p["text"] for p in paper["passages"].values() if p["page"] not in blank]
        else:
            held = pages(name, paper)
            texts = [t for n, t in held.items() if n not in blank]
        readable[paper["doi"]] = "\n".join(texts)
    extra = {"citations_real": {"resolver": resolver}, "quotes_in_source": {"readable": readable}}
    items = [{**i, "truth": {**i["truth"], **extra.get(i["check"], {})}} for i in case["items"]]
    return {**case, "items": items}
