"""Docling parsing and provenance, adapted from the measured paper RAG prototype."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import tiktoken
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types import DoclingDocument as DLDocument
from llama_index.core.schema import TextNode
from llama_index.node_parser.docling import DoclingNodeParser
from llama_index.readers.docling import DoclingReader

MODELS_DIR = Path(os.environ.get("PAPERS_DOCLING_ARTIFACTS_PATH", "/models/docling"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class MarkdownTableSerializerProvider(ChunkingSerializerProvider):
    """Serializer provider that preserves tables as Markdown chunks."""

    def get_serializer(self, doc: DLDocument) -> ChunkingDocSerializer:
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
        )


def build_docling_converter(
    *,
    do_ocr: bool = False,
    do_formula_enrichment: bool = False,
    artifacts_path: Path | None = None,
) -> DocumentConverter:
    """Create a Docling DocumentConverter configured for scientific PDFs."""
    opts = PdfPipelineOptions(
        artifacts_path=artifacts_path or (MODELS_DIR if MODELS_DIR.exists() else None),
        do_ocr=do_ocr,
        do_table_structure=True,
        do_formula_enrichment=do_formula_enrichment,
    )
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = True
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _to_top_left_bbox(
    page_no: int,
    bbox: dict[str, Any],
    page_heights: dict[int, float],
) -> list[float | int]:
    """Convert Docling bbox (BOTTOMLEFT or TOPLEFT) to [page, x0, y0, x1, y1] top-left origin."""
    left = float(bbox["l"])
    top = float(bbox["t"])
    right = float(bbox["r"])
    bottom = float(bbox["b"])
    origin = str(bbox.get("coord_origin", "BOTTOMLEFT")).upper()

    if origin == "BOTTOMLEFT":
        page_h = page_heights[page_no]
        y0 = page_h - top
        y1 = page_h - bottom
    else:
        y0 = top
        y1 = bottom

    x0, x1 = min(left, right), max(left, right)
    y0, y1 = min(y0, y1), max(y0, y1)
    return [int(page_no), round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]


def parse_paper(
    pdf_path: Path,
    *,
    project_id: str,
    file_id: str,
    converter: DocumentConverter | None = None,
    max_tokens: int = 512,
    do_ocr: bool = False,
    do_formula_enrichment: bool = False,
) -> tuple[list[TextNode], dict[str, Any]]:
    """Parse a PDF via LlamaIndex DoclingReader + DoclingNodeParser (HybridChunker).

    Returns (nodes, stats) where each TextNode carries metadata:
        project_id, file_id, sha256, document_name, page, bboxes, chunk_type, headings.
    """
    conv = converter or build_docling_converter(
        do_ocr=do_ocr,
        do_formula_enrichment=do_formula_enrichment,
    )
    file_hash = sha256_file(pdf_path)

    parse_started = time.perf_counter()
    reader = DoclingReader(
        export_type=DoclingReader.ExportType.JSON,
        doc_converter=conv,
    )
    li_docs = list(reader.lazy_load_data(file_path=pdf_path))
    parse_seconds = time.perf_counter() - parse_started

    if not li_docs:
        return [], {
            "file_id": file_id,
            "document_name": pdf_path.name,
            "sha256": file_hash,
            "parse_seconds": round(parse_seconds, 2),
            "chunk_seconds": 0.0,
            "total_seconds": round(parse_seconds, 2),
            "chunk_count": 0,
        }

    # Extract exact page heights for BOTTOMLEFT -> TOPLEFT coordinate conversion
    dl_dict = json.loads(li_docs[0].text)
    page_heights: dict[int, float] = {}
    page_widths: dict[int, float] = {}
    for key, page_info in (dl_dict.get("pages") or {}).items():
        size = page_info.get("size") or {}
        if "height" in size:
            page_heights[int(key)] = float(size["height"])
        if "width" in size:
            page_widths[int(key)] = float(size["width"])

    chunk_started = time.perf_counter()
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=max_tokens,
    )
    chunker = HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
        repeat_table_header=True,
        serializer_provider=MarkdownTableSerializerProvider(),
    )
    node_parser = DoclingNodeParser(chunker=chunker)
    raw_nodes = node_parser.get_nodes_from_documents(li_docs)
    chunk_seconds = time.perf_counter() - chunk_started

    nodes: list[TextNode] = []
    with_provenance = 0
    table_chunks = 0
    formula_chunks = 0

    excluded_keys = [
        "project_id",
        "file_id",
        "sha256",
        "document_name",
        "page",
        "bboxes",
        "chunk_type",
        "headings",
        "doc_item_labels",
        "chunk_index",
    ]

    for idx, raw_node in enumerate(raw_nodes):
        raw_meta = raw_node.metadata or {}
        headings: list[str] = list(raw_meta.get("headings") or [])
        doc_items: list[dict[str, Any]] = list(raw_meta.get("doc_items") or [])

        bboxes: list[list[float | int]] = []
        labels: list[str] = []
        for item in doc_items:
            label = str(item.get("label", ""))
            if label:
                labels.append(label)
            for prov in (item.get("prov") or []) if pdf_path.suffix.lower() == ".pdf" else []:
                pno = prov.get("page_no")
                bbox = prov.get("bbox")
                if pno is not None and bbox:
                    bboxes.append(_to_top_left_bbox(int(pno), bbox, page_heights))

        if bboxes:
            with_provenance += 1
            primary_page = int(bboxes[0][0])
        else:
            primary_page = None

        if "table" in labels:
            chunk_type = "table"
            table_chunks += 1
        elif "formula" in labels:
            chunk_type = "formula"
            formula_chunks += 1
        else:
            chunk_type = "text"

        # Contextualize chunk with section headings so retrieval matches section titles + tables
        body = raw_node.get_content().strip()
        if not body:
            continue
        heading_prefix = " > ".join(h.strip() for h in headings if h and h.strip())
        if heading_prefix and not body.startswith(heading_prefix):
            contextual_text = f"{heading_prefix}\n\n{body}"
        else:
            contextual_text = body

        node = TextNode(
            id_=f"{project_id}:{file_id}:{idx}",
            text=contextual_text,
            metadata={
                "project_id": project_id,
                "file_id": file_id,
                "sha256": file_hash,
                "document_name": pdf_path.name,
                "page": primary_page,
                "page_width": page_widths.get(primary_page),
                "page_height": page_heights.get(primary_page),
                "bboxes": bboxes,
                "chunk_type": chunk_type,
                "headings": headings,
                "doc_item_labels": sorted(set(labels)),
                "chunk_index": idx,
                "locator": (
                    {"type": "page", "page": primary_page}
                    if primary_page
                    else {"type": "section", "headings": headings, "chunk_index": idx}
                ),
            },
            excluded_embed_metadata_keys=list(excluded_keys),
            excluded_llm_metadata_keys=list(excluded_keys),
        )
        nodes.append(node)

    stats = {
        "file_id": file_id,
        "document_name": pdf_path.name,
        "sha256": file_hash,
        "pages": len(page_heights),
        "do_ocr": do_ocr,
        "do_formula_enrichment": do_formula_enrichment,
        "parse_seconds": round(parse_seconds, 2),
        "chunk_seconds": round(chunk_seconds, 2),
        "total_seconds": round(parse_seconds + chunk_seconds, 2),
        "chunk_count": len(nodes),
        "chunks_with_provenance": with_provenance,
        "table_chunks": table_chunks,
        "formula_chunks": formula_chunks,
    }
    return nodes, stats


def parse_table(path: Path, *, project_id: str, file_id: str) -> tuple[list[TextNode], dict]:
    """Index small reference tables with row locators, never synthetic pages."""
    import csv
    import zipfile

    from openpyxl import load_workbook

    max_rows, max_columns, max_cell = 10_000, 100, 10_000
    if path.stat().st_size > 5 * 1024 * 1024:
        raise ValueError("Reference table exceeds 5 MiB")
    file_hash = sha256_file(path)
    nodes: list[TextNode] = []
    count = 0

    def add_row(sheet: str | None, row_number: int, cells: list) -> None:
        nonlocal count
        count += 1
        if count > max_rows or len(cells) > max_columns:
            raise ValueError("Reference table exceeds 10000 rows or 100 columns")
        values = [str(cell) if cell is not None else "" for cell in cells]
        if any(len(value) > max_cell for value in values):
            raise ValueError("Reference table cell exceeds 10000 characters")
        if not any(values):
            return
        index = len(nodes)
        locator = {"type": "row", "row": row_number}
        if sheet is not None:
            locator["sheet"] = sheet
        nodes.append(
            TextNode(
                id_=f"{project_id}:{file_id}:{index}",
                text=" | ".join(values),
                metadata={
                    "project_id": project_id,
                    "file_id": file_id,
                    "sha256": file_hash,
                    "document_name": path.name,
                    "page": None,
                    "bboxes": [],
                    "headings": [sheet] if sheet else [],
                    "chunk_type": "table",
                    "chunk_index": index,
                    "locator": locator,
                },
            )
        )

    if path.suffix.lower() in (".csv", ".tsv"):
        with path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(
                source, delimiter="\t" if path.suffix.lower() == ".tsv" else ",", strict=True
            )
            try:
                for row_number, row in enumerate(reader, 1):
                    add_row(None, row_number, row)
            except csv.Error as exc:
                raise ValueError("Invalid or oversized delimited table") from exc
    else:
        try:
            with zipfile.ZipFile(path) as archive:
                entries = archive.infolist()
                if (
                    len(entries) > 1000
                    or sum(item.file_size for item in entries) > 50 * 1024 * 1024
                ):
                    raise ValueError("Excel archive exceeds safe expansion limits")
            workbook = load_workbook(path, read_only=True, data_only=True, keep_links=False)
            try:
                for sheet in workbook:
                    if (sheet.max_row or 0) > max_rows or (sheet.max_column or 0) > max_columns:
                        raise ValueError("Reference table exceeds 10000 rows or 100 columns")
                    for row_number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                        add_row(sheet.title, row_number, list(row))
            finally:
                workbook.close()
        except zipfile.BadZipFile as exc:
            raise ValueError("Invalid Excel file") from exc
    return nodes, {"chunk_count": len(nodes)}
