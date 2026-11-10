"""The formats a journal asks for besides the PDF: the LaTeX source, a Word file, a version for
reviewers with line numbers, and an anonymized version for blind review.

The Word file is converted from the Markdown by pandoc, so its tables are Word tables; a missing
pandoc is reported, never faked.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from logos_writing.paper import Paper

REMOVED = "[link removed for review]"
URL = re.compile(r"https?://\S+|`[^`]*(?:\.py|\.lock|github|zenodo)[^`]*`")
#: What blind review leaves out: who wrote it and who paid for it.
IDENTIFYING = ("declarations", "acknowledgments")


def source_zip(files: dict[str, bytes]) -> bytes:
    """The LaTeX source with its bibliography and figures, as many journals ask for it."""
    keep = {
        k: v
        for k, v in files.items()
        if k.endswith((".tex", ".bib")) or k.startswith("figures/") and k.endswith(".pdf")
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(keep):
            z.writestr(
                zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0)),
                keep[name],
                compress_type=zipfile.ZIP_DEFLATED,
            )
    return out.getvalue()


def docx(markdown: str, images: dict[str, bytes], timeout: int = 120) -> tuple[bytes | None, str]:
    """The Word file of a Markdown paper; (None, why) when pandoc is missing or fails."""
    binary = shutil.which("pandoc")
    if binary is None:
        return None, "pandoc is not installed on this engine"
    with tempfile.TemporaryDirectory(prefix="writing-docx-") as tmp:
        root = Path(tmp)
        for name, data in images.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (root / "paper.md").write_text(markdown, encoding="utf-8")
        try:
            done = subprocess.run(
                [binary, "paper.md", "-o", "paper.docx", "--resource-path", "."],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"pandoc took longer than {timeout} s"
        out = root / "paper.docx"
        if done.returncode != 0 or not out.exists():
            first = done.stderr.strip().splitlines()
            return None, first[0] if first else f"pandoc exited with {done.returncode}"
        return out.read_bytes(), ""


def anonymized(paper: Paper) -> Paper:
    """The paper for blind review: no declarations or acknowledgments, and every link that could
    name the authors removed."""

    def blind(text: str) -> str:
        return URL.sub(REMOVED, text)

    matter = []
    for s in paper.back_matter:
        if s.section_id in IDENTIFYING:
            continue
        matter.append(
            s.model_copy(
                update={
                    "paragraphs": [
                        p.model_copy(
                            update={
                                "sentences": [
                                    x.model_copy(update={"text": blind(x.text)})
                                    for x in p.sentences
                                ]
                            }
                        )
                        for p in s.paragraphs
                    ]
                }
            )
        )
    return paper.model_copy(update={"back_matter": matter})
