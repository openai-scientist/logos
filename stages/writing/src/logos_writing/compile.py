"""The PDF: the LaTeX source compiled by tectonic in a scratch directory.

Tectonic runs BibTeX itself and fetches the TeX packages it needs once, into its cache. Two reruns
after the first pass resolve the citations and cross-references; letting tectonic decide loops on
the bibliography to its limit. A missing
tectonic or a failed compile is reported with the log's first errors; it never fakes a PDF.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Compiled:
    pdf: bytes | None
    errors: list[str]
    log: str


def tectonic_path() -> str | None:
    return shutil.which("tectonic")


def compile_pdf(files: dict[str, bytes], main: str = "paper.tex", timeout: int = 300) -> Compiled:
    """Compile ``main`` with every file of ``files`` (relative path -> bytes) beside it."""
    binary = tectonic_path()
    if binary is None:
        return Compiled(None, ["tectonic is not installed on this engine"], "")
    with tempfile.TemporaryDirectory(prefix="writing-tex-") as tmp:
        root = Path(tmp)
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        try:
            done = subprocess.run(
                [binary, "--keep-logs", "--chatter", "minimal", "--reruns", "2", main],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return Compiled(None, [f"tectonic took longer than {timeout} s"], "")
        log = done.stdout + done.stderr
        pdf = root / Path(main).with_suffix(".pdf")
        if done.returncode != 0 or not pdf.exists():
            errors = re.findall(r"^(?:error|!)[: ].*$", log, flags=re.M)[:5]
            return Compiled(None, errors or [f"tectonic exited with {done.returncode}"], log)
        return Compiled(pdf.read_bytes(), [], log)
