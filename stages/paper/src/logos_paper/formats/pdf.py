"""Compile a paper.tex to PDF with tectonic."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

TEX_ENGINE = "tectonic"
_MAX_REASON = 300


def _reason(output: str, log: Path) -> str:
    """The first error line of the engine output or of its log."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if line.lower().startswith("error"):
            return line[:_MAX_REASON]
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("!"):
                return line[:_MAX_REASON]
    return (lines[-1] if lines else f"{TEX_ENGINE} failed without a message")[:_MAX_REASON]


def compile_pdf(
    tex: str, files: dict[str, bytes], timeout_seconds: float = 300
) -> tuple[bytes | None, str]:
    """``(pdf, "")`` on success, else ``(None, reason)``: no TeX engine on PATH, a compile error
    (its first error line) or a timeout."""
    engine = shutil.which(TEX_ENGINE)
    if engine is None:
        return None, f"{TEX_ENGINE} is not installed or not on PATH"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        (root / "paper.tex").write_text(tex, encoding="utf-8")
        for name, content in files.items():
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"file name {name!r} leaves the build directory")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        try:
            done = subprocess.run(
                [engine, "--keep-logs", "--outdir", str(root), "paper.tex"],
                cwd=root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"{TEX_ENGINE} timed out after {timeout_seconds:g} seconds"
        pdf = root / "paper.pdf"
        if done.returncode != 0 or not pdf.exists():
            return None, _reason(done.stderr + "\n" + done.stdout, root / "paper.log")
        return pdf.read_bytes(), ""
