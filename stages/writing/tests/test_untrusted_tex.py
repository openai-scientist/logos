"""TeX that a paper's own text could carry must not run a command on the engine."""

import shutil
from pathlib import Path

import pytest

from logos_writing import compile as compile_module

needs_tectonic = pytest.mark.skipif(
    shutil.which("tectonic") is None, reason="tectonic is not installed on this machine"
)

DOCUMENT = rb"""\documentclass{article}
\begin{document}
%s
Plain text.
\end{document}
"""
SHELL_ESCAPE = rb"\immediate\write18{echo escaped > marker.txt}"
#: A write that TeX allows beside the source: it proves the marker check can see a file.
ALLOWED_WRITE = rb"\immediate\openout3=marker.txt \immediate\write3{written}\immediate\closeout3"


def _compile_and_find_marker(monkeypatch, tex: bytes) -> tuple[list[str], bool]:
    seen: dict[str, object] = {}
    run = compile_module.subprocess.run

    def spy(args, **kwargs):
        done = run(args, **kwargs)
        seen["args"] = [str(a) for a in args]
        seen["marker"] = (Path(kwargs["cwd"]) / "marker.txt").exists()
        return done

    monkeypatch.setattr(compile_module.subprocess, "run", spy)
    compile_module.compile_pdf({"paper.tex": DOCUMENT % tex})
    return seen["args"], seen["marker"]  # type: ignore[return-value]


@needs_tectonic
def test_tex_with_write18_does_not_run_a_command(monkeypatch):
    args, marker = _compile_and_find_marker(monkeypatch, SHELL_ESCAPE)
    assert marker is False
    assert not any("shell-escape" in a or a.startswith("-Z") for a in args)


@needs_tectonic
def test_the_marker_check_sees_a_file_that_tex_may_write(monkeypatch):
    """Positive control: a file written beside the source is found, so the check above can fail."""
    _, marker = _compile_and_find_marker(monkeypatch, ALLOWED_WRITE)
    assert marker is True
