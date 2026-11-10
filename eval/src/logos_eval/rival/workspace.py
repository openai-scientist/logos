"""The workspace of the coding-agent rival: a folder, saved scripts and a subprocess that runs them.

The subprocess is NOT a security sandbox. It has a time limit, the workspace as its working
directory and an environment without the caller's variables, but it can still read and write
anywhere the user can, and it has network access. Run it only on code from a model you chose to
trust with that machine; the bench machine is such a place, an unknown host is not.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

DATA_FILE = "data.csv"
SCRIPT_DIR = "scripts"
#: An observation is cut to this many characters, so one noisy script cannot fill the context.
OUTPUT_LIMIT = 6000
_KEEP_ENV = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL")


class WorkspaceError(ValueError):
    """A path or a request the workspace refuses; the message goes back to the agent."""


@dataclass(frozen=True)
class RunResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def clip(text: str, limit: int = OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n[... cut ...]\n" + text[-limit // 2 :]


class Workspace:
    def __init__(self, root: Path, *, python: str = sys.executable) -> None:
        self.root = root.resolve()
        self.python = python
        (self.root / SCRIPT_DIR).mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        """The file ``name`` inside the workspace; a path that leaves it is refused."""
        target = (self.root / name).resolve()
        if not target.is_relative_to(self.root):
            raise WorkspaceError(f"{name!r} is outside the workspace")
        return target

    def read(self, name: str) -> str:
        target = self.path(name)
        try:
            return clip(target.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            raise WorkspaceError(f"cannot read {name!r}: {exc.strerror or exc}") from exc

    def write(self, name: str, content: str) -> None:
        target = self.path(name)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise WorkspaceError(f"cannot write {name!r}: {exc.strerror or exc}") from exc

    def save_script(self, code: str) -> str:
        """Save ``code`` as the next numbered script; return its workspace-relative name."""
        count = len(list((self.root / SCRIPT_DIR).glob("*.py")))
        name = f"{SCRIPT_DIR}/{count + 1:03d}.py"
        self.write(name, code)
        return name

    def run(self, script: str, *, timeout: float) -> RunResult:
        target = self.path(script)
        if not target.is_file():
            raise WorkspaceError(f"{script!r} is not a saved script")
        env = {k: os.environ[k] for k in _KEEP_ENV if k in os.environ}
        env["PYTHONHASHSEED"] = "0"
        env["PYTHONIOENCODING"] = "utf-8"
        try:
            done = subprocess.run(
                [self.python, str(target)],
                cwd=self.root,
                env=env,
                capture_output=True,
                timeout=max(timeout, 1.0),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            return RunResult(None, _text(exc.stdout), _text(exc.stderr), True)
        return RunResult(done.returncode, _text(done.stdout), _text(done.stderr), False)


def _text(raw: bytes | None) -> str:
    return (raw or b"").decode("utf-8", errors="replace")
