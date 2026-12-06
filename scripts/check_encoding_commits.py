"""Fail when one commit changes both how a table is encoded for a model and the independent
recompute. The recompute reads the same data its own way, so a change of the encoding that edits
it in the same commit could hide a difference it exists to find.

Two commits in a row still pass: what holds an encoding to its version is the digest test of
``packages/analysis``. Commits before ``FIRST`` are history.

    python scripts/check_encoding_commits.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST = "b79f111b"
# Commits already in the shared history: history moves forward only, so they cannot be split.
# 86350d59 added the ordered `scores` mapping to both sides; the two implementations differ
# (the recompute normalises labels and refuses conflicting aliases).
ACCEPTED = frozenset({"86350d59e638fec594ee405db5586b6a1ff0a361"})
ENCODING = "packages/analysis/src/logos_analysis/frame.py"
RECOMPUTE = "packages/recompute/src/logos_recompute/core.py"
_MARK = "@"


def offenders(log: str) -> list[str]:
    """The commits of ``log`` (``git log --format=@%H --name-only``) that change both files."""
    found: list[str] = []
    commit, files = "", set()
    for line in [*log.splitlines(), _MARK]:
        if line.startswith(_MARK):
            if {ENCODING, RECOMPUTE} <= files:
                found.append(commit)
            commit, files = line[len(_MARK) :], set()
        elif line.strip():
            files.add(line.strip())
    return found


def main() -> int:
    log = subprocess.run(
        ["git", "log", f"--format={_MARK}%H", "--name-only", f"{FIRST}..HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    bad = [commit for commit in offenders(log) if commit not in ACCEPTED]
    for commit in bad:
        print(f"{commit}: changes both {ENCODING} and {RECOMPUTE}; split it into two commits")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
