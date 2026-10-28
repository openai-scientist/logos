"""Fail when code text cites something a reader of this repository cannot open.

Comments and docstrings once cited planning notes (``spec §19``, rule ids such as ``(R1)``,
guard nicknames such as ``G-critic``), letters a design gave to its parts (``lane E``) and runs
by nickname (``live6``, ``live run 9``). None of these is in the repository, so the rule or the
part they stand for must be written out instead.

    python scripts/check_text.py [path ...]
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".yaml", ".yml", ".toml"}
# Applied migrations are history: they keep the text they were written with. This file names
# the patterns it looks for.
SKIP = re.compile(r"(^|/)alembic/versions/|^scripts/check_text\.py$")
PATTERNS = {
    "spec citation": re.compile(r"\bspec(?: §| section \d|\s\d+\.\d)"),
    "run nickname": re.compile(r"\blive ?(?:run ?)?\d+\b|\b[Aa]udit of live"),
    "guard nickname": re.compile(r"\bG-(?:ask|critic|actionable|directive|subset|close)\b"),
    # A rule id alone in brackets, or leading a bracketed note: "(R1)", "(P3: ...)".
    "rule id": re.compile(r"\((?:R[1-9]|P[1-4]|B\d{1,2}|G\d)(?:\)|[;:]| \w)"),
    # A design's letter for one of its parts ("lane E", ``lane_c``, "phase D"): name the part by
    # what it does instead (exploration, confirmatory, robustness).
    "design shorthand": re.compile(r"\b[Ll]ane[ _-]?[A-Ea-e]\b|\b[Pp]hase [A-Z]\b"),
}


def files(paths: list[str]) -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [ROOT / p for p in listed if Path(p).suffix in SUFFIXES and not SKIP.search(p)]


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a Windows console is cp1252
    problems = 0
    for path in files(argv):
        if not path.exists():
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for name, pattern in PATTERNS.items():
                if pattern.search(line):
                    problems += 1
                    print(f"{path.relative_to(ROOT).as_posix()}:{number}: {name}: {line.strip()}")
    if problems:
        print(f"\n{problems} line(s) cite text outside the repository; write the rule out instead.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
