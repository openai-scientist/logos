"""Fail when code text cites something a reader of this repository cannot open.

Comments and docstrings once cited planning notes (``spec §19``, rule ids such as ``(R1)``,
guard nicknames such as ``G-critic``), letters a design gave to its parts (``lane E``) and runs
by nickname (``live6``, ``live run 9``), the local working notes under ``plans/`` and the ids of
tasks. None of these is in the repository, so the rule or the part they stand for must be written
out instead. A Python name that carries such an id is named by what it holds.

    python scripts/check_text.py [path ...]
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".md", ".sh"}
# Applied migrations are history: they keep the text they were written with. This file and its
# test name the patterns it looks for.
SKIP = re.compile(r"(^|/)alembic/versions/|^scripts/(?:tests/test_)?check_text\.py$")
PATTERNS = {
    "spec citation": re.compile(r"\bspec(?: §| section \d|\s\d+\.\d)"),
    "run nickname": re.compile(r"\blive ?(?:run ?)?\d+\b|\b[Aa]udit of live"),
    "guard nickname": re.compile(r"\bG-(?:ask|critic|actionable|directive|subset|close)\b"),
    # A rule id alone in brackets, or leading a bracketed note: "(R1)", "(P3: ...)".
    "rule id": re.compile(r"\((?:R[1-9]|P[1-4]|B\d{1,2}|G\d)(?:\)|[;:]| \w)"),
    # A design's letter for one of its parts ("lane E", ``lane_c``, "phase D"): name the part by
    # what it does instead (exploration, confirmatory, robustness).
    "design shorthand": re.compile(r"\b[Ll]ane[ _-]?[A-Ea-e]\b|\b[Pp]hase [A-Z]\b"),
    # The local working notes: a plan, a brief or a saved result under ``plans/``.
    "working note": re.compile(r"\bplans/(?:evidence|archive|briefs|reports|[\w.-]+\.md)"),
    # A file that once held the limits of a bench: the limits are constants of its module.
    "bar file": re.compile(r"[\w.-]+-bars\.md\b"),
    # The id of a task in a to-do list ("T247"), or a numbered commit or wave of a plan.
    "task id": re.compile(r"\bT[1-9]\d{2}[a-z]?\b|\bcommit \d+\b|\bwave \d+\b"),
}
# A paper names the ways an analysis was repeated "(R1)", "(R2)": the writer's own printed labels.
REPEATED = re.compile(r"\(R[1-9]\)")
# A name that carries the id of a gate, a task or a round ("G1_MAX", ``_g1``, ``t247_rows``)
# instead of what it holds.
SYMBOL = re.compile(r"(?:^|_)[GgTt]\d+(?:_|$)")


def files(paths: list[str]) -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *paths],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [ROOT / p for p in listed if Path(p).suffix in SUFFIXES and not SKIP.search(p)]


def text_problems(text: str) -> list[tuple[int, str, str]]:
    """``(line, kind, text)`` of each line that cites something outside the repository."""
    return [
        (number, name, line.strip())
        for number, line in enumerate(text.splitlines(), 1)
        for name, pattern in PATTERNS.items()
        if pattern.search(line)
    ]


def symbol_problems(source: str) -> list[tuple[int, str, str]]:
    """``(line, kind, name)`` of each function, class or assigned name that carries an id."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
        else:
            continue
        found += [(node.lineno, "id in a name", n) for n in names if SYMBOL.search(n)]
    return found


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # a Windows console is cp1252
    problems = 0
    for path in files(argv):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        writer = path.is_relative_to(ROOT / "stages" / "writing")
        found = text_problems(REPEATED.sub("", text) if writer else text)
        if path.suffix == ".py":
            found += symbol_problems(text)
        for number, name, line in found:
            problems += 1
            print(f"{path.relative_to(ROOT).as_posix()}:{number}: {name}: {line}")
    if problems:
        print(f"\n{problems} line(s) cite text outside the repository; write the rule out instead.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
