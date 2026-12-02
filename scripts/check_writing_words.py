"""Fail when the writing stage's code holds a new list of words.

What a paper says, and the words that say it, belong to the Writing Bank, the contract or the
record of the study: code reads them from there. A list of words typed into the code (a regex of
alternatives, a tuple or a dict of phrases) is knowledge the bank's reviewers never saw, and it
fits the studies its author had in mind. This check finds every such list in
``stages/writing/src/logos_writing`` and compares it with the lists already on file
(``scripts/writing_words.txt``): a list that is not on file is a problem, and so is a line of the
file whose list is gone. The file only shrinks: a list leaves it when its words move to the bank,
and no list is added to it without the owner's word.

    python scripts/check_writing_words.py          # check
    python scripts/check_writing_words.py --list   # print every list found, as the file holds them
"""

import ast
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "stages" / "writing" / "src" / "logos_writing"
ON_FILE = ROOT / "scripts" / "writing_words.txt"
#: The fewest words that make a list.
LEAST = 3
#: The functions of ``re`` whose first argument is a pattern.
PATTERN_CALLS = {"compile", "search", "match", "fullmatch", "sub", "subn", "findall", "finditer"}
#: A word of a language, as a list holds it: letters, with spaces, hyphens or apostrophes inside.
WORD = re.compile(r"^[a-z][a-z' -]{2,}$")
#: What a pattern holds that is no letter of a word: escapes, classes and quantifiers.
SYNTAX = re.compile(r"\\[a-zA-Z]|\[[^\]]*\]|\{\d*,?\d*\}|\(\?[:=!<P][^)]*?>?")


def word_alternatives(pattern: str) -> int:
    """How many alternatives of ``pattern`` hold a word of three letters or more."""
    bare = SYNTAX.sub(" ", pattern)
    return sum(1 for part in bare.split("|") if re.search(r"[a-z]{3,}", part))


def _text(node: ast.AST) -> str | None:
    """The literal text of a string, of strings joined by ``+`` or written side by side, or of an
    f-string's fixed parts; None for anything else."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value for v in node.values if isinstance(v, ast.Constant))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None or right is None else left + right
    return None


def _is_pattern_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in PATTERN_CALLS
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "re"
        and bool(node.args)
    )


def _is_word_collection(node: ast.AST) -> bool:
    """A tuple, list or set of words, or a dict whose keys or values are words or phrases."""
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        items = [_text(e) for e in node.elts]
    elif isinstance(node, ast.Dict):
        keys = [_text(k) for k in node.keys if k is not None]
        values = [_text(v) for v in node.values]
        return _words(keys) >= LEAST or sum(1 for v in values if v and " " in v) >= LEAST
    else:
        return False
    return _words(items) >= LEAST


def _words(items: list[str | None]) -> int:
    return sum(1 for i in items if i is not None and WORD.match(i))


def _mark(node: ast.AST) -> str:
    return hashlib.sha256(ast.unparse(node).encode()).hexdigest()[:10]


def lists_of(source: str) -> list[tuple[int, str, str]]:
    """``(line, name, mark)`` of each list of words in ``source``: a pattern of word
    alternatives anywhere, and a collection of words assigned at the top of the module. ``name``
    is the constant it is assigned to, or the function it is written in; ``mark`` changes when
    the list does."""
    tree = ast.parse(source)
    found: list[tuple[int, str, str]] = []
    scope: dict[int, str] = {}
    for holder in ast.walk(tree):
        if isinstance(holder, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for inner in ast.walk(holder):
                scope.setdefault(id(inner), holder.name)
    named: dict[int, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            name = next((t.id for t in targets if isinstance(t, ast.Name)), None)
            if name is None:
                continue
            for inner in ast.walk(node.value):
                named[id(inner)] = name
            if _is_word_collection(node.value):
                found.append((node.lineno, name, _mark(node.value)))
    for node in ast.walk(tree):
        if not _is_pattern_call(node):
            continue
        pattern = _text(node.args[0])
        if pattern is None or word_alternatives(pattern) < LEAST:
            continue
        name = named.get(id(node)) or scope.get(id(node)) or "module"
        found.append((node.lineno, name, _mark(node.args[0])))
    return sorted(set(found))


def found_lists(root: Path = SOURCE) -> dict[str, int]:
    """Every list of the writing code as ``path:name:mark`` -> its line."""
    out: dict[str, int] = {}
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root).as_posix()
        for line, name, mark in lists_of(path.read_text(encoding="utf-8")):
            out[f"{relative}:{name}:{mark}"] = line
    return out


def on_file(path: Path = ON_FILE) -> list[str]:
    """The lists the file holds: the first field of each line that is not a comment."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [x.split()[0] for x in lines if x.strip() and not x.startswith("#")]


def problems(found: dict[str, int], filed: list[str]) -> list[str]:
    out = [
        f"problem: {key.split(':')[0]}:{line}: a list of words in code ({key}); read the words "
        "from the Writing Bank, the contract or the record"
        for key, line in found.items()
        if key not in filed
    ]
    out += [
        f"problem: scripts/writing_words.txt: {key} is on file but no longer in the code; "
        "remove its line"
        for key in filed
        if key not in found
    ]
    return out


def main(argv: list[str]) -> int:
    found = found_lists()
    if "--list" in argv:
        for key in found:
            print(key)
        return 0
    out = problems(found, on_file())
    for line in out:
        print(line)
    if out:
        print(f"\n{len(out)} problem(s): the lists of words on file may only shrink.")
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
