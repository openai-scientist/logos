"""The frozen answer key and the files it was computed from."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
KEY_DIR = ROOT / "eval" / "s1"
CACHE = ROOT / ".cache" / "bench" / "s1"
ANSWERS = "answers.mvp.json"
P60_DIR = KEY_DIR / "p60"
P60_ANSWERS = "answers.json"


class BenchError(Exception):
    """The bench cannot run honestly: a key or a data file is not the frozen one."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_sha256(key_dir: Path) -> str:
    """The sha256 ``FROZEN.md`` of ``key_dir`` names."""
    frozen = (key_dir / "FROZEN.md").read_text(encoding="utf-8")
    named = re.search(r"sha256 `([0-9a-f]{64})`", frozen)
    if not named:
        raise BenchError(f"{key_dir / 'FROZEN.md'} names no sha256")
    return named[1]


def load_answers(key_dir: Path = KEY_DIR, name: str = ANSWERS) -> tuple[dict[str, Any], str]:
    """(answers, their sha256), only when the file is the one ``FROZEN.md`` names."""
    named = frozen_sha256(key_dir)
    path = key_dir / name
    found = sha256(path)
    if found != named:
        raise BenchError(f"{path} has sha256 {found}; FROZEN.md froze {named}")
    return json.loads(path.read_text(encoding="utf-8")), found


def dataset_paths(spec: dict[str, Any], raw: Path) -> dict[str, Path]:
    """name in the key -> file under ``raw``. The key was written with Windows separators."""
    return {name: raw.joinpath(*name.split("\\")) for name in spec["files"]}


def file_problems(answers: dict[str, Any], raw: Path) -> list[str]:
    """One line per file that is missing or differs from the one the key was computed on. A key
    that names the hash of a table's documentation checks the ``.names`` beside it too."""
    wanted: dict[Path, str] = {}
    for spec in answers["datasets"].values():
        for name, path in dataset_paths(spec, raw).items():
            wanted[path] = spec["files"][name]
            if "documentation_sha256" in spec:
                wanted[path.with_suffix(".names")] = spec["documentation_sha256"]
    problems = []
    for path, named in wanted.items():
        if not path.is_file():
            problems.append(f"{path}: missing")
        elif (found := sha256(path)) != named:
            problems.append(f"{path}: sha256 {found}, the key has {named}")
    return problems
