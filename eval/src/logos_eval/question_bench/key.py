"""The Question bench's keys and the manifest that names their sha256.

Two keys live under ``eval/question_bench/``: ``answers.mvp.json`` (the projects of
``eval/topics.json`` on today's public tables, built by ``build_key.py``) and ``gold/cases.json``
(14 situations on real papers). ``MANIFEST.json`` beside them is written by :func:`record` and
names the sha256 of each; a key is read only when its bytes are the ones named.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
KEY_DIR = ROOT / "eval" / "question_bench"
MANIFEST = "MANIFEST.json"
#: key name -> its path under ``KEY_DIR``
KEYS = {"mvp": "answers.mvp.json", "gold": "gold/cases.json"}
#: the commit the keys were taken back from after da3b3ffda deleted them
RESTORED_FROM = "ff72bfe39"


class BenchError(Exception):
    """The bench cannot run honestly: a key is not the one the manifest names."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(date: str, key_dir: Path = KEY_DIR) -> dict[str, Any]:
    """Write ``MANIFEST.json``: the sha256 of every key as it is on disk now."""
    manifest = {
        "restored_from": RESTORED_FROM,
        "recorded": date,
        "sha256": {path: sha256(key_dir / path) for path in KEYS.values()},
    }
    text = json.dumps(manifest, indent=1) + "\n"
    (key_dir / MANIFEST).write_text(text, encoding="utf-8", newline="\n")
    return manifest


def load_answers(name: str = "mvp", key_dir: Path = KEY_DIR) -> tuple[dict[str, Any], str]:
    """(key, its sha256), only when the file is the one ``MANIFEST.json`` names."""
    if name not in KEYS:
        raise BenchError(f"no key {name}: one of {sorted(KEYS)}")
    named = json.loads((key_dir / MANIFEST).read_text("utf-8"))["sha256"][KEYS[name]]
    path = key_dir / KEYS[name]
    found = sha256(path)
    if found != named:
        raise BenchError(f"{path} has sha256 {found}; {MANIFEST} names {named}")
    return json.loads(path.read_text(encoding="utf-8")), found
