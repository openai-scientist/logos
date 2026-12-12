"""The frozen S2 answer key: one case per project of the workbook whose dataset has an S1 key."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from logos_eval.s1.key import ROOT
from logos_eval.s1.key import load_answers as _load

KEY_DIR = ROOT / "eval" / "s2"
#: the spec's S2: every project of the workbook as a topic in words, with no data
TOPICS_DIR = KEY_DIR / "topics"
TIERS = {"mvp": KEY_DIR, "topics": TOPICS_DIR}
CACHE = ROOT / ".cache" / "bench" / "s2"


def load_answers(key_dir: Path = KEY_DIR) -> tuple[dict[str, Any], str]:
    """(answers, their sha256), only when the file is the one ``FROZEN.md`` names."""
    return _load(key_dir)
