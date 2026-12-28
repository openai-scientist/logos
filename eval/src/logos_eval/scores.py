"""Where a run's scores are kept: a score is never written over. Each scoring
writes a new file, named by the scorer version and the time, under
``.cache/bench/scores/<group>/<run>/``, beside the run and linked to it by its id. A rescore adds
a file and no observation: the run is the same run.

A run scored before this store existed has its ``score.json`` in its own folder; it is read when
the store holds nothing for the run, and it is never touched."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_eval import tables

Json = dict[str, Any]
STORE = tables.CACHE / "scores"
LEGACY = "score.json"


def _home(folder: Path) -> Path:
    """The store's folder of a run: its group (``runs`` or ``plain_agent``) and its id."""
    return STORE / folder.parent.name / folder.name


def save(folder: Path, body: Json) -> Path:
    """Write one more score of the run in ``folder``; return its path. Nothing is overwritten."""
    home = _home(folder)
    home.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = home / f"score-{body.get('scorer') or 'unknown'}-{stamp}.json"
    n = 1
    while path.exists():  # two scores in the same microsecond: still two files
        path = home / f"score-{body.get('scorer') or 'unknown'}-{stamp}-{n}.json"
        n += 1
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def history(folder: Path) -> list[Path]:
    """Every score of the run, oldest first: the legacy ``score.json`` then the store's files."""
    legacy = [folder / LEGACY] if (folder / LEGACY).is_file() else []
    home = _home(folder)
    kept = sorted(home.glob("score-*.json"), key=_stamp) if home.is_dir() else []
    return legacy + kept


def _stamp(path: Path) -> str:
    parts = path.stem.split("-")
    return "-".join(parts[2:])


def latest_path(folder: Path) -> Path | None:
    found = history(folder)
    return found[-1] if found else None


def latest(folder: Path) -> Json:
    """The newest score of the run, or ``{}`` when it was never scored."""
    path = latest_path(folder)
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


#: the verdict shown of a score that names no rule: it was judged by the one before 2026-12-26
NOT_RESCORED = "not_rescored"


def earlier(folder: Path) -> Json:
    """The newest score of the run by the rule before 2026-12-26, which named no ``rule``, or
    ``{}``: a report gives it beside today's."""
    held = (json.loads(p.read_text(encoding="utf-8")) for p in reversed(history(folder)))
    return next((s for s in held if "rule" not in s), {})


def name_of(path: Path | None) -> str | None:
    """A score file named so the report can cite it: from the store or the run's folder."""
    if path is None:
        return None
    if path.name == LEGACY:
        return f"{path.parent.parent.name}/{path.parent.name}/{LEGACY}"
    return str(path.relative_to(STORE)).replace("\\", "/")
