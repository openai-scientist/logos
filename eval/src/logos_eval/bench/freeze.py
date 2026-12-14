"""Register a held-out run before it starts.

``register`` writes the commit, every hash, the configuration of the system and the decision
rules. ``check`` refuses a run that differs from it in any of them. The registration is committed
after the commit it names, so what changed since may only be registrations."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logos_eval.bench import verdict
from logos_eval.bench.contract import BenchRefused
from logos_eval.bench.runner import git, read, write
from logos_eval.s1.key import ROOT

WHERE = "eval/bench/registrations"
FOLDER = ROOT / WHERE
KEPT = ("suite", "tier", "fake", "hashes", "config")


def register(made: dict[str, Any], folder: Path = FOLDER) -> Path:
    if made["fake"]:
        raise BenchRefused("a run of the scripted model is never registered")
    if made["uncommitted"]:
        raise BenchRefused("commit the working tree first: a registration names one commit")
    path = folder / f"{made['suite']}.json"
    if path.is_file():
        raise BenchRefused(
            f"{path.name} exists: a new series starts by removing it, with the reason in the commit"
        )
    kept = {name: made[name] for name in (*KEPT, "commit")}
    write(path, {**kept, "rules": verdict.rules(), "registered": datetime.now(UTC).isoformat()})
    return path


def changed_since(commit: str) -> list[str]:
    return [name for name in git("diff", "--name-only", commit, "HEAD").splitlines() if name]


def check(made: dict[str, Any], folder: Path = FOLDER) -> None:
    path = folder / f"{made['suite']}.json"
    if not path.is_file():
        raise BenchRefused(f"{made['suite']} is not registered: task bench -- register")
    if made["uncommitted"]:
        raise BenchRefused("the working tree has changes: a held-out run is tied to one commit")
    held = read(path)
    for name in KEPT:
        if held[name] != made[name]:
            raise BenchRefused(f"{name} differs from the registration")
    if held["rules"] != verdict.rules():
        raise BenchRefused("the decision rules differ from the registration")
    if other := [n for n in changed_since(held["commit"]) if not n.startswith(f"{WHERE}/")]:
        raise BenchRefused(f"changed since the registration: {', '.join(other[:5])}")
