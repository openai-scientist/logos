"""Public bench kits: a pinned list of source files, a frozen claim per task and the truth that
comes with it.

A kit lives in ``eval/kits/<name>/kit.json``. It holds the licence, every source file with its
URL and SHA-256, and the tasks. No data file is in git: ``build`` downloads each file into a cache
outside the repository and refuses a file whose hash differs from the pinned one.

    uv run --package logos-eval python eval/kits/kits.py build            # every kit
    uv run --package logos-eval python eval/kits/kits.py build r1 ml2     # some kits
    uv run --package logos-eval python eval/kits/kits.py build --cache DIR

The cache is ``LOGOS_KIT_CACHE`` when set, else ``logos-bench-store/kits`` beside the repository.
A kit never runs a test on a table. The truth that needs a computation (the pooled effect of the
held-out sites, the experimental interval) is computed by the scorer at scoring time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from logos_eval.bench.answer import Answer, Sign
from logos_eval.bench.score import Claim, Result, score_replication, score_significance

KITS_DIR = Path(__file__).resolve().parent
REPO_ROOT = KITS_DIR.parents[1]
KIT_NAMES = ("r1", "ml2", "lalonde")
#: Seed of every draw and every split in the kits, over a sorted list.
SEED = 20261103
_LFS_MAGIC = b"version https://git-lfs"
_TIMEOUT = 300


class KitError(Exception):
    """A source file is missing, unreachable or does not match its pinned hash."""


def default_cache() -> Path:
    env = os.environ.get("LOGOS_KIT_CACHE")
    return Path(env) if env else REPO_ROOT.parent / "logos-bench-store" / "kits"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_kit(name: str, kits_dir: Path = KITS_DIR) -> dict[str, Any]:
    return json.loads((kits_dir / name / "kit.json").read_text(encoding="utf-8"))


# -- download and hash check --------------------------------------------------------------------


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "logos-eval-kits"})
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:
            return response.read()
    except (urllib.error.URLError, OSError) as exc:
        raise KitError(f"cannot download {url}: {exc}") from exc


def _fetch(entry: dict[str, Any]) -> bytes:
    """The bytes of one source file. A Git LFS pointer is replaced by the file it points to."""
    body = _download(entry["url"])
    if body.startswith(_LFS_MAGIC) and entry.get("lfs_url"):
        body = _download(entry["lfs_url"])
    return body


def ensure_file(entry: dict[str, Any], cache: Path) -> Path:
    """The cached file, downloaded when it is missing or its hash differs. Raises ``KitError`` when
    the downloaded bytes do not have the pinned hash; a file with a wrong hash is never kept."""
    target = cache / entry["name"]
    if target.is_file() and sha256_file(target) == entry["sha256"]:
        return target
    body = _fetch(entry)
    actual = sha256_bytes(body)
    if actual != entry["sha256"]:
        raise KitError(
            f"{entry['name']}: hash {actual} differs from the pinned {entry['sha256']} "
            f"(source {entry['url']})"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return target


def join_csv_bytes(entry: dict[str, Any], cache: Path) -> bytes:
    """A table built from headerless numeric text files stacked in order, with a header row."""
    width = len(entry["columns"])
    lines = [",".join(entry["columns"])]
    for part in entry["parts"]:
        tokens = (cache / part).read_text(encoding="ascii").split()
        if len(tokens) % width:
            raise KitError(f"{entry['name']}: {part} has {len(tokens)} values, not n x {width}")
        for start in range(0, len(tokens), width):
            row = (repr(float(t)).removesuffix(".0") for t in tokens[start : start + width])
            lines.append(",".join(row))
    return ("\n".join(lines) + "\n").encode("ascii")


def _join_csv(entry: dict[str, Any], cache: Path) -> Path:
    body = join_csv_bytes(entry, cache)
    actual = sha256_bytes(body)
    if actual != entry["sha256"]:
        raise KitError(f"{entry['name']}: hash {actual} differs from the pinned {entry['sha256']}")
    target = cache / entry["name"]
    target.write_bytes(body)
    return target


def site_split(sites: list[str], seed: int = SEED) -> tuple[list[str], list[str]]:
    """One third of the sites (rounded down) go to the table, the rest are held out. A seeded
    shuffle of the sorted list, so the split is the same on every machine."""
    ordered = sorted(sites)
    random.Random(seed).shuffle(ordered)
    cut = len(ordered) // 3
    return sorted(ordered[:cut]), sorted(ordered[cut:])


def _check_sites(kit: dict[str, Any], cache: Path) -> None:
    import pandas as pd

    for slate in kit.get("slates", []):
        found = (
            pd.read_csv(cache / slate["file"], usecols=[slate["site_column"]], encoding="latin-1")[
                slate["site_column"]
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        if sorted(found) != slate["sites"]:
            raise KitError(f"{slate['file']}: the site list differs from the frozen one")
        table, held_out = site_split(slate["sites"])
        if table != slate["table_sites"] or held_out != slate["held_out_sites"]:
            raise KitError(f"{slate['file']}: the frozen site split is not the seeded split")


def build_kit(name: str, cache: Path, kits_dir: Path = KITS_DIR) -> list[Path]:
    """Download every source file of the kit into ``cache`` and check every hash."""
    kit = read_kit(name, kits_dir)
    cache = cache / name
    built = [ensure_file(entry, cache) for entry in kit["files"]]
    built += [_join_csv(entry, cache) for entry in kit.get("joins", [])]
    if kit.get("slates"):
        _check_sites(kit, cache)
    return built


# -- tasks --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    id: str
    kit: str
    claim: Claim
    #: Direction of the original finding: positive, negative, or None when the source states none.
    direction: Sign | None
    pilot: bool
    group: str
    files: tuple[str, ...]
    block_dois: tuple[str, ...]
    truth: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def load_tasks(name: str, kits_dir: Path = KITS_DIR) -> list[Task]:
    """Every task of the kit, pilot tasks included (they carry ``pilot``)."""
    kit = read_kit(name, kits_dir)
    tasks = []
    for item in kit["tasks"]:
        claim = item["claim"]
        tasks.append(
            Task(
                id=item["id"],
                kit=name,
                claim=Claim(outcome=claim["outcome"], exposure=claim["exposure"]),
                direction=claim.get("direction"),
                pilot=bool(item.get("pilot", False)),
                group=item.get("group", ""),
                files=tuple(item["files"]),
                block_dois=tuple(item.get("block", {}).get("dois", [])),
                truth=item.get("truth", {}),
                raw=item,
            )
        )
    return tasks


def scored_tasks(name: str, kits_dir: Path = KITS_DIR) -> list[Task]:
    return [t for t in load_tasks(name, kits_dir) if not t.pilot]


def score_r1(task: Task, answer: Answer | None) -> Result:
    """An R1 answer against the frozen SCORE label: met when the sign equals the original's and
    p is below 0.05. A task marked ``significance`` states an interaction with no single direction
    and is met when the test is significant at 0.05, whatever its sign."""
    if task.kit != "r1" or "criteria_met" not in task.truth:
        raise KitError(f"{task.id} has no label to score a replication")
    if task.raw["claim"].get("scoring") == "significance":
        return score_significance(answer, task.claim, criteria_met=bool(task.truth["criteria_met"]))
    if task.direction is None:
        raise KitError(f"{task.id} has no direction to score a replication")
    return score_replication(
        answer,
        task.claim,
        original_sign=task.direction,
        criteria_met=bool(task.truth["criteria_met"]),
    )


# -- command line -------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="download the source files of the kits and check hashes")
    build.add_argument("kits", nargs="*", help=f"any of {', '.join(KIT_NAMES)}; none means all")
    build.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args(argv)
    unknown = [k for k in args.kits if k not in KIT_NAMES]
    if unknown:
        parser.error(f"unknown kit {', '.join(unknown)}")
    cache = args.cache or default_cache()
    failed = False
    for name in args.kits or KIT_NAMES:
        try:
            files = build_kit(name, cache)
        except KitError as exc:
            failed = True
            print(f"{name}: FAILED: {exc}", file=sys.stderr)
            continue
        tasks = load_tasks(name)
        print(f"{name}: {len(files)} files match their hashes; {len(tasks)} tasks; {cache / name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
