"""Keep a batch's evidence for the long term, outside `.cache`, append-only and indexed.

    python -m logos_eval.archive small [--to E:/Working/capstone/logos-evidence] [--backup <dir>]
    python -m logos_eval.archive verify small [--to ...]

Copies, for every run the batch's ledger names: the run folder (LOGOS or plain agent), the key of
its desk, the ledger, every report generated for the batch, and the plans that froze it. A file
already archived is never overwritten: the same bytes are skipped, different bytes stop the
archive with the path (history is kept). `index.json` lists every archived file
with its size and sha256, and the batch file's `retention` and `owner`; `README.md` says what
the folder holds and how to trace a number back. `--backup` mirrors the archive to a second place.
`verify` is the restore test: it copies the archive into a temporary folder and checks every file
there against the hash `index.json` holds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from logos_eval import tables

ROOT = tables.ROOT
BENCH = tables.CACHE
BATCHES = ROOT / "eval" / "batches"
DEFAULT_TO = ROOT.parent / "logos-evidence"
NOTES = ("spec-evaluation-1.1.md", "benchmark/PREREG-5.md", "progress-bench.md")
PLANS = tuple(f"plans/{name}" for name in NOTES)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Clash(Exception):
    """An archived file would be overwritten by different bytes."""


def keep(source: Path, target: Path, index: dict[str, dict]) -> str:
    """Copy one file unless the archive holds it already; return what happened."""
    if target.exists():
        if sha256(target) != sha256(source):
            raise Clash(f"{target} is archived with other bytes than {source}")
        state = "kept"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        state = "added"
    index[target.as_posix()] = {"bytes": target.stat().st_size, "sha256": sha256(target)}
    return state


def tree(source: Path, target: Path, index: dict[str, dict], counts: dict[str, int]) -> None:
    for path in sorted(p for p in source.rglob("*") if p.is_file()):
        state = keep(path, target / path.relative_to(source), index)
        counts[state] = counts.get(state, 0) + 1


def archive(batch: str, to: Path) -> dict:
    ledger_path = BENCH / "ledgers" / f"{batch}.json"
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    home = to / batch
    index: dict[str, dict] = {}
    counts: dict[str, int] = {}
    open_runs, missing = [], []
    desks = set()
    for entry in ledger["runs"]:
        if entry.get("desk"):
            desks.add(entry["desk"])
        if not entry.get("closed"):
            open_runs.append(entry.get("ticket"))
            continue
        run = entry.get("run")
        if not run:
            continue
        kind = "plain_agent" if entry["arm"] == "plain_agent" else "runs"
        source = BENCH / kind / run
        if not source.is_dir():
            missing.append(f"{kind}/{run}")
            continue
        tree(source, home / kind / run, index, counts)
        scored = BENCH / "scores" / kind / run  # every versioned score of the run
        if scored.is_dir():
            tree(scored, home / "scores" / kind / run, index, counts)
    for desk in sorted(desks):
        if (BENCH / "keys" / desk).is_dir():
            tree(BENCH / "keys" / desk, home / "keys" / desk, index, counts)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    # the ledger moves while a batch runs: each archive keeps its own dated copy
    keep(ledger_path, home / "ledgers" / f"{batch}-{stamp}.json", index)
    for report in sorted((BENCH / "reports").glob(f"{batch}*")):
        if report.is_dir():
            tree(report, home / "reports" / report.name, index, counts)
    for plan in PLANS:
        source = ROOT / plan
        if source.is_file():
            name = f"{source.stem}-{sha256(source)[:12]}{source.suffix}"
            keep(source, home / "plans" / name, index)
    faults = ROOT / "eval" / "faults.jsonl"
    if faults.is_file():
        keep(faults, home / "faults" / f"faults-{sha256(faults)[:12]}.jsonl", index)
    old = BATCHES / "history" / f"{batch}.json"
    held = old if old.is_file() else BATCHES / f"{batch}.json"
    plan = json.loads(held.read_text(encoding="utf-8")) if held.is_file() else {}
    if held.is_file():
        keep(held, home / "batches" / f"{batch}-{sha256(held)[:12]}.json", index)
    old = home / "index.json"
    merged = json.loads(old.read_text(encoding="utf-8"))["files"] if old.exists() else {}
    merged.update(index)
    summary = {
        "batch": batch,
        "archived_at": stamp,
        "retention": plan.get("retention") or "not set in the batch file",
        "owner": plan.get("owner") or "not set in the batch file",
        "ledger_spent_usd": ledger.get("spent_usd"),
        "runs_in_ledger": len(ledger["runs"]),
        "open_runs_not_archived": open_runs,
        "missing_run_folders": missing,
        "copied": counts,
        "files": dict(sorted(merged.items())),
    }
    old.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    (home / "README.md").write_text(
        README.format(batch=batch, retention=summary["retention"], owner=summary["owner"]),
        encoding="utf-8",
    )
    return {k: v for k, v in summary.items() if k != "files"}


def mirror(home: Path, backup: Path) -> dict:
    """Copy the archive of one batch to a second place, append-only as the first."""
    index: dict[str, dict] = {}
    counts: dict[str, int] = {}
    # index.json and README.md describe the archive and are rewritten on each archive; every
    # other file is evidence and stays append-only in the backup as in the first copy
    described = {"index.json", "README.md"}
    for path in sorted(p for p in home.rglob("*") if p.is_file()):
        target = backup / home.name / path.relative_to(home)
        if path.parent == home and path.name in described:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            counts["rewritten"] = counts.get("rewritten", 0) + 1
            continue
        state = keep(path, target, index)
        counts[state] = counts.get(state, 0) + 1
    return {"backup": str(backup / home.name), "copied": counts}


def verify(home: Path) -> dict:
    """The restore test: copy the archive into a temporary folder, then hash every file there
    against ``index.json``. What is missing or differs is named."""
    files = json.loads((home / "index.json").read_text(encoding="utf-8"))["files"]
    with tempfile.TemporaryDirectory() as scratch:
        restored = Path(scratch) / home.name
        shutil.copytree(home, restored)
        missing, differ = [], []
        for name, held in files.items():
            # the index names files where the archive was first written; a backup holds the same
            # tree under another root, so read each name from the batch folder down
            parts = Path(name).parts
            path = restored.joinpath(*parts[parts.index(home.name) + 1 :])
            if not path.is_file():
                missing.append(name)
            elif sha256(path) != held["sha256"]:
                differ.append(name)
    return {"files": len(files), "restored_and_same": len(files) - len(missing) - len(differ),
            "missing": missing, "differ": differ}  # fmt: skip


README = """# Evidence of the bench batch `{batch}`

Append-only copy of the batch's evidence, made by `python -m logos_eval.archive {batch}`.
A file here is never overwritten; a newer ledger, report or plan is added beside the older one.

- `runs/<run>/`: one LOGOS run (run.json, records.jsonl, events.jsonl, blobs/, person/, products).
- `plain_agent/<run>/`: one plain-agent run.
- `keys/<desk>/`: the case's key and truth for each desk the batch used.
- `ledgers/`: the batch ledger at each archive time (spending, open and closed runs).
- `reports/`: every report generated for the batch, each version in its own folder.
- `plans/`, `faults/`: the spec, PREREG, progress log and fault list, named by their hash.
- `scores/`: every versioned score of each run; a rescore adds a file beside the older ones.
- `batches/`: the batch file with its planned matrix, named by its hash.
- `index.json`: every file with its size and sha256.

Retention: {retention}. Owner: {owner}.
Restore test: `python -m logos_eval.archive verify {batch}` copies this folder to a temporary
place and checks every file against `index.json`.

To trace a number of a report back to its event: `task bench -- trace <run> <event or key>`,
pointed at the run folder here.
"""


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    checking = bool(argv) and argv[0] == "verify"
    parser.add_argument("batch")
    parser.add_argument("--to", type=Path, default=DEFAULT_TO)
    if not checking:
        parser.add_argument("--backup", type=Path, help="a second place that mirrors the archive")
    args = parser.parse_args(argv[1:] if checking else argv)
    if checking:
        found = verify(args.to / args.batch)
        print(json.dumps(found, indent=1, ensure_ascii=False))
        return 1 if found["missing"] or found["differ"] else 0
    made = archive(args.batch, args.to)
    if args.backup:
        made["backup"] = mirror(args.to / args.batch, args.backup)
    print(json.dumps(made, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
