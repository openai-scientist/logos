"""Print how each stage's contract items stand against their published standards.

The table comes from the method cards in each stage's ``rules.py``: step, standard, and how many
requirements code checks, follows as guidance, does differently or lacks, and how many ``check``
rows name no proof (a test with a reference value and a violation case). It gives no score. Run it
with ``uv run --all-packages python scripts/conformance.py``. With ``--check`` it also collects every
named proof in its project and exits non-zero when one does not exist.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

STAGES = {
    "dataset": "logos_dataset.rules",
    "hypothesis": "logos_hypothesis.rules",
    "experiment_design": "logos_experiment_design.rules",
    "execution": "logos_execution.rules",
}
STATUSES = ("check", "guidance", "different", "missing")
LEVELS = ("must", "should")
ROOT = Path(__file__).resolve().parents[1]


def counts(requirements) -> Counter:
    """How many requirements hold each pair of level and status."""
    return Counter((r.level, r.status) for r in requirements)


def unproved(requirements) -> int:
    """How many ``check`` requirements name no proof."""
    return sum(1 for r in requirements if r.status == "check" and not r.proof)


def row(label: str, standard: str, counted: Counter, missing_proof: int) -> str:
    cells = [f"{counted[(level, status)]:>3}" for level in LEVELS for status in STATUSES]
    return f"{label:<22} {standard[:48]:<48} " + " ".join(cells) + f" {missing_proof:>6}"


def project_dirs(root: Path) -> dict[str, Path]:
    """Every project directory of ``scripts/lanes.toml``, by name."""
    config = tomllib.loads((root / "scripts" / "lanes.toml").read_text(encoding="utf-8"))
    return {name: root / body["dir"] for name, body in config["projects"].items()}


def collect(project: Path, node_ids: list[str]) -> subprocess.CompletedProcess[str]:
    """Collect test ids (relative to ``project``) without running them."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            *node_ids,
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )


def check_proofs(root: Path, proofs: list[str]) -> list[str]:
    """The proofs that cannot be collected, each with the reason."""
    dirs = project_dirs(root)
    by_project: dict[Path, list[str]] = {}
    problems = []
    for proof in sorted(set(proofs)):
        path = (root / proof.partition("::")[0]).resolve()
        owner = max(
            (d for d in dirs.values() if d.resolve() in path.parents),
            key=lambda d: len(d.parts),
            default=None,
        )
        if "::" not in proof or owner is None:
            problems.append(f"{proof}: not a 'path::test' inside a project of scripts/lanes.toml")
            continue
        by_project.setdefault(owner, []).append(proof)
    for owner, group in by_project.items():
        local = {}
        for proof in group:
            file, _, test = proof.partition("::")
            local[proof] = (
                f"{(root / file).resolve().relative_to(owner.resolve()).as_posix()}::{test}"
            )
        if collect(owner, list(local.values())).returncode == 0:
            continue
        for proof, node_id in local.items():
            result = collect(owner, [node_id])
            if result.returncode != 0:
                problems.append(f"{proof}: not collected (pytest exit {result.returncode})")
    return problems


def main(argv: list[str]) -> int:
    heads = [f"{level[0]}:{status[:3]}" for level in LEVELS for status in STATUSES]
    print(
        f"{'step':<22} {'standard':<48} "
        + " ".join(f"{h:>5}" for h in heads).replace("  ", " ")
        + " unprov"
    )
    proofs: list[str] = []
    grand = 0
    for stage, module in STAGES.items():
        cards = importlib.import_module(module).METHOD_CARDS
        print(f"\n{stage}")
        total: Counter = Counter()
        missing = 0
        for card in cards:
            found = counts(card.requirements)
            total += found
            missing += unproved(card.requirements)
            proofs += [r.proof for r in card.requirements if r.proof]
            print(row(card.step, card.standard, found, unproved(card.requirements)))
        print(row("all steps", "", total, missing))
        grand += missing
    print(f"\n{grand} check rows name no proof")
    if "--check" not in argv:
        return 0
    problems = check_proofs(ROOT, proofs)
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"{len(set(proofs))} proofs named, {len(problems)} not found")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
