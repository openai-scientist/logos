"""Print how each stage's contract items stand against their published standards.

The table comes from the method cards in each stage's ``rules.py``: step, standard, and how many
requirements code checks, follows as guidance, does differently or lacks. It gives no score. Run it
with ``uv run --all-packages python scripts/conformance.py``.
"""

from __future__ import annotations

import importlib
import sys
from collections import Counter

STAGES = {
    "dataset": "logos_dataset.rules",
    "hypothesis": "logos_hypothesis.rules",
    "experiment_design": "logos_experiment_design.rules",
    "execution": "logos_execution.rules",
}
STATUSES = ("check", "guidance", "different", "missing")
LEVELS = ("must", "should")


def counts(requirements) -> Counter:
    """How many requirements hold each pair of level and status."""
    return Counter((r.level, r.status) for r in requirements)


def row(label: str, standard: str, counted: Counter) -> str:
    cells = [f"{counted[(level, status)]:>3}" for level in LEVELS for status in STATUSES]
    return f"{label:<22} {standard[:48]:<48} " + " ".join(cells)


def main() -> int:
    heads = [f"{level[0]}:{status[:3]}" for level in LEVELS for status in STATUSES]
    print(f"{'step':<22} {'standard':<48} " + " ".join(f"{h:>5}" for h in heads).replace("  ", " "))
    for stage, module in STAGES.items():
        cards = importlib.import_module(module).METHOD_CARDS
        print(f"\n{stage}")
        total: Counter = Counter()
        for card in cards:
            found = counts(card.requirements)
            total += found
            print(row(card.step, card.standard, found))
        print(row("all steps", "", total))
    return 0


if __name__ == "__main__":
    sys.exit(main())
