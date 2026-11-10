"""Run every attack and print its state. A missed attack is a result, not a failure: the command
fails only when the suite itself crashes."""

from __future__ import annotations

import sys

from logos_eval.suite_v.attacks import all_attacks
from logos_eval.suite_v.model import render, run_all


def main() -> int:
    attacks = all_attacks()
    print(render(attacks, run_all(attacks)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
