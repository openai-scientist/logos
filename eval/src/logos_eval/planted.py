"""Plant known truths in a table of students, run the whole system on it, and score the run.

    python -m logos_eval.planted make --out DIR --seed 1 [--rows 8000] [--null]
    python -m logos_eval.planted score --truth DIR/truth.json --run RUN_DIR --out score.json

``make`` writes ``DIR/table.csv`` and ``DIR/truth.json`` and prints the driver command to run on
the table. Upload only the table. The truth file is read by ``score`` alone: if it reaches the
Platform, the run proves nothing. Write the folder outside the repository and outside any ``runs``
folder, and commit neither file.

The table has two real effects, three absent pairs with a story, one confounder that is in the
table and one that is not, and four planted errors (a different scale in one batch, an impossible
code, a duplicated block of rows, a column that copies an outcome). ``--null`` permutes the outcome
columns together, so no effect is left. ``score`` writes facts about one run; it is not an error
rate of the agents.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from logos_eval.e2e_checks import FAIL
from logos_eval.planted_score import score
from logos_eval.planted_table import generate

PROBLEM = (
    "What relates to how well students do in their courses and how they feel about their "
    "studies, and which of these relations survive adjustment for who the students are?"
)
TABLE_FILE = "table.csv"
TRUTH_FILE = "truth.json"
_EVAL_DIR = Path(__file__).resolve().parents[2]


def unsafe_place(out: Path) -> str | None:
    """Why ``out`` is a bad place for the truth file, or ``None``."""
    resolved = out.resolve()
    if resolved.is_relative_to(_EVAL_DIR):
        return f"{resolved} is inside the repository's eval folder"
    if "runs" in resolved.parts:
        return f"{resolved} is inside a runs folder"
    return None


def driver_command(table: Path, run_dir: Path) -> str:
    return (
        "uv run --package logos-eval python -m logos_eval.e2e "
        f"--file {shlex.quote(str(table))} --out {shlex.quote(str(run_dir))} "
        f"--problem {shlex.quote(PROBLEM)}"
    )


def make(out: Path, seed: int, rows: int, null: bool) -> int:
    warning = unsafe_place(out)
    if warning:
        print(f"warning: {warning}; the truth must not be committed or uploaded", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    frame, truth = generate(seed, rows, null=null)
    frame.to_csv(out / TABLE_FILE, index=False)
    (out / TRUTH_FILE).write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out / TABLE_FILE} ({len(frame)} rows) and {out / TRUTH_FILE}")
    print("Upload the table only. Keep the truth file away from the Platform. Run:")
    print(driver_command(out / TABLE_FILE, out.with_name(out.name + "-run")))
    return 0


def score_run(truth_file: Path, run_dir: Path, out: Path) -> int:
    if not truth_file.is_file():
        print(f"no such file: {truth_file}", file=sys.stderr)
        return 2
    result = score(json.loads(truth_file.read_text(encoding="utf-8")), run_dir)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(result["verdict"]["line"])
    print(result["note"])
    if result["provenance"]["freeze"] == FAIL:
        print(
            f"the run's commit {result['provenance']['commit'] or 'unknown'} is not the frozen "
            f"commit {result['provenance']['frozen_commit']}",
            file=sys.stderr,
        )
        return 1
    return 0 if result["verdict"]["status"] == "pass" else 1


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="logos_eval.planted", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    maker = commands.add_parser("make", help="write the table and its truth")
    maker.add_argument(
        "--out", type=Path, required=True, help="folder for table.csv and truth.json"
    )
    maker.add_argument("--seed", type=int, required=True)
    maker.add_argument("--rows", type=int, default=8000)
    maker.add_argument("--null", action="store_true", help="permute the outcomes: no effect left")
    scorer = commands.add_parser("score", help="score a saved run")
    scorer.add_argument("--truth", type=Path, required=True)
    scorer.add_argument("--run", type=Path, required=True, help="the folder logos_eval.e2e wrote")
    scorer.add_argument("--out", type=Path, required=True, help="the score file to write")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "make":
        return make(args.out, args.seed, args.rows, args.null)
    return score_run(args.truth, args.run, args.out)


if __name__ == "__main__":
    raise SystemExit(main())
