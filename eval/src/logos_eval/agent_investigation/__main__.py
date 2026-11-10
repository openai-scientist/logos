"""Run the agentic investigation bench.

    python -m logos_eval.agent_investigation --out DIR [--cache DIR] [--table CSV] [--repeats N]

Writes report.json, summary.md and bank.jsonl. This build has no model client: it runs the code
arm, scores it against the constant rule, applies the bar and prints the token estimate of a run
with a model, so the owner can decide on the run. The questionnaire is downloaded into ``--cache``
on first use and checked against its SHA-256.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from logos_eval.agent_investigation import arms as arms_mod
from logos_eval.agent_investigation import schema, tasks
from logos_eval.agent_investigation.run import estimate_tokens, report, run_arms, summary
from logos_eval.agent_investigation.score import BAR_HASH_PATH, load_bar


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.agent_investigation", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/agent_investigation"))
    parser.add_argument("--table", type=Path, help="the survey CSV, for the column views")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args(argv)

    bar = load_bar()
    repeats = args.repeats or bar["repeats"]
    rows = schema.load(schema.fetch(args.cache))
    bank = tasks.bank(rows)
    columns = [c for t in bank for c in t.columns]
    views = arms_mod.table_views(args.table, columns) if args.table else {}
    records = run_arms(bank, {"code": arms_mod.code_answer}, repeats)
    rep = report(
        bank,
        records,
        bar,
        tasks=len(bank),
        repeats=repeats,
        bank_sha256=tasks.digest(bank),
        schema_sha256=schema.SHA256,
        bar_sha256=BAR_HASH_PATH.read_text(encoding="utf-8").strip(),
        views="table" if args.table else "names only",
        estimate=estimate_tokens(bank, views, rows, repeats),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    lines = "".join(json.dumps(t.model_dump(mode="json")) + "\n" for t in bank)
    (args.out / "bank.jsonl").write_text(lines, encoding="utf-8")
    text = summary(rep, bar)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # a piped Windows stream
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
