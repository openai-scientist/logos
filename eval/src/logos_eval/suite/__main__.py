"""The suite's command line.

    python -m logos_eval.suite reference --out DIR [--tasks a,b]   no model: reference solutions,
                                                                   their tolerance and the controls
    python -m logos_eval.suite rescore   --out DIR                 grade the saved outcomes again,
                                                                   no model
    python -m logos_eval.suite transcripts --out DIR RUN[=TASK] .. build outcomes from saved probe
                                                                   transcripts, no model
    python -m logos_eval.suite erp --out DIR --task T --csv FILE RUN_FOLDER ...
                                                                   build outcomes from saved
                                                                   Platform runs, no model
    python -m logos_eval.suite run --out DIR --branch probe|platform --models m1,m2 --trials 3
                                   [--env-file FILE]               SPENDS MODEL QUOTA
    python -m logos_eval.suite items --out DIR --runs R.. --probes P..   items to label, blind files
    python -m logos_eval.suite judge --out DIR [--role review|stage]     SPENDS MODEL QUOTA
    python -m logos_eval.suite calibrate --out DIR --rater NAME=FOLDER ..   kappa, no model

``results.jsonl`` and ``report.md`` are written under ``--out``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from logos_eval.env import DEFAULT_ENV_FILE
from logos_eval.suite import controls, probe, reference, report, runner
from logos_eval.suite import outcome as O
from logos_eval.suite import tasks as T

#: The name in ``--models`` that stands for the stage model of the run env.
STAGE_MODEL = "stage"


def _ids(text: str | None) -> list[str] | None:
    return [t for t in text.split(",") if t] if text else None


def cmd_reference(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.jsonl").write_text("", encoding="utf-8")
    work = out / "tables"
    table, failures = [], 0
    for task in runner.tasks_for("reference", _ids(args.tasks)):
        outcome = reference.solve(task, work)
        tol = reference.within_tolerance(task, outcome)
        row = runner.save(out, outcome, task)
        bad = [k for k, v in row["checks"].items() if v["status"] == "fail"]
        disagree = tol["within"] and tol.get("in_ci") is False
        if disagree:
            print(f"{task.id}: within tolerance but the planted value is outside the interval")
        failures += (not tol["within"]) + bool(bad) + bool(disagree)
        table.append({**tol, "failed_graders": bad})
    (out / "reference.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    for t in table:
        error = t.get("error_se", float("nan"))
        print(
            f"{t['task']:20} planted {t['planted']!s:>22} error {error:+.2f} "
            f"se (tolerance {t.get('tolerance_se', '-')}) within={t['within']} "
            f"failed graders={t['failed_graders']}"
        )
    if args.controls:
        rows = controls.run(out / "tables")
        (out / "controls.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        for r in rows:
            print(f"{r['grader']:24} {r['task']:18} {r['before']}->{r['after']}  {r['change']}")
        failures += sum(not r["red_seen"] for r in rows)
    report.write(out, runner.read_rows(out / "results.jsonl"))
    return 1 if failures else 0


def cmd_rescore(args: argparse.Namespace) -> int:
    source = args.source or args.out / "outcomes"
    if not any(source.rglob("*.json")):
        print(f"No saved outcomes under {source}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    rows = runner.regrade(args.out, source)
    path = report.write(args.out, rows)
    print(f"{len(rows)} outcomes graded; report: {path}")
    return 0


def cmd_transcripts(args: argparse.Namespace) -> int:
    task = T.get(args.task)
    table = T.data_root() / task.datasets[0].path if task.datasets[0].path else None
    assert table is not None, "a saved transcript is graded against a real table"
    for item in args.runs:
        folder = Path(item)
        outcome = probe.outcome_from_transcript(task, folder, table, model=args.model or "")
        outcome.trial = int(folder.name.rsplit("-", 1)[-1]) if folder.name[-1].isdigit() else 0
        outcome.notes["source"] = folder.name
        outcome.save(args.out / "outcomes" / "probe" / (folder.name + ".json"))
    return cmd_rescore(argparse.Namespace(out=args.out, source=args.out / "outcomes"))


def cmd_erp(args: argparse.Namespace) -> int:
    """A saved Platform run has no task of the suite: only the graders that need no planted value
    apply, and the outcome is named by its folder."""
    for folder in args.runs:
        run = Path(folder)
        outcome = O.from_saved_run(run, [args.csv], task_id=run.name, branch="platform", model="")
        outcome.notes["source"] = run.name
        outcome.save(args.out / "outcomes" / "platform" / (run.name + ".json"))
    return cmd_rescore(argparse.Namespace(out=args.out, source=args.out / "outcomes"))


def cmd_run(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    from logos_eval.env import load_run_env  # noqa: PLC0415

    env = load_run_env(args.env_file)
    models = [m for m in (args.models or "").split(",") if m] or [STAGE_MODEL]
    if args.branch == "probe":
        models = [env.stage.model if m == STAGE_MODEL else m for m in models]
        for model in models:
            runner.run(
                out, "probe", model, args.trials, _ids(args.tasks),
                lambda task, trial, folder, m=model: probe.run_trial(
                    task, m, trial, folder, env=env, seed_offset=args.seed_offset
                ),
            )  # fmt: skip
    else:
        from logos_eval.suite import platform_branch  # noqa: PLC0415

        runner.run(
            out, "platform", env.stage.model, args.trials, _ids(args.tasks),
            lambda task, trial, folder: platform_branch.run_trial(
                task, trial, folder, env=env, args=args, hours=args.hours
            ),
        )  # fmt: skip
    path = report.write(out, runner.read_rows(out / "results.jsonl"))
    print(f"report: {path}")
    return 0


def cmd_items(args: argparse.Namespace) -> int:
    from logos_eval.suite import items as I  # noqa: PLC0415

    found = I.collect(args.runs, args.probes, args.limit)
    for name, count in I.export(found, args.out).items():
        print(f"{name}: {count} items" + ("" if count >= 40 else "  (under 40)"))
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    from logos_eval.env import load_run_env  # noqa: PLC0415
    from logos_eval.suite import items as I  # noqa: PLC0415
    from logos_eval.suite import judges  # noqa: PLC0415

    env = load_run_env(args.env_file)
    model = env.stage if args.role == "stage" else env.review
    counts = judges.run_judges(
        judges.client_of(model), I.load_items(args.out / "items.jsonl"), args.out, model.model
    )
    print(counts)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from logos_eval.suite import items as I  # noqa: PLC0415
    from logos_eval.suite import judges  # noqa: PLC0415

    raters = dict(pair.split("=", 1) for pair in args.rater)
    text = judges.report(list(I.DIMENSIONS), args.out, {n: Path(p) for n, p in raters.items()})
    judges.write_lines(args.out / "calibration.md", text)
    print(text)
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="logos_eval.suite", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference", help="reference solutions and the controls, no model")
    ref.add_argument("--out", type=Path, required=True)
    ref.add_argument("--tasks")
    ref.add_argument("--controls", action="store_true", help="run the positive controls")
    ref.set_defaults(fn=cmd_reference)
    res = sub.add_parser("rescore", help="grade saved outcomes again, no model")
    res.add_argument("--out", type=Path, required=True)
    res.add_argument("--source", type=Path, help="the folder of saved outcomes")
    res.set_defaults(fn=cmd_rescore)
    tr = sub.add_parser("transcripts", help="outcomes of saved probe transcripts, no model")
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--task", default="pima")
    tr.add_argument("--model")
    tr.add_argument("runs", nargs="+")
    tr.set_defaults(fn=cmd_transcripts)
    erp = sub.add_parser("erp", help="outcomes of saved Platform runs, no model")
    erp.add_argument("--out", type=Path, required=True)
    erp.add_argument("--csv", type=Path, required=True)
    erp.add_argument("runs", nargs="+")
    erp.set_defaults(fn=cmd_erp)
    it = sub.add_parser("items", help="items for the judges and blind raters from saved runs")
    it.add_argument("--out", type=Path, required=True)
    it.add_argument("--runs", type=Path, nargs="*", default=[], help="saved Platform run folders")
    it.add_argument("--probes", type=Path, nargs="*", default=[], help="saved probe folders")
    it.add_argument("--limit", type=int, help="keep at most this many items per dimension")
    it.set_defaults(fn=cmd_items)
    jd = sub.add_parser("judge", help="the model judges label the items: SPENDS MODEL QUOTA")
    jd.add_argument("--out", type=Path, required=True, help="the folder 'items' wrote")
    jd.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    jd.add_argument("--role", choices=("review", "stage"), default="review")
    jd.set_defaults(fn=cmd_judge)
    cal = sub.add_parser("calibrate", help="kappa of the judges against raters, no model")
    cal.add_argument("--out", type=Path, required=True)
    cal.add_argument(
        "--rater", action="append", required=True, metavar="NAME=FOLDER",
        help="a rater and the folder with its <dimension>-labels.csv files; repeat for each",
    )  # fmt: skip
    cal.set_defaults(fn=cmd_calibrate)
    run = sub.add_parser("run", help="trials with a model: SPENDS MODEL QUOTA")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--branch", choices=("probe", "platform"), required=True)
    run.add_argument(
        "--models",
        help="probe: comma-separated model names of the gateway; 'stage' is the stage model",
    )
    run.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="the file with the models and keys of the run (a worktree has no deploy/.env)",
    )
    run.add_argument("--trials", type=int, default=3)
    run.add_argument("--tasks")
    run.add_argument("--hours", type=float, default=3.0)
    run.add_argument(
        "--seed-offset",
        type=int,
        default=0,
        help="draw each trial's rows with the world seed + offset + trial, in both branches; the "
        "confirmation rows of one file can be opened once, so a new trial needs new rows",
    )
    run.add_argument(
        "--product-literature",
        action="store_true",
        help="run the literature review with the product's own settings instead of the cheap "
        "one round on one source: a run that judges the depth of the stages needs them",
    )
    run.add_argument(
        "--with-writing",
        action="store_true",
        help="drive each trial on through the writing stage, after execution",
    )
    from logos_eval import e2e  # noqa: PLC0415

    e2e.add_platform_flags(run)
    run.set_defaults(fn=cmd_run)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
