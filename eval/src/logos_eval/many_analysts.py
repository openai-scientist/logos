"""Many-analysts bench: where does the Logos estimate lie among the estimates of expert teams that
analysed the same table to answer the same question?

The kit is the red-cards study of Silberzahn et al. (2018): 29 teams, one table of 146,028
player-referee pairs, one question (do referees give more red cards to dark-skinned players?).
The kit folder ``eval/kits/many_analysts`` holds the licence, the pinned sources and the team
estimates; the table is downloaded on demand and never enters git.

    python -m logos_eval.many_analysts fetch [--dest DIR]
    python -m logos_eval.many_analysts run --out FILE.jsonl --runs N [--table FILE]
    python -m logos_eval.many_analysts score FILE.jsonl [--json FILE]

``run`` drives one Platform run per line through ``logos_eval.e2e`` with the scripted researcher
stating the kit's claim, and saves the main estimate and the robustness forks of the run. ``score``
prints the bars of ``t283-many-analysts-bars.md``. Every team estimate is put on the odds-ratio
scale by ``odds_ratio``; a Logos estimate is compared only when its metric converts without a
guess (``log_odds_ratio``), and any other run is listed as not comparable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import statistics
import sys
import time
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from logos_eval import dogfood, e2e
from logos_eval.env import EnvError, load_run_env
from logos_eval.gates import load_partial

KIT_DIR = Path(__file__).resolve().parents[2] / "kits" / "many_analysts"
TEAMS_FILE = KIT_DIR / "teams.csv"
KIT_FILE = KIT_DIR / "kit.json"

#: The dataset of the study (OSF node 47tnc, licence CC0 1.0): a zip of one CSV of 146,028 pairs.
DATA_URL = "https://osf.io/download/fv8c3/"
ZIP_SHA256 = "2277de70583e7a5259758c255b6019b4e78065f532f757d868f9372161e1156f"
CSV_NAME = "CrowdstormingDataJuly1st.csv"
CSV_SHA256 = "6dbc24e6f62862b0fc083ef5dc70487cf51739032bd0a04b4fed8aab3a81889a"
ROWS = 146028
#: The table the runs upload: the CSV above plus ``skinTone``, the mean of the two raters.
TABLE_NAME = "redcards.csv"
RATERS = ("rater1", "rater2")
SKIN_TONE = "skinTone"
#: The claim of the student: the one the 29 teams answered.
CLAIM = {"outcome": "redCards", "exposure": SKIN_TONE, "direction": "> 0"}
PROBLEM = (
    "Are soccer referees more likely to give red cards to dark-skin-toned players than to "
    "light-skin-toned players?"
)
#: Logos estimate metrics that convert to an odds ratio without a guess.
LOGOS_METRIC = "log_odds_ratio"
TIMEOUT = 300
#: The fewest comparable specifications (main plus forks) a run needs to give a spread.
MIN_SPECS = 3


# -- the kit -----------------------------------------------------------------------------------


class KitError(Exception):
    """A downloaded file does not match its pinned hash or shape."""


def default_dest() -> Path:
    """The kit cache of ``eval/kits/kits.py`` (``LOGOS_KIT_CACHE``, else ``logos-bench-store/kits``
    beside the repository) with one folder for this kit; it lies outside the repository."""
    env = os.environ.get("LOGOS_KIT_CACHE")
    cache = (
        Path(env)
        if env
        else Path(__file__).resolve().parents[3].parent / "logos-bench-store" / "kits"
    )
    return cache / "many_analysts"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_table(csv_bytes: bytes) -> pd.DataFrame:
    """The upload table: every column of the study's file and ``skinTone``, the mean of the two
    raters' 5-point ratings (0 very light to 1 very dark); empty when a rater is missing."""
    if _sha256(csv_bytes) != CSV_SHA256:
        raise KitError(f"{CSV_NAME} hash mismatch: expected {CSV_SHA256}, got {_sha256(csv_bytes)}")
    frame = pd.read_csv(io.BytesIO(csv_bytes))
    if len(frame) != ROWS:
        raise KitError(f"{CSV_NAME} has {len(frame)} rows, expected {ROWS}")
    frame[SKIN_TONE] = frame[list(RATERS)].mean(axis=1, skipna=False)
    return frame


def fetch(dest: Path) -> Path:
    """The table in ``dest``, downloaded and built when missing. The zip's hash is checked before
    it is opened and the CSV's before it is used; a file that differs is never kept."""
    path = dest / TABLE_NAME
    if path.exists():
        return path
    with httpx.stream("GET", DATA_URL, follow_redirects=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        archive = b"".join(response.iter_bytes())
    if _sha256(archive) != ZIP_SHA256:
        raise KitError(f"the zip hash differs: expected {ZIP_SHA256}, got {_sha256(archive)}")
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        frame = build_table(zipped.read(CSV_NAME))
    dest.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    frame.to_csv(part, index=False)
    part.replace(path)
    return path


# -- the teams ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Team:
    team: int
    approach: str
    units: str
    odds_ratio: float
    low: float
    high: float


def odds_ratio(units: str, value: float) -> float:
    """A team's effect size on the odds-ratio scale.

    OR is kept. IRR (incidence rate ratio) is read as an odds ratio: a red card is rare (1.3% of
    pairs), where the two ratios agree. D (standardised mean difference) becomes ln(OR) = d * pi /
    sqrt(3) (Chinn 2000). R (correlation) becomes d = 2r / sqrt(1 - r^2), then as D. Each
    conversion is increasing, so interval ends convert the same way."""
    if units in ("OR", "IRR"):
        return value
    if units == "D":
        return math.exp(value * math.pi / math.sqrt(3))
    if units == "R":
        return odds_ratio("D", 2 * value / math.sqrt(1 - value**2))
    raise ValueError(f"unknown effect size unit {units!r}")


def load_teams(path: Path = TEAMS_FILE) -> list[Team]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [
            Team(
                int(row["team"]),
                row["approach"],
                row["units"],
                odds_ratio(row["units"], float(row["estimate"])),
                odds_ratio(row["units"], float(row["low"])),
                odds_ratio(row["units"], float(row["high"])),
            )
            for row in csv.DictReader(handle)
        ]


def team_summary(teams: Sequence[Team]) -> dict[str, Any]:
    """The range, median and spread (standard deviation and inter-quartile range of the log odds
    ratio) of the teams' point estimates."""
    logs = [math.log(t.odds_ratio) for t in teams]
    quartiles = statistics.quantiles(logs, n=4)
    return {
        "teams": len(teams),
        "min": min(t.odds_ratio for t in teams),
        "max": max(t.odds_ratio for t in teams),
        "median": statistics.median(t.odds_ratio for t in teams),
        "sd_log": statistics.stdev(logs),
        "iqr_log": quartiles[2] - quartiles[0],
    }


# -- what a Logos run leaves -------------------------------------------------------------------


def logos_odds_ratio(estimate: Mapping[str, Any] | None) -> tuple[float, float, float] | None:
    """The estimate and its interval as odds ratios, or ``None`` when the metric is not a log odds
    ratio (nothing else converts without a guess)."""
    if estimate is None or estimate.get("metric") != LOGOS_METRIC:
        return None
    return (
        math.exp(estimate["value"]),
        math.exp(estimate["ci_low"]),
        math.exp(estimate["ci_high"]),
    )


def _estimate_line(estimate: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if estimate is None:
        return None
    return {k: estimate.get(k) for k in ("metric", "value", "ci_low", "ci_high", "p_value")}


def run_line(index: int, record: e2e.Record, folder: Path, minutes: float) -> dict[str, Any]:
    """The saved line of a run: the main estimate of the primary hypothesis and the estimate of
    each robustness fork of that hypothesis. ``main`` is None when the run saved no evidence
    bundle (the run does not count)."""
    main, forks = None, []
    if (folder / dogfood.EVENTS_FILE).is_file() and (folder / dogfood.OBJECTS_DIR).is_dir():
        run = dogfood.load_run(folder)
        bundle = dogfood.bundle(run)
        if bundle:
            verdicts = list(dogfood.main_verdicts(run))
            primary = next((v for v in verdicts if v.get("gate") == "primary"), None)
            primary = primary or (verdicts[0] if verdicts else None)
            if primary is not None:
                results = {
                    r.get("experiment_id"): r for r in bundle.get("confirmatory_results", [])
                }
                result = results.get(primary.get("experiment_id")) or {}
                main = {
                    "hypothesis_id": primary.get("hypothesis_id"),
                    "experiment_id": primary.get("experiment_id"),
                    "verdict": primary.get("verdict"),
                    "estimate": _estimate_line(result.get("estimate")),
                }
                forks = [
                    {
                        "experiment_id": entry.get("experiment_id"),
                        "verdict": entry.get("verdict"),
                        "estimate": _estimate_line(entry.get("estimate")),
                    }
                    for entry in bundle.get("robustness", [])
                    if entry.get("kind") == "fork"
                    and entry.get("hypothesis_id") == primary.get("hypothesis_id")
                ]
    return {
        "run": index,
        "failure": record.failure,
        "main": main,
        "forks": forks,
        "minutes": round(minutes, 1),
    }


def run_once(
    platform: e2e.Platform,
    env: Any,
    table: Path,
    index: int,
    folder: Path,
    hours: float,
    poll: float,
) -> dict[str, Any]:
    """One Logos run on the table: start it, let the scripted researcher state the claim, save
    the run files."""
    config = e2e.Config(
        problem=PROBLEM, limit_seconds=hours * 3600, poll_seconds=poll, claim=dict(CLAIM)
    )
    record = e2e.Record()
    started = time.monotonic()
    try:
        e2e.start(platform, record, env, table, config, f"many-analysts-{index}")
        e2e.drive(platform, record, config, folder)
    except e2e.PlatformError as exc:
        record.fail(None, exc.code, exc.message)
    except KeyboardInterrupt:
        record.fail(None, "INTERRUPTED", "the bench was stopped")
        raise
    finally:
        e2e.write_run_files(record, folder)
    return run_line(index, record, folder, (time.monotonic() - started) / 60)


# -- the bars ----------------------------------------------------------------------------------


def _valid(line: Mapping[str, Any]) -> bool:
    return line.get("failure") is None and line.get("main") is not None


def _specs(line: Mapping[str, Any]) -> list[tuple[float, float, float]]:
    """The main estimate and every fork estimate of a run that convert to odds ratios."""
    found = [logos_odds_ratio((line["main"] or {}).get("estimate"))]
    found += [logos_odds_ratio(fork.get("estimate")) for fork in line.get("forks") or []]
    return [spec for spec in found if spec is not None]


def score(lines: Sequence[Mapping[str, Any]], teams: Sequence[Team]) -> dict[str, Any]:
    """The two bars over the valid runs.

    Bar 1: the main estimate of every comparable run lies inside the range of the teams' point
    estimates. Bar 2: the spread of the Logos specifications (standard deviation of the log odds
    ratio over the main estimate and its forks, averaged over the runs that have at least
    ``MIN_SPECS``) is at most the spread of the teams."""
    summary = team_summary(teams)
    valid = [ln for ln in lines if _valid(ln)]
    comparable, not_comparable, rows = [], [], []
    for line in valid:
        main = logos_odds_ratio(line["main"].get("estimate"))
        if main is None:
            metric = ((line["main"].get("estimate") or {}).get("metric")) or "no estimate"
            not_comparable.append({"run": line["run"], "metric": metric})
            continue
        specs = _specs(line)
        spread = (
            statistics.stdev(math.log(s[0]) for s in specs) if len(specs) >= MIN_SPECS else None
        )
        row = {
            "run": line["run"],
            "odds_ratio": main[0],
            "ci": [main[1], main[2]],
            "inside_range": summary["min"] <= main[0] <= summary["max"],
            "teams_with_interval_overlap": sum(
                t.low <= main[2] and main[1] <= t.high for t in teams
            ),
            "specs": len(specs),
            "sd_log": spread,
        }
        comparable.append(row)
        rows.append(row)
    spreads = [r["sd_log"] for r in rows if r["sd_log"] is not None]
    mean_spread = sum(spreads) / len(spreads) if spreads else None
    inside = sum(r["inside_range"] for r in comparable)
    return {
        "teams": summary,
        "runs_valid": len(valid),
        "runs_left_out": [
            {"run": ln["run"], "failure": ln.get("failure")} for ln in lines if not _valid(ln)
        ],
        "not_comparable": not_comparable,
        "runs": comparable,
        "inside_range": {
            "count": inside,
            "total": len(comparable),
            "passed": None if not comparable else inside == len(comparable),
        },
        "spread": {
            "logos_sd_log": mean_spread,
            "teams_sd_log": summary["sd_log"],
            "ratio": None if mean_spread is None else mean_spread / summary["sd_log"],
            "runs": len(spreads),
            "passed": None if mean_spread is None else mean_spread <= summary["sd_log"],
        },
    }


def _mark(passed: bool | None) -> str:
    return {True: "pass", False: "FAIL", None: "n/a"}[passed]


def _fixed(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_score(result: Mapping[str, Any]) -> str:
    teams, inside, spread = result["teams"], result["inside_range"], result["spread"]
    lines = [
        f"teams: {teams['teams']}, odds ratio range [{teams['min']:.3f}, {teams['max']:.3f}], "
        f"median {teams['median']:.3f}, sd of log {teams['sd_log']:.3f}, "
        f"iqr of log {teams['iqr_log']:.3f}",
        f"runs valid: {result['runs_valid']}, comparable: {inside['total']}",
        f"bar 1  main estimate inside the team range: {inside['count']}/{inside['total']} "
        f"{_mark(inside['passed'])}",
        "bar 2  spread of Logos specifications (sd of log odds ratio) "
        f"{_fixed(spread['logos_sd_log'])} over {spread['runs']} runs, teams "
        f"{_fixed(spread['teams_sd_log'])}, ratio {_fixed(spread['ratio'])}, at most 1: "
        f"{_mark(spread['passed'])}",
    ]
    for row in result["runs"]:
        lines.append(
            f"run {row['run']}: OR {row['odds_ratio']:.3f} CI [{row['ci'][0]:.3f}, "
            f"{row['ci'][1]:.3f}], overlaps {row['teams_with_interval_overlap']} team intervals, "
            f"{row['specs']} specifications"
        )
    for item in result["not_comparable"]:
        lines.append(f"not comparable: run {item['run']} metric {item['metric']}")
    for item in result["runs_left_out"]:
        lines.append(f"left out: run {item['run']} failure {item['failure']}")
    return "\n".join(lines)


# -- commands ----------------------------------------------------------------------------------


def load_lines(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """The lines of several files, a run saved twice counted once; a cut line is skipped."""
    seen: set[int] = set()
    merged = []
    for path in paths:
        for text in path.read_text(encoding="utf-8").splitlines():
            try:
                line = json.loads(text)
            except ValueError:
                continue
            if line["run"] not in seen:
                seen.add(line["run"])
                merged.append(line)
    return merged


def _fetch(args: argparse.Namespace) -> int:
    try:
        path = fetch(args.dest)
    except (KitError, httpx.HTTPError) as exc:
        print(f"fetch: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


def _run(args: argparse.Namespace) -> int:
    table = args.table or args.dest / TABLE_NAME
    if not table.is_file():
        print(f"run: no table at {table}; run the fetch command first", file=sys.stderr)
        return 2
    try:
        env = load_run_env()
    except EnvError as exc:
        print(f"models: {exc}", file=sys.stderr)
        return 2
    platform = e2e.Platform(args.url, args.origin)
    try:
        e2e.sign_in(platform, args.email, args.code)
    except e2e.PlatformError as exc:
        print(f"sign-in: {exc}", file=sys.stderr)
        return 2
    done = {line["run"] for line in load_partial(args.out)}
    work = args.out.parent / f"{args.out.stem}-runs"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as out:
        for index in range(args.first_run, args.first_run + args.runs):
            if index in done:
                continue
            line = run_once(
                platform, env, table, index, work / f"run-{index}", args.hours, args.poll
            )
            out.write(json.dumps(line, default=str) + "\n")
            out.flush()
            print(f"run {index}: {line['minutes']} min, failure {line['failure']}", file=sys.stderr)
    return 0


def _score(args: argparse.Namespace) -> int:
    result = score(load_lines(args.files), load_teams())
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(format_score(result))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="logos_eval.many_analysts", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download and check the table")
    fetch_parser.add_argument("--dest", type=Path, default=default_dest())
    fetch_parser.set_defaults(handler=_fetch)
    run = commands.add_parser("run", help="drive Logos runs on the table, one JSON line per run")
    run.add_argument("--out", type=Path, required=True, help="the JSONL file; a stop goes on")
    run.add_argument("--runs", type=int, required=True, help="runs to make")
    run.add_argument("--first-run", type=int, default=1, help="number of the first run")
    run.add_argument("--table", type=Path, help="the table (default: the fetched one)")
    run.add_argument("--dest", type=Path, default=default_dest(), help="where fetch put the table")
    run.add_argument("--url", default=e2e.DEFAULT_URL, help="the Platform API base URL")
    run.add_argument("--origin", default=e2e.DEFAULT_ORIGIN, help="an Origin the Platform allows")
    run.add_argument("--email", default=e2e.DEFAULT_EMAIL, help="the development admin's address")
    run.add_argument("--code", help="the sign-in code from the Platform log")
    run.add_argument("--hours", type=float, default=3.0, help="wall-clock limit of one run")
    run.add_argument("--poll", type=float, default=10.0, help="seconds between polls")
    run.set_defaults(handler=_run)
    score_parser = commands.add_parser("score", help="print the bars of the saved runs")
    score_parser.add_argument("files", type=Path, nargs="+", help="JSONL files to merge")
    score_parser.add_argument("--json", type=Path, help="also write the bars as JSON")
    score_parser.set_defaults(handler=_score)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
