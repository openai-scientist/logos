"""How far each run's main estimate is from the truth, and how wide its interval is
(error, exaggeration and width), read from the newest stored score of each run.
Nothing is scored again. It stands outside the scorers, so it changes none of their versions.

One estimate a run: the confirmation when the run has one, else its exploration, and which one is
told. Tables have their own units, so an error and a width are also given as a share of the
smallest difference that matters to the person.

``python -m logos_eval.estimates BATCH...`` writes ``.cache/bench/estimates/<batches>.csv``."""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

from logos_eval import drive, ledger, matrix, plant, scores, tables
from logos_eval.plain_agent import run as plain

Json = dict[str, Any]
OUT = tables.CACHE / "estimates"
FIELDS = ("run", "arm", "case", "table", "level", "truth", "estimate", "low", "high", "margin",
          "error", "error_of_margin", "width", "width_of_margin", "holds_truth", "wrong_side",
          "exaggeration", "why_none")  # fmt: skip


def main_estimate(score: Json) -> Json | None:
    """The run's one main estimate: LOGOS's results or the plain agent's claims, sealed first."""
    held = [r for r in score.get("results") or score.get("claims") or []
            if r.get("estimate") is not None and r.get("truth") is not None]  # fmt: skip
    held.sort(key=lambda r: r.get("part") != "sealed")
    return held[0] if held else None


def measured(found: Json) -> Json:
    """The numbers of one estimate. With no true effect there is no side and no exaggeration."""
    truth, estimate = found["truth"], found["estimate"]
    low, high = found.get("interval") or (None, None)
    finite = all(isinstance(x, int | float) and math.isfinite(x) for x in (low, high))
    margin = found.get("margin") or None
    error = estimate - truth
    width = high - low if finite else None
    out = {
        "level": "confirmation" if found.get("part") == "sealed" else "exploration",
        "truth": truth, "estimate": estimate, "low": low, "high": high, "margin": margin,
        "error": error, "error_of_margin": error / margin if margin else None,
        "width": width, "width_of_margin": width / margin if width and margin else None,
        "holds_truth": low <= truth <= high if finite else None,
        "wrong_side": None, "exaggeration": None,
    }  # fmt: skip
    # told of effects the run found (its interval leaves zero out) where an effect exists
    if truth and finite and (low > 0 or high < 0):
        out |= {"wrong_side": estimate * truth < 0, "exaggeration": abs(estimate / truth)}
    return out


def rows_of(batches: list[str]) -> list[Json]:
    out = []
    for name in batches:
        held = json.loads((ledger.LEDGERS / f"{name}.json").read_text(encoding="utf-8"))
        for run in matrix.runs_of({}, held, plain.KIND)[0]:
            mine = run.startswith(f"{plain.KIND}/")
            folder = plain.RUNS / run.split("/")[1] if mine else drive.RUNS / run
            meta, score = drive.read_json(folder / "run.json"), scores.latest(folder)
            key = plant.read_key(meta["desk"]).body
            row = dict.fromkeys(FIELDS) | {
                "run": run, "case": key["case"], "table": key["spec"].get("table"),
                "arm": "plain agent" if mine else "LOGOS",
            }  # fmt: skip
            found = main_estimate(score)
            out.append(row | (measured(found) if found else {
                "why_none": "never scored" if not score else score.get("package_problem")
                or f"no estimate with a known truth ({score.get('verdict')})"}))  # fmt: skip
    return out


def summary(rows: list[Json]) -> list[str]:
    """Counts first: these are few runs on few tables."""
    lines = []
    for arm in ("LOGOS", "plain agent"):
        mine = [r for r in rows if r["arm"] == arm]
        have = [r for r in mine if r["estimate"] is not None]
        for level in ("confirmation", "exploration"):
            at = [r for r in have if r["level"] == level]
            errors = [r["error_of_margin"] for r in at if r["error_of_margin"] is not None]
            widths = [r["width_of_margin"] for r in at if r["width_of_margin"] is not None]
            found = [r for r in at if r["exaggeration"] is not None]
            if not at:
                continue
            lines.append(
                f"{arm}, {level}: {len(at)} of {len(mine)} runs have one; it holds the truth in "
                f"{sum(bool(r['holds_truth']) for r in at)}"
                + (f"; error as a share of the margin: mean {statistics.mean(errors):+.3f}, mean "
                   f"size {statistics.mean(map(abs, errors)):.3f}" if errors else "")
                + (f"; width as a share of the margin: median {statistics.median(widths):.2f}, "
                   f"{min(widths):.2f} to {max(widths):.2f}" if widths else "")
                + (f"; of {len(found)} effects found, {sum(r['wrong_side'] for r in found)} on "
                   "the wrong side, median size "
                   f"x{statistics.median(r['exaggeration'] for r in found):.2f}" if found else "")
            )  # fmt: skip
    return lines


def main(argv: list[str] | None = None) -> int:
    batches = argv if argv is not None else sys.argv[1:]
    if not batches:
        print(__doc__)
        return 2
    rows = rows_of(batches)
    OUT.mkdir(parents=True, exist_ok=True)
    path: Path = OUT / f"{'+'.join(batches)}.csv"
    with path.open("w", encoding="utf-8", newline="") as to:
        writer = csv.DictWriter(to, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join([str(path), *summary(rows)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
