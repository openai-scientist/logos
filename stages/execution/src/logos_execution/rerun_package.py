"""Run a LOGOS research package again from the data: ``python rerun.py [clean table] [run ...]``.

Every package carries this file as ``rerun.py``. It reads the clean table in the package, or the
one named: the data version the plan was locked on (CSV or Parquet, its rows in their own order;
its hash is in ``splits.json``). A package made before the table was put in it needs one named.
For each run it takes the rows ``splits.json`` gives that run,
writes them with the run's plan and code in an empty folder, runs the platform's harness and
scorer (``code/platform/``) as the platform did, and compares every number with the frozen
result in ``results/``; the checks beside the plan (``forks/``) run again the same way. One of
them reads a column as it was recorded: the cells whose unit was changed are changed back, by the
marks ``splits.json`` keeps of them. Where it keeps none, that check runs only by its name and on
a table that holds the column as recorded. It needs the packages the
harness imports (pandas, pyarrow, scikit-learn, statsmodels, SciPy); another version of them may
change a digit, so a difference is printed with both values. It exits 0 only when every number it
ran again agrees.

Two numbers agree when ``|then - now| <= absolute + relative * size`` (``TOLERANCE``, by kind
of number); ``size`` is the number itself, or for a difference of two scores the larger of the
two scores it subtracts (fold by fold for a fold's difference). The same code on the same rows
and seed does not give the same last digits every time: a random forest's average precision
moved by about 1e-6 in one fold between two runs on one machine (LOGOS's bench, run real-3:
-0.014808384 then -0.014809380; probably its trees summed by several threads in another order),
and a gradient boosting or a solver stopped on a tolerance can do the same. So:

* a ``score`` (a metric of a model) and a ``difference`` of two scores (a fold's difference, a
  paired estimate, a quantile of its bootstrap) agree to 1e-5 absolute plus 1e-5 of their size:
  ten times that jitter. A difference carries the jitter of the scores it subtracts, not a share
  of itself, so its size is theirs: two RMSEs near 10,000 that differ by 50 may move by 0.1;
* the ``width`` of an interval (a standard error times a quantile) agrees to 1e-5 absolute plus
  1e-4 of its value: the standard error of a few fold differences carries their jitter, magnified.

A real difference is still found: a score or a difference below 1 that moves by 0.0001, the
fourth decimal a report shows, is past its tolerance (at most 2e-5), and every smallest
difference that matters a plan states is larger still. A number past the tolerance is printed,
with both values and the tolerance it missed."""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: how far a number run again may move and still be the same number, by kind (see above)
TOLERANCE = {
    "score": {"absolute": 1e-5, "relative": 1e-5},
    "difference": {"absolute": 1e-5, "relative": 1e-5},
    "width": {"absolute": 1e-5, "relative": 1e-4},
}
Z95 = 1.959963984540054


def marked(text: str, rows: int) -> np.ndarray:
    """The rows of the clean table marked in ``text``, one bit a row."""
    bits = np.frombuffer(base64.b64decode(text), dtype=np.uint8)
    return np.unpackbits(bits)[:rows].astype(bool)


def rows_of(run: dict, splits: dict) -> np.ndarray:
    """The positions in the clean table of the rows a run reads, in the order it read them."""
    sealed = marked(splits["sealed"], splits["rows"])
    inside, outside = np.flatnonzero(sealed), np.flatnonzero(~sealed)
    if run["part"] == "development":
        return outside
    return inside if run["sealed_only"] else np.concatenate([outside, inside])


def differences(result: dict, scores: dict, alpha: float = 0.05) -> list[str]:
    """Every number of the frozen result the new run does not give again; ``alpha``: the plan's."""
    found = []

    configs = scores.get("configs") or {}

    def size(metric: str | None, *names: str | None) -> float | None:
        """The larger mean score of the configurations a difference subtracts."""
        means = []
        for name in names:
            values = [f[metric] for f in configs.get(name) or [] if f.get(metric) is not None]
            means += [abs(sum(values) / len(values))] if values else []
        return max(means) if means and metric else None

    def same(name: str, was: float, now: float | None, kind: str = "difference",
             of: float | None = None) -> None:  # fmt: skip
        scale = max(abs(was), of or 0.0)
        allowed = TOLERANCE[kind]["absolute"] + TOLERANCE[kind]["relative"] * scale
        if now is None or abs(was - now) > allowed:
            found.append(
                f"{name}: {was} in the package, {now} now (a {kind}: it may move by {allowed:.2g})"
            )

    for arm in result.get("arms") or []:
        folds = (scores.get("configs") or {}).get(arm["config"]) or []
        values = [f[arm["metric"]] for f in folds if f.get(arm["metric"]) is not None]
        same(arm["name"], arm["value"], sum(values) / len(values) if values else None, "score")
    paired = {f"{p['compared']}-{p['reference']}": p for p in scores.get("paired") or [] if p}
    metrics = [a["metric"] for a in result.get("arms") or [] if a.get("metric")]
    for item in result["items"]:
        was = item["evidence"]
        metric = item.get("metric") or (metrics[0] if metrics else None)
        if was["method"] == "paired_bootstrap":
            now = paired.get(item["key"])
            of = now and size(metric, now.get("compared"), now.get("reference"))
            same(item["label"], was["estimate"], now and now["estimate"], of=of)
            if now and len(now["draws"]) == len(was["draws"]):
                for q in (0.025, 0.975):
                    same(
                        f"{item['label']} (quantile {q})",
                        float(np.quantile(was["draws"], q)),
                        float(np.quantile(now["draws"], q)),
                        of=of,
                    )
            else:
                found.append(f"{item['label']}: the bootstrap draws differ in number")
        elif was["method"] in ("corrected_resampled_t", "spread"):
            metric, folds = item["metric"], scores.get("configs") or {}
            base = {(f["repeat"], f["fold"]): f.get(metric) for f in folds[item["reference"]]}
            pairs = [
                (f[metric], base[(f["repeat"], f["fold"])])
                for f in folds[item["compared"]]
                if f.get(metric) is not None and base.get((f["repeat"], f["fold"])) is not None
            ]
            if len(pairs) != len(was["values"]):
                found.append(f"{item['label']}: {len(was['values'])} folds then, {len(pairs)} now")
                continue
            for i, (before, (a, b)) in enumerate(zip(was["values"], pairs, strict=True), start=1):
                same(f"{item['label']} (fold {i})", before, a - b, of=max(abs(a), abs(b)))
        elif was["method"] == "registered_interval":
            values = (scores.get("estimate") or {}).get("values")
            of = size(metric, item.get("compared"), item.get("reference"))
            same(item["label"], was["estimate"], values and values[0], of=of)
            if values:
                at = 1 - alpha / 2
                q = float(stats.norm.ppf(at) if was.get("df") is None else
                          stats.t.ppf(at, was["df"]))  # fmt: skip
                same(f"{item['label']} (width of the interval)", was["se"] * 2 * q,
                     values[2] - values[1], "width")  # fmt: skip
                if was.get("centre") is not None:
                    same(f"{item['label']} (middle of the interval)", was["centre"],
                         (values[1] + values[2]) / 2, of=of)  # fmt: skip
    return found


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    splits = json.loads((here / "splits.json").read_text("utf-8"))
    enclosed = (here / splits["table"]).resolve() if splits.get("table") else None
    known = splits["runs"] | (splits.get("forks") or {})
    if enclosed and (not argv or argv[0] in known):
        argv = [str(enclosed), *argv]
    if not argv:
        print(__doc__)
        return 2
    path = Path(argv[0]).resolve()
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if len(table) != splits["rows"]:
        print(f"the table has {len(table)} rows; the plan was locked on {splits['rows']}")
        return 2
    clean = path == enclosed or (
        hashlib.sha256(path.read_bytes()).hexdigest() == splits.get("clean_sha256")
    )
    if path.suffix != ".parquet":
        print("read from text: a column may get another type than the plan's; Parquet keeps them")
    elif not clean:
        print(
            "This is not the table the plan was locked on: its sha256 is not the one in "
            "splits.json. A number that differs below may come from the table, not the method.",
            flush=True,
        )
    wrong = 0
    for name in argv[1:] or [*sorted(splits["runs"]), *sorted(splits.get("forks") or {})]:
        run = known[name]
        recorded = run.get("as_recorded")
        if recorded and not (clean and run.get("cells") is not None) and (clean or not argv[1:]):
            print(
                f"{name}: NOT RUN: it reads {recorded} as it was recorded, which is "
                "not in this package. Ask whoever holds the data as first read for the clean "
                "table without that change of unit, then: python rerun.py <that table> "
                f'"{name}"'
            )
            continue
        if name in splits["runs"]:
            result = json.loads((here / "results" / f"{name}.json").read_text("utf-8"))
            plan = json.loads((here / "plans" / f"{name}.json").read_text("utf-8"))
        else:
            held = json.loads((here / "forks" / f"{name}.json").read_text("utf-8"))
            result, plan = held["result"], held["plan"]
        with tempfile.TemporaryDirectory() as folder:
            to = Path(folder)
            for script in ("harness.py", "score.py"):
                shutil.copy(here / "code" / "platform" / script, to / script)
            shutil.copy(here / "code" / f"{run.get('code') or run['design']}.py", to / "runfn.py")
            (to / "plan.json").write_text(json.dumps(plan), "utf-8")
            read = rows_of(run, splits)
            rows = table.iloc[read][run["columns"]].reset_index(drop=True)
            # a column blank in the unopened rows was read as another type: here it has its own
            blank = {c: t for c, t in (splits.get("blank") or {}).items() if c in rows}
            rows = rows.astype(blank if path == enclosed else {})
            for cells in run.get("cells") or [] if clean else []:
                at = marked(cells["rows"], splits["rows"])[read]
                now = pd.to_numeric(rows[recorded]).astype(float)
                rows[recorded] = now.where(~at, now / cells["factor"])
            rows.to_parquet(to / "table.parquet")
            for script in ("harness.py", "score.py"):
                done = subprocess.run([sys.executable, script], cwd=to, capture_output=True)  # noqa: S603
                if done.returncode != 0:
                    print(f"{name}: {script} stopped\n{done.stderr.decode('utf-8', 'replace')}")
                    return 1
            scores = json.loads((to / "scores.json").read_text("utf-8"))
        found = differences(result, scores, float(plan.get("alpha") or 0.05))
        wrong += bool(found)
        print(f"{name}: " + ("the same numbers" if not found else "DIFFERENT"))
        for line in found:
            print(f"  {line}")
    held = {p.stem for p in (here / "forks").glob("*.json")} if not argv[1:] else set()
    for name in sorted(held - set(known)):
        print(f"{name}: NOT RUN: the package does not say which rows it read")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
