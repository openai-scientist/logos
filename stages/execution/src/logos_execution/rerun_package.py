"""Run a LOGOS research package again from the data: ``python rerun.py <clean table> [run ...]``.

Every package carries this file as ``rerun.py``. The package holds no row of data, so it needs
the clean data version the plan was locked on (CSV or Parquet, its rows in their own order; its
hash is in ``splits.json``). For each run it takes the rows ``splits.json`` gives that run,
writes them with the run's plan and code in an empty folder, runs the platform's harness and
scorer (``code/platform/``) as the platform did, and compares every number with the frozen
result in ``results/``. It needs the packages the harness imports (pandas, pyarrow,
scikit-learn, statsmodels, SciPy); another version of them may change a digit, so a difference
is printed with both values. It exits 0 only when every number agrees."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

#: two runs of one computation agree to the rounding of floating point
TOLERANCE = 1e-6
Z95 = 1.959963984540054


def rows_of(run: dict, splits: dict) -> np.ndarray:
    """The positions in the clean table of the rows a run reads, in the order it read them."""
    bits = np.frombuffer(base64.b64decode(splits["sealed"]), dtype=np.uint8)
    sealed = np.unpackbits(bits)[: splits["rows"]].astype(bool)
    inside, outside = np.flatnonzero(sealed), np.flatnonzero(~sealed)
    if run["part"] == "development":
        return outside
    return inside if run["sealed_only"] else np.concatenate([outside, inside])


def differences(result: dict, scores: dict) -> list[str]:
    """Every number of the frozen result the new run does not give again."""
    found = []

    def same(name: str, was: float, now: float | None) -> None:
        if now is None or abs(was - now) > TOLERANCE * max(1.0, abs(was)):
            found.append(f"{name}: {was} in the package, {now} now")

    for arm in result.get("arms") or []:
        folds = (scores.get("configs") or {}).get(arm["config"]) or []
        values = [f[arm["metric"]] for f in folds if f.get(arm["metric"]) is not None]
        same(arm["name"], arm["value"], sum(values) / len(values) if values else None)
    paired = {f"{p['compared']}-{p['reference']}": p for p in scores.get("paired") or [] if p}
    for item in result["items"]:
        was = item["evidence"]
        if was["method"] == "paired_bootstrap":
            now = paired.get(item["key"])
            same(item["label"], was["estimate"], now and now["estimate"])
            if now and len(now["draws"]) == len(was["draws"]):
                for q in (0.025, 0.975):
                    same(
                        f"{item['label']} (quantile {q})",
                        float(np.quantile(was["draws"], q)),
                        float(np.quantile(now["draws"], q)),
                    )
            else:
                found.append(f"{item['label']}: the bootstrap draws differ in number")
        elif was["method"] in ("corrected_resampled_t", "spread"):
            metric, folds = item["metric"], scores.get("configs") or {}
            base = {(f["repeat"], f["fold"]): f.get(metric) for f in folds[item["reference"]]}
            now = [
                f[metric] - base[(f["repeat"], f["fold"])]
                for f in folds[item["compared"]]
                if f.get(metric) is not None and base.get((f["repeat"], f["fold"])) is not None
            ]
            if len(now) != len(was["values"]):
                found.append(f"{item['label']}: {len(was['values'])} folds then, {len(now)} now")
                continue
            for i, (before, after) in enumerate(zip(was["values"], now, strict=True), start=1):
                same(f"{item['label']} (fold {i})", before, after)
        elif was["method"] == "registered_interval":
            values = (scores.get("estimate") or {}).get("values")
            same(item["label"], was["estimate"], values and values[0])
            if values:
                q = Z95 if was.get("df") is None else float(stats.t.ppf(0.975, was["df"]))
                same(f"{item['label']} (width of the interval)", was["se"] * 2 * q,
                     values[2] - values[1])  # fmt: skip
    return found


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    here = Path(__file__).resolve().parent
    splits = json.loads((here / "splits.json").read_text("utf-8"))
    path = Path(argv[0])
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if len(table) != splits["rows"]:
        print(f"the table has {len(table)} rows; the plan was locked on {splits['rows']}")
        return 2
    wrong = 0
    for name in argv[1:] or sorted(splits["runs"]):
        run = splits["runs"][name]
        with tempfile.TemporaryDirectory() as folder:
            to = Path(folder)
            for script in ("harness.py", "score.py"):
                shutil.copy(here / "code" / "platform" / script, to / script)
            shutil.copy(here / "code" / f"{run['design']}.py", to / "runfn.py")
            shutil.copy(here / "plans" / f"{name}.json", to / "plan.json")
            rows = table.iloc[rows_of(run, splits)][run["columns"]].reset_index(drop=True)
            rows.to_parquet(to / "table.parquet")
            for script in ("harness.py", "score.py"):
                done = subprocess.run([sys.executable, script], cwd=to, capture_output=True)  # noqa: S603
                if done.returncode != 0:
                    print(f"{name}: {script} stopped\n{done.stderr.decode('utf-8', 'replace')}")
                    return 1
            scores = json.loads((to / "scores.json").read_text("utf-8"))
        result = json.loads((here / "results" / f"{name}.json").read_text("utf-8"))
        found = differences(result, scores)
        wrong += bool(found)
        print(f"{name}: " + ("the same numbers" if not found else "DIFFERENT"))
        for line in found:
            print(f"  {line}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
