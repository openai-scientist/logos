"""``predictions(config)`` in the assistant's analysis fits a tuned configuration as the harness
does: a search over folds that keep each unit whole reads the units (I16: the locked weighted
model, tuned by GroupKFold, stopped with a ValueError, so no exploratory analysis could score
it on the sealed rows)."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from logos_design.check import sandbox_files  # noqa: E402

from management.workspace.execution.analyse import PRELUDE  # noqa: E402

RUNFN = """
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV


def build(config_id, seed):
    return RandomizedSearchCV(
        LogisticRegression(max_iter=500), {"C": [0.1, 1.0]}, n_iter=2, cv=GroupKFold(3),
        scoring="neg_brier_score", random_state=seed,
    )
"""


def test_a_search_by_units_is_fitted_with_the_units(tmp_path):
    rng = np.random.default_rng(0)
    n = 120
    table = pd.DataFrame(
        {"x1": rng.normal(size=n), "id": np.arange(n), "y": rng.choice(["no", "yes"], size=n)}
    )
    table.to_parquet(tmp_path / "table.parquet")
    plan = {
        "outcome": "y", "kind": "binary", "positive_class": "yes", "features": ["x1"],
        "configs": [{"id": "C1"}], "seed_base": 7, "train_rows": 90, "group_by": ["id"],
    }  # fmt: skip
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "runfn.py").write_text(RUNFN)
    (tmp_path / "prelude.py").write_text(PRELUDE)
    (tmp_path / "harness.py").write_bytes(sandbox_files()["harness.py"])
    # the same model the harness fits: its search by the units
    (tmp_path / "analysis.py").write_text(
        "out = predictions('C1')\n"
        "m = runfn.build('C1', 7)\n"
        "k = pd.Series(pd.factorize(table['id'])[0])\n"
        "m.fit(table[['x1']].iloc[:90], y.iloc[:90].astype(int), groups=k.iloc[:90].to_numpy())\n"
        "same = np.allclose(m.predict_proba(table[['x1']].iloc[90:])[:, 1], out.p)\n"
        "print(len(out), out.p.between(0, 1).all() and same)\n"
    )
    done = subprocess.run(
        [sys.executable, "prelude.py"], cwd=tmp_path, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-600:]
    assert done.stdout.split()[-2:] == ["30", "True"]
