"""``folds(config)`` in the assistant's analysis: the run's own out-of-fold predictions of the
development rows, from the platform's harness run again on the same splits and seeds."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from logos_design import fill  # noqa: E402
from logos_design.check import sandbox_files  # noqa: E402
from logos_design.model import (  # noqa: E402
    ColumnFact,
    DataFacts,
    Decisions,
    Deviation,
    HandedRule,
    QuestionFacts,
    Sealed,
)
from logos_design.runfn import source  # noqa: E402
from logos_execution.plan import run_plan  # noqa: E402

from management.workspace.execution import service  # noqa: E402
from management.workspace.execution.analyse import PRELUDE  # noqa: E402

DEV, SEALED = 160, 40


def _protocol():
    data = DataFacts(
        handoff_schema_version="1.2", workspace_id="ws", data_version_id="dv",
        clean_version_id="cv", clean_sha256="a" * 64, rows=DEV + SEALED, outcome="y",
        outcome_kind="binary", positive_class="yes",
        columns=[ColumnFact(name="y", role="outcome"), *(ColumnFact(name=f"x{i}") for i in (1, 2))],
        constraints=[HandedRule(kind="sealed_part", columns=[])], readiness="confirmation",
        sealed=Sealed(method="random", rows=SEALED), looks=[], published=True,
    )  # fmt: skip
    question = QuestionFacts(
        object_id="q", version=1, status="approved", question_type="predict",
        text="Can x1 and x2 predict y better than the baseline?", looked="before",
    )  # fmt: skip
    decisions = Decisions(
        level="confirmation", outcome="y", primary_metric="average_precision", sesoi=0.01,
        known_before="Only the column list.", sesoi_basis="practical",
        sesoi_source="The team acts on a gain of one point.",
    )  # fmt: skip
    quick = [
        Deviation(field="validation.tuning", standard_value="small_random_search", value="none",
                  reason="A test of the analysis sandbox, not of the tuning: no search."),
        Deviation(field="validation.repeats", standard_value=5, value=2,
                  reason="A test of the analysis sandbox: two repeats keep it quick."),
    ]  # fmt: skip
    return fill(question, data, decisions, deviations=quick).protocol


def test_folds_gives_every_development_row_its_out_of_fold_prediction(tmp_path):
    protocol = _protocol()
    rng = np.random.default_rng(3)
    x1, x2 = rng.normal(size=DEV), rng.normal(size=DEV)
    y = np.where(rng.random(DEV) < 1 / (1 + np.exp(-2 * x1)), "yes", "no")
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_parquet(tmp_path / "table.parquet")
    plan = run_plan(protocol, "development")
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "runfn.py").write_text(source(protocol))
    (tmp_path / "harness.py").write_bytes(sandbox_files()["harness.py"])
    (tmp_path / "prelude.py").write_text(PRELUDE)
    config, other = (c["id"] for c in plan["configs"][:2])
    (tmp_path / "analysis.py").write_text(
        f"d, e = folds({config!r}), folds({other!r})\n"
        "print(json.dumps({'rows': len(d), 'unique': int(d.index.nunique()),\n"
        "    'repeats': int(d['repeat'].nunique()), 'cols': list(d.columns),\n"
        "    'paired': bool(d.index.equals(e.index) and d[['repeat', 'fold', 'y']].equals(\n"
        "        e[['repeat', 'fold', 'y']])), 'differ': bool((d.p != e.p).any()),\n"
        "    'y_matches': bool((d.y == y.loc[d.index]).all())}))\n"
    )
    done = subprocess.run(
        [sys.executable, "prelude.py"], cwd=tmp_path, capture_output=True, text=True, timeout=600
    )
    assert done.returncode == 0, done.stderr[-2000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["cols"] == ["repeat", "fold", "y", "p"] and seen["y_matches"]
    assert seen["paired"] and seen["differ"]  # two configurations compare by position
    # each development row is scored once in each repeat of the folds, never trained on there
    assert seen["unique"] == DEV and seen["rows"] == DEV * seen["repeats"] == DEV * 2


def test_folds_reads_the_runs_predictions_when_they_came_with_the_code(tmp_path):
    """No harness is there, so a fit would fail: the predictions are the run's own."""
    protocol = _protocol()
    pd.DataFrame({"x1": [0.1, 0.2], "x2": [1.0, 2.0], "y": ["yes", "no"]}).to_parquet(
        tmp_path / "table.parquet"
    )
    plan = run_plan(protocol, "development")
    config = plan["configs"][0]["id"]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    (tmp_path / "runfn.py").write_text(source(protocol))
    (tmp_path / "prelude.py").write_text(PRELUDE)
    pd.DataFrame({"row": [1, 0], "repeat": [0, 0], "fold": [0, 1], "value": [0.3, 0.8]}).to_parquet(
        tmp_path / f"pred_{config}.parquet"
    )
    (tmp_path / "analysis.py").write_text(
        f"d = folds({config!r})\nprint(json.dumps([list(d.index), list(d.y), list(d.p)]))\n"
    )
    done = subprocess.run(
        [sys.executable, "prelude.py"], cwd=tmp_path, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout.strip().splitlines()[-1]) == [[1, 0], [0.0, 1.0], [0.3, 0.8]]


def test_the_predictions_held_stay_under_their_size_and_drop_the_oldest(monkeypatch):
    monkeypatch.setattr(service, "PREDICTIONS_BYTES", 10)
    app = SimpleNamespace()
    keys = [service.predictions_key("t", {"n": n}, "code") for n in (1, 2)]
    assert keys[0] != keys[1]
    for key in keys:
        service.keep_predictions(app, key, {"pred_C1.parquet": b"x" * 8})
    assert service.predictions_of(app, keys[0]) == {}
    assert set(service.predictions_of(app, keys[1])) == {"pred_C1.parquet"}
