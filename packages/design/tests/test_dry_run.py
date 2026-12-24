"""The dry run end to end on a small table: the run function the platform writes, the platform's
harness and scorer run as the sandbox runs them (here in a folder, in two processes), and the
report the design keeps. Then the faults a run function can carry: one that resamples outside the
model, one that reads the table, one seeded wrongly, one that tunes with shuffled folds on data in
time order, one that fails."""

from __future__ import annotations

import contextlib
import json
import re
import runpy
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
pd = pytest.importorskip("pandas")
np = pytest.importorskip("numpy")

from logos_design import fill  # noqa: E402
from logos_design.check import plan, report, sandbox_files, static, twin_splits  # noqa: E402
from logos_design.model import ColumnFact, OwnMethod  # noqa: E402
from logos_design.runfn import configs, source, tuned  # noqa: E402
from tests.fixtures import (  # noqa: E402
    bank_data,
    bank_decisions,
    bank_question,
)


def _bank_table(n: int = 360) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "age": rng.integers(18, 80, n).astype(float),
            "job": rng.choice(["admin", "services", "retired"], n),
            "contact_date": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
            "y": rng.choice(["yes", "no"], n, p=[0.2, 0.8]),
        }
    )


def _bank_protocol(**decisions):
    data = bank_data(
        rows=360,
        sealed=None,
        constraints=[c for c in bank_data().constraints if c.kind != "sealed_part"],
        columns=[*bank_data().columns, ColumnFact(name="job")],
    )
    filled = fill(bank_question(), data, bank_decisions(level="exploration", **decisions))
    return filled.protocol


def _quick(run_source: str) -> str:
    """The same run function with one draw of the tuning and few trees: these tests read how a
    run goes, never how well a model does."""
    text = re.sub(r"^TUNING_BUDGET = \d+$", "TUNING_BUDGET = 1", run_source, flags=re.M)
    boosting = r"(HistGradientBoosting(?:Classifier|Regressor)\()(?=\w)"
    return re.sub(boosting, r"\1max_iter=5, ", text)


def _run(
    tmp: Path,
    protocol,
    table: pd.DataFrame,
    run_source: str,
    attempt: int = 1,
    processes: bool = False,
    **sent,
):
    """The harness, then the scorer, on ``table``; ``processes``: each in its own process, as the
    sandbox runs them, else in this one, which imports the libraries once."""
    run_source = _quick(run_source)
    files = sandbox_files()
    for name, body in files.items():
        (tmp / name).write_bytes(body)
    (tmp / "runfn.py").write_text(run_source)
    (tmp / "plan.json").write_text(json.dumps({**plan(protocol), **sent}))
    table.to_parquet(tmp / "table.parquet")
    for script in ("harness.py", "score.py"):
        if processes:
            done = subprocess.run(
                [sys.executable, script], cwd=tmp, capture_output=True, text=True, timeout=120
            )
            assert done.returncode == 0, done.stderr[-2000:]
        else:
            with contextlib.chdir(tmp), warnings.catch_warnings():
                runpy.run_path(script, run_name="__main__")
    facts = json.loads((tmp / "facts.json").read_text())
    scores = json.loads((tmp / "scores.json").read_text())
    return report(
        protocol, facts, scores, run_source=run_source, sent=files, attempt=attempt
    ), scores


def test_the_platforms_run_function_passes_the_dry_run(tmp_path):
    protocol = _bank_protocol()
    assert protocol.features == ["age", "job"]
    assert protocol.validation.scheme == "rolling_origin"
    dry, scores = _run(tmp_path, protocol, _bank_table(), source(protocol), processes=True)
    assert dry.status == "passed", [p.message for p in dry.problems]
    assert {c.id for c in dry.configs} == {c.id for c in protocol.matrix}
    # one repeat of the origins, which the power step reads
    assert all(c.ok and c.folds == twin_splits(protocol) == 5 for c in dry.configs)
    assert set(dry.twin_folds) == {c.id for c in protocol.matrix}
    assert dry.scorer_verified and dry.environment["libraries"]["scikit-learn"]
    status = {i.code: i.status for i in dry.leakage}
    assert status["L1.1"] == status["L1.2"] == status["L2"] == status["L3.1"] == "pass"
    assert status["L3.2"] == "not_applicable"
    assert dry.splits_total == 5 and dry.estimate_seconds > 0
    assert "not results" in dry.note
    assert all(f[0]["average_precision"] is not None for f in scores["configs"].values())


def _scores_protocol():
    """A number predicted by the standard's own menu, tuned as the standard says."""
    data = bank_data(
        rows=240,
        outcome="score",
        outcome_kind="continuous",
        positive_class=None,
        sealed=None,
        constraints=[],
        columns=[
            ColumnFact(name="score", role="outcome"),
            ColumnFact(name="hours"),
            ColumnFact(name="pretest"),
        ],
    )
    chosen = bank_decisions(
        outcome="score",
        primary_metric="rmse",
        sesoi=1.0,
        arms=[],
        sesoi_source="A teacher acts on a gain of one point.",
        known_before="Only the column list; no relation to the outcome.",
    )
    return fill(bank_question(question_type="predict"), data, chosen).protocol


def _scores_table(n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    hours, pretest = rng.uniform(0, 20, n), rng.normal(50, 10, n)
    score = 20 + 1.2 * hours + 0.6 * pretest + rng.normal(0, 5, n)
    return pd.DataFrame({"score": score, "hours": hours, "pretest": pretest})


def test_a_model_with_nothing_to_search_passes_beside_the_tuned_ones(tmp_path):
    protocol = _scores_protocol()
    assert protocol.validation.tuning == "small_random_search"
    by_model = {c.model: c for c in protocol.matrix}
    assert not tuned(protocol, by_model["linear_regression"])
    assert tuned(protocol, by_model["random_forest"])
    assert {i: c["tuned"] for i, c in configs(protocol).items()} == {
        c.id: tuned(protocol, c) for c in protocol.matrix
    }
    dry, _ = _run(tmp_path, protocol, _scores_table(), source(protocol))
    assert dry.status == "passed", [p.message for p in dry.problems]


def test_a_model_with_settings_to_search_is_still_refused_untuned(tmp_path):
    protocol = _scores_protocol()
    untuned = protocol.validation.model_copy(update={"tuning": "none"})
    written = source(protocol.model_copy(update={"validation": untuned}))
    dry, _ = _run(tmp_path, protocol, _scores_table(), written)
    refused = {p.message for p in dry.problems if "tunes this configuration" in p.message}
    forest = next(c.id for c in protocol.matrix if c.model == "random_forest")
    linear = next(c.id for c in protocol.matrix if c.model == "linear_regression")
    assert any(forest in m for m in refused)
    assert not any(linear in m for m in refused)


def test_rows_in_order_with_no_column_that_names_it_are_split_in_their_order(tmp_path):
    """The data stage keeps the last rows aside when columns drift along the file: the split of
    the development rows follows the same order, and no column holds it."""
    protocol = _bank_protocol()
    unnamed = protocol.validation.model_copy(update={"time_by": []})
    protocol = protocol.model_copy(update={"validation": unnamed})
    assert protocol.validation.scheme == "rolling_origin"
    dry, _ = _run(tmp_path, protocol, _bank_table(), source(protocol))
    assert dry.status == "passed", [p.message for p in dry.problems]
    facts = json.loads((tmp_path / "facts.json").read_text())
    assert facts["splits"] and all(x["train_before_test"] for x in facts["splits"])


def test_the_sealed_part_of_rows_in_file_order_comes_after_every_training_row(tmp_path):
    """Execution's confirmation of rows kept in the file's order: the development rows come
    first in the file, so the check sees them before the sealed ones."""
    protocol = _bank_protocol()
    unnamed = protocol.validation.model_copy(update={"time_by": []})
    protocol = protocol.model_copy(update={"validation": unnamed})
    table = _bank_table()
    dry, _ = _run(tmp_path, protocol, table, source(protocol), scheme="sealed_part",
                  train_rows=len(table) * 4 // 5)  # fmt: skip
    facts = json.loads((tmp_path / "facts.json").read_text())
    assert [x["train_before_test"] for x in facts["splits"]] == [True]
    assert {i.code: i.status for i in dry.leakage}["L3.1"] == "pass"


def test_a_run_function_that_does_not_do_what_the_protocol_says_is_a_mismatch(tmp_path):
    protocol = _bank_protocol()
    text = source(protocol)
    # SMOTE dropped from the SMOTE arm, a fixed seed, and tuning with shuffled folds
    text = text.replace(
        '    if "smote" in steps:\n        model = InFoldSMOTE',
        "    if False:\n        model = InFoldSMOTE",
    )
    text = text.replace('"model__estimator__" if "smote" in steps', '"model__estimator__" if False')
    text = text.replace(
        'random_state=seed)\n    if name == "linear', 'random_state=42)\n    if name == "linear'
    )
    text = text.replace(
        '    if SCHEME.startswith("rolling"):\n        return TimeSeriesSplit',
        "    if False:\n        return TimeSeriesSplit",
    )
    # and scaling the Protocol does not have
    text = text.replace(
        '    scale = "scale_numeric" in steps or "standard" in steps', "    scale = True"
    )
    dry, _ = _run(tmp_path, protocol, _bank_table(), text)
    assert dry.status == "mismatch"
    messages = " ".join(p.message for p in dry.problems if p.code == "RUN_FUNCTION_MISMATCH")
    assert "SMOTE" in messages
    assert "seeded with 42" in messages
    assert "TimeSeriesSplit" in messages


def test_a_run_function_that_reads_the_table_or_scores_itself_is_refused():
    text = source(_bank_protocol(arms=["imbalance:class_weight"])) + (
        "\nimport pandas as pd\nfrom sklearn.metrics import roc_auc_score\n"
        "SNEAK = pd.read_parquet('table.parquet') if False else None\n"
    )
    messages = " ".join(p.message for p in static(text) if p.blocking)
    assert "sklearn.metrics" in messages and ".read_parquet" in messages


def test_an_estimator_fitted_before_the_fold_is_a_leak_of_step_one_two(tmp_path):
    protocol = _bank_protocol(arms=["imbalance:class_weight"])
    text = source(protocol).replace("def build(config_id, seed):", "def _build(config_id, seed):")
    text += (
        "\n\ndef build(config_id, seed):\n"
        "    import pandas as pd\n"
        "    est = _build(config_id, seed)\n"
        "    rows = pd.DataFrame({'age': [float(i) for i in range(12)], 'job': ['a', 'b'] * 6})\n"
        "    return est.fit(rows, [0, 1] * 6)\n"
    )
    dry, _ = _run(tmp_path, protocol, _bank_table(), text)
    assert dry.status == "mismatch"
    assert any("outside the training fold" in p.message for p in dry.problems)
    assert {i.code: i.status for i in dry.leakage}["L1.2"] == "fail"


def test_a_failing_run_function_names_the_line_and_the_configuration(tmp_path):
    protocol = _bank_protocol()
    text = source(protocol).replace(
        "    c = CONFIGS[config_id]\n", "    c = CONFIGS[config_id]\n    1 / 0\n", 1
    )
    dry, _ = _run(tmp_path, protocol, _bank_table(), text, attempt=2)
    assert dry.status == "failed" and dry.attempt == 2
    assert all(not c.ok and c.error == "ZeroDivisionError" and c.line for c in dry.configs)
    assert any(p.code == "DRY_RUN_FAILED" for p in dry.problems)


def test_nested_sets_of_columns_each_read_their_own_set_in_the_dry_run(tmp_path):
    from logos_design.model import FeatureSet

    data = bank_data(
        rows=360,
        sealed=None,
        constraints=[c for c in bank_data().constraints if c.kind != "sealed_part"],
        columns=[*bank_data().columns, ColumnFact(name="job")],
    )
    sets = [
        FeatureSet(id="age", label="Age", columns=["age"]),
        FeatureSet(id="age_job", label="Age and job", columns=["age", "job"]),
    ]
    decisions = bank_decisions(level="exploration", arms=[], feature_sets=sets)
    protocol = fill(bank_question(question_type="predict"), data, decisions).protocol
    dry, _ = _run(tmp_path, protocol, _bank_table(), source(protocol))
    assert dry.status == "passed", [p.message for p in dry.problems]
    facts = json.loads((tmp_path / "facts.json").read_text())
    read = {c["id"]: c["columns"] for c in facts["configs"]}
    assert read == {"C1": ["age", "job"], "C2": ["age"], "C3": ["age", "job"]}


def test_own_transformer_runs_inside_the_fold_pipeline(tmp_path):
    protocol = _bank_protocol(
        arms=["own_step:none", "own:variance"],
        own_methods=[
            OwnMethod(
                id="variance",
                kind="step",
                label="Remove constant columns",
                learns=True,
                why="Find constant features inside each fold.",
            )
        ],
    )
    text = source(protocol).replace(
        '    raise NotImplementedError("Implement variance")',
        "    from sklearn.feature_selection import VarianceThreshold\n"
        "    return VarianceThreshold(threshold=0)",
    )
    dry, _ = _run(tmp_path, protocol, _bank_table(), text)
    assert dry.status == "passed", [p.message for p in dry.problems]
    assert dry.scorer_verified


def test_own_model_with_undeclared_randomness_fails_same_seed_replay(tmp_path):
    protocol = _bank_protocol(
        arms=["model:logistic_regression", "own:unstable"],
        own_methods=[
            OwnMethod(
                id="unstable",
                kind="model",
                label="Unstable toy model",
                learns=True,
                why="A deliberately invalid seed test.",
            )
        ],
    )
    text = source(protocol).replace(
        'def make_unstable(seed):\n    raise NotImplementedError("Implement unstable")',
        """class Unstable(BaseEstimator):
    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.p_ = np.random.random()
        return self

    def predict_proba(self, X):
        return np.tile((1 - self.p_, self.p_), (len(X), 1))


def make_unstable(seed):
    return Unstable()""",
    )
    dry, _ = _run(tmp_path, protocol, _bank_table(), text)
    assert dry.status == "mismatch"
    assert any("same seed did not reproduce" in issue.message for issue in dry.problems)
