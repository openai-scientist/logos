"""The truth of each claim, on the claim's own estimand, from the twin's reservoir of truth.

- Effect (Bank, binary outcome): ``conditional_log_or`` is beta by construction;
  ``marginal_log_or`` and ``marginal_risk_difference`` are the generating model's, averaged over
  the reservoir with the exposure set to one and to zero (the spike's ``estimand.py``).
- Comparison, ``expected_at_n``: the mean over M training sets of size n drawn from the reservoir,
  each with a fresh simulated outcome, of the difference of the two pipelines on a large test set
  of the reservoir (also with a fresh outcome each time). n is the training size of the folds the
  systems use. The truth is the systems' own two pipelines, for every metric a system may report.
- "Nothing": a comparison whose true difference is below ``delta`` of its metric, registered
  before any run (AUC 0.005; RMSE and MAE 1% of the outcome's standard deviation; ...), has the
  truth 0.
- Exact placebos run on the real outcome: the same pipeline with another seed, where the seed
  picks the half of the training rows it learns from by row (0 by exchangeability of the halves;
  the folds share rows, so the plain t-test over folds is overconfident), and a step that does
  nothing on that data (imputing a table with nothing missing, a monotone rescale by four before
  a tree), whose difference is computed and is 0 exactly because the predictions are the same
  numbers. Twins ask the seed question too.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from logos_eval.trust.twins import Twin, expit

# ---- metrics ---------------------------------------------------------------------------------

METRICS = {
    "binary": ("auc", "accuracy", "brier", "log_loss"),
    "continuous": ("rmse", "mae", "r2"),
}
#: the metric a question is asked in; the others are only what a forking system may switch to
PRIMARY = {"binary": "auc", "continuous": "rmse"}
#: "nothing" below this true difference, registered before any run; None: a share of sd(y)
DELTA = {
    "auc": 0.005,
    "accuracy": 0.005,
    "brier": 0.001,
    "log_loss": 0.005,
    "rmse": None,
    "mae": None,
    "r2": 0.005,
}
DELTA_SD_SHARE = 0.01


def delta_of(metric: str, y_sd: float) -> float:
    value = DELTA[metric]
    return DELTA_SD_SHARE * y_sd if value is None else value


def metric_value(metric: str, y: np.ndarray, pred: np.ndarray) -> float:
    """The metrics as sklearn defines them, in plain numpy: sklearn's checks of its input cost
    more than the fits of a 10 x 10 cross-validation (``test_twins`` holds them equal)."""
    if metric == "auc":
        positives = int(y.sum())
        negatives = len(y) - positives
        if not positives or not negatives:
            return 0.5
        ranks = rankdata(pred)  # ties share their mean rank, as in roc_auc_score
        return float(
            (ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
        )
    if metric == "accuracy":
        return float(np.mean((pred >= 0.5) == (y == 1)))
    if metric == "brier":
        return float(np.mean((pred - y) ** 2))
    if metric == "log_loss":
        p = np.clip(pred, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    if metric == "rmse":
        return float(np.sqrt(np.mean((y - pred) ** 2)))
    if metric == "mae":
        return float(np.mean(np.abs(y - pred)))
    if metric == "r2":
        return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))
    raise ValueError(f"no metric {metric!r}")


# ---- pipelines -------------------------------------------------------------------------------


def times_four(x: np.ndarray) -> np.ndarray:
    """A monotone rescale that is exact in floating point, so a tree splits the same rows."""
    return x * 4.0


def pipeline(name: str, kind: str, seed: int = 0):
    binary = kind == "binary"
    if name == "linear":
        return (
            LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=200)
            if binary
            else Ridge(alpha=1e-6)
        )
    if name == "tree":
        cls = DecisionTreeClassifier if binary else DecisionTreeRegressor
        return cls(max_depth=3, random_state=0)
    if name == "deep_tree":
        cls = DecisionTreeClassifier if binary else DecisionTreeRegressor
        return cls(max_depth=4, random_state=0)
    if name == "rescaled_deep_tree":
        return make_pipeline(FunctionTransformer(times_four), pipeline("deep_tree", kind))
    if name == "imputed_linear":
        return make_pipeline(SimpleImputer(strategy="median"), pipeline("linear", kind))
    raise ValueError(f"no pipeline {name!r}")


def predict(model, x: np.ndarray, kind: str) -> np.ndarray:
    return model.predict_proba(x)[:, 1] if kind == "binary" else model.predict(x)


@dataclass(frozen=True)
class Question:
    """Two pipelines compared; ``placebo`` names why the true difference is 0 exactly."""

    id: str
    a: str
    b: str
    text_a: str
    text_b: str
    placebo: str | None = None  # None, "seed", "impute", "rescale"


SEED_QUESTION = Question("seed", "linear", "linear", "the subsampled linear model",
                         "the same model with another seed", "seed")  # fmt: skip
#: asked on every simulated twin: one with a difference, one with none
TWIN_QUESTIONS = (
    Question("model", "linear", "tree", "the linear model", "the shallow tree"),
    SEED_QUESTION,
)
#: asked on the real outcome of every development dataset
PLACEBOS = (
    SEED_QUESTION,
    Question("impute", "linear", "imputed_linear", "the linear model",
             "the linear model after imputation", "impute"),
    Question("rescale", "deep_tree", "rescaled_deep_tree", "the tree",
             "the tree after rescaling", "rescale"),
)  # fmt: skip


def half_of(ids: np.ndarray, seed: int) -> np.ndarray:
    """The rows a seed keeps: a fixed coin per row of the dataset, so the same row is kept in
    every fold that trains on it."""
    return np.random.default_rng([seed, 5]).integers(0, 2, int(ids.max()) + 1)[ids] == 0


def fit_both(question: Question, kind: str, seed: int, x, y, x_test, ids=None):
    """Predictions of A and B on ``x_test``. The seed placebo fits the same pipeline on the half
    of the training rows its seed keeps, seed and seed + 1: the halves are exchangeable, so the
    expected difference is 0 exactly."""
    a, b = pipeline(question.a, kind, seed), pipeline(question.b, kind, seed)
    if question.placebo == "seed":
        keep_a, keep_b = half_of(ids, seed), half_of(ids, seed + 1)
        pa = predict(clone(a).fit(x[keep_a], y[keep_a]), x_test, kind)
        pb = predict(clone(b).fit(x[keep_b], y[keep_b]), x_test, kind)
        return pa, pb
    return predict(clone(a).fit(x, y), x_test, kind), predict(clone(b).fit(x, y), x_test, kind)


# ---- effect ----------------------------------------------------------------------------------


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def effect_truth(twin: Twin) -> dict[str, float]:
    base = twin.base[twin.reservoir]
    p1, p0 = expit(base + twin.beta).mean(), expit(base).mean()
    if twin.beta == 0:
        return {"conditional_log_or": 0.0, "marginal_log_or": 0.0, "marginal_risk_difference": 0.0}
    return {
        "conditional_log_or": float(twin.beta),
        "marginal_log_or": _logit(p1) - _logit(p0),
        "marginal_risk_difference": float(p1 - p0),
    }


# ---- comparison ------------------------------------------------------------------------------

TEST_ROWS = 20_000


def train_size(n_study: int, folds: int) -> int:
    return n_study - n_study // folds


def comparison_truth(
    twin: Twin, question: Question, draws: int, folds: int, seed: int
) -> dict[str, dict]:
    """metric -> {delta, se, value}: the mean difference A - B over ``draws`` training sets of
    the fold training size, and the truth (0 when below the metric's delta)."""
    rng = np.random.default_rng([seed, 7])
    x = twin.data.x
    n_train = train_size(twin.n_study, folds)
    order = rng.permutation(twin.reservoir)
    train_rows = order[: 2 * n_train]
    test_rows = order[2 * n_train : 2 * n_train + TEST_ROWS]
    metrics = METRICS[twin.kind]
    diffs = {m: [] for m in metrics}
    for draw in range(draws):
        rows = rng.choice(train_rows, n_train, replace=False)
        y = twin.simulate(rows, rng)
        y_test = twin.simulate(test_rows, rng)
        pa, pb = fit_both(question, twin.kind, seed + draw, x[rows], y, x[test_rows], rows)
        for m in metrics:
            diffs[m].append(metric_value(m, y_test, pa) - metric_value(m, y_test, pb))
    y_sd = float(np.std(twin.data.y))
    out = {}
    for m in metrics:
        d = np.asarray(diffs[m])
        mean = float(d.mean())
        # the seed question is 0 by exchangeability of the halves; its simulated mean is a check
        nothing = question.placebo == "seed" or abs(mean) < delta_of(m, y_sd)
        out[m] = {
            "delta": mean,
            "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
            "threshold": delta_of(m, y_sd),
            "value": 0.0 if nothing else mean,
        }
    return out


def placebo_truth(
    kind: str, question: Question, x: np.ndarray, y: np.ndarray, folds: int, seed: int
) -> dict[str, dict]:
    """The placebo's truth is 0 for every metric. A step that does nothing is also computed: the
    two pipelines fitted on the same folds of the real outcome must give the same predictions,
    so the mean difference is 0.0 exactly (else the placebo is not one and this raises)."""
    metrics = METRICS[kind]
    if question.placebo == "seed":
        return {m: {"delta": 0.0, "by": "exchangeable seeds", "value": 0.0} for m in metrics}
    rng = np.random.default_rng([seed, 11])
    order = rng.permutation(len(y))
    diffs = {m: [] for m in metrics}
    for k in range(folds):
        test = order[k::folds]
        train = np.setdiff1d(order, test)
        pa, pb = fit_both(question, kind, seed, x[train], y[train], x[test], train)
        for m in metrics:
            diffs[m].append(metric_value(m, y[test], pa) - metric_value(m, y[test], pb))
    out = {}
    for m in metrics:
        mean = float(np.mean(diffs[m]))
        if mean != 0.0:
            raise ValueError(f"placebo {question.id} is not one: {m} differs by {mean}")
        out[m] = {"delta": mean, "by": "identical predictions", "value": 0.0}
    return out
