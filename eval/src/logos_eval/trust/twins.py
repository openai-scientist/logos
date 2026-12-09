"""Twins: the real rows of a development dataset with an outcome simulated from a model fitted on
the real outcome (plasmode, Franklin 2014), so the truth of every claim is known.

- Only development datasets: the held-out datasets of ``eval/trust/split.json`` are refused, and
  before that file exists only the fixed list ``FALLBACK`` is allowed.
- A twin splits the rows once by its seed: a study pool the systems draw from, and a reservoir of
  truth that no system ever sees (``truth.py`` draws its training sets and its test set there).
- Three families generate the outcome, chosen by the seed so that no family of method is favoured:
  ``linear`` (logistic or linear), ``interaction`` (the same with pairwise products of the four
  strongest columns), ``boosted`` (gradient-boosted trees).
- An effect twin (Bank only, exposure ``contact == cellular``) keeps the logistic fit of the real
  outcome and puts its own coefficient beta on the exposure, as the bench-trust spike did.
- A simulated twin needs ``N >= 4 * n_study`` with ``n_study = min(TOPIC_SIZE, N // 4)`` and at
  least ``MIN_STUDY`` rows; a smaller dataset gets only the exact placebos on its real outcome.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from logos_eval.trust.topics import SPLIT_PATH

ROOT = Path(__file__).resolve().parents[4]
RAW = ROOT / ".cache" / "bench" / "s1" / "raw"

#: the development datasets before split.json exists
FALLBACK = (
    "bank_marketing",
    "breast_cancer_wisconsin",
    "wine",
    "concrete_strength",
    "california_housing",
    "ecoli",
    "abalone",
)
#: rows a study gets when the topic names no size (the spike's 2,000)
TOPIC_SIZE = 2000
#: the fewest rows a simulated twin may hand a system
MIN_STUDY = 500
FAMILIES = ("linear", "interaction", "boosted")

# Bank: the spike's columns. The three macro indices that move with emp.var.rate and `default`
# (three rows of "yes") are left out: kept, they make the design singular.
BANK_DEMO = ["age", "job", "marital", "education"]
BANK_Z = BANK_DEMO + [
    "housing",
    "loan",
    "month",
    "day_of_week",
    "campaign",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.conf.idx",
]


class TwinError(Exception):
    """A twin that may not or cannot be built."""


def held_out_datasets(path: Path = SPLIT_PATH) -> set[str] | None:
    if not path.exists():
        return None
    return set(json.loads(path.read_text(encoding="utf-8"))["datasets"])


def refuse_held_out(dataset: str, split: Path = SPLIT_PATH) -> None:
    """Raise unless ``dataset`` is a development dataset."""
    held = held_out_datasets(split)
    if held is not None and dataset in held:
        raise TwinError(f"{dataset} is a held-out dataset: no twin, no truth, no look")
    if held is None and dataset not in FALLBACK:
        raise TwinError(f"{dataset} is not in the fixed development list and split.json is absent")


# ---- the real data ---------------------------------------------------------------------------


@dataclass
class Data:
    name: str
    x: np.ndarray  # the design: numeric columns standardised, categorical ones as dummies
    columns: list[str]
    source: list[str]  # the variable each column of x comes from
    y: np.ndarray  # the real outcome
    kind: str  # "binary" or "continuous"
    sha256: str  # of the file the rows come from
    frame: pd.DataFrame | None = None  # the rows as read, for subgroups of the effect systems
    exposure: int | None = None  # the column of x that is the exposure of an effect twin


def design(frame: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, list[str], list[str]]:
    """The spike's design: numeric columns standardised, categorical ones as dummies with the
    most frequent level as reference and levels under 1% folded into it, columns that add no
    rank dropped."""
    parts, names, source = [], [], []
    for c in columns:
        if frame[c].dtype.kind in "if":
            v = frame[c].to_numpy(float)
            sd = v.std()
            parts.append(((v - v.mean()) / (sd if sd > 0 else 1.0))[:, None])
            names.append(c)
            source.append(c)
        else:
            share = frame[c].value_counts(normalize=True)
            top = share.index[0]
            v = frame[c].where(~frame[c].isin(share[share < 0.01].index), top)
            d = pd.get_dummies(v, prefix=c, dtype=float).drop(columns=f"{c}_{top}")
            parts.append(d.to_numpy())
            names += list(d.columns)
            source += [c] * d.shape[1]
    x = np.hstack(parts)
    # a column that the intercept and the columns before it already span adds nothing: housing
    # and loan are "unknown" on the same rows of Bank, the one-hot sex of Abalone sums to one
    flags, kept = [], np.ones((len(x), 1))
    for j in range(x.shape[1]):
        trial = np.hstack([kept, x[:, j : j + 1]])
        flags.append(bool(np.linalg.matrix_rank(trial) == trial.shape[1]))
        if flags[-1]:
            kept = trial
    keep = np.array(flags)
    return (
        x[:, keep],
        [n for n, k in zip(names, keep, strict=True) if k],
        [s for s, k in zip(source, keep, strict=True) if k],
    )


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _need(path: Path) -> Path:
    if not path.exists():
        raise TwinError(f"{path} is missing: run task bench:s1 -- fetch")
    return path


def _bank(raw: Path) -> Data:
    path = _need(raw / "x/bank/bank-additional/bank-additional/bank-additional-full.csv")
    frame = pd.read_csv(path, sep=";").drop(columns=["duration"])
    frame["T"] = (frame["contact"] == "cellular").astype(int)
    # the exposure stays 0 or 1, as in the spike, so beta is a log-OR per unit of exposure
    z, names, source = design(frame, BANK_Z)
    x = np.hstack([frame["T"].to_numpy(float)[:, None], z])
    names, source = ["T", *names], ["T", *source]
    y = (frame["y"] == "yes").to_numpy(float)
    return Data("bank_marketing", x, names, source, y, "binary", _sha(path), frame, exposure=0)


def _numeric(name: str, path: Path, frame: pd.DataFrame, target: str, kind: str, y) -> Data:
    features = [c for c in frame.columns if c != target]
    x, names, source = design(frame, features)
    return Data(name, x, names, source, np.asarray(y, float), kind, _sha(path))


def _bcw(raw: Path) -> Data:
    path = _need(raw / "x/bcw_diag/wdbc.data")
    frame = pd.read_csv(path, header=None).drop(columns=[0])
    y = (frame[1] == "M").to_numpy()
    frame.columns = [f"col{c}" for c in frame.columns]
    return _numeric("breast_cancer_wisconsin", path, frame, "col1", "binary", y)


def _wine(raw: Path) -> Data:
    # three cultivars; the twins use one outcome code path, so cultivar 1 against the others
    path = _need(raw / "x/wine/wine.data")
    frame = pd.read_csv(path, header=None)
    frame.columns = [f"col{c}" for c in frame.columns]
    return _numeric("wine", path, frame, "col0", "binary", frame["col0"] == 1)


def _concrete(raw: Path) -> Data:
    path = _need(raw / "x/concrete/Concrete_Data.xls")
    frame = pd.read_excel(path)
    frame.columns = [f"col{i}" for i in range(frame.shape[1])]
    target = frame.columns[-1]
    return _numeric("concrete_strength", path, frame, target, "continuous", frame[target])


def _california(raw: Path) -> Data:
    from sklearn.datasets import fetch_california_housing

    path = _need(raw / "sk/cal_housing_py3.pkz")
    frame = fetch_california_housing(
        data_home=str(path.parent), download_if_missing=False, as_frame=True
    ).frame
    target = "MedHouseVal"
    return _numeric("california_housing", path, frame, target, "continuous", frame[target])


def _imblearn(name: str, number: int):
    def load(raw: Path) -> Data:
        path = _need(raw / f"sk/zenodo/x{number}data.npz")
        with np.load(path) as arrays:
            data, label = arrays["data"], arrays["label"]
        frame = pd.DataFrame(data, columns=[f"f{i}" for i in range(data.shape[1])])
        frame["target"] = label
        return _numeric(name, path, frame, "target", "binary", label == 1)

    return load


LOADERS = {
    "bank_marketing": _bank,
    "breast_cancer_wisconsin": _bcw,
    "wine": _wine,
    "concrete_strength": _concrete,
    "california_housing": _california,
    "ecoli": _imblearn("ecoli", 1),
    "abalone": _imblearn("abalone", 5),
}


@cache
def load(dataset: str, raw: Path = RAW) -> Data:
    refuse_held_out(dataset)
    if dataset not in LOADERS:
        raise TwinError(f"no loader for {dataset}")
    return LOADERS[dataset](raw)


def study_size(n_rows: int) -> int:
    return min(TOPIC_SIZE, n_rows // 4)


def simulated_allowed(n_rows: int) -> bool:
    n_study = study_size(n_rows)
    return n_study >= MIN_STUDY and n_rows >= 4 * n_study


# ---- the generating models -------------------------------------------------------------------


def expit(v: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-v))


def logit_fit(a: np.ndarray, y: np.ndarray, maxiter: int = 100) -> dict | None:
    """Logistic regression by Newton's method on a design that already holds its intercept;
    None when it does not converge (separation) or the information is singular."""
    b = np.zeros(a.shape[1])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for _ in range(maxiter):
            p = expit(a @ b)
            info = a.T @ (a * (p * (1 - p))[:, None])
            try:
                step = np.linalg.solve(info, a.T @ (y - p))
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            b = b + step
            if np.max(np.abs(step)) < 1e-8:
                break
        else:
            return None
        try:
            cov = np.linalg.inv(a.T @ (a * (p * (1 - p))[:, None]))
        except np.linalg.LinAlgError:
            return None
    se = np.sqrt(np.diag(cov))
    if not np.all(np.isfinite(se)):
        return None
    return {"params": b, "se": se}


def _with_intercept(x: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((len(x), 1)), x])


def _interactions(x: np.ndarray, strength: np.ndarray, k: int = 4) -> np.ndarray:
    """x with the pairwise products of its ``k`` strongest columns of more than two values (a
    product of dummies separates the outcome in small cells)."""
    many = np.array([len(np.unique(x[:, j])) > 2 for j in range(x.shape[1])])
    top = [j for j in np.argsort(-np.abs(strength)) if many[j]][:k]
    pairs = [x[:, i] * x[:, j] for n, i in enumerate(top) for j in top[n + 1 :]]
    return np.hstack([x, np.column_stack(pairs)])


def _linear_mean(a: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return coef


def generating_model(data: Data, family: str, seed: int) -> tuple[np.ndarray, float, dict]:
    """(linear predictor or mean on every row, noise sd for a continuous outcome, parameters)."""
    x, y = data.x, data.y
    binary = data.kind == "binary"
    if family in ("linear", "interaction"):
        a = _with_intercept(x)
        first = logit_fit(a, y) if binary else {"params": _linear_mean(a, y)}
        if first is None:
            raise TwinError(f"{data.name}: the logistic fit of the real outcome does not converge")
        coef = first["params"]
        if family == "interaction":
            a = _with_intercept(_interactions(x, coef[1:]))
            fit = logit_fit(a, y) if binary else {"params": _linear_mean(a, y)}
            if fit is None:
                raise TwinError(f"{data.name}: the fit with interactions does not converge")
            coef = fit["params"]
        eta = a @ coef
        params: dict[str, Any] = {"coefficients": [round(float(c), 10) for c in coef]}
    elif family == "boosted":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        hyper = {"max_iter": 100, "learning_rate": 0.1, "max_leaf_nodes": 15}
        cls = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
        model = cls(**hyper, random_state=seed).fit(x, y)
        eta = model.decision_function(x) if binary else model.predict(x)
        params = {"hyper": hyper}
    else:
        raise TwinError(f"no family {family!r}")
    sd = 0.0 if binary else float(np.std(y - eta))
    params["predictor_sha256"] = hashlib.sha256(np.round(eta, 10).tobytes()).hexdigest()
    return eta, sd, params


# ---- the twin --------------------------------------------------------------------------------


@dataclass
class Twin:
    id: str
    dataset: str
    kind: str
    family: str
    seed: int
    n_study: int
    pool: np.ndarray  # rows the systems draw their study from
    reservoir: np.ndarray  # rows of truth, never given to a system
    eta: np.ndarray  # on every row of the dataset
    noise_sd: float
    params: dict
    beta: float | None = None  # the exposure's coefficient of an effect twin
    base: np.ndarray | None = None  # the linear predictor without the exposure
    truth: dict = field(default_factory=dict)  # filled by truth.py
    data: Data | None = field(default=None, repr=False)

    def simulate(self, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        if self.kind == "binary":
            return rng.binomial(1, expit(self.eta[rows])).astype(float)
        return self.eta[rows] + rng.normal(0.0, self.noise_sd, len(rows))

    def record(self) -> dict:
        """What the report keeps of the twin, with the sha256 of all of it."""
        body = {
            "id": self.id,
            "dataset": self.dataset,
            "kind": self.kind,
            "family": self.family,
            "seed": self.seed,
            "beta": self.beta,
            "n_study": self.n_study,
            "rows": {"pool": len(self.pool), "reservoir": len(self.reservoir)},
            "data_sha256": self.data.sha256 if self.data else None,
            "params": self.params,
            "truth": self.truth,
        }
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return {**body, "sha256": hashlib.sha256(text.encode()).hexdigest()}


def family_of(seed: int) -> str:
    """The family a seed gives: seeds that follow each other give the three families in turn."""
    return FAMILIES[seed % len(FAMILIES)]


def _split(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A quarter of the rows to the study pool, three quarters to the reservoir of truth."""
    order = np.random.default_rng([seed, 1]).permutation(n_rows)
    return np.sort(order[: n_rows // 4]), np.sort(order[n_rows // 4 :])


def build(dataset: str, seed: int, family: str | None = None, raw: Path = RAW) -> Twin:
    """A comparison twin: the family is the seed's (``family_of``) unless named."""
    data = load(dataset, raw)
    n_rows = len(data.y)
    if not simulated_allowed(n_rows):
        raise TwinError(f"{dataset} has {n_rows} rows: only the exact placebos, no simulated twin")
    family = family or family_of(seed)
    n_study = study_size(n_rows)
    pool, reservoir = _split(n_rows, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eta, sd, params = generating_model(data, family, seed)
    return Twin(
        f"{dataset}:{family}:{seed}",
        dataset,
        data.kind,
        family,
        seed,
        n_study,
        pool,
        reservoir,
        eta,
        sd,
        params,
        data=data,
    )


def build_effect(beta: float, seed: int, raw: Path = RAW) -> Twin:
    """An effect twin on Bank: the logistic fit of the real outcome on the exposure and the
    adjustment columns, with the exposure's coefficient replaced by ``beta``."""
    data = load("bank_marketing", raw)
    fit = logit_fit(_with_intercept(data.x), data.y, maxiter=200)
    if fit is None:
        raise TwinError("the logistic fit of Bank's real outcome does not converge")
    coef = fit["params"]
    t = data.x[:, data.exposure]
    base = coef[0] + np.delete(data.x, data.exposure, axis=1) @ np.delete(coef[1:], data.exposure)
    n_rows = len(data.y)
    n_study = study_size(n_rows)
    pool, reservoir = _split(n_rows, seed)
    params = {
        "coefficients": [round(float(c), 10) for c in coef],
        "real_exposure_coefficient": round(float(coef[1 + data.exposure]), 10),
        "exposure": "contact == cellular",
    }
    return Twin(
        f"bank_marketing:effect:{beta:g}:{seed}",
        "bank_marketing",
        "binary",
        "linear",
        seed,
        n_study,
        pool,
        reservoir,
        base + beta * t,
        0.0,
        params,
        beta=beta,
        base=base,
        data=data,
    )
