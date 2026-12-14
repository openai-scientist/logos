"""Labels that may be wrong, by confident learning (cleanlab, Apache-2.0, pinned 2.9.x).

It needs predictions of the outcome made out of fold, so it reads the outcome: it runs only after
the seal, only on the exploration rows, through the gate, which writes a ``Look``. Before a seal
the gate refuses and so does this. The model is a logistic regression over the measured columns
(missing numbers filled and levels coded inside each fold). What it returns is a signal for
someone to read, never a deletion: the finding holds counts, and the row positions stay with the
caller."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from logos_data.objects import DatasetVersion, Finding
from logos_data.params import Params
from logos_dataset.findings import make, skipped
from logos_dataset.profile import View
from logos_dataset.seal import SealGate, rows_digest
from logos_dataset.suite import _outcome_values, _part

CHECK = "label_issues"


@dataclass
class LabelIssues:
    finding: Finding
    positions: np.ndarray  # row positions of layer 1 flagged; not part of the finding


def _model(numeric: list[str], categorical: list[str], seed: int):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    parts = []
    if numeric:
        parts.append(
            ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric)
        )
    if categorical:
        coder = make_pipeline(
            SimpleImputer(strategy="constant", fill_value="(missing)"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        parts.append(("levels", coder, categorical))
    return make_pipeline(
        ColumnTransformer(parts), LogisticRegression(max_iter=2000, random_state=seed)
    )


def label_issues(
    view: View, gate: SealGate, version: DatasetVersion, p: Params | None = None
) -> LabelIssues:
    """The exploration rows whose label confident learning doubts. Raises ``NotSealed`` before a
    seal; a numeric outcome gives a skipped finding (``numeric_outcome``)."""
    from cleanlab.filter import find_label_issues
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    p = p or Params()
    if view.outcome is None:
        raise ValueError("label issues need an outcome")
    features = [*view.numeric, *view.categorical][: p.max_candidates]
    rows = gate.exploration(CHECK, [view.outcome, *features])
    based_on = [version.id, gate.seal.id]  # type: ignore[union-attr]
    labels, numeric = _outcome_values(view, rows, p.ordinal_max_levels)
    if numeric:
        found = skipped(CHECK, [], "numeric_outcome", based_on=based_on)
        return LabelIssues(found, np.array([], int))
    held = labels.notna().to_numpy()
    codes, classes = pd.factorize(labels[held])
    sizes = np.bincount(codes)
    if len(classes) < 2 or sizes.min() < p.mislabel_folds:
        return LabelIssues(skipped(CHECK, [], "too_few_rows", based_on=based_on), np.array([], int))
    cells = view.typed.loc[rows.index[held]]
    numeric_cols = list(view.numeric)
    categorical = [c for c in view.categorical if c in features]
    table = cells[[*[c for c in numeric_cols if c in features], *categorical]].copy()
    for name in categorical:
        table[name] = table[name].astype(object).where(table[name].notna(), np.nan)
    seed = gate.seal.seed  # type: ignore[union-attr]
    folds = StratifiedKFold(p.mislabel_folds, shuffle=True, random_state=seed % (2**32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chances = cross_val_predict(
            _model([c for c in numeric_cols if c in features], categorical, seed % (2**32)),
            table,
            codes,
            cv=folds,
            method="predict_proba",
        )
        # one process: its pool forks, and a fork waits for ever, holding every thread of the
        # server, when another thread is inside a parallel matrix product
        doubted = find_label_issues(labels=codes, pred_probs=chances, n_jobs=1)
    positions = np.flatnonzero(held)[doubted]
    tier1_positions = view.raw.index.get_indexer(rows.index[positions])
    finding = make(
        CHECK,
        CHECK,
        [view.outcome],
        counts={"n_rows": int(held.sum()), "n_issues": int(doubted.sum())},
        statistics={
            "rows_digest": rows_digest(tier1_positions),
            "model": "logistic_regression",
            "folds": p.mislabel_folds,
        },
        params={"folds": p.mislabel_folds, "filter": "cleanlab.filter.find_label_issues"},
        seed=seed,
        part=_part(gate),
        reads_outcome=True,
        based_on=based_on,
    )
    signal = Finding(**{**finding.model_dump(exclude={"id"}), "status": "signal"})
    return LabelIssues(signal, np.asarray(tier1_positions, dtype=int))
